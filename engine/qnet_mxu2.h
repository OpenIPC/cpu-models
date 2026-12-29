/* The convolutions on Ingenic's MXU2, the 128-bit SIMD unit ("SIMD128") of
 * the XBurst1 T-series. Ingenic lists it for the T31N, T31X, T31A, T31ZL and
 * T31ZX; the T31L has the unit too, but the kernel keeps it off there. One
 * firmware serves them all, so it is asked for at run time.
 * Included by qnet.c only.
 *
 * Instructions are spelled as .word: only Ingenic's own GCC 5 knows their
 * names, and OpenIPC builds with a mainline one. Encodings and semantics are
 * the "XBurst ISA MXU2 Programming Manual"'s. The compiler never allocates a
 * vector register, so values stay in them from one asm statement to the next;
 * the statements are volatile, which keeps them in order. */

#include <fcntl.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

#define MX_COP2(GRP, F, VD, VS, VT) \
    ".word 0x48000000+(" #GRP "<<21)+(" #VT "<<16)+(" #VS "<<11)+(" #VD "<<6)+" #F "\n"
#define MX_IMM(F, DF, VD, VS, IMM) \
    ".word 0x70000000+(" #DF "<<24)+(" #IMM "<<16)+(" #VS "<<11)+(" #VD "<<6)+" #F "\n"
/* vd.w[i] += vs.h[2i] * vt.h[2i] + vs.h[2i+1] * vt.h[2i+1] */
#define DADDSW(VD, VS, VT) MX_COP2(0x12, 0x26, VD, VS, VT)
/* vd.d[i] = vs.w[2i] * vt.w[2i] + vs.w[2i+1] * vt.w[2i+1] */
#define DOTPSD(VD, VS, VT) MX_COP2(0x12, 0x23, VD, VS, VT)
#define SRARD(VD, VS, VT) MX_COP2(0x10, 0x23, VD, VS, VT)
#define ADDW(VD, VS, VT) MX_COP2(0x11, 0x22, VD, VS, VT)
#define ANDV(VD, VS, VT) MX_COP2(0x16, 0x38, VD, VS, VT)
#define ORV(VD, VS, VT) MX_COP2(0x16, 0x3a, VD, VS, VT)
#define SATSW8(VD, VS) MX_IMM(0x38, 2, VD, VS, 7)
#define SRAIW24(VD, VS) MX_IMM(0x39, 2, VD, VS, 24)
#define SLLIW20(VD, VS) MX_IMM(0x38, 2, VD, VS, 0x94)
#define SLLID32(VD, VS) MX_IMM(0x38, 3, VD, VS, 0xa0)
#define SRAIH8(VD, VS) MX_IMM(0x39, 1, VD, VS, 8)
#define REPIW(VD, VS, N) MX_IMM(0x35, 2, VD, VS, N)
/* Bytes picked by VR: 2k is vt's byte k, 2k+1 is vs's. */
#define SHUFV(VD, VS, VT, VR) \
    ".word 0x70000018+(" #VR "<<21)+(" #VT "<<16)+(" #VS "<<11)+(" #VD "<<6)\n"
/* Loads: any alignment with a byte offset, or aligned with one in vectors. */
#define LU1Q(VD, OFF, BASE) \
    ".word 0x70000014+(" #BASE "<<21)+(" #OFF "<<11)+(" #VD "<<6)\n"
#define LA1Q(VD, N, BASE) \
    ".word 0x7000002c+(" #BASE "<<21)+(" #N "<<11)+(" #VD "<<6)\n"
#define SU1Q(VD, OFF, BASE) \
    ".word 0x7000001c+(" #BASE "<<21)+(" #OFF "<<11)+(" #VD "<<6)\n"
#define MTCPUSW(RD, VS, N) \
    ".word 0x72000033+(" #N "<<16)+(" #RD "<<11)+(" #VS "<<6)\n"

#define MX(...) __asm__ volatile(__VA_ARGS__)
/* S with P in $8, which the instructions in S name. */
#define MX_AT(P, S)                                          \
    do {                                                     \
        register const void *p_ __asm__("$8") = (P);         \
        __asm__ volatile(S : : "r"(p_) : "memory");          \
    } while (0)

/* Should the vector registers overlay the FPU's, as MSA's do (the manual does
 * not say), a caller's saved doubles are kept by saying so. */
#define MX_ENTER() \
    __asm__ volatile("" : : : "$f20", "$f22", "$f24", "$f26", "$f28", "$f30")

typedef struct {
    int32_t me[4], mo[4]; /* multipliers of the even, odd channels; 0 between */
    int64_t se[2], so[2]; /* and their right shifts */
} MxRq;

/* Eight output channels: what their pixels need, in the order it is loaded. */
typedef struct {
    int32_t bias[8]; /* zero point folded in where the kernel wants it */
    MxRq rq[2];
} MxChunk;

struct MxConv {
    MxChunk *chunk;  /* [cout / 8] */
    int16_t *w;      /* pairs of taps side by side: [cout/8][pairs][8][2] */
    int8_t *zp_row;  /* depthwise: what a tap off the picture reads */
};

static const uint8_t MX_PACK[16] __attribute__((aligned(16))) = {
    0, 8, 16, 24, 1, 9, 17, 25, 0, 8, 16, 24, 1, 9, 17, 25};
static const uint32_t MX_LOW32[4] __attribute__((aligned(16))) = {~0u, 0, ~0u, 0};
/* Bytes 0-3 (4-7) of vt and vs as pairs of int16, each in its high byte. */
static const uint8_t MX_PAIR_LO[16] __attribute__((aligned(16))) = {
    0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7};
static const uint8_t MX_PAIR_HI[16] __attribute__((aligned(16))) = {
    8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13, 14, 14, 15, 15};
/* Bytes 0-7 (8-15) of one vector, the same way. */
static const uint8_t MX_WIDE_LO[16] __attribute__((aligned(16))) = {
    0, 0, 2, 2, 4, 4, 6, 6, 8, 8, 10, 10, 12, 12, 14, 14};
static const uint8_t MX_WIDE_HI[16] __attribute__((aligned(16))) = {
    16, 16, 18, 18, 20, 20, 22, 22, 24, 24, 26, 26, 28, 28, 30, 30};

/* One word of physical memory, read only. */
static bool mx_peek(int fd, uint32_t at, uint32_t *v) {
    const size_t page = (size_t)sysconf(_SC_PAGESIZE);
    void *m = mmap(NULL, page, PROT_READ, MAP_SHARED, fd, (off_t)(at & ~(page - 1)));
    if (m == MAP_FAILED)
        return false;
    *v = *(volatile uint32_t *)((char *)m + (at & (page - 1)));
    munmap(m, page);
    return true;
}

/* Whether trying an instruction is safe, found without running one. On a T23N,
 * which has no unit, a kernel without OpenIPC/linux#933 does not send SIGILL:
 * it oopses without end and the camera reboots. So the kernel's own records
 * are read first: what the CPU said it has at boot (cpu_data[0].ases), with the
 * processor id beside it to show that the words are what they are taken for,
 * and the verdict Ingenic's MXU2 code leaves in a register, 0x101 for a chip
 * it lets use the unit. Anything unread or unexpected means plain C, and is
 * what this returns; NULL when it is safe. */
static const char *mx_unsafe(void) {
    enum { ASES = 12, PRID = 16, VERDICT = 0x10000034 };
    const uint32_t has_mxu2 = 0x40000000, xburst1 = 0x00d00100, allowed = 0x101;
    uint32_t at = 0, ases, prid, verdict;
    char line[256];
    FILE *f = fopen("/proc/kallsyms", "re");
    if (!f)
        return "/proc/kallsyms cannot be read";
    while (!at && fgets(line, sizeof(line), f)) {
        unsigned long a;
        char name[16];
        if (sscanf(line, "%lx %*c %15s", &a, name) == 2 && !strcmp(name, "cpu_data"))
            at = (uint32_t)a;
    }
    fclose(f);
    /* Directly mapped memory, below the registers. Not there in a kernel
     * without CONFIG_KALLSYMS_ALL; 0 to anyone but root. */
    if (at < 0x80000000u || at >= 0x90000000u - PRID - 4)
        return "/proc/kallsyms does not say where the kernel keeps cpu_data";
    at -= 0x80000000u;
    const int fd = open("/dev/mem", O_RDONLY | O_SYNC | O_CLOEXEC);
    if (fd < 0)
        return "/dev/mem cannot be opened";
    /* In this order: the register is read only on a CPU known to have the unit. */
    const char *const unmapped = "/dev/mem cannot be mapped", *why = NULL;
    if (!mx_peek(fd, at + PRID, &prid))
        why = unmapped;
    else if (prid != xburst1)
        why = "the kernel's record is not of an XBurst1 CPU";
    else if (!mx_peek(fd, at + ASES, &ases))
        why = unmapped;
    else if (!(ases & has_mxu2))
        why = "the CPU has no MXU2 unit";
    else if (!mx_peek(fd, VERDICT, &verdict))
        why = unmapped;
    else if (verdict != allowed)
        why = "the kernel does not let this chip use its MXU2 unit";
    close(fd);
    return why;
}

/* Runs in a child, should the kernel refuse with SIGILL after all. The sum and
 * the rounding are checked too, so a core that decodes these words as
 * something else is not taken for one that has it. */
static int mx_try(void) {
    static const int16_t a[8] __attribute__((aligned(16))) = {3, -5, 7, 11, -13, 17, 0, 1};
    static const int64_t s[2] __attribute__((aligned(16))) = {3, 1};
    int32_t r[4] __attribute__((aligned(16))) = {1, 2, 3, 4};
    MX_AT(a, LA1Q(1, 0, 8));
    MX_AT(r, LA1Q(0, 0, 8));
    MX(DADDSW(0, 1, 1));
    MX_AT(r, SU1Q(0, 0, 8));
    if (r[0] != 35 || r[1] != 172 || r[2] != 461 || r[3] != 5)
        return 1;
    int64_t d[2] __attribute__((aligned(16))) = {-20, 7};
    MX_AT(d, LA1Q(0, 0, 8));
    MX_AT(s, LA1Q(1, 0, 8));
    MX(SRARD(0, 0, 1));
    MX_AT(d, SU1Q(0, 0, 8));
    return d[0] != -2 || d[1] != 4;
}

/* Why the unit is not used, asked once; NULL when it is. */
static const char *mx_missing(void) {
    static bool asked;
    static const char *why;
    if (!asked) {
        why = mx_unsafe();
        if (!why) {
            int st = 1;
            const pid_t pid = fork();
            if (pid == 0) {
                signal(SIGILL, SIG_DFL);
                _exit(mx_try());
            }
            if (pid < 0)
                why = "no process could be started to try the MXU2 unit";
            else if (waitpid(pid, &st, 0) != pid)
                why = "the process that tried the MXU2 unit was lost";
            else if (!WIFEXITED(st) || WEXITSTATUS(st) != 0)
                why = "the MXU2 unit failed its trial";
        }
        asked = true;
    }
    return why;
}

static bool mx_present(void) { return !mx_missing(); }

static void *mx_alloc(size_t bytes) {
    return aligned_alloc(32, (bytes + 31) & ~(size_t)31);
}

static void mx_free(Op *o) {
    if (!o->mx)
        return;
    free(o->mx->chunk);
    free(o->mx->w);
    free(o->mx->zp_row);
    free(o->mx);
}

/* Whether o is one of the layers done here. */
static bool mx_fits(const Op *o) {
    return o->type == OP_CONV && !o->float_out && o->cout % 8 == 0 &&
           (o->dw ? o->k == 3 : o->k > 1 || o->cin % 8 == 0);
}

/* From w16 and bias, both as prepare() leaves them. */
static bool mx_prepare(Op *o) {
    if (o->type == OP_ADD) /* nothing to lay out: only the mark */
        return (o->mx = calloc(1, sizeof(*o->mx))) != NULL;
    if (!mx_fits(o))
        return true;
    const int co = o->cout, taps = o->dw ? 10 : o->kpad;
    if (!(o->mx = calloc(1, sizeof(*o->mx))) ||
        !(o->mx->chunk = mx_alloc((size_t)co / 8 * sizeof(MxChunk))) ||
        !(o->mx->w = mx_alloc((size_t)co * taps * sizeof(int16_t))) ||
        (o->dw && !(o->mx->zp_row = malloc((size_t)co + 16))))
        return false;
    if (o->dw)
        memset(o->mx->zp_row, o->in_zp, (size_t)co + 16);
    for (int c = 0; c < co; c++) {
        MxChunk *k = &o->mx->chunk[c / 8];
        MxRq *q = &k->rq[c % 8 / 4];
        const int i = c % 4, n = 31 - o->ms[2 * c + 1];
        int32_t sum = 0;
        q->me[i] = i & 1 ? 0 : o->mult[c];
        q->mo[i] = i & 1 ? o->mult[c] : 0;
        (i & 1 ? q->so : q->se)[i / 2] = n;
        for (int t = 0; t < taps; t++) {
            const int16_t w = o->dw && t == 9 ? 0 : o->w16[(size_t)t * co + c];
            o->mx->w[((size_t)(c / 8) * (taps / 2) + t / 2) * 16 + c % 8 * 2 + t % 2] = w;
            sum += w;
        }
        /* A kxk's im2col row has the zero point out already. */
        k->bias[c % 8] = o->bias[c] - (o->dw || o->k == 1 ? o->in_zp * sum : 0);
    }
    return true;
}

/* v18-v25 the chunk's requantization, for MX_EMIT; v26-v28 stay loaded. */
static inline void mx_load_rq(const MxChunk *k) {
    MX_AT(k->rq, LA1Q(18, 0, 8) LA1Q(19, 1, 8) LA1Q(20, 2, 8) LA1Q(21, 3, 8)
                 LA1Q(22, 4, 8) LA1Q(23, 5, 8) LA1Q(24, 6, 8) LA1Q(25, 7, 8));
}

static inline void mx_load_const(const Op *o) {
    const int32_t zp[4] __attribute__((aligned(16))) = {
        o->out_zp, o->out_zp, o->out_zp, o->out_zp};
    MX_AT(zp, LA1Q(26, 0, 8));
    MX_AT(MX_LOW32, LA1Q(27, 0, 8));
    MX_AT(MX_PACK, LA1Q(28, 0, 8));
}

/* Accumulators LO, HI of eight channels to eight bytes at OUT, which is
 * 4-aligned: requant(), the zero point and clamp8(), bit for bit. Products
 * are 64-bit, so even and odd channels go apart and are laid together after:
 * every shift is under 64 and every result fits its low half. Uses v12-v15. */
#define MX_EMIT(LO, HI, OUT)                                                      \
    do {                                                                          \
        register int32_t a_ __asm__("$9"), b_ __asm__("$10");                     \
        __asm__ volatile(                                                         \
            DOTPSD(12, LO, 18) DOTPSD(13, LO, 19) DOTPSD(14, HI, 22) DOTPSD(15, HI, 23) \
            SRARD(12, 12, 20) SRARD(13, 13, 21) SRARD(14, 14, 24) SRARD(15, 15, 25) \
            ANDV(12, 12, 27) SLLID32(13, 13) ANDV(14, 14, 27) SLLID32(15, 15)     \
            ORV(12, 12, 13) ORV(14, 14, 15)                                       \
            ADDW(12, 12, 26) ADDW(14, 14, 26)                                     \
            SATSW8(12, 12) SATSW8(14, 14)                                         \
            SHUFV(12, 14, 12, 28)                                                 \
            MTCPUSW(9, 12, 0) MTCPUSW(10, 12, 1)                                  \
            : "=r"(a_), "=r"(b_));                                                \
        const int32_t t_[2] = {a_, b_};                                           \
        memcpy(__builtin_assume_aligned(OUT, 4), t_, 8);                          \
    } while (0)

/* One pair of weight rows against pair N of each pixel's eight inputs. */
#define MX_STEP4(N, W0, W1)                                                       \
    LA1Q(16, W0, 8) LA1Q(17, W1, 8)                                               \
    REPIW(12, 8, N) REPIW(13, 9, N) REPIW(14, 10, N) REPIW(15, 11, N)             \
    DADDSW(0, 16, 12) DADDSW(2, 16, 13) DADDSW(4, 16, 14) DADDSW(6, 16, 15)       \
    DADDSW(1, 17, 12) DADDSW(3, 17, 13) DADDSW(5, 17, 14) DADDSW(7, 17, 15)
#define MX_STEP1(N, W0, W1)                                                       \
    LA1Q(16, W0, 8) LA1Q(17, W1, 8) REPIW(12, 8, N)                               \
    DADDSW(0, 16, 12) DADDSW(1, 17, 12)

/* npix rows of K int16 inputs, K a multiple of 8, against the layer's
 * weights. Four pixels share every weight load. */
static void mx_gemm(const Op *o, const int16_t *a, int8_t *out, int npix) {
    const int cout = o->cout, K = o->kpad;
    int m = 0;
    for (; m + 4 <= npix; m += 4, a += 4 * K) {
        const int16_t *w = o->mx->w;
        for (int c = 0; c < cout; c += 8, w += 8 * K) {
            const MxChunk *k = &o->mx->chunk[c / 8];
            MX_AT(k->bias, LA1Q(0, 0, 8) LA1Q(1, 1, 8) LA1Q(2, 0, 8) LA1Q(3, 1, 8)
                           LA1Q(4, 0, 8) LA1Q(5, 1, 8) LA1Q(6, 0, 8) LA1Q(7, 1, 8));
            register const int16_t *wp __asm__("$8") = w;
            register const int16_t *x0 __asm__("$9") = a;
            register const int16_t *x1 __asm__("$10") = a + K;
            register const int16_t *x2 __asm__("$11") = a + 2 * K;
            register const int16_t *x3 __asm__("$12") = a + 3 * K;
            const int16_t *end = a + K;
            __asm__ volatile(
                ".set push\n.set noreorder\n"
                "1:\n"
                LU1Q(8, 0, 9) LU1Q(9, 0, 10) LU1Q(10, 0, 11) LU1Q(11, 0, 12)
                MX_STEP4(0, 0, 1) MX_STEP4(1, 2, 3)
                "addiu %1, %1, 16\n addiu %2, %2, 16\n"
                MX_STEP4(2, 4, 5)
                "addiu %3, %3, 16\n addiu %4, %4, 16\n"
                MX_STEP4(3, 6, 7)
                "bne %1, %5, 1b\n"
                "addiu %0, %0, 128\n"
                ".set pop\n"
                : "+r"(wp), "+r"(x0), "+r"(x1), "+r"(x2), "+r"(x3)
                : "r"(end) : "memory");
            mx_load_rq(k);
            int8_t *d = out + (size_t)m * cout + c;
            MX_EMIT(0, 1, d);
            MX_EMIT(2, 3, d + cout);
            MX_EMIT(4, 5, d + 2 * cout);
            MX_EMIT(6, 7, d + 3 * cout);
        }
    }
    for (; m < npix; m++, a += K) {
        const int16_t *w = o->mx->w;
        for (int c = 0; c < cout; c += 8, w += 8 * K) {
            const MxChunk *k = &o->mx->chunk[c / 8];
            MX_AT(k->bias, LA1Q(0, 0, 8) LA1Q(1, 1, 8));
            register const int16_t *wp __asm__("$8") = w;
            register const int16_t *x0 __asm__("$9") = a;
            const int16_t *end = a + K;
            __asm__ volatile(
                ".set push\n.set noreorder\n"
                "1:\n"
                LU1Q(8, 0, 9)
                MX_STEP1(0, 0, 1) MX_STEP1(1, 2, 3) MX_STEP1(2, 4, 5) MX_STEP1(3, 6, 7)
                "addiu %1, %1, 16\n"
                "bne %1, %2, 1b\n"
                "addiu %0, %0, 128\n"
                ".set pop\n"
                : "+r"(wp), "+r"(x0) : "r"(end) : "memory");
            mx_load_rq(k);
            MX_EMIT(0, 1, out + (size_t)m * cout + c);
        }
    }
}

/* n int8, a multiple of 8, to int16; v29, v30 hold MX_WIDE_*. Reads up to 8
 * bytes past the end, which a tensor's buffer has. */
static void mx_widen(const int8_t *s, int16_t *d, int n) {
    for (int i = 0; i < n; i += 16) {
        MX_AT(s + i, LU1Q(0, 0, 8));
        MX(SHUFV(1, 0, 0, 29) SHUFV(2, 0, 0, 30) SRAIH8(1, 1) SRAIH8(2, 2));
        MX_AT(d + i, SU1Q(1, 0, 8));
        if (i + 8 < n)
            MX_AT(d + i, SU1Q(2, 16, 8));
    }
}

static void mx_conv1x1(const Op *o, const Tensor *ti, Tensor *to, int16_t *col) {
    MX_ENTER();
    const int hw = to->h * to->w, cin = o->cin;
    mx_load_const(o);
    MX_AT(MX_WIDE_LO, LA1Q(29, 0, 8));
    MX_AT(MX_WIDE_HI, LA1Q(30, 0, 8));
    for (int m = 0; m < hw; m += 4) {
        const int n = hw - m < 4 ? hw - m : 4;
        mx_widen(ti->q + (size_t)m * cin, col, n * cin);
        mx_gemm(o, col, to->q + (size_t)m * o->cout, n);
    }
}

static void mx_conv_kxk(const Op *o, const Tensor *ti, Tensor *to, int16_t *col) {
    MX_ENTER();
    mx_load_const(o);
    for (int oy = 0; oy < to->h; oy++) {
        im2col_row(o, ti, to->w, oy, col);
        mx_gemm(o, col, to->q + (size_t)oy * to->w * o->cout, to->w);
    }
}

/* Taps A and B, side by side, of eight channels against weight pair W0, W1. */
#define MX_DW_PAIR(A, B, W0, W1)                                                  \
    do {                                                                          \
        register const int8_t *a_ __asm__("$8") = (A), *b_ __asm__("$9") = (B);   \
        __asm__ volatile(LU1Q(12, 0, 8) LU1Q(13, 0, 9)                            \
                         SHUFV(14, 13, 12, 29) SHUFV(15, 13, 12, 30)              \
                         SRAIH8(14, 14) SRAIH8(15, 15)                            \
                         DADDSW(10, 14, W0) DADDSW(11, 15, W1)                    \
                         : : "r"(a_), "r"(b_) : "memory");                        \
    } while (0)

/* 3x3 depthwise, eight channels at a time, their weights held in v0-v9 over
 * the whole picture. The zero point is folded into the bias, and a tap off
 * the picture reads a row of zero points, so the border is no other case. */
static void mx_depthwise(const Op *o, const Tensor *ti, Tensor *to) {
    MX_ENTER();
    const int st = o->stride, pad = o->pad, c = o->cout;
    const int8_t *off = o->mx->zp_row;
    mx_load_const(o);
    MX_AT(MX_PAIR_LO, LA1Q(29, 0, 8));
    MX_AT(MX_PAIR_HI, LA1Q(30, 0, 8));
    for (int ch = 0; ch < c; ch += 8) {
        const MxChunk *k = &o->mx->chunk[ch / 8];
        MX_AT(o->mx->w + (size_t)ch * 10,
              LA1Q(0, 0, 8) LA1Q(1, 1, 8) LA1Q(2, 2, 8) LA1Q(3, 3, 8) LA1Q(4, 4, 8)
              LA1Q(5, 5, 8) LA1Q(6, 6, 8) LA1Q(7, 7, 8) LA1Q(8, 8, 8) LA1Q(9, 9, 8));
        MX_AT(k->bias, LA1Q(16, 0, 8) LA1Q(17, 1, 8));
        mx_load_rq(k);
        for (int oy = 0; oy < to->h; oy++) {
            const int8_t *row[3];
            for (int i = 0; i < 3; i++) {
                const int iy = oy * st - pad + i;
                row[i] = iy < 0 || iy >= ti->h ? NULL : ti->q + (size_t)iy * ti->w * c + ch;
            }
            int8_t *d = to->q + (size_t)oy * to->w * c + ch;
            for (int ox = 0; ox < to->w; ox++, d += c) {
                const int x0 = ox * st - pad;
                const int8_t *t[9];
                for (int i = 0; i < 3; i++)
                    for (int j = 0; j < 3; j++) {
                        const int ix = x0 + j;
                        t[3 * i + j] = !row[i] || ix < 0 || ix >= ti->w
                            ? off : row[i] + ix * c;
                    }
                MX(ANDV(10, 16, 16) ANDV(11, 17, 17));
                MX_DW_PAIR(t[0], t[1], 0, 1);
                MX_DW_PAIR(t[2], t[3], 2, 3);
                MX_DW_PAIR(t[4], t[5], 4, 5);
                MX_DW_PAIR(t[6], t[7], 6, 7);
                MX_DW_PAIR(t[8], t[8], 8, 9);
                MX_EMIT(10, 11, d);
            }
        }
    }
}

/* Bytes 4H..4H+3 of a vector to the top of its words. */
#define MX_TOP(H) \
    {8 * H, 8 * H, 8 * H, 8 * H, 8 * H + 2, 8 * H + 2, 8 * H + 2, 8 * H + 2, \
     8 * H + 4, 8 * H + 4, 8 * H + 4, 8 * H + 4, 8 * H + 6, 8 * H + 6, 8 * H + 6, 8 * H + 6}
static const uint8_t MX_TOPS[4][16] __attribute__((aligned(16))) = {
    MX_TOP(0), MX_TOP(1), MX_TOP(2), MX_TOP(3)};

/* requant() of V's words in place, by even and odd multipliers E, O and shift
 * S; T is scratch, v27 the low-half mask. */
#define MX_RQ(V, T, E, O, S)                                                      \
    DOTPSD(T, V, O) DOTPSD(V, V, E) SRARD(T, T, S) SRARD(V, V, S)                 \
    ANDV(V, V, 27) SLLID32(T, T) ORV(V, V, T)
/* Quarter C of v0 and v1 through add()'s three roundings, into D. */
#define MX_ADD4(D, C)                                                             \
    SHUFV(D, 0, 0, C) SHUFV(3, 1, 1, C) SRAIW24(D, D) SRAIW24(3, 3)               \
    SLLIW20(D, D) SLLIW20(3, 3) ADDW(D, D, 25) ADDW(3, 3, 29)                     \
    MX_RQ(D, 2, 16, 17, 18) MX_RQ(3, 2, 19, 20, 21) ADDW(D, D, 3)                 \
    MX_RQ(D, 2, 22, 23, 24) ADDW(D, D, 26) SATSW8(D, D)

/* add(), sixteen at a time; how many it did, the rest being the caller's. */
static size_t mx_add(const Op *o, const int8_t *a, const int8_t *b, int8_t *d, size_t e) {
    MX_ENTER();
    const int32_t m[3] = {o->m_a, o->m_b, o->m_o}, s[3] = {o->s_a, o->s_b, o->s_o};
    struct { int32_t e[4], o[4]; int64_t n[2]; } c[3] __attribute__((aligned(16)));
    int32_t z[2][4] __attribute__((aligned(16)));
    for (int i = 0; i < 3; i++) {
        c[i].e[0] = c[i].e[2] = c[i].o[1] = c[i].o[3] = m[i];
        c[i].e[1] = c[i].e[3] = c[i].o[0] = c[i].o[2] = 0;
        c[i].n[0] = c[i].n[1] = 31 - s[i];
    }
    for (int i = 0; i < 4; i++) {
        z[0][i] = -o->zp_a * (1 << 20);
        z[1][i] = -o->zp_b * (1 << 20);
    }
    const Op out = {.out_zp = o->zp_o};
    mx_load_const(&out);
    MX_AT(c, LA1Q(16, 0, 8) LA1Q(17, 1, 8) LA1Q(18, 2, 8) LA1Q(19, 3, 8) LA1Q(20, 4, 8)
             LA1Q(21, 5, 8) LA1Q(22, 6, 8) LA1Q(23, 7, 8) LA1Q(24, 8, 8));
    MX_AT(z, LA1Q(25, 0, 8) LA1Q(29, 1, 8));
    MX_AT(MX_TOPS, LA1Q(8, 0, 8) LA1Q(9, 1, 8) LA1Q(10, 2, 8) LA1Q(11, 3, 8));
    size_t i = 0;
    for (; i + 16 <= e; i += 16) {
        MX_AT(a + i, LU1Q(0, 0, 8));
        MX_AT(b + i, LU1Q(1, 0, 8));
        MX(MX_ADD4(4, 8) MX_ADD4(5, 9) MX_ADD4(6, 10) MX_ADD4(7, 11));
        MX(SHUFV(4, 5, 4, 28) SHUFV(6, 7, 6, 28));
        MX_AT(d + i, SU1Q(4, 0, 8));
        MX_AT(d + i, SU1Q(6, 8, 8)); /* its last 8 bytes: the next vector's, or the slack */
    }
    return i;
}
