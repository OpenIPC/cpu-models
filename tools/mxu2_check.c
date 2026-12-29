/* The MXU2 kernels (engine/qnet_mxu2.h) against the plain C ones, on the chip
 * itself: every value of every layer, and the time a crop takes each way.
 *
 *   mipsel-openipc-linux-musl-gcc -std=gnu11 -O2 -static -D_GNU_SOURCE -Iengine \
 *       -o mxu2-check tools/mxu2_check.c -lm
 *   ./mxu2-check person.qnet [crop.nv21 ...]
 *
 * Noise is fed besides the crops given: it drives the sums further than a
 * picture does. The engine is included, not linked, to reach its layers.
 *
 * Exits 0 when the two agree, 1 when a value differs, 2 when it could not run,
 * and 3 when MXU2 is not in use: plain C agrees with itself and proves nothing,
 * though its time is still printed. */
#include "qnet.c"

#include <time.h>

static double ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}

int main(int argc, char **argv) {
    enum { NOISE = 6, BOXES = 256 };
    QNet *c = argc > 1 ? qnet_open(argv[1]) : NULL, *v = c ? qnet_open(argv[1]) : NULL;
    if (!v || v->kind != KIND_DETECTOR) {
        fprintf(stderr, "usage: %s person.qnet [crop.nv21 ...]\n", argv[0]);
        return 2;
    }
    int on = 0;
    for (int j = 0; j < v->n_ops; j++) {
        on += v->op[j].mx != NULL;
        mx_free(&c->op[j]);
        c->op[j].mx = NULL;
    }
    const char *why = qnet_why_plain_c();
    printf("MXU2 (SIMD128): %s, %d of %d layers use it\n",
        why ? why : "in use", on, v->n_ops);

    const int w = v->in_w, h = v->in_h;
    const size_t size = (size_t)w * h * 3 / 2;
    uint8_t *f = malloc(size);
    if (!f) {
        fprintf(stderr, "out of memory\n");
        return 2;
    }
    static QBox bc[BOXES], bv[BOXES];
    double tc = 0, tv = 0;
    long values = 0, bad = 0;
    int runs = 0;
    for (int i = 0; i < argc - 2 + NOISE; i++) {
        if (i < argc - 2) {
            FILE *in = fopen(argv[i + 2], "rb");
            const bool ok = in && fread(f, 1, size, in) == size;
            if (in)
                fclose(in);
            if (!ok) {
                fprintf(stderr, "%s: not a %dx%d NV21 crop\n", argv[i + 2], w, h);
                return 2;
            }
        } else {
            srand((unsigned)i + 1);
            for (size_t k = 0; k < size; k++)
                f[k] = (uint8_t)(i & 1 ? rand() >> 8 : (rand() >> 8 & 1) * 255);
        }
        const double t0 = ms();
        const int nc = qnet_detect(c, f, w, f + w * h, w, bc, BOXES, 1);
        const double t1 = ms();
        const int nv = qnet_detect(v, f, w, f + w * h, w, bv, BOXES, 1);
        tv += ms() - t1;
        tc += t1 - t0;
        runs++;
        bad += nc != nv || (nc > 0 && memcmp(bc, bv, (size_t)nc * sizeof(*bc)));
        for (int k = 1; k < c->n_t; k++) {
            const Tensor *x = &c->t[k], *y = &v->t[k];
            const size_t e = (size_t)x->h * x->w * x->c;
            values += (long)e;
            for (size_t n = 0; n < e; n++)
                bad += x->kind == T_FLOAT ? memcmp(&x->f[n], &y->f[n], sizeof(float)) != 0
                     : x->kind == T_INT8 ? x->q[n] != y->q[n] : 0;
        }
    }
    printf("%d crops, %ld values: %ld differ\n", runs, values, bad);
    if (on)
        printf("plain C %.1f ms a crop, with MXU2 %.1f ms\n", tc / runs, tv / runs);
    else
        printf("plain C %.1f ms a crop; the MXU2 kernels were not checked\n", tc / runs);
    free(f);
    qnet_close(c);
    qnet_close(v);
    return bad ? 1 : on ? 0 : 3;
}
