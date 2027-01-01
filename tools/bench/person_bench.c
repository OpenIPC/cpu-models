/* person-bench: how fast this camera's CPU runs the person detector.
 *
 *   person-bench [seconds]
 *
 * One static file with the model inside. It measures, in this order:
 *   - how much of the CPU is free as the camera stands, over a few seconds
 *   - the clock the CPU really runs at
 *   - the detector, for `seconds` (10), on the engine cameras use
 * and says whether the results are the reference ones, bit for bit: a time
 * taken on a wrong answer means nothing. The network costs the same whatever is
 * in a crop, and only sorting its boxes does not, so the input is generated,
 * not a picture.
 *
 * Two times are given for a crop. "cpu" is the processor time it used, and is
 * the one to compare between cameras; "wall" is how long it took with
 * everything else the camera was doing. Reads /proc, writes one temporary
 * file (the model, deleted at once) and changes nothing. */
#define _GNU_SOURCE
#include "qnet.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <time.h>
#include <unistd.h>

#if defined(__arm__)
#include <sys/auxv.h>
#endif

/* FNV-1a of every head value of the crops below; scripts/build.sh fails when
 * the host and ARMv7 builds do not both arrive at it. */
#define REFERENCE 0x7f2c034au

enum { CROPS = 4, BOXES = 64 };

__asm__(".section .rodata\n"
        ".balign 16\n"
        "model_start: .incbin \"" MODEL "\"\n"
        "model_end: .byte 0\n"
        ".balign 4\n"
        ".previous\n");
extern const uint8_t model_start[], model_end[];

static double now(clockid_t c) {
    struct timespec t;
    clock_gettime(c, &t);
    return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}

static QNet *load(void) {
    char path[] = "/tmp/person-bench.XXXXXX";
    const int fd = mkstemp(path);
    if (fd < 0)
        return NULL;
    const size_t n = (size_t)(model_end - model_start);
    const int ok = write(fd, model_start, n) == (ssize_t)n;
    close(fd);
    QNet *net = ok ? qnet_open(path) : NULL;
    unlink(path);
    return net;
}

/* Smooth shapes and noise, the same on every machine. */
static void crop(uint8_t *f, size_t size, int w, unsigned seed) {
    uint32_t r = seed * 2654435761u + 1;
    for (size_t i = 0; i < size; i++) {
        r = r * 1664525u + 1013904223u;
        const unsigned x = (unsigned)(i % (size_t)w), y = (unsigned)(i / (size_t)w);
        f[i] = (uint8_t)(((x * (seed + 1)) ^ (y * 3)) / 2 + (r >> 27));
    }
}

static uint32_t hash(uint32_t h, const QNet *n) {
    for (int lv = 0; lv < 3; lv++)
        for (int reg = 0; reg < 2; reg++) {
            int hh, ww;
            const uint8_t *p = (const uint8_t *)qnet_head(n, lv, reg, &hh, &ww);
            const size_t bytes = (size_t)hh * (size_t)ww * (reg ? 4 : 1) * sizeof(float);
            for (size_t i = 0; i < bytes; i++)
                h = (h ^ p[i]) * 16777619u;
        }
    return h;
}

/* Busy and total jiffies of all cores. */
static int cpu_ticks(unsigned long long *busy, unsigned long long *total) {
    unsigned long long v[8] = {0};
    FILE *f = fopen("/proc/stat", "r");
    if (!f)
        return 0;
    const int n = fscanf(f, "cpu %llu %llu %llu %llu %llu %llu %llu %llu", &v[0], &v[1],
        &v[2], &v[3], &v[4], &v[5], &v[6], &v[7]);
    fclose(f);
    *total = 0;
    for (int i = 0; i < 8; i++)
        *total += v[i];
    *busy = *total - v[3] - v[4];   /* idle, iowait */
    return n >= 5;
}

/* Instructions that wait for each other take a cycle each. An estimate: it read
 * 880 for a 900 MHz Cortex-A7 and 598 for a 600 MHz Cortex-A5. */
static double clock_mhz(void) {
#if defined(__arm__)
    double best = 0;
    for (int t = 0; t < 5; t++) {
        unsigned n = 400000, x = 1;
        const double t0 = now(CLOCK_THREAD_CPUTIME_ID);
        __asm__ volatile(
            "1:\n"
            ".rept 98\n add %1, %1, %1\n .endr\n"
            "subs %0, %0, #1\n bne 1b\n" : "+r"(n), "+r"(x) : : "cc");
        const double mhz = 400000 * 99.0 / (now(CLOCK_THREAD_CPUTIME_ID) - t0) / 1e3;
        if (mhz > best)
            best = mhz;
    }
    return best;
#else
    return 0;
#endif
}

static void line_of(const char *path, const char *key) {
    char s[256];
    FILE *f = fopen(path, "r");
    while (f && fgets(s, sizeof s, f))
        if (!strncmp(s, key, strlen(key))) {
            fputs(s, stdout);
            break;
        }
    if (f)
        fclose(f);
}

int main(int argc, char **argv) {
    const int seconds = argc > 1 ? atoi(argv[1]) : 10;
    if (seconds < 1 || seconds > 600) {
        fprintf(stderr, "usage: person-bench [seconds, 1-600]\n");
        return 2;
    }
    setvbuf(stdout, NULL, _IOLBF, 0);
#if defined(__arm__)
    if (!(getauxval(AT_HWCAP) & (1u << 12))) {
        printf("this CPU has no NEON: the detector does not run on it\n");
        return 3;
    }
#endif
    line_of("/proc/cpuinfo", "CPU part");
    line_of("/proc/cpuinfo", "Hardware");
    line_of("/proc/meminfo", "MemTotal");
    line_of("/proc/meminfo", "MemAvailable");

    unsigned long long b0, t0, b1, t1;
    double load_pct = -1;
    const int stat = cpu_ticks(&b0, &t0);
    sleep(5);
    if (stat && cpu_ticks(&b1, &t1) && t1 > t0)
        load_pct = 100.0 * (double)(b1 - b0) / (double)(t1 - t0);
    if (load_pct >= 0)
        printf("cpu in use before the test  %.0f%% of %ld core(s)\n", load_pct,
            sysconf(_SC_NPROCESSORS_ONLN));
    const double mhz = clock_mhz();
    if (mhz > 0)
        printf("cpu clock, about            %.0f MHz\n", mhz);

    QNet *n = load();
    const int w = n ? qnet_width(n) : 0, h = n ? qnet_height(n) : 0;
    const size_t size = (size_t)w * (size_t)h * 3 / 2;
    uint8_t *f = n ? malloc(size * CROPS) : NULL;
    if (!f) {
        fprintf(stderr, "person-bench: cannot load the model (is /tmp writable?)\n");
        return 2;
    }
    QBox box[BOXES];
    uint32_t sum = 2166136261u;
    for (int i = 0; i < CROPS; i++) {
        uint8_t *c = f + size * (size_t)i;
        crop(c, size, w, (unsigned)i);
        if (qnet_detect(n, c, w, c + w * h, w, box, BOXES, 1) < 0) {
            fprintf(stderr, "person-bench: the detector failed\n");
            return 2;
        }
        sum = hash(sum, n);
    }

    int runs = 0;
    double best = 1e9;
    const double c0 = now(CLOCK_PROCESS_CPUTIME_ID), w0 = now(CLOCK_MONOTONIC);
    double wall = 0;
    while (wall < seconds * 1e3) {
        const uint8_t *c = f + size * (size_t)(runs++ % CROPS);
        const double a = now(CLOCK_PROCESS_CPUTIME_ID);
        qnet_detect(n, c, w, c + w * h, w, box, BOXES, 1);
        const double d = now(CLOCK_PROCESS_CPUTIME_ID) - a;
        best = d < best ? d : best;
        wall = now(CLOCK_MONOTONIC) - w0;
    }
    const double cpu = (now(CLOCK_PROCESS_CPUTIME_ID) - c0) / runs;
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);

    const int exact = sum == REFERENCE;
    printf("results                     %s (%08x)\n",
        exact ? "correct" : "WRONG, the times below mean nothing", (unsigned)sum);
    printf("one crop, cpu               %.1f ms (best %.1f)\n", cpu, best);
    printf("one crop, wall              %.1f ms (%d crops in %.1f s)\n", wall / runs, runs,
        wall / 1e3);
    printf("memory, peak                %ld KB\n", ru.ru_maxrss);
    printf("one crop a second costs     %.1f%% of one core\n", cpu / 10);
    free(f);
    qnet_close(n);
    return exact ? 0 : 1;
}
