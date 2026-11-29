#define _POSIX_C_SOURCE 200809L
/* person-try: the person detector, on your own pictures.
 *
 * Runs person.qnet the way a camera runs it -- 320x192 crops sized for a
 * person of a given height, in the NV21 the camera hands the model -- over
 * JPEG/PNG/BMP files, and says who it found and how sure it was. For tuning a
 * camera without waiting for a firmware build (which objectDetect.personPx
 * and preset suit this scene?), and for collecting the pictures it gets wrong.
 *
 *   person-try [options] FILE|DIR...       find people, one line per picture
 *   person-try [options] -P DIR -N DIR     measure: recall and false alarms
 *
 *   -m FILE   the model (default: ./person.qnet, else
 *             /usr/share/majestic/person.qnet); its thresholds are read
 *             from the .json beside it
 *   -p PX     how tall a person stands in these pictures, in their pixels:
 *             what objectDetect.personPx is on the camera, for pictures at
 *             the main stream's size (default 120). 0 hands the whole
 *             picture to the model as one crop
 *   -s NAME   the preset a box must clear: fewerFalseAlarms, balanced
 *             (default) or catchEverything; or a score, 1-100
 *   -o DIR    write each picture to DIR with its boxes drawn: green clears
 *             the preset, yellow is below it but would keep a track alive
 *   -v        every crop: where it was, its boxes, its best score, its time
 *   -P DIR    pictures with a person in them, and -N DIR without: prints
 *             recall and false alarms at all three presets, and the
 *             pictures each preset gets wrong
 *
 * A camera looks only where something moved; this looks everywhere, tiling
 * the whole picture with overlapping crops. So it finds what the camera
 * would find when the motion is in the right place, and a little more. */
#include <dirent.h>
#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_JPEG
#define STBI_ONLY_PNG
#define STBI_ONLY_BMP
#define STBI_NO_HDR
#define STBI_NO_LINEAR
#include "stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

#include "qnet.h"

/* In training the median person filled this share of the input's height:
 * the crop is the person's height divided by it (tools/crops.py, FILL). */
#define FILL 0.47
/* Neighbouring crops overlap by a quarter, so nobody is cut in half by a
 * seam; boxes from two crops overlapping by more than MERGE_IOU are one
 * person. */
#define STEP 0.75
#define MERGE_IOU 0.4f
#define MAX_BOXES 64
#define MAX_PEOPLE 256

enum { FEWER, BALANCED, CATCH, PRESETS };
static const char *const PRESET_NAME[PRESETS] = {
    "fewerFalseAlarms", "balanced", "catchEverything"};
/* What OpenIPC/cpu-models measured for its person model, for a model
 * without its .json. */
static double thr[PRESETS] = {0.45, 0.28, 0.10};

typedef struct {
    int x, y, w, h, score;
} Box;

static QNet *net;
static int in_w, in_h;
static uint8_t *nv21;
static float *rgb;
static int verbose;
static double infer_ms;
static long crops_run;

static double now_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}

/* "presets": {"balanced": {"human": 0.28}, ...}: enough of JSON for the
 * file the release writes. */
static void read_thresholds(const char *model) {
    char path[4096];
    snprintf(path, sizeof path, "%s", model);
    char *dot = strrchr(path, '.');
    if (!dot || strchr(dot, '/'))
        return;
    strcpy(dot, ".json");
    FILE *f = fopen(path, "rb");
    if (!f)
        return;
    char buf[8192];
    const size_t n = fread(buf, 1, sizeof buf - 1, f);
    fclose(f);
    buf[n] = 0;
    for (int p = 0; p < PRESETS; p++) {
        const char *at = strstr(buf, PRESET_NAME[p]);
        at = at ? strstr(at, "\"human\"") : NULL;
        at = at ? strchr(at, ':') : NULL;
        if (at)
            thr[p] = strtod(at + 1, NULL);
    }
}

/* The model's best score anywhere in the crop, box or not: the heads' top
 * cell. A crop whose best is under the box floor would otherwise read 0. */
static int crop_best(void) {
    float top = -INFINITY;
    int h, w;
    const float *f;
    for (int l = 0; (f = qnet_head(net, l, 0, &h, &w)) != NULL; l++)
        for (int i = 0; i < h * w; i++)
            if (f[i] > top)
                top = f[i];
    return isinf(top) ? 0 : (int)(100.0f / (1.0f + expf(-top)) + 0.5f);
}

/* The crop (x0, y0, cw, ch) of the picture, area-averaged to the model's
 * input, as NV21 in BT.709 limited range: the frame a camera's VI or VPSS
 * delivers, and the conversion tools/crops.py measures the presets with. */
static void make_input(const uint8_t *img, int iw, int x0, int y0, int cw, int ch) {
    for (int oy = 0; oy < in_h; oy++) {
        int sy0 = y0 + (int)((long)oy * ch / in_h);
        int sy1 = y0 + (int)((long)(oy + 1) * ch / in_h);
        if (sy1 <= sy0)
            sy1 = sy0 + 1;
        for (int ox = 0; ox < in_w; ox++) {
            int sx0 = x0 + (int)((long)ox * cw / in_w);
            int sx1 = x0 + (int)((long)(ox + 1) * cw / in_w);
            if (sx1 <= sx0)
                sx1 = sx0 + 1;
            double s[3] = {0, 0, 0};
            for (int sy = sy0; sy < sy1; sy++)
                for (int sx = sx0; sx < sx1; sx++)
                    for (int c = 0; c < 3; c++)
                        s[c] += img[((size_t)sy * iw + sx) * 3 + c];
            const double n = (double)(sy1 - sy0) * (sx1 - sx0);
            float *p = rgb + ((size_t)oy * in_w + ox) * 3;
            for (int c = 0; c < 3; c++)
                p[c] = (float)(s[c] / n);
        }
    }
    uint8_t *vu = nv21 + (size_t)in_w * in_h;
    for (int y = 0; y < in_h; y++)
        for (int x = 0; x < in_w; x++) {
            const float *p = rgb + ((size_t)y * in_w + x) * 3;
            const double v = 16 + (0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2]) * 219 / 255;
            nv21[(size_t)y * in_w + x] = (uint8_t)fmin(fmax(round(v), 0), 255);
        }
    for (int y = 0; y < in_h / 2; y++)
        for (int x = 0; x < in_w / 2; x++) {
            double cb = 0, cr = 0;
            for (int dy = 0; dy < 2; dy++)
                for (int dx = 0; dx < 2; dx++) {
                    const float *p = rgb + ((size_t)(2 * y + dy) * in_w + 2 * x + dx) * 3;
                    cb += 128 + (-0.1146 * p[0] - 0.3854 * p[1] + 0.5 * p[2]) * 224 / 255;
                    cr += 128 + (0.5 * p[0] - 0.4542 * p[1] - 0.0458 * p[2]) * 224 / 255;
                }
            vu[(size_t)y * in_w + 2 * x] = (uint8_t)fmin(fmax(round(cr / 4), 0), 255);
            vu[(size_t)y * in_w + 2 * x + 1] = (uint8_t)fmin(fmax(round(cb / 4), 0), 255);
        }
}

static float iou(const Box *a, const Box *b) {
    const int x0 = a->x > b->x ? a->x : b->x, y0 = a->y > b->y ? a->y : b->y;
    const int x1 = a->x + a->w < b->x + b->w ? a->x + a->w : b->x + b->w;
    const int y1 = a->y + a->h < b->y + b->h ? a->y + a->h : b->y + b->h;
    if (x1 <= x0 || y1 <= y0)
        return 0;
    const float in = (float)(x1 - x0) * (y1 - y0);
    return in / ((float)a->w * a->h + (float)b->w * b->h - in);
}

/* A box from one crop, kept unless a better one from another crop already
 * covers the same person; a worse one it covers is replaced. */
static void add_box(Box *people, int *n, Box b) {
    for (int i = 0; i < *n; i++)
        if (iou(&people[i], &b) > MERGE_IOU) {
            if (b.score > people[i].score)
                people[i] = b;
            return;
        }
    if (*n < MAX_PEOPLE)
        people[(*n)++] = b;
}

static int run_crop(const uint8_t *img, int iw, int x0, int y0, int cw, int ch,
    Box *people, int *n, int *best) {
    make_input(img, iw, x0, y0, cw, ch);
    QBox det[MAX_BOXES];
    const double t0 = now_ms();
    const int k = qnet_detect(net, nv21, in_w, nv21 + (size_t)in_w * in_h, in_w,
        det, MAX_BOXES, 1);
    const double ms = now_ms() - t0;
    if (k < 0)
        return -1;
    infer_ms += ms;
    crops_run++;
    const int top = crop_best();
    if (top > *best)
        *best = top;
    for (int i = 0; i < k; i++) {
        const Box b = {
            x0 + det[i].x * cw / in_w, y0 + det[i].y * ch / in_h,
            det[i].w * cw / in_w, det[i].h * ch / in_h, det[i].score};
        if (b.w > 0 && b.h > 0)
            add_box(people, n, b);
    }
    if (verbose)
        printf("  crop %dx%d@(%d,%d) -> %d box(es), best score %d, in %.0f ms\n",
            cw, ch, x0, y0, k, top, ms);
    return k;
}

/* Crop positions along one side: steps of STEP crops, the last flush with
 * the edge so the whole side is covered. */
static int positions(int side, int crop, int *at, int max) {
    int n = 0;
    const int step = (int)(crop * STEP) > 0 ? (int)(crop * STEP) : 1;
    for (int p = 0; n < max; p += step) {
        if (p + crop >= side) {
            at[n++] = side - crop;
            break;
        }
        at[n++] = p;
    }
    return n;
}

/* Everyone in one picture, merged across crops; *best the best score seen. */
static int scan(const uint8_t *img, int iw, int ih, int person_px, Box *people, int *best) {
    int n = 0;
    *best = 0;
    if (person_px <= 0)
        return run_crop(img, iw, 0, 0, iw, ih, people, &n, best) < 0 ? -1 : n;
    int ch = (int)(person_px / FILL + 0.5), cw = ch * in_w / in_h;
    if (cw > iw) {
        cw = iw;
        ch = cw * in_h / in_w;
    }
    if (ch > ih) {
        ch = ih;
        cw = ch * in_w / in_h;
    }
    if (cw < 2 || ch < 2)
        return -1;
    int xs[512], ys[512];
    const int nx = positions(iw, cw, xs, 512), ny = positions(ih, ch, ys, 512);
    for (int j = 0; j < ny; j++)
        for (int i = 0; i < nx; i++)
            if (run_crop(img, iw, xs[i], ys[j], cw, ch, people, &n, best) < 0)
                return -1;
    return n;
}

/* --- drawing: rectangles and a 3x5 digit font, nothing to install ------ */

static const uint16_t DIGIT[10] = {
    075557, 022222, 071747, 071717, 055711, 074717, 074757, 071111, 075757, 075717};

static void put(uint8_t *img, int iw, int ih, int x, int y, const uint8_t c[3]) {
    if (x < 0 || y < 0 || x >= iw || y >= ih)
        return;
    memcpy(img + ((size_t)y * iw + x) * 3, c, 3);
}

static void rect(uint8_t *img, int iw, int ih, Box b, int t, const uint8_t c[3]) {
    for (int k = 0; k < t; k++) {
        for (int x = b.x; x < b.x + b.w; x++) {
            put(img, iw, ih, x, b.y + k, c);
            put(img, iw, ih, x, b.y + b.h - 1 - k, c);
        }
        for (int y = b.y; y < b.y + b.h; y++) {
            put(img, iw, ih, b.x + k, y, c);
            put(img, iw, ih, b.x + b.w - 1 - k, y, c);
        }
    }
}

static void number(uint8_t *img, int iw, int ih, int x, int y, int v, int s, const uint8_t c[3]) {
    char txt[8];
    snprintf(txt, sizeof txt, "%d", v);
    for (int d = 0; txt[d]; d++) {
        const uint16_t g = DIGIT[txt[d] - '0'];
        for (int row = 0; row < 5; row++)
            for (int col = 0; col < 3; col++)
                if (g >> ((4 - row) * 3 + (2 - col)) & 1)
                    for (int dy = 0; dy < s; dy++)
                        for (int dx = 0; dx < s; dx++)
                            put(img, iw, ih, x + (d * 4 + col) * s + dx, y + row * s + dy, c);
    }
}

static void draw(uint8_t *img, int iw, int ih, const Box *people, int n, int cut) {
    static const uint8_t GREEN[3] = {0, 230, 0}, YELLOW[3] = {255, 200, 0};
    const int t = ih / 400 + 2, s = ih / 300 + 2;
    for (int i = 0; i < n; i++) {
        if (people[i].score * 2 < cut)
            continue;
        const uint8_t *c = people[i].score >= cut ? GREEN : YELLOW;
        rect(img, iw, ih, people[i], t, c);
        number(img, iw, ih, people[i].x + t + 1, people[i].y + t + 1, people[i].score, s, c);
    }
}

/* --- files ------------------------------------------------------------ */

static int is_picture(const char *name) {
    const char *e = strrchr(name, '.');
    return e && (!strcasecmp(e, ".jpg") || !strcasecmp(e, ".jpeg") ||
                 !strcasecmp(e, ".png") || !strcasecmp(e, ".bmp"));
}

static int by_name(const void *a, const void *b) {
    return strcmp(*(char *const *)a, *(char *const *)b);
}

/* FILE, or the pictures in DIR in name order, appended to *list. */
static void collect(const char *path, char ***list, int *n, int *cap) {
    struct stat st;
    if (stat(path, &st) != 0) {
        fprintf(stderr, "person-try: %s: %s\n", path, strerror(errno));
        return;
    }
    const int first = *n;
    if (S_ISDIR(st.st_mode)) {
        DIR *d = opendir(path);
        struct dirent *e;
        while (d && (e = readdir(d))) {
            if (!is_picture(e->d_name))
                continue;
            if (*n == *cap)
                *list = realloc(*list, (size_t)(*cap = *cap ? *cap * 2 : 256) * sizeof **list);
            const size_t l = strlen(path) + strlen(e->d_name) + 2;
            (*list)[*n] = malloc(l);
            snprintf((*list)[(*n)++], l, "%s/%s", path, e->d_name);
        }
        if (d)
            closedir(d);
        qsort(*list + first, (size_t)(*n - first), sizeof **list, by_name);
    } else {
        if (*n == *cap)
            *list = realloc(*list, (size_t)(*cap = *cap ? *cap * 2 : 256) * sizeof **list);
        (*list)[(*n)++] = strdup(path);
    }
}

/* One picture: its people at the cut, its best score (-1 if unreadable). */
static int one(const char *path, int person_px, int cut, const char *out_dir) {
    int iw, ih, c;
    uint8_t *img = stbi_load(path, &iw, &ih, &c, 3);
    if (!img) {
        printf("%s: cannot read (%s)\n", path, stbi_failure_reason());
        return -1;
    }
    static Box people[MAX_PEOPLE];
    int best = 0;
    const int n = scan(img, iw, ih, person_px, people, &best);
    if (n < 0) {
        printf("%s: %dx%d, no crop fits\n", path, iw, ih);
        stbi_image_free(img);
        return -1;
    }
    int shown = 0;
    for (int i = 0; i < n; i++)
        shown += people[i].score >= cut;
    printf("%s: %dx%d, %d %s at %d (best score %d)", path, iw, ih, shown,
        shown == 1 ? "person" : "people", cut, best);
    for (int i = 0; i < n; i++)
        if (people[i].score >= cut)
            printf(" [%d,%d %dx%d %d]", people[i].x, people[i].y, people[i].w,
                people[i].h, people[i].score);
    printf("\n");
    if (out_dir) {
        draw(img, iw, ih, people, n, cut);
        const char *base = strrchr(path, '/');
        base = base ? base + 1 : path;
        char outp[4096];
        snprintf(outp, sizeof outp, "%s/%s", out_dir, base);
        char *e = strrchr(outp, '.');
        if (e && strlen(e) < 5)
            strcpy(e, ".jpg");
        if (!stbi_write_jpg(outp, iw, ih, 3, img, 90))
            fprintf(stderr, "person-try: cannot write %s\n", outp);
    }
    stbi_image_free(img);
    return best;
}

typedef struct {
    const char *path;
    int best;
} Seen;

static int by_best(const void *a, const void *b) {
    return ((const Seen *)a)->best - ((const Seen *)b)->best;
}

/* -P/-N: every picture's best score, then each preset's recall and false
 * alarms, and the pictures it gets wrong -- the people it misses with the
 * lowest scores first, the empty scenes it fires on with the highest. */
static void measure(char **pos, int np, char **neg, int nn, int person_px, const char *out_dir,
    int cut) {
    Seen *sp = calloc((size_t)np + 1, sizeof *sp), *sn = calloc((size_t)nn + 1, sizeof *sn);
    int rp = 0, rn = 0;
    for (int i = 0; i < np; i++) {
        const int b = one(pos[i], person_px, cut, out_dir);
        if (b >= 0)
            sp[rp++] = (Seen){pos[i], b};
    }
    for (int i = 0; i < nn; i++) {
        const int b = one(neg[i], person_px, cut, out_dir);
        if (b >= 0)
            sn[rn++] = (Seen){neg[i], b};
    }
    qsort(sp, (size_t)rp, sizeof *sp, by_best);
    qsort(sn, (size_t)rn, sizeof *sn, by_best);
    printf("\n%d pictures with a person, %d without, person height %d px\n\n", rp, rn, person_px);
    printf("| preset | threshold | found | recall | false alarms | per empty picture |\n");
    printf("|---|---|---|---|---|---|\n");
    for (int p = 0; p < PRESETS; p++) {
        const int t = (int)(thr[p] * 100 + 0.5);
        int hit = 0, fa = 0;
        for (int i = 0; i < rp; i++)
            hit += sp[i].best >= t;
        for (int i = 0; i < rn; i++)
            fa += sn[i].best >= t;
        printf("| %s | %d | %d/%d | %.3f | %d/%d | %.3f |\n", PRESET_NAME[p], t, hit, rp,
            rp ? (double)hit / rp : 0, fa, rn, rn ? (double)fa / rn : 0);
    }
    printf("\nmissed at %d, lowest first:\n", cut);
    for (int i = 0, k = 0; i < rp && sp[i].best < cut && k < 20; i++, k++)
        printf("  %3d  %s\n", sp[i].best, sp[i].path);
    printf("false alarms at %d, highest first:\n", cut);
    for (int i = rn - 1, k = 0; i >= 0 && sn[i].best >= cut && k < 20; i--, k++)
        printf("  %3d  %s\n", sn[i].best, sn[i].path);
    free(sp);
    free(sn);
}

static void usage(void) {
    fprintf(stderr,
        "usage: person-try [-m model] [-p person_px] [-s preset|score] [-o dir] [-v] FILE|DIR...\n"
        "       person-try [options] -P people_dir -N empty_dir\n"
        "presets: fewerFalseAlarms, balanced (default), catchEverything\n");
}

int main(int argc, char **argv) {
    const char *model = NULL, *preset = "balanced", *out_dir = NULL;
    const char *pos_dir = NULL, *neg_dir = NULL;
    int person_px = 120, opt;
    while ((opt = getopt(argc, argv, "m:p:s:o:vP:N:h")) != -1) {
        switch (opt) {
        case 'm': model = optarg; break;
        case 'p': person_px = atoi(optarg); break;
        case 's': preset = optarg; break;
        case 'o': out_dir = optarg; break;
        case 'v': verbose = 1; break;
        case 'P': pos_dir = optarg; break;
        case 'N': neg_dir = optarg; break;
        default: usage(); return opt == 'h' ? 0 : 2;
        }
    }
    if (optind == argc && !(pos_dir && neg_dir)) {
        usage();
        return 2;
    }
    if (!model)
        model = access("person.qnet", R_OK) == 0 ? "person.qnet"
                                                 : "/usr/share/majestic/person.qnet";
    net = qnet_open(model);
    if (!net) {
        fprintf(stderr, "person-try: cannot load the model %s\n", model);
        return 1;
    }
    read_thresholds(model);
    in_w = qnet_width(net);
    in_h = qnet_height(net);
    nv21 = malloc((size_t)in_w * in_h * 3 / 2);
    rgb = malloc((size_t)in_w * in_h * 3 * sizeof *rgb);
    int cut = -1;
    for (int p = 0; p < PRESETS; p++)
        if (!strcasecmp(preset, PRESET_NAME[p]))
            cut = (int)(thr[p] * 100 + 0.5);
    if (cut < 0) {
        char *end;
        const long v = strtol(preset, &end, 10);
        if (*end || v < 1 || v > 100) {
            fprintf(stderr, "person-try: -s takes a preset or a score 1-100, not %s\n", preset);
            return 2;
        }
        cut = (int)v;
    }
    if (out_dir && mkdir(out_dir, 0755) != 0 && errno != EEXIST) {
        fprintf(stderr, "person-try: %s: %s\n", out_dir, strerror(errno));
        return 1;
    }
    printf("model %s, %dx%d input; thresholds fewerFalseAlarms %d, balanced %d, "
           "catchEverything %d; reporting at %d\n",
        model, in_w, in_h, (int)(thr[FEWER] * 100 + 0.5), (int)(thr[BALANCED] * 100 + 0.5),
        (int)(thr[CATCH] * 100 + 0.5), cut);

    char **files = NULL;
    int n = 0, cap = 0;
    if (pos_dir && neg_dir) {
        char **neg = NULL;
        int nn = 0, ncap = 0;
        collect(pos_dir, &files, &n, &cap);
        collect(neg_dir, &neg, &nn, &ncap);
        measure(files, n, neg, nn, person_px, out_dir, cut);
    } else {
        for (int i = optind; i < argc; i++)
            collect(argv[i], &files, &n, &cap);
        for (int i = 0; i < n; i++)
            one(files[i], person_px, cut, out_dir);
    }
    if (crops_run)
        fprintf(stderr, "%ld crop(s), %.1f ms a crop in the model\n", crops_run,
            infer_ms / crops_run);
    qnet_close(net);
    return 0;
}
