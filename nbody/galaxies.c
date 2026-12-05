/* Two colliding disk galaxies: direct N-body simulation with MPI.
 *
 * Every star attracts every other star (N^2 pairs per step, no tree codes or
 * other approximations). Each galaxy is a heavy core plus a disk of stars on
 * near-circular orbits; the two approach each other on a parabolic orbit.
 *
 * Parallelisation: each rank owns a contiguous slice of the stars. Every step
 *   1. kick + drift its own stars (leapfrog, kick-drift-kick),
 *   2. MPI_Allgatherv the new positions, so every rank knows all of them,
 *   3. compute the forces on its own stars from all N stars.
 * Communication is O(N) per step, computation O(N^2 / ranks), so the bigger
 * N gets, the less the network matters.
 *
 * Correctness check: total energy (kinetic + potential) must stay constant;
 * the drift between start and end is printed.
 *
 *   mpirun ... ./bin/galaxies <stars> <steps> [frame_every] [out.mp4|out.ppm|none] [equal|auto] [hier|flat] [cpu|gpu]
 *
 * out.mp4  rank 0 draws a frame every frame_every steps and pipes it to ffmpeg
 * out.ppm  only the final frame as an image
 * none     no output (for benchmarks)
 *
 * hier  (default) hierarchical exchange: ranks on one machine hand their
 *       positions to a local leader, the leaders swap whole machine blocks
 *       over the network once, and each leader broadcasts locally
 * flat  one MPI_Allgatherv over all ranks; the library does not know that
 *       some links are much slower than others
 *
 * gpu   in a CUDA build (`make cuda`), the first rank on that machine computes
 *       its stars on the graphics card; `auto` then hands it most of the stars
 */
#include <math.h>
#include <mpi.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef USE_CUDA
#include "galaxies_gpu.h"
#endif

#define PI 3.14159265358979323846

/* units: G = 1, disk radius ~1, one orbit at the disk edge takes ~5 time units */
#ifndef DT
#define DT 0.015f /* time step */
#endif
#ifndef EPS
#define EPS 0.1f /* softening length: 0.05 let close passes near a core blow up energy by 23% */
#endif
#define EPS2 (EPS * EPS)
#define MCORE  1.0      /* mass of each galaxy's core */
#define MDISK  0.5      /* mass of each galaxy's disk (shared by its stars) */
#define HDISK  0.3      /* exponential disk scale length */
#define RMIN   0.15
#define RMAX   1.4

static int N;
static int on_gpu; /* this rank computes on the GPU */
static float *X, *Y, *Z, *M; /* all positions (refreshed every step) and masses */

/* ------------------------------------------------------------------ setup */

/* deterministic random numbers per (star, k): same universe for any number of ranks */
static double rnd(int i, int k) {
    uint64_t h = (uint64_t)i * 0x9E3779B97F4A7C15ULL + (uint64_t)k * 0xC2B2AE3D27D4EB4FULL + 1;
    h ^= h >> 31;
    h *= 0xBF58476D1CE4E5B9ULL;
    h ^= h >> 29;
    h *= 0x94D049BB133111EBULL;
    h ^= h >> 32;
    return (h >> 11) * (1.0 / 9007199254740992.0);
}

static double gauss(int i, int k) {
    return sqrt(-2 * log(rnd(i, k) + 1e-12)) * cos(2 * PI * rnd(i, k + 1));
}

/* One galaxy in stars [first, first+n): star `first` is the core. The disk lies
 * in the xy plane, is tilted by `incl` around x and turned by `node` around z. */
static void make_galaxy(int first, int n, const double c[3], const double v[3], double incl, double node,
                        float *vel) {
    double ci = cos(incl), si = sin(incl), cn = cos(node), sn = sin(node);
#define ROT(x, y, z, o)                                     \
    do {                                                    \
        double y1 = (y) * ci - (z) * si, z1 = (y) * si + (z) * ci; \
        o[0] = (x) * cn - y1 * sn;                          \
        o[1] = (x) * sn + y1 * cn;                          \
        o[2] = z1;                                          \
    } while (0)

    X[first] = c[0], Y[first] = c[1], Z[first] = c[2], M[first] = MCORE;
    vel[3 * first] = v[0], vel[3 * first + 1] = v[1], vel[3 * first + 2] = v[2];
    for (int s = first + 1; s < first + n; s++) {
        /* radius from an exponential disk (surface density ~ e^(-r/h)), truncated */
        double r = RMAX;
        for (int t = 0; t < 40; t += 2) {
            r = -HDISK * log((rnd(s, t) + 1e-12) * (rnd(s, t + 1) + 1e-12));
            if (r >= RMIN && r <= RMAX) break;
        }
        if (r < RMIN || r > RMAX) r = RMIN + (RMAX - RMIN) * rnd(s, 50);
        double phi = 2 * PI * rnd(s, 51);
        double z = 0.02 * gauss(s, 52);

        /* circular speed from the core (softened) plus the disk mass inside r */
        double x = r / HDISK, menc = MDISK * (1 - (1 + x) * exp(-x));
        double a = MCORE * r / pow(r * r + EPS2, 1.5) + menc / (r * r);
        double vc = sqrt(a * r);
        double vt = vc * (1 + 0.03 * gauss(s, 54)), vr = 0.03 * vc * gauss(s, 56), vz = 0.02 * vc * gauss(s, 58);

        double p[3], w[3];
        ROT(r * cos(phi), r * sin(phi), z, p);
        ROT(-sin(phi) * vt + cos(phi) * vr, cos(phi) * vt + sin(phi) * vr, vz, w);
        X[s] = c[0] + p[0], Y[s] = c[1] + p[1], Z[s] = c[2] + p[2];
        M[s] = MDISK / (n - 1);
        vel[3 * s] = v[0] + w[0], vel[3 * s + 1] = v[1] + w[1], vel[3 * s + 2] = v[2] + w[2];
    }
#undef ROT
}

/* Both galaxies on a bound elliptic orbit (pericentre Q, eccentricity E),
 * starting near apocentre, rotated so they start side by side on the x axis.
 * Bound means they come back after the first pass and eventually merge. */
#define Q 1.2
#define E 0.6
static void make_universe(float *vel) {
    double Mtot = 2 * (MCORE + MDISK), p = Q * (1 + E), h = sqrt(Mtot * p);
    double f = -170 * PI / 180; /* true anomaly: just before apocentre, approaching */
    double R0 = p / (1 + E * cos(f));
    double vr = Mtot / h * E * sin(f), vt = Mtot / h * (1 + E * cos(f));
    double ca[3] = {-R0 / 2, 0, 0}, va[3] = {-vr / 2, -vt / 2, 0};
    double cb[3] = {R0 / 2, 0, 0}, vb[3] = {vr / 2, vt / 2, 0};
    int na = N / 2;
    make_galaxy(0, na, ca, va, 15 * PI / 180, 0, vel);                  /* nearly prograde: long tidal tails */
    make_galaxy(na, N - na, cb, vb, 60 * PI / 180, 40 * PI / 180, vel); /* tilted */
}

/* --------------------------------------------------------------- physics */

/* accelerations on stars [first, first+n) from all N stars */
static void accel(int first, int n, float *restrict ax, float *restrict ay, float *restrict az) {
    const float *restrict x = X, *restrict y = Y, *restrict z = Z, *restrict m = M;
    for (int i = 0; i < n; i++) {
        float xi = x[first + i], yi = y[first + i], zi = z[first + i];
        float sx = 0, sy = 0, sz = 0;
        for (int j = 0; j < N; j++) { /* j == i adds 0: dx = dy = dz = 0 */
            float dx = x[j] - xi, dy = y[j] - yi, dz = z[j] - zi;
            float r2 = dx * dx + dy * dy + dz * dz + EPS2;
            float inv = 1.0f / sqrtf(r2);
            float s = m[j] * inv * inv * inv;
            sx += dx * s;
            sy += dy * s;
            sz += dz * s;
        }
        ax[i] = sx, ay[i] = sy, az[i] = sz;
    }
}

/* accel() on the CPU, or on the GPU for the rank that drives it */
static void forces(int first, int n, float *ax, float *ay, float *az) {
#ifdef USE_CUDA
    if (on_gpu) {
        int err = gpu_accel(first, n, N, X, Y, Z, M, EPS2, ax, ay, az);
        if (err) {
            fprintf(stderr, "GPU error %d\n", err);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        return;
    }
#endif
    accel(first, n, ax, ay, az);
}

/* this rank's share of the total energy (double, to measure small drifts) */
static double energy(int first, int n, const float *vel) {
    double e = 0;
#ifdef USE_CUDA
    if (on_gpu) { /* the GPU rank owns most stars: potential on the GPU as well */
        float *phi = malloc(sizeof(float) * (n ? n : 1));
        if (gpu_potential(first, n, N, X, Y, Z, M, EPS2, phi)) MPI_Abort(MPI_COMM_WORLD, 1);
        for (int i = 0; i < n; i++) {
            const float *v = vel + 3 * i;
            e += 0.5 * M[first + i] * ((double)v[0] * v[0] + (double)v[1] * v[1] + (double)v[2] * v[2]) +
                 0.5 * M[first + i] * phi[i];
        }
        free(phi);
        return e;
    }
#endif
    for (int i = first; i < first + n; i++) {
        double v2 = (double)vel[3 * (i - first)] * vel[3 * (i - first)] +
                    (double)vel[3 * (i - first) + 1] * vel[3 * (i - first) + 1] +
                    (double)vel[3 * (i - first) + 2] * vel[3 * (i - first) + 2];
        double pot = 0;
        for (int j = 0; j < N; j++) {
            if (j == i) continue;
            double dx = X[j] - X[i], dy = Y[j] - Y[i], dz = Z[j] - Z[i];
            pot -= M[j] / sqrt(dx * dx + dy * dy + dz * dz + EPS2);
        }
        e += 0.5 * M[i] * v2 + 0.5 * M[i] * pot; /* 0.5: every pair is counted twice */
    }
    return e;
}

/* -------------------------------------------------------------- pictures */

#define FW 1280
#define FH 720

static float *film, *glow;
static unsigned char *rgb;

static void blur(float *img, float *tmp, int r) { /* separable box blur, RGB */
    for (int y = 0; y < FH; y++)
        for (int c = 0; c < 3; c++) {
            float s = 0;
            for (int x = -r; x <= r; x++) s += x >= 0 ? img[3 * (y * FW + x) + c] : 0;
            for (int x = 0; x < FW; x++) {
                tmp[3 * (y * FW + x) + c] = s / (2 * r + 1);
                if (x + r + 1 < FW) s += img[3 * (y * FW + x + r + 1) + c];
                if (x - r >= 0) s -= img[3 * (y * FW + x - r) + c];
            }
        }
    for (int x = 0; x < FW; x++)
        for (int c = 0; c < 3; c++) {
            float s = 0;
            for (int y = -r; y <= r; y++) s += y >= 0 ? tmp[3 * (y * FW + x) + c] : 0;
            for (int y = 0; y < FH; y++) {
                img[3 * (y * FW + x) + c] = s / (2 * r + 1);
                if (y + r + 1 < FH) s += tmp[3 * ((y + r + 1) * FW + x) + c];
                if (y - r >= 0) s -= tmp[3 * ((y - r) * FW + x) + c];
            }
        }
}

/* Project all stars (camera tilted 40 degrees), add up light, add glow, tone map. */
static void draw(void) {
    static float *tmp;
    if (!tmp) tmp = malloc(sizeof(float) * 3 * FW * FH);
    memset(film, 0, sizeof(float) * 3 * FW * FH);
    const float tilt = 40 * PI / 180, ct = cosf(tilt), st = sinf(tilt);
    const float ppu = FW / 14.0f;                   /* pixels per unit length */
    const float w = 0.5f * 30000.0f / N;            /* same brightness for any N */
    const float col[2][3] = {{0.55f, 0.75f, 1.0f}, {1.0f, 0.72f, 0.45f}}; /* blue / orange */
    for (int i = 0; i < N; i++) {
        float sx = FW / 2 + X[i] * ppu, sy = FH / 2 - (Y[i] * ct - Z[i] * st) * ppu;
        int px = (int)floorf(sx), py = (int)floorf(sy);
        if (px < 0 || py < 0 || px >= FW - 1 || py >= FH - 1) continue;
        float fx = sx - px, fy = sy - py;
        const float *c = col[i >= N / 2];
        float wt[4] = {(1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy};
        int at[4] = {py * FW + px, py * FW + px + 1, (py + 1) * FW + px, (py + 1) * FW + px + 1};
        for (int k = 0; k < 4; k++)
            for (int ch = 0; ch < 3; ch++) film[3 * at[k] + ch] += w * wt[k] * c[ch];
    }
    memcpy(glow, film, sizeof(float) * 3 * FW * FH);
    blur(glow, tmp, 6);
    blur(glow, tmp, 6);
    for (int i = 0; i < 3 * FW * FH; i++) {
        float v = film[i] + 2.5f * glow[i];
        /* square root first: faint tidal tails stay visible next to the bright cores */
        rgb[i] = (unsigned char)(255.0f * (1.0f - expf(-1.6f * sqrtf(v))));
    }
}

/* ------------------------------------------------------------------- main */

static void split(int size, int automatic, int *count) {
    if (!automatic) {
        for (int r = 0; r < size; r++) count[r] = N / size + (r < N % size);
        return;
    }
    /* measure stars per second while every rank computes at once */
    int probe = N / size < 256 ? N / size : 256;
    if (on_gpu) probe = N < 32768 ? N : 32768; /* a GPU needs many stars to show its speed */
    if (probe < 1) probe = 1;
    float *a = malloc(3 * sizeof(float) * probe);
    MPI_Barrier(MPI_COMM_WORLD);
    double t = MPI_Wtime();
    int done = 0;
    while (MPI_Wtime() - t < 0.4 || done < 2 * probe) {
        forces(0, probe, a, a + probe, a + 2 * probe);
        done += probe;
    }
    double my = done / (MPI_Wtime() - t), *speeds = malloc(size * sizeof(double)), sum = 0;
    free(a);
    MPI_Allgather(&my, 1, MPI_DOUBLE, speeds, 1, MPI_DOUBLE, MPI_COMM_WORLD);
    for (int r = 0; r < size; r++) sum += speeds[r];
    int given = 0;
    for (int r = 0; r < size; r++) {
        count[r] = (int)(N * speeds[r] / sum);
        if (count[r] < 1) count[r] = 1;
        given += count[r];
    }
    for (int r = 0; given < N; r = (r + 1) % size) count[r]++, given++;
    for (int r = size - 1; given > N; r = (r + size - 1) % size)
        if (count[r] > 1) count[r]--, given--;
    free(speeds);
}

static int ends_with(const char *s, const char *suffix) {
    size_t a = strlen(s), b = strlen(suffix);
    return a >= b && strcmp(s + a - b, suffix) == 0;
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    if (argc < 3) {
        if (rank == 0)
            fprintf(stderr, "usage: %s <stars> <steps> [frame_every] [out.mp4|out.ppm|none] [equal|auto] [hier|flat] [cpu|gpu]\n",
                    argv[0]);
        MPI_Finalize();
        return 1;
    }
    N = atoi(argv[1]);
    int steps = atoi(argv[2]);
    int every = argc > 3 ? atoi(argv[3]) : 4;
    const char *out = argc > 4 ? argv[4] : "none";
    int automatic = !(argc > 5 && strcmp(argv[5], "equal") == 0);
    int hier = !(argc > 6 && strcmp(argv[6], "flat") == 0);
    int want_gpu = argc > 7 && strcmp(argv[7], "gpu") == 0;
    int video = ends_with(out, ".mp4"), still = ends_with(out, ".ppm");

    X = malloc(N * sizeof(float)), Y = malloc(N * sizeof(float)), Z = malloc(N * sizeof(float));
    M = malloc(N * sizeof(float));
    float *vel_all = malloc(3 * sizeof(float) * N);
    make_universe(vel_all); /* every rank builds the same universe, then keeps its slice */

#ifdef USE_CUDA
    if (want_gpu) { /* the first rank on this machine drives the GPU */
        MPI_Comm here;
        MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &here);
        int local;
        MPI_Comm_rank(here, &local);
        on_gpu = local == 0;
        MPI_Comm_free(&here);
        if (on_gpu) printf("rank %d drives the GPU: %s\n", rank, gpu_name());
    }
#endif
    (void)want_gpu;

    int *count = malloc(size * sizeof(int)), *first = malloc(size * sizeof(int));
    int *cnt3 = malloc(size * sizeof(int)), *disp3 = malloc(size * sizeof(int));
    split(size, automatic, count);
    first[0] = 0;
    for (int r = 1; r < size; r++) first[r] = first[r - 1] + count[r - 1];
    for (int r = 0; r < size; r++) cnt3[r] = 3 * count[r], disp3[r] = 3 * first[r];
    int n = count[rank], i0 = first[rank];

    /* Machines: `node` holds the ranks of this machine, `leaders` rank 0 of every
     * machine. The hierarchical exchange needs each machine's ranks to be
     * consecutive (the default hostfile mapping), otherwise fall back to flat. */
    MPI_Comm node, leaders;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &node);
    int nrank, nsize;
    MPI_Comm_rank(node, &nrank);
    MPI_Comm_size(node, &nsize);
    int lo, hi;
    MPI_Allreduce(&rank, &lo, 1, MPI_INT, MPI_MIN, node);
    MPI_Allreduce(&rank, &hi, 1, MPI_INT, MPI_MAX, node);
    int ok = hi - lo + 1 == nsize, all_ok;
    MPI_Allreduce(&ok, &all_ok, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
    if (!all_ok) hier = 0;
    MPI_Comm_split(MPI_COMM_WORLD, nrank == 0 ? 0 : MPI_UNDEFINED, rank, &leaders);
    int *ncnt3 = malloc(nsize * sizeof(int)), *ndisp3 = malloc(nsize * sizeof(int)); /* within the machine */
    for (int q = 0; q < nsize; q++) ncnt3[q] = cnt3[lo + q], ndisp3[q] = disp3[lo + q] - disp3[lo];
    int nodes = 0, *lcnt3 = NULL, *ldisp3 = NULL; /* machine blocks, on leaders */
    if (leaders != MPI_COMM_NULL) {
        MPI_Comm_size(leaders, &nodes);
        int block[2] = {disp3[lo], 0};
        for (int q = lo; q <= hi; q++) block[1] += cnt3[q];
        int *blocks = malloc(2 * nodes * sizeof(int));
        MPI_Allgather(block, 2, MPI_INT, blocks, 2, MPI_INT, leaders);
        lcnt3 = malloc(nodes * sizeof(int)), ldisp3 = malloc(nodes * sizeof(int));
        for (int q = 0; q < nodes; q++) ldisp3[q] = blocks[2 * q], lcnt3[q] = blocks[2 * q + 1];
        free(blocks);
    }

    float *vel = malloc(3 * sizeof(float) * (n ? n : 1));
    memcpy(vel, vel_all + 3 * i0, 3 * sizeof(float) * n);
    free(vel_all);
    float *acc = malloc(3 * sizeof(float) * (n ? n : 1));
    float *ax = acc, *ay = acc + n, *az = acc + 2 * n;
    float *packed = malloc(3 * sizeof(float) * N); /* x,y,z interleaved for the exchange */

    FILE *ff = NULL;
    if (rank == 0 && (video || still)) {
        film = malloc(sizeof(float) * 3 * FW * FH);
        glow = malloc(sizeof(float) * 3 * FW * FH);
        rgb = malloc(3 * FW * FH);
    }
    if (rank == 0 && video) {
        char cmd[512];
        snprintf(cmd, sizeof cmd,
                 "ffmpeg -loglevel error -y -f rawvideo -pix_fmt rgb24 -s %dx%d -r 30 -i - "
                 "-c:v libx264 -preset veryfast -crf 20 -pix_fmt yuv420p '%s'",
                 FW, FH, out);
        ff = popen(cmd, "w");
        if (!ff) {
            perror("ffmpeg");
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
    }

    double e0_mine = energy(i0, n, vel), e0;
    MPI_Allreduce(&e0_mine, &e0, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    forces(i0, n, ax, ay, az);

    double t_comp = 0, t_comm = 0, t_draw = 0;
    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();
    for (int s = 0; s < steps; s++) {
        double t = MPI_Wtime();
        for (int i = 0; i < n; i++) { /* kick half a step, drift a whole step */
            vel[3 * i] += 0.5f * DT * ax[i];
            vel[3 * i + 1] += 0.5f * DT * ay[i];
            vel[3 * i + 2] += 0.5f * DT * az[i];
            packed[3 * (i0 + i)] = X[i0 + i] + DT * vel[3 * i];
            packed[3 * (i0 + i) + 1] = Y[i0 + i] + DT * vel[3 * i + 1];
            packed[3 * (i0 + i) + 2] = Z[i0 + i] + DT * vel[3 * i + 2];
        }
        double t1 = MPI_Wtime();
        if (!hier) {
            MPI_Allgatherv(MPI_IN_PLACE, 0, MPI_DATATYPE_NULL, packed, cnt3, disp3, MPI_FLOAT, MPI_COMM_WORLD);
        } else {
            float *mine = packed + disp3[lo]; /* this machine's block */
            if (nrank == 0)
                MPI_Gatherv(MPI_IN_PLACE, 0, MPI_DATATYPE_NULL, mine, ncnt3, ndisp3, MPI_FLOAT, 0, node);
            else
                MPI_Gatherv(packed + disp3[rank], cnt3[rank], MPI_FLOAT, NULL, NULL, NULL, MPI_FLOAT, 0, node);
            if (nrank == 0)
                MPI_Allgatherv(MPI_IN_PLACE, 0, MPI_DATATYPE_NULL, packed, lcnt3, ldisp3, MPI_FLOAT, leaders);
            MPI_Bcast(packed, 3 * N, MPI_FLOAT, 0, node);
        }
        double t2 = MPI_Wtime();
        for (int j = 0; j < N; j++) X[j] = packed[3 * j], Y[j] = packed[3 * j + 1], Z[j] = packed[3 * j + 2];
        forces(i0, n, ax, ay, az);
        for (int i = 0; i < n; i++) { /* second half kick */
            vel[3 * i] += 0.5f * DT * ax[i];
            vel[3 * i + 1] += 0.5f * DT * ay[i];
            vel[3 * i + 2] += 0.5f * DT * az[i];
        }
        double t3 = MPI_Wtime();
        t_comp += (t1 - t) + (t3 - t2);
        t_comm += t2 - t1;
        if (rank == 0 && video && s % every == 0) {
            draw();
            fwrite(rgb, 1, 3 * FW * FH, ff);
            t_draw += MPI_Wtime() - t3;
        }
    }
    double total = MPI_Wtime() - t0;

    double e1_mine = energy(i0, n, vel), e1;
    MPI_Reduce(&e1_mine, &e1, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    if (rank == 0 && still) {
        draw();
        FILE *f = fopen(out, "wb");
        fprintf(f, "P6\n%d %d\n255\n", FW, FH);
        fwrite(rgb, 1, 3 * FW * FH, f);
        fclose(f);
    }
    if (ff) pclose(ff);

    /* statistics per machine */
    char host[MPI_MAX_PROCESSOR_NAME] = {0};
    int hlen;
    MPI_Get_processor_name(host, &hlen);
    if (on_gpu) strncat(host, " [GPU]", sizeof host - strlen(host) - 1);
    double mine[2] = {t_comp, t_comm}, *all = rank == 0 ? malloc(2 * size * sizeof(double)) : NULL;
    char *hosts = rank == 0 ? malloc((size_t)size * MPI_MAX_PROCESSOR_NAME) : NULL;
    MPI_Gather(mine, 2, MPI_DOUBLE, all, 2, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Gather(host, MPI_MAX_PROCESSOR_NAME, MPI_CHAR, hosts, MPI_MAX_PROCESSOR_NAME, MPI_CHAR, 0, MPI_COMM_WORLD);
    if (rank == 0) {
        printf("[%s, %s] %d stars, %d steps (t = %.1f), %d procs: total %.2f s (%.1f ms/step), %.2f G interactions/s\n",
               automatic ? "auto" : "equal", hier ? "hier" : "flat", N, steps, steps * DT, size, total, 1000 * total / steps,
               (double)N * N * steps / total / 1e9);
        printf("   energy %.6f -> %.6f, drift %.3f%%\n", e0, e1, 100 * fabs((e1 - e0) / e0));
        if (video) printf("   drawing frames on rank 0: %.2f s\n", t_draw);
        for (int r = 0; r < size; r++) {
            const char *h = hosts + (size_t)r * MPI_MAX_PROCESSOR_NAME;
            int seen = 0;
            for (int q = 0; q < r; q++)
                if (strcmp(h, hosts + (size_t)q * MPI_MAX_PROCESSOR_NAME) == 0) seen = 1;
            if (seen) continue;
            int k = 0, stars = 0;
            double cmin = 1e9, cmax = 0, mmin = 1e9, mmax = 0;
            for (int q = 0; q < size; q++) {
                if (strcmp(h, hosts + (size_t)q * MPI_MAX_PROCESSOR_NAME) != 0) continue;
                k++;
                stars += count[q];
                double cp = all[2 * q], cm = all[2 * q + 1];
                if (cp < cmin) cmin = cp;
                if (cp > cmax) cmax = cp;
                if (cm < mmin) mmin = cm;
                if (cm > mmax) mmax = cm;
            }
            printf("   %-28s %2d ranks, %6d stars (%2.0f%%), compute %.2f..%.2f s, exchange+wait %.2f..%.2f s\n",
                   h, k, stars, 100.0 * stars / N, cmin, cmax, mmin, mmax);
        }
    }
    if (leaders != MPI_COMM_NULL) MPI_Comm_free(&leaders);
    MPI_Comm_free(&node);
    MPI_Finalize();
    return 0;
}
