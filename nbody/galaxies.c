/* Two colliding disk galaxies: N-body simulation with MPI.
 *
 * Each galaxy is a small core, a disk of stars on near-circular orbits, and
 * a halo of dark matter: an invisible, roughly spherical cloud with six
 * times the mass of the stars. The halos brake the galaxies when they pass
 * through each other (dynamical friction), so after a few passes they merge
 * into one. The two galaxies start on a parabolic orbit.
 *
 * Forces, every particle on every other:
 *   direct  all N^2 pairs, on the CPU or (--gpu) on the graphics card
 *   --tree  Barnes-Hut (tree.c): distant groups of particles count as one
 *           point, about N log N work, ~0.5% force error at theta 0.5
 *
 * Parallelisation: each rank owns a contiguous slice of the particles. Every
 * step it kicks and drifts its own particles (leapfrog), all positions are
 * exchanged so every rank knows all of them, and each rank computes the
 * forces on its own particles. Exchange between machines is hierarchical by
 * default: ranks on one machine hand their positions to a local leader, the
 * leaders swap whole machine blocks over the network once, and each leader
 * broadcasts locally (--exchange flat: one MPI_Allgatherv over all ranks,
 * which does not know that some links are much slower than others).
 *
 * Load balance: direct forces split particles by each rank's measured
 * speed; the tree code re-sorts particles along the Morton curve every
 * --rebalance steps and splits it by the measured time per particle.
 *
 * Correctness check: total energy (kinetic + potential) must stay constant;
 * the drift between start and end is printed.
 *
 *   mpirun ... ./bin/galaxies <particles> <steps> [--tree] [--gpu] [--out x.mp4] ...
 *   (run without arguments for all options)
 */
#include <math.h>
#include <mpi.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "tree.h"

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
#define MCORE  0.1      /* each galaxy's core: one heavy particle */
#define MDISK  0.5      /* each galaxy's disk of visible stars */
#define HDISK  0.3      /* exponential disk scale length */
#define RMIN   0.15
#define RMAX   1.4
#define MHALO  3.0      /* each galaxy's dark matter halo (6x the stars) */
#define AHALO  1.2      /* Plummer scale radius of the halo */
#define HCUT   0.95     /* keep the inner 95% of the Plummer sphere (radius < 5.4 AHALO) */
#define MPLUM  (MHALO / HCUT) /* mass of the full Plummer sphere the halo is cut from */
#define HALO_SHARE 0.4  /* share of the particles that are dark matter */

static int N, NV;       /* particles, visible stars */
static unsigned char *KIND; /* 0 / 1: star of galaxy A / B, 2: core or dark matter (not drawn) */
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

/* One galaxy in particles [first, first+n): a core, then the disk stars, then
 * the dark matter halo. The disk lies in the xy plane, is tilted by `incl`
 * around x and turned by `node` around z. */
static void make_galaxy(int first, int n, int g, const double c[3], const double v[3], double incl, double node,
                        float *vel) {
    double ci = cos(incl), si = sin(incl), cn = cos(node), sn = sin(node);
#define ROT(x, y, z, o)                                     \
    do {                                                    \
        double y1 = (y) * ci - (z) * si, z1 = (y) * si + (z) * ci; \
        o[0] = (x) * cn - y1 * sn;                          \
        o[1] = (x) * sn + y1 * cn;                          \
        o[2] = z1;                                          \
    } while (0)
    int nh = (int)(n * HALO_SHARE), nd = n - 1 - nh;

    X[first] = c[0], Y[first] = c[1], Z[first] = c[2], M[first] = MCORE, KIND[first] = 2;
    vel[3 * first] = v[0], vel[3 * first + 1] = v[1], vel[3 * first + 2] = v[2];

    for (int s = first + 1; s < first + 1 + nd; s++) { /* disk */
        /* radius from an exponential disk (surface density ~ e^(-r/h)), truncated */
        double r = RMAX;
        for (int t = 0; t < 40; t += 2) {
            r = -HDISK * log((rnd(s, t) + 1e-12) * (rnd(s, t + 1) + 1e-12));
            if (r >= RMIN && r <= RMAX) break;
        }
        if (r < RMIN || r > RMAX) r = RMIN + (RMAX - RMIN) * rnd(s, 50);
        double phi = 2 * PI * rnd(s, 51);
        double z = 0.02 * gauss(s, 52);

        /* circular speed from everything inside r: core (softened), disk, halo */
        double x = r / HDISK, menc = MDISK * (1 - (1 + x) * exp(-x));
        double a = MCORE * r / pow(r * r + EPS2, 1.5) + menc / (r * r) + MPLUM * r / pow(r * r + AHALO * AHALO, 1.5);
        double vc = sqrt(a * r);
        double vt = vc * (1 + 0.03 * gauss(s, 54)), vr = 0.03 * vc * gauss(s, 56), vz = 0.02 * vc * gauss(s, 58);

        double p[3], w[3];
        ROT(r * cos(phi), r * sin(phi), z, p);
        ROT(-sin(phi) * vt + cos(phi) * vr, cos(phi) * vt + sin(phi) * vr, vz, w);
        X[s] = c[0] + p[0], Y[s] = c[1] + p[1], Z[s] = c[2] + p[2];
        M[s] = MDISK / nd, KIND[s] = g;
        vel[3 * s] = v[0] + w[0], vel[3 * s + 1] = v[1] + w[1], vel[3 * s + 2] = v[2] + w[2];
    }
#undef ROT

    for (int s = first + 1 + nd; s < first + n; s++) { /* halo: Plummer sphere in equilibrium */
        /* radius: invert the enclosed mass M(r) = MPLUM r^3 / (r^2 + a^2)^1.5 */
        double m = HCUT * (rnd(s, 0) + 1e-9);
        double r = AHALO / sqrt(pow(m, -2.0 / 3) - 1);
        /* speed: fraction q of the escape speed, drawn from q^2 (1 - q^2)^3.5
         * by rejection (Aarseth, Henon & Wielen 1974) */
        double q = 0;
        for (int k = 3; k < 400; k += 2) {
            q = rnd(s, k);
            if (0.1 * rnd(s, k + 1) < q * q * pow(1 - q * q, 3.5)) break;
        }
        double speed = q * sqrt(2 * MPLUM / sqrt(r * r + AHALO * AHALO));
        double cz = 2 * rnd(s, 1) - 1, ph = 2 * PI * rnd(s, 2), sz = sqrt(1 - cz * cz);
        double vz = 2 * rnd(s, 401) - 1, vph = 2 * PI * rnd(s, 402), svz = sqrt(1 - vz * vz);
        X[s] = c[0] + r * sz * cos(ph), Y[s] = c[1] + r * sz * sin(ph), Z[s] = c[2] + r * cz;
        M[s] = MHALO / nh, KIND[s] = 2;
        vel[3 * s] = v[0] + speed * svz * cos(vph);
        vel[3 * s + 1] = v[1] + speed * svz * sin(vph);
        vel[3 * s + 2] = v[2] + speed * vz;
    }
}

/* Both galaxies on a parabolic orbit with pericentre Q (as point masses),
 * starting R0 apart side by side on the x axis. The halos overlap long before
 * the disks touch and drain the orbit's energy, so the galaxies merge. */
#define Q  1.5
#define E  1.0
#define R0 9.0
static void make_universe(float *vel) {
    double Mtot = 2 * (MCORE + MDISK + MHALO), p = Q * (1 + E), h = sqrt(Mtot * p);
    double f = -acos((p / R0 - 1) / E); /* true anomaly: negative = still approaching */
    double vr = Mtot / h * E * sin(f), vt = Mtot / h * (1 + E * cos(f));
    double ca[3] = {-R0 / 2, 0, 0}, va[3] = {-vr / 2, -vt / 2, 0};
    double cb[3] = {R0 / 2, 0, 0}, vb[3] = {vr / 2, vt / 2, 0};
    int na = N / 2;
    make_galaxy(0, na, 0, ca, va, 15 * PI / 180, 0, vel);                  /* nearly prograde: long tidal tails */
    make_galaxy(na, N - na, 1, cb, vb, 60 * PI / 180, 40 * PI / 180, vel); /* tilted */
    NV = 0;
    for (int i = 0; i < N; i++) NV += KIND[i] < 2;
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

/* Project the visible stars (camera tilted 40 degrees, slowly circling the
 * scene as time t goes on), add up light, add glow, tone map. */
static void draw(double t) {
    static float *tmp;
    if (!tmp) tmp = malloc(sizeof(float) * 3 * FW * FH);
    memset(film, 0, sizeof(float) * 3 * FW * FH);
    const float tilt = 40 * PI / 180, ct = cosf(tilt), st = sinf(tilt);
    const float az = 0.02f * t, ca = cosf(az), sa = sinf(az);
    const float ppu = FW / 14.0f;                   /* pixels per unit length */
    const float w = 0.5f * 30000.0f / NV;           /* same brightness for any N */
    const float col[2][3] = {{0.55f, 0.75f, 1.0f}, {1.0f, 0.72f, 0.45f}}; /* blue / orange */
    for (int i = 0; i < N; i++) {
        if (KIND[i] > 1) continue;
        float x = X[i] * ca + Y[i] * sa, y = -X[i] * sa + Y[i] * ca;
        float sx = FW / 2 + x * ppu, sy = FH / 2 - (y * ct - Z[i] * st) * ppu;
        int px = (int)floorf(sx), py = (int)floorf(sy);
        if (px < 0 || py < 0 || px >= FW - 1 || py >= FH - 1) continue;
        float fx = sx - px, fy = sy - py;
        const float *c = col[KIND[i]];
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

/* ------------------------------------------------- ownership and exchange */

static int rank, size;
static int *count, *first;      /* particles [first[r], first[r] + count[r]) belong to rank r */
static MPI_Comm node, leaders;  /* ranks on this machine; rank 0 of every machine */
static int nrank, nsize, mlo, mhi; /* my rank on this machine, ranks here, their world ranks mlo..mhi */
static int hier, nodes, *node_lo, *node_hi; /* leaders: world rank range of every machine */

static void set_first(void) {
    first[0] = 0;
    for (int r = 1; r < size; r++) first[r] = first[r - 1] + count[r - 1];
}

/* Every rank has filled in k floats per particle for its own particles of
 * buf; afterwards every rank has all of them. */
static void exchange(float *buf, int k) {
    static int *c, *d, *nc, *nd, *lc, *ld;
    if (!c) {
        c = malloc(size * sizeof(int)), d = malloc(size * sizeof(int));
        nc = malloc(nsize * sizeof(int)), nd = malloc(nsize * sizeof(int));
        lc = malloc((nodes ? nodes : 1) * sizeof(int)), ld = malloc((nodes ? nodes : 1) * sizeof(int));
    }
    for (int r = 0; r < size; r++) c[r] = k * count[r], d[r] = k * first[r];
    if (!hier) {
        MPI_Allgatherv(MPI_IN_PLACE, 0, MPI_DATATYPE_NULL, buf, c, d, MPI_FLOAT, MPI_COMM_WORLD);
        return;
    }
    /* 1. gather this machine's particles on its leader */
    for (int q = 0; q < nsize; q++) nc[q] = c[mlo + q], nd[q] = d[mlo + q] - d[mlo];
    if (nrank == 0)
        MPI_Gatherv(MPI_IN_PLACE, 0, MPI_DATATYPE_NULL, buf + d[mlo], nc, nd, MPI_FLOAT, 0, node);
    else
        MPI_Gatherv(buf + d[rank], c[rank], MPI_FLOAT, NULL, NULL, NULL, MPI_FLOAT, 0, node);
    /* 2. leaders swap whole machine blocks: the only traffic between machines */
    if (nrank == 0) {
        for (int q = 0; q < nodes; q++) {
            ld[q] = d[node_lo[q]], lc[q] = 0;
            for (int r = node_lo[q]; r <= node_hi[q]; r++) lc[q] += c[r];
        }
        MPI_Allgatherv(MPI_IN_PLACE, 0, MPI_DATATYPE_NULL, buf, lc, ld, MPI_FLOAT, leaders);
    }
    /* 3. leader hands everything to the ranks on its machine */
    MPI_Bcast(buf, k * N, MPI_FLOAT, 0, node);
}

static void setup_machines(int want_hier) {
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &node);
    MPI_Comm_rank(node, &nrank);
    MPI_Comm_size(node, &nsize);
    MPI_Allreduce(&rank, &mlo, 1, MPI_INT, MPI_MIN, node);
    MPI_Allreduce(&rank, &mhi, 1, MPI_INT, MPI_MAX, node);
    /* the hierarchical exchange needs each machine's ranks to be consecutive
     * (the default hostfile mapping); otherwise fall back to flat */
    int ok = mhi - mlo + 1 == nsize, all_ok;
    MPI_Allreduce(&ok, &all_ok, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
    hier = want_hier && all_ok;
    MPI_Comm_split(MPI_COMM_WORLD, nrank == 0 ? 0 : MPI_UNDEFINED, rank, &leaders);
    if (leaders != MPI_COMM_NULL) {
        MPI_Comm_size(leaders, &nodes);
        int mine[2] = {mlo, mhi}, *all = malloc(2 * nodes * sizeof(int));
        MPI_Allgather(mine, 2, MPI_INT, all, 2, MPI_INT, leaders);
        node_lo = malloc(nodes * sizeof(int)), node_hi = malloc(nodes * sizeof(int));
        for (int q = 0; q < nodes; q++) node_lo[q] = all[2 * q], node_hi[q] = all[2 * q + 1];
        free(all);
    }
}

/* Reorder all particles by the permutation ord (new i = old ord[i]); `extra`
 * holds k floats per particle that move along. */
static void permute(const int *ord, float *extra, int k) {
    float *tmp = malloc(sizeof(float) * N * (k > 1 ? k : 1));
    float *arr[4] = {X, Y, Z, M};
    for (int a = 0; a < 4; a++) {
        for (int i = 0; i < N; i++) tmp[i] = arr[a][ord[i]];
        memcpy(arr[a], tmp, sizeof(float) * N);
    }
    unsigned char *kt = malloc(N);
    for (int i = 0; i < N; i++) kt[i] = KIND[ord[i]];
    memcpy(KIND, kt, N);
    free(kt);
    if (extra) {
        for (int i = 0; i < N; i++) memcpy(tmp + (size_t)k * i, extra + (size_t)k * ord[i], sizeof(float) * k);
        memcpy(extra, tmp, sizeof(float) * N * k);
    }
    free(tmp);
}

/* Tree code: sort all particles along the Morton curve (rank 0 decides the
 * order, so every rank applies the same one) and give every rank a
 * contiguous piece of it. With `automatic`, each piece holds an amount of
 * work proportional to the rank's speed. Work is the measured time per
 * particle in the last step (dense cores cost more than stars far out in
 * the tails), times the speed (interactions/s) of the machine it was
 * measured on, so seconds from the laptop and the desktop can be compared. */
static void rebalance(int automatic, double my_speed, float **vel, float **acc, float **cost, float **phi, int *n,
                      int *i0) {
    double speed; /* this machine's interactions per second */
    MPI_Allreduce(&my_speed, &speed, 1, MPI_DOUBLE, MPI_SUM, node);
    speed /= nsize;
    float *full = malloc(sizeof(float) * 7 * N); /* vx vy vz ax ay az work */
    for (int i = 0; i < *n; i++) {
        float *f = full + 7 * (size_t)(*i0 + i);
        f[0] = (*vel)[3 * i], f[1] = (*vel)[3 * i + 1], f[2] = (*vel)[3 * i + 2];
        f[3] = (*acc)[i], f[4] = (*acc)[*n + i], f[5] = (*acc)[2 * *n + i], f[6] = (*cost)[i] * speed;
    }
    exchange(full, 7);

    int *ord = malloc(N * sizeof(int));
    if (rank == 0) memcpy(ord, tree_order(), N * sizeof(int)); /* tree built from the current positions */
    MPI_Bcast(ord, N, MPI_INT, 0, MPI_COMM_WORLD);
    permute(ord, full, 7);
    free(ord);

    double *speeds = malloc(size * sizeof(double)), sum = 0, work = 0;
    MPI_Allgather(&speed, 1, MPI_DOUBLE, speeds, 1, MPI_DOUBLE, MPI_COMM_WORLD);
    for (int r = 0; r < size; r++) sum += speeds[r];
    for (int i = 0; i < N; i++) work += automatic ? full[7 * (size_t)i + 6] : 1;
    /* walk along the curve and cut where each rank's share of the work is reached */
    double target = 0, done = 0;
    int r = 0, start = 0;
    for (int i = 0; i < N && r < size - 1; i++) {
        if (i == start) target += work * (automatic ? speeds[r] / sum : 1.0 / size);
        done += automatic ? full[7 * (size_t)i + 6] : 1;
        if (done >= target || N - (i + 1) <= size - 1 - r) {
            count[r++] = i + 1 - start;
            start = i + 1;
        }
    }
    for (; r < size; r++) count[r] = r == size - 1 ? N - start : 0;
    free(speeds);
    set_first();

    *n = count[rank], *i0 = first[rank];
    int m = *n ? *n : 1;
    *vel = realloc(*vel, sizeof(float) * 3 * m), *acc = realloc(*acc, sizeof(float) * 3 * m);
    *cost = realloc(*cost, sizeof(float) * m), *phi = realloc(*phi, sizeof(float) * m);
    for (int i = 0; i < *n; i++) {
        const float *f = full + 7 * (size_t)(*i0 + i);
        (*vel)[3 * i] = f[0], (*vel)[3 * i + 1] = f[1], (*vel)[3 * i + 2] = f[2];
        (*acc)[i] = f[3], (*acc)[*n + i] = f[4], (*acc)[2 * *n + i] = f[5], (*cost)[i] = f[6];
    }
    free(full);
}

/* ------------------------------------------------------------------- main */

static const char *option(int argc, char **argv, const char *name, const char *def) {
    for (int i = 3; i < argc; i++)
        if (strcmp(argv[i], name) == 0) return i + 1 < argc ? argv[i + 1] : def;
    return def;
}

static int has(int argc, char **argv, const char *name) {
    for (int i = 3; i < argc; i++)
        if (strcmp(argv[i], name) == 0) return 1;
    return 0;
}

static const char *USAGE =
    "usage: %s <particles> <steps> [options]\n"
    "  --out FILE         .mp4: video (needs ffmpeg on rank 0's machine), .ppm: final frame\n"
    "  --every K          a video frame every K steps (default 4)\n"
    "  --split auto|equal auto: share work by measured speed (default auto)\n"
    "  --exchange hier|flat  between machines (default hier)\n"
    "  --gpu              direct forces on the GPU (CUDA build)\n"
    "  --tree             Barnes-Hut tree instead of direct N^2 forces\n"
    "  --theta X          tree opening angle (default 0.5; smaller = more accurate)\n"
    "  --rebalance K      tree: re-sort and rebalance every K steps (default 20)\n";

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    const char *known[] = {"--out", "--every", "--split", "--exchange", "--theta", "--rebalance", "--gpu", "--tree"};
    int bad = argc < 3;
    for (int i = 3; i < argc; i++) {
        int ok = 0;
        for (int k = 0; k < 8; k++) ok |= strcmp(argv[i], known[k]) == 0;
        if (!ok && (i == 3 || strncmp(argv[i - 1], "--", 2) != 0 || strcmp(argv[i - 1], "--gpu") == 0 ||
                    strcmp(argv[i - 1], "--tree") == 0))
            bad = 1;
    }
    if (bad) {
        if (rank == 0) fprintf(stderr, USAGE, argv[0]);
        MPI_Finalize();
        return 1;
    }
    N = atoi(argv[1]);
    int steps = atoi(argv[2]);
    int every = atoi(option(argc, argv, "--every", "4"));
    const char *out = option(argc, argv, "--out", "none");
    int automatic = strcmp(option(argc, argv, "--split", "auto"), "equal") != 0;
    int want_hier = strcmp(option(argc, argv, "--exchange", "hier"), "flat") != 0;
    int want_gpu = has(argc, argv, "--gpu"), use_tree = has(argc, argv, "--tree");
    float theta = (float)atof(option(argc, argv, "--theta", "0.5"));
    int rebal = atoi(option(argc, argv, "--rebalance", "20"));
    int video = ends_with(out, ".mp4"), still = ends_with(out, ".ppm");
    if (use_tree && want_gpu) {
        if (rank == 0) fprintf(stderr, "--tree runs on the CPU; leave out --gpu\n");
        MPI_Finalize();
        return 1;
    }

    X = malloc(N * sizeof(float)), Y = malloc(N * sizeof(float)), Z = malloc(N * sizeof(float));
    M = malloc(N * sizeof(float)), KIND = malloc(N);
    float *vel_all = malloc(3 * sizeof(float) * N);
    make_universe(vel_all); /* every rank builds the same universe, then keeps its slice */
    if (use_tree) {         /* start in Morton order, positions exactly as on rank 0 */
        int *ord = malloc(N * sizeof(int));
        if (rank == 0) {
            tree_build(N, X, Y, Z, M);
            memcpy(ord, tree_order(), N * sizeof(int));
        }
        MPI_Bcast(ord, N, MPI_INT, 0, MPI_COMM_WORLD);
        permute(ord, vel_all, 3);
        free(ord);
        MPI_Bcast(X, N, MPI_FLOAT, 0, MPI_COMM_WORLD);
        MPI_Bcast(Y, N, MPI_FLOAT, 0, MPI_COMM_WORLD);
        MPI_Bcast(Z, N, MPI_FLOAT, 0, MPI_COMM_WORLD);
    }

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

    count = malloc(size * sizeof(int)), first = malloc(size * sizeof(int));
    split(size, automatic && !use_tree, count); /* the tree code balances after its first step */
    set_first();
    setup_machines(want_hier);
    int n = count[rank], i0 = first[rank];

    float *vel = malloc(3 * sizeof(float) * (n ? n : 1));
    memcpy(vel, vel_all + 3 * i0, 3 * sizeof(float) * n);
    free(vel_all);
    float *acc = malloc(3 * sizeof(float) * (n ? n : 1));
    float *cost = malloc(sizeof(float) * (n ? n : 1)), *phi = malloc(sizeof(float) * (n ? n : 1));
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

    /* forces at the start; the tree code also gets potentials and costs */
    double inter = 0, inter_since = 0, t_since = 0, t_bal = 0;
    double e0_mine, e0;
    if (use_tree) {
        tree_build(N, X, Y, Z, M);
        double t = MPI_Wtime();
        inter_since = tree_forces(i0, n, X, Y, Z, M, theta, EPS2, acc, acc + n, acc + 2 * n, phi, cost);
        t_since = MPI_Wtime() - t;
        e0_mine = 0;
        for (int i = 0; i < n; i++)
            e0_mine += 0.5 * M[i0 + i] *
                       ((double)vel[3 * i] * vel[3 * i] + (double)vel[3 * i + 1] * vel[3 * i + 1] +
                        (double)vel[3 * i + 2] * vel[3 * i + 2] + phi[i]);
        double tb = MPI_Wtime();
        rebalance(automatic, inter_since / t_since, &vel, &acc, &cost, &phi, &n, &i0);
        t_bal += MPI_Wtime() - tb;
        inter_since = t_since = 0;
    } else {
        e0_mine = energy(i0, n, vel);
        forces(i0, n, acc, acc + n, acc + 2 * n);
    }
    MPI_Allreduce(&e0_mine, &e0, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

    double t_comp = 0, t_comm = 0, t_draw = 0;
    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();
    for (int s = 0; s < steps; s++) {
        float *ax = acc, *ay = acc + n, *az = acc + 2 * n;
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
        exchange(packed, 3);
        double t2 = MPI_Wtime();
        for (int j = 0; j < N; j++) X[j] = packed[3 * j], Y[j] = packed[3 * j + 1], Z[j] = packed[3 * j + 2];
        if (use_tree) {
            tree_build(N, X, Y, Z, M);
            double tf = MPI_Wtime();
            double k = tree_forces(i0, n, X, Y, Z, M, theta, EPS2, ax, ay, az, phi, cost);
            t_since += MPI_Wtime() - tf;
            inter_since += k, inter += k;
        } else {
            forces(i0, n, ax, ay, az);
        }
        for (int i = 0; i < n; i++) { /* second half kick */
            vel[3 * i] += 0.5f * DT * ax[i];
            vel[3 * i + 1] += 0.5f * DT * ay[i];
            vel[3 * i + 2] += 0.5f * DT * az[i];
        }
        double t3 = MPI_Wtime();
        t_comp += (t1 - t) + (t3 - t2);
        t_comm += t2 - t1;
        if (rank == 0 && video && s % every == 0) {
            draw((s + 1) * DT);
            fwrite(rgb, 1, 3 * FW * FH, ff);
            t_draw += MPI_Wtime() - t3;
        }
        /* again after step 2: the very first measurement is taken with cold caches */
        if (use_tree && rebal > 0 && ((s + 1) % rebal == 0 || s + 1 == 2) && s + 1 < steps) {
            double tb = MPI_Wtime();
            rebalance(automatic, t_since > 0 ? inter_since / t_since : 1, &vel, &acc, &cost, &phi, &n, &i0);
            t_bal += MPI_Wtime() - tb;
            inter_since = t_since = 0;
        }
    }
    double total = MPI_Wtime() - t0;

    double e1_mine = 0, e1;
    if (use_tree) /* potentials from the last step's walk, at the final positions */
        for (int i = 0; i < n; i++)
            e1_mine += 0.5 * M[i0 + i] *
                       ((double)vel[3 * i] * vel[3 * i] + (double)vel[3 * i + 1] * vel[3 * i + 1] +
                        (double)vel[3 * i + 2] * vel[3 * i + 2] + phi[i]);
    else
        e1_mine = energy(i0, n, vel);
    MPI_Reduce(&e1_mine, &e1, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    double inter_all = 0;
    MPI_Reduce(&inter, &inter_all, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    if (!use_tree) inter_all = (double)N * N * steps;
    if (rank == 0 && still) {
        draw(steps * DT);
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
        char method[64];
        if (use_tree) snprintf(method, sizeof method, "tree theta %.2f", theta);
        else snprintf(method, sizeof method, "direct");
        printf("[%s, %s, %s] %d particles, %d steps (t = %.1f), %d procs: total %.2f s (%.1f ms/step)\n", method,
               automatic ? "auto" : "equal", hier ? "hier" : "flat", N, steps, steps * DT, size, total,
               1000 * total / steps);
        printf("   %.0f interactions per particle per step, %.2f G interactions/s\n", inter_all / N / steps,
               inter_all / total / 1e9);
        printf("   energy %.6f -> %.6f, drift %.3f%%\n", e0, e1, 100 * fabs((e1 - e0) / e0));
        if (use_tree) printf("   rebalancing (every %d steps): %.2f s\n", rebal, t_bal);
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
            printf("   %-28s %2d ranks, %7d particles (%2.0f%%), compute %.2f..%.2f s, exchange+wait %.2f..%.2f s\n",
                   h, k, stars, 100.0 * stars / N, cmin, cmax, mmin, mmax);
        }
    }
    if (leaders != MPI_COMM_NULL) MPI_Comm_free(&leaders);
    MPI_Comm_free(&node);
    MPI_Finalize();
    return 0;
}
