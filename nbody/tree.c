/* Barnes-Hut octree.
 *
 * Build: give every particle a 63-bit Morton key (x, y, z coordinates
 * quantised to 21 bits each, bits interleaved), radix sort by key, then cut
 * the sorted array recursively: at depth L the 3 key bits for that depth
 * say which of the 8 child cubes a particle is in, so every node is a
 * contiguous range of the sorted array. Nodes are stored depth first, each
 * with `next`, the index right after its subtree, so the tree can be walked
 * without a stack.
 *
 * Walk: the caller's particles are taken in the Morton order of the latest
 * build, so a group of GROUP of them sits close together in space even after
 * they have moved and mixed since the caller last sorted its arrays. For each
 * group, collect an interaction list: a
 * node far enough from the whole group counts as one point at its centre of
 * mass, otherwise it is opened; opened leaves add their particles. Then
 * every particle of the group sums over the same list with the same simple
 * loop as the direct code, which the compiler vectorises. */
#include "tree.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define LEAF  16 /* at most this many particles in a leaf */
#define GROUP 32 /* particles that share one interaction list */

typedef struct {
    float x, y, z, m; /* centre of mass, mass */
    float size;       /* side of the cube */
    float delta;      /* distance from the centre of mass to the cube's centre */
    int lo, hi;       /* particles [lo, hi) of the sorted array */
    int next;         /* first node after this subtree */
    int leaf;
} Node;

static Node *T;
static int nn, cap_nodes, nsorted;
static uint64_t *key, *ktmp;
static int *idx, *itmp, cap_n;
static float *sx, *sy, *sz, *sm; /* particles in Morton order */

static uint64_t spread(uint64_t v) { /* 21 bits -> every third bit of 63 */
    v &= 0x1fffff;
    v = (v | v << 32) & 0x1f00000000ffffULL;
    v = (v | v << 16) & 0x1f0000ff0000ffULL;
    v = (v | v << 8) & 0x100f00f00f00f00fULL;
    v = (v | v << 4) & 0x10c30c30c30c30c3ULL;
    v = (v | v << 2) & 0x1249249249249249ULL;
    return v;
}

static void radix_sort(int N) { /* sort (key, idx) by key, 6 passes of 11 bits */
    static int hist[2048];
    for (int pass = 0; pass < 6; pass++) {
        int shift = 11 * pass;
        memset(hist, 0, sizeof hist);
        for (int i = 0; i < N; i++) hist[(key[i] >> shift) & 2047]++;
        int sum = 0;
        for (int b = 0; b < 2048; b++) {
            int c = hist[b];
            hist[b] = sum;
            sum += c;
        }
        for (int i = 0; i < N; i++) {
            int d = hist[(key[i] >> shift) & 2047]++;
            ktmp[d] = key[i];
            itmp[d] = idx[i];
        }
        uint64_t *k = key;
        key = ktmp, ktmp = k;
        int *t = idx;
        idx = itmp, itmp = t;
    }
}

static int new_node(void) {
    if (nn == cap_nodes) {
        cap_nodes = cap_nodes ? 2 * cap_nodes : 1024;
        T = realloc(T, cap_nodes * sizeof(Node));
    }
    return nn++;
}

static int build(int lo, int hi, int level, double cx, double cy, double cz, double half) {
    int me = new_node();
    double m = 0, mx = 0, my = 0, mz = 0;
    int leaf = hi - lo <= LEAF || level == 21;
    if (leaf) {
        for (int i = lo; i < hi; i++) {
            m += sm[i];
            mx += sm[i] * sx[i], my += sm[i] * sy[i], mz += sm[i] * sz[i];
        }
    } else {
        int shift = 3 * (20 - level), start = lo;
        double h = half / 2;
        for (int o = 0; o < 8 && start < hi; o++) {
            int a = start, b = hi; /* first particle whose octant at this depth is > o */
            while (a < b) {
                int mid = (a + b) / 2;
                if ((int)((key[mid] >> shift) & 7) <= o) a = mid + 1;
                else b = mid;
            }
            if (a > start) { /* octant bits: 4 = x, 2 = y, 1 = z */
                int c = build(start, a, level + 1, cx + (o & 4 ? h : -h), cy + (o & 2 ? h : -h),
                              cz + (o & 1 ? h : -h), h);
                m += T[c].m;
                mx += T[c].m * T[c].x, my += T[c].m * T[c].y, mz += T[c].m * T[c].z;
            }
            start = a;
        }
    }
    Node *n = &T[me]; /* T may have moved while the children were built */
    n->m = (float)m;
    n->x = (float)(m > 0 ? mx / m : cx), n->y = (float)(m > 0 ? my / m : cy), n->z = (float)(m > 0 ? mz / m : cz);
    n->size = (float)(2 * half);
    n->delta = (float)sqrt((n->x - cx) * (n->x - cx) + (n->y - cy) * (n->y - cy) + (n->z - cz) * (n->z - cz));
    n->lo = lo, n->hi = hi, n->leaf = leaf;
    n->next = nn;
    return me;
}

void tree_build(int N, const float *x, const float *y, const float *z, const float *m) {
    if (N > cap_n) {
        cap_n = N;
        key = realloc(key, N * sizeof *key), ktmp = realloc(ktmp, N * sizeof *ktmp);
        idx = realloc(idx, N * sizeof *idx), itmp = realloc(itmp, N * sizeof *itmp);
        sx = realloc(sx, N * sizeof *sx), sy = realloc(sy, N * sizeof *sy);
        sz = realloc(sz, N * sizeof *sz), sm = realloc(sm, N * sizeof *sm);
    }
    float lo[3] = {x[0], y[0], z[0]}, hi[3] = {x[0], y[0], z[0]};
    for (int i = 1; i < N; i++) {
        lo[0] = fminf(lo[0], x[i]), hi[0] = fmaxf(hi[0], x[i]);
        lo[1] = fminf(lo[1], y[i]), hi[1] = fmaxf(hi[1], y[i]);
        lo[2] = fminf(lo[2], z[i]), hi[2] = fmaxf(hi[2], z[i]);
    }
    double side = fmax(hi[0] - lo[0], fmax(hi[1] - lo[1], hi[2] - lo[2])) * 1.0001 + 1e-6;
    double scale = 2097152.0 / side;
    for (int i = 0; i < N; i++) {
        uint64_t qx = (uint64_t)((x[i] - lo[0]) * scale), qy = (uint64_t)((y[i] - lo[1]) * scale),
                 qz = (uint64_t)((z[i] - lo[2]) * scale);
        if (qx > 2097151) qx = 2097151;
        if (qy > 2097151) qy = 2097151;
        if (qz > 2097151) qz = 2097151;
        key[i] = spread(qx) << 2 | spread(qy) << 1 | spread(qz);
        idx[i] = i;
    }
    radix_sort(N);
    nsorted = N;
    for (int i = 0; i < N; i++) sx[i] = x[idx[i]], sy[i] = y[idx[i]], sz[i] = z[idx[i]], sm[i] = m[idx[i]];
    nn = 0;
    build(0, N, 0, lo[0] + side / 2, lo[1] + side / 2, lo[2] + side / 2, side / 2);
}

const int *tree_order(void) { return idx; }
int tree_nodes(void) { return nn; }

/* interaction list: points (x, y, z, m) */
static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + 1e-9 * t.tv_nsec;
}

static float *lx, *ly, *lz, *lm;
static int ln, lcap;
static int *mine, cap_mine; /* the caller's particles in Morton order */

static inline void push(float x, float y, float z, float m) {
    if (ln == lcap) {
        lcap = lcap ? 2 * lcap : 4096;
        lx = realloc(lx, lcap * sizeof(float)), ly = realloc(ly, lcap * sizeof(float));
        lz = realloc(lz, lcap * sizeof(float)), lm = realloc(lm, lcap * sizeof(float));
    }
    lx[ln] = x, ly[ln] = y, lz[ln] = z, lm[ln] = m;
    ln++;
}

double tree_forces(int first, int n, const float *x, const float *y, const float *z, const float *m, float theta,
                   float eps2, float *ax, float *ay, float *az, float *phi, float *cost) {
    double interactions = 0;
    if (n > cap_mine) cap_mine = n, mine = realloc(mine, n * sizeof(int));
    int c = 0;
    for (int k = 0; k < nsorted && c < n; k++)
        if (idx[k] >= first && idx[k] < first + n) mine[c++] = idx[k];

    for (int g0 = 0; g0 < n; g0 += GROUP) {
        double t0 = now();
        int g1 = g0 + GROUP < n ? g0 + GROUP : n;
        int p0 = mine[g0];
        float bl[3] = {x[p0], y[p0], z[p0]}, bh[3] = {x[p0], y[p0], z[p0]};
        for (int g = g0 + 1; g < g1; g++) {
            int i = mine[g];
            bl[0] = fminf(bl[0], x[i]), bh[0] = fmaxf(bh[0], x[i]);
            bl[1] = fminf(bl[1], y[i]), bh[1] = fmaxf(bh[1], y[i]);
            bl[2] = fminf(bl[2], z[i]), bh[2] = fmaxf(bh[2], z[i]);
        }
        float bc[3], be[3]; /* box centre and half extents */
        for (int d = 0; d < 3; d++) bc[d] = 0.5f * (bl[d] + bh[d]), be[d] = 0.5f * (bh[d] - bl[d]);

        ln = 0;
        for (int i = 0; i < nn;) {
            const Node *q = &T[i];
            float dx = fmaxf(fabsf(q->x - bc[0]) - be[0], 0), dy = fmaxf(fabsf(q->y - bc[1]) - be[1], 0),
                  dz = fmaxf(fabsf(q->z - bc[2]) - be[2], 0);
            float d2 = dx * dx + dy * dy + dz * dz, r = q->size / theta + q->delta;
            /* far enough: one point. The 3*size^2 test always opens a cube the
             * group might sit in, so each particle meets itself exactly once. */
            if (d2 >= r * r && d2 >= 3 * q->size * q->size) {
                push(q->x, q->y, q->z, q->m);
                i = q->next;
            } else if (q->leaf) {
                for (int k = q->lo; k < q->hi; k++) push(sx[k], sy[k], sz[k], sm[k]);
                i = q->next;
            } else {
                i++;
            }
        }

        const float *restrict px = lx, *restrict py = ly, *restrict pz = lz, *restrict pm = lm;
        for (int g = g0; g < g1; g++) {
            int i = mine[g];
            float xi = x[i], yi = y[i], zi = z[i], sxa = 0, sya = 0, sza = 0, sp = 0;
            for (int j = 0; j < ln; j++) {
                float ddx = px[j] - xi, ddy = py[j] - yi, ddz = pz[j] - zi;
                float inv = 1.0f / sqrtf(ddx * ddx + ddy * ddy + ddz * ddz + eps2);
                float s = pm[j] * inv;
                sp += s;
                s *= inv * inv;
                sxa += ddx * s, sya += ddy * s, sza += ddz * s;
            }
            ax[i - first] = sxa, ay[i - first] = sya, az[i - first] = sza;
            if (phi) phi[i - first] = -sp + m[i] / sqrtf(eps2); /* minus the particle's own term */
        }
        if (cost) { /* measured time, shared by the group's particles */
            float tc = (float)((now() - t0) / (g1 - g0));
            for (int g = g0; g < g1; g++) cost[mine[g] - first] = tc;
        }
        interactions += (double)ln * (g1 - g0);
    }
    return interactions;
}
