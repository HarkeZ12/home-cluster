/* Game of Life with MPI and halo exchange.
 *
 * The R x C grid is a torus (edges wrap around). Each rank owns a contiguous
 * block of rows plus two "ghost" rows: a copy of the last row of the rank
 * above and of the first row of the rank below. Every step:
 *   1. swap edge rows with both neighbours (MPI_Sendrecv),
 *   2. compute the next generation of its own rows.
 *
 * Row distribution:
 *   equal  every rank gets the same number of rows
 *   auto   ranks first measure their own speed; faster ranks get more rows
 *
 * The initial state depends only on (row, column), not on the number of
 * processes, so the final checksum must be identical for any process count
 * and any distribution.
 *
 *   mpirun ... ./bin/life <rows> <cols> <steps> [equal|auto] [snapshot.pgm]
 */
#include <mpi.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int R, C;

/* deterministic initial state: ~30% of cells alive */
static unsigned char initial(int row, int col) {
    uint64_t h = (uint64_t)row * 0x9E3779B97F4A7C15ULL ^ (uint64_t)col * 0xC2B2AE3D27D4EB4FULL;
    h ^= h >> 31;
    h *= 0xBF58476D1CE4E5B9ULL;
    h ^= h >> 29;
    return (h % 100) < 30;
}

/* one generation for rows 1..n; rows 0 and n+1 are the ghost rows */
static void step(const unsigned char *cur, unsigned char *next, int n) {
    for (int r = 1; r <= n; r++) {
        const unsigned char *up = cur + (size_t)(r - 1) * C;
        const unsigned char *me = cur + (size_t)r * C;
        const unsigned char *dn = cur + (size_t)(r + 1) * C;
        unsigned char *out = next + (size_t)r * C;
        for (int c = 0; c < C; c++) {
            int l = c == 0 ? C - 1 : c - 1, d = c == C - 1 ? 0 : c + 1;
            int k = up[l] + up[c] + up[d] + me[l] + me[d] + dn[l] + dn[c] + dn[d];
            out[c] = k == 3 || (k == 2 && me[c]);
        }
    }
}

/* Rows per second this rank computes, measured while all ranks compute at
 * once and on a block as large as the one it will really get: a small block
 * fits in the CPU cache and makes a machine with slow memory look fast. */
static double measure_speed(int n) {
    unsigned char *a = calloc((size_t)(n + 2) * C, 1), *b = calloc((size_t)(n + 2) * C, 1);
    for (size_t i = 0; i < (size_t)(n + 2) * C; i++) a[i] = initial((int)(i / C), (int)(i % C));
    MPI_Barrier(MPI_COMM_WORLD);
    double t = MPI_Wtime();
    int steps = 0;
    while (MPI_Wtime() - t < 0.3 || steps < 2) { /* at least ~0.3 s and 2 steps */
        step(a, b, n);
        unsigned char *tmp = a;
        a = b;
        b = tmp;
        steps++;
    }
    double speed = (double)n * steps / (MPI_Wtime() - t);
    free(a);
    free(b);
    return speed;
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    if (argc < 4) {
        if (rank == 0) fprintf(stderr, "usage: %s <rows> <cols> <steps> [equal|auto] [snapshot.pgm]\n", argv[0]);
        MPI_Finalize();
        return 1;
    }
    R = atoi(argv[1]);
    C = atoi(argv[2]);
    int steps = atoi(argv[3]);
    int automatic = argc > 4 && strcmp(argv[4], "auto") == 0;
    const char *snapshot = argc > 5 ? argv[5] : NULL;

    /* --- split the rows --- */
    int *count = malloc(size * sizeof(int)), *first = malloc(size * sizeof(int));
    double *speeds = malloc(size * sizeof(double));
    if (automatic) {
        double my = measure_speed(R / size > 64 ? R / size : 64);
        MPI_Allgather(&my, 1, MPI_DOUBLE, speeds, 1, MPI_DOUBLE, MPI_COMM_WORLD);
        double sum = 0;
        for (int r = 0; r < size; r++) sum += speeds[r];
        int given = 0;
        for (int r = 0; r < size; r++) {
            count[r] = (int)(R * speeds[r] / sum);
            if (count[r] < 1) count[r] = 1;
            given += count[r];
        }
        for (int r = 0; given < R; r = (r + 1) % size) {
            count[r]++;
            given++;
        }
        for (int r = size - 1; given > R; r = (r + size - 1) % size)
            if (count[r] > 1) {
                count[r]--;
                given--;
            }
    } else {
        for (int r = 0; r < size; r++) count[r] = R / size + (r < R % size);
    }
    first[0] = 0;
    for (int r = 1; r < size; r++) first[r] = first[r - 1] + count[r - 1];

    int n = count[rank], row0 = first[rank];
    int up = (rank - 1 + size) % size, down = (rank + 1) % size;
    unsigned char *cur = calloc((size_t)(n + 2) * C, 1), *next = calloc((size_t)(n + 2) * C, 1);
    for (int r = 0; r < n; r++)
        for (int c = 0; c < C; c++) cur[(size_t)(r + 1) * C + c] = initial(row0 + r, c);

    /* --- simulation --- */
    double t_comm = 0, t_comp = 0;
    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();
    for (int s = 0; s < steps; s++) {
        double t = MPI_Wtime();
        /* my first row goes up; I receive the first row of the rank below */
        MPI_Sendrecv(cur + C, C, MPI_UNSIGNED_CHAR, up, 0,
                     cur + (size_t)(n + 1) * C, C, MPI_UNSIGNED_CHAR, down, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        /* my last row goes down; I receive the last row of the rank above */
        MPI_Sendrecv(cur + (size_t)n * C, C, MPI_UNSIGNED_CHAR, down, 1,
                     cur, C, MPI_UNSIGNED_CHAR, up, 1, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        double t2 = MPI_Wtime();
        step(cur, next, n);
        t_comp += MPI_Wtime() - t2;
        t_comm += t2 - t;
        unsigned char *tmp = cur;
        cur = next;
        next = tmp;
    }
    double total = MPI_Wtime() - t0;

    /* --- check: live cells and a checksum, independent of the distribution --- */
    unsigned long long alive = 0, sum = 0;
    for (int r = 0; r < n; r++)
        for (int c = 0; c < C; c++)
            if (cur[(size_t)(r + 1) * C + c]) {
                alive++;
                sum += ((unsigned long long)(row0 + r) * 1000003ULL + (unsigned long long)c) * 2654435761ULL;
            }
    unsigned long long g_alive, g_sum;
    MPI_Reduce(&alive, &g_alive, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(&sum, &g_sum, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);

    /* --- statistics per machine --- */
    char host[MPI_MAX_PROCESSOR_NAME] = {0};
    int hlen;
    MPI_Get_processor_name(host, &hlen);
    double mine[2] = {t_comp, t_comm}, *all = rank == 0 ? malloc(2 * size * sizeof(double)) : NULL;
    char *hosts = rank == 0 ? malloc((size_t)size * MPI_MAX_PROCESSOR_NAME) : NULL;
    MPI_Gather(mine, 2, MPI_DOUBLE, all, 2, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Gather(host, MPI_MAX_PROCESSOR_NAME, MPI_CHAR, hosts, MPI_MAX_PROCESSOR_NAME, MPI_CHAR, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        int cross = 0; /* how many neighbour boundaries go over the network */
        for (int r = 0; r < size && size > 1; r++)
            if (strcmp(hosts + (size_t)r * MPI_MAX_PROCESSOR_NAME,
                       hosts + (size_t)((r + 1) % size) * MPI_MAX_PROCESSOR_NAME) != 0) cross++;
        printf("[%s] %dx%d, %d steps, %d procs: total %.2f s (%.1f ms/step), boundaries over the network: %d/%d\n",
               automatic ? "auto" : "equal", R, C, steps, size, total, 1000 * total / steps, cross, size);
        printf("   live cells %llu, checksum %016llx\n", g_alive, g_sum);
        for (int r = 0; r < size; r++) {
            const char *h = hosts + (size_t)r * MPI_MAX_PROCESSOR_NAME;
            int seen = 0;
            for (int q = 0; q < r; q++)
                if (strcmp(h, hosts + (size_t)q * MPI_MAX_PROCESSOR_NAME) == 0) seen = 1;
            if (seen) continue;
            int k = 0, rows = 0;
            double cmin = 1e9, cmax = 0, mmin = 1e9, mmax = 0;
            for (int q = 0; q < size; q++) {
                if (strcmp(h, hosts + (size_t)q * MPI_MAX_PROCESSOR_NAME) != 0) continue;
                k++;
                rows += count[q];
                double cp = all[2 * q], cm = all[2 * q + 1];
                if (cp < cmin) cmin = cp;
                if (cp > cmax) cmax = cp;
                if (cm < mmin) mmin = cm;
                if (cm > mmax) mmax = cm;
            }
            printf("   %-28s %2d ranks, %5d rows (%2.0f%%), compute %.2f..%.2f s, exchange+wait %.2f..%.2f s\n",
                   h, k, rows, 100.0 * rows / R, cmin, cmax, mmin, mmax);
        }
    }

    /* --- optional: gather the whole grid on rank 0 and save an image --- */
    if (snapshot) {
        int *cnt = NULL, *disp = NULL;
        unsigned char *full = NULL;
        if (rank == 0) {
            cnt = malloc(size * sizeof(int));
            disp = malloc(size * sizeof(int));
            for (int r = 0; r < size; r++) {
                cnt[r] = count[r] * C;
                disp[r] = first[r] * C;
            }
            full = malloc((size_t)R * C);
        }
        MPI_Gatherv(cur + C, n * C, MPI_UNSIGNED_CHAR, full, cnt, disp, MPI_UNSIGNED_CHAR, 0, MPI_COMM_WORLD);
        if (rank == 0) {
            FILE *f = fopen(snapshot, "wb");
            fprintf(f, "P5\n%d %d\n255\n", C, R);
            for (size_t i = 0; i < (size_t)R * C; i++) full[i] = full[i] ? 0 : 255;
            fwrite(full, 1, (size_t)R * C, f);
            fclose(f);
        }
    }

    MPI_Finalize();
    return 0;
}
