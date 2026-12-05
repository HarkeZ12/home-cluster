/* Mandelbrot with MPI, DYNAMIC distribution (master-worker).
 *
 * Rank 0 is the master: it does not compute, it hands out chunks of CHUNK rows
 * and places finished rows into the image. The other ranks are workers: each
 * sends the result of its previous chunk (which doubles as a request for the
 * next one) and gets back the first row of a new chunk, or -1 when the work
 * is done.
 *
 * A faster machine simply comes back more often and ends up doing more of the
 * work, and results travel over the network while others are still computing
 * instead of all at once at the end.
 *
 * The tag of a worker's message is the chunk's first row + 1 (0 = "no result
 * yet"), so the master can receive rows straight into their place in the image.
 *
 *   mpirun ... ./bin/mandelbrot_dynamic [max_iterations] [rows_per_chunk]
 */
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define W 3000
#define H 2000

static int MAX_IT = 2000;

static unsigned char pixel(int x, int y) {
    double cr = -2.2 + 3.2 * x / W, ci = -1.1 + 2.2 * y / H;
    double zr = 0, zi = 0;
    int i = 0;
    while (zr * zr + zi * zi < 4.0 && i < MAX_IT) {
        double t = zr * zr - zi * zi + cr;
        zi = 2 * zr * zi + ci;
        zr = t;
        i++;
    }
    return i == MAX_IT ? 0 : (unsigned char)(255 - (i * 8) % 256);
}

static void master(int size, int chunk, unsigned char *img) {
    int next = 0, active = size - 1;
    while (active > 0) {
        MPI_Status st;
        MPI_Probe(MPI_ANY_SOURCE, MPI_ANY_TAG, MPI_COMM_WORLD, &st);
        int count;
        MPI_Get_count(&st, MPI_UNSIGNED_CHAR, &count);
        int start = st.MPI_TAG - 1; /* -1 = first request, carries no rows */
        unsigned char *dst = start >= 0 ? img + (size_t)start * W : NULL;
        MPI_Recv(dst, count, MPI_UNSIGNED_CHAR, st.MPI_SOURCE, st.MPI_TAG, MPI_COMM_WORLD, MPI_STATUS_IGNORE);

        int job = next < H ? next : -1;
        if (job >= 0) next += chunk;
        else active--;
        MPI_Send(&job, 1, MPI_INT, st.MPI_SOURCE, 0, MPI_COMM_WORLD);
    }
}

static void worker(int chunk, double *busy, int *rows_done) {
    unsigned char *buf = malloc((size_t)chunk * W);
    MPI_Send(NULL, 0, MPI_UNSIGNED_CHAR, 0, 0, MPI_COMM_WORLD); /* give me work */
    for (;;) {
        int start;
        MPI_Recv(&start, 1, MPI_INT, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        if (start < 0) break;
        int rows = start + chunk <= H ? chunk : H - start;
        double t = MPI_Wtime();
        for (int r = 0; r < rows; r++)
            for (int x = 0; x < W; x++) buf[(size_t)r * W + x] = pixel(x, start + r);
        *busy += MPI_Wtime() - t;
        *rows_done += rows;
        MPI_Send(buf, rows * W, MPI_UNSIGNED_CHAR, 0, start + 1, MPI_COMM_WORLD);
    }
    free(buf);
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    if (argc > 1) MAX_IT = atoi(argv[1]);
    int chunk = argc > 2 ? atoi(argv[2]) : 10;
    if (size < 2) {
        if (rank == 0) fprintf(stderr, "needs at least 2 processes (master + worker)\n");
        MPI_Finalize();
        return 1;
    }

    unsigned char *img = rank == 0 ? malloc((size_t)W * H) : NULL;
    double busy = 0;
    int rows_done = 0;

    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();
    if (rank == 0) master(size, chunk, img);
    else worker(chunk, &busy, &rows_done);
    double total = MPI_Wtime() - t0;

    /* who did how many rows, and for how long */
    char host[MPI_MAX_PROCESSOR_NAME] = {0};
    int hlen;
    MPI_Get_processor_name(host, &hlen);
    double *busies = rank == 0 ? malloc(size * sizeof(double)) : NULL;
    int *rows = rank == 0 ? malloc(size * sizeof(int)) : NULL;
    char *hosts = rank == 0 ? malloc((size_t)size * MPI_MAX_PROCESSOR_NAME) : NULL;
    MPI_Gather(&busy, 1, MPI_DOUBLE, busies, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Gather(&rows_done, 1, MPI_INT, rows, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Gather(host, MPI_MAX_PROCESSOR_NAME, MPI_CHAR, hosts, MPI_MAX_PROCESSOR_NAME, MPI_CHAR, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        FILE *f = fopen("mandelbrot.pgm", "wb");
        fprintf(f, "P5\n%d %d\n255\n", W, H);
        fwrite(img, 1, (size_t)W * H, f);
        fclose(f);

        printf("[dynamic, max_it %d, chunk %d rows] %d procs (%d workers): total %.2f s\n",
               MAX_IT, chunk, size, size - 1, total);
        for (int r = 0; r < size; r++) {
            const char *h = hosts + (size_t)r * MPI_MAX_PROCESSOR_NAME;
            int seen = 0;
            for (int q = 0; q < r; q++)
                if (strcmp(h, hosts + (size_t)q * MPI_MAX_PROCESSOR_NAME) == 0) seen = 1;
            if (seen) continue;
            int n = 0, nrows = 0, has_master = 0;
            double mn = 1e9, mx = 0;
            for (int q = 0; q < size; q++) {
                if (strcmp(h, hosts + (size_t)q * MPI_MAX_PROCESSOR_NAME) != 0) continue;
                if (q == 0) {
                    has_master = 1;
                    continue;
                }
                n++;
                nrows += rows[q];
                if (busies[q] < mn) mn = busies[q];
                if (busies[q] > mx) mx = busies[q];
            }
            printf("   %-28s %2d workers%s, did %4d rows (%2.0f%%), computed for %.2f .. %.2f s\n",
                   h, n, has_master ? " + master" : "", nrows, 100.0 * nrows / H, mn, mx);
        }
    }
    MPI_Finalize();
    return 0;
}
