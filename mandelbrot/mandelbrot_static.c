/* Mandelbrot with MPI, STATIC distribution.
 *
 * Rank r computes rows r, r+size, r+2*size, ... (round robin), then everyone
 * sends their rows to rank 0, which assembles mandelbrot.pgm. Simple, but
 * every rank gets the same amount of work no matter how fast it is.
 *
 *   mpirun ... ./bin/mandelbrot_static [max_iterations]   (default 2000)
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

/* Print min..max of times[] per machine, so imbalance between machines shows. */
static void per_host(const char *hosts, const double *times, int size) {
    for (int r = 0; r < size; r++) {
        const char *h = hosts + (size_t)r * MPI_MAX_PROCESSOR_NAME;
        int seen = 0;
        for (int q = 0; q < r; q++)
            if (strcmp(h, hosts + (size_t)q * MPI_MAX_PROCESSOR_NAME) == 0) seen = 1;
        if (seen) continue;
        int n = 0;
        double mn = 1e9, mx = 0;
        for (int q = r; q < size; q++)
            if (strcmp(h, hosts + (size_t)q * MPI_MAX_PROCESSOR_NAME) == 0) {
                n++;
                if (times[q] < mn) mn = times[q];
                if (times[q] > mx) mx = times[q];
            }
        printf("   %-28s %2d ranks, computed for %.2f .. %.2f s\n", h, n, mn, mx);
    }
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    if (argc > 1) MAX_IT = atoi(argv[1]);

    double t0 = MPI_Wtime();
    int my_rows = 0;
    for (int y = rank; y < H; y += size) my_rows++;
    unsigned char *mine = malloc((size_t)my_rows * W);
    for (int y = rank, k = 0; y < H; y += size, k++)
        for (int x = 0; x < W; x++) mine[(size_t)k * W + x] = pixel(x, y);
    double t_calc = MPI_Wtime() - t0;

    double *times = rank == 0 ? malloc(size * sizeof(double)) : NULL;
    MPI_Gather(&t_calc, 1, MPI_DOUBLE, times, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    char host[MPI_MAX_PROCESSOR_NAME] = {0};
    int hlen;
    MPI_Get_processor_name(host, &hlen);
    char *hosts = rank == 0 ? malloc((size_t)size * MPI_MAX_PROCESSOR_NAME) : NULL;
    MPI_Gather(host, MPI_MAX_PROCESSOR_NAME, MPI_CHAR, hosts, MPI_MAX_PROCESSOR_NAME, MPI_CHAR, 0, MPI_COMM_WORLD);
    double t_send = MPI_Wtime();

    if (rank == 0) {
        unsigned char *img = malloc((size_t)W * H);
        for (int k = 0, y = 0; y < H; y += size, k++)
            memcpy(img + (size_t)y * W, mine + (size_t)k * W, W);
        for (int r = 1; r < size; r++) {
            int rows = 0;
            for (int y = r; y < H; y += size) rows++;
            unsigned char *buf = malloc((size_t)rows * W);
            MPI_Recv(buf, rows * W, MPI_UNSIGNED_CHAR, r, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            for (int k = 0, y = r; y < H; y += size, k++)
                memcpy(img + (size_t)y * W, buf + (size_t)k * W, W);
            free(buf);
        }
        double total = MPI_Wtime() - t0;
        FILE *f = fopen("mandelbrot.pgm", "wb");
        fprintf(f, "P5\n%d %d\n255\n", W, H);
        fwrite(img, 1, (size_t)W * H, f);
        fclose(f);

        double slowest = 0;
        for (int r = 0; r < size; r++)
            if (times[r] > slowest) slowest = times[r];
        printf("[static, max_it %d] %d procs: compute (slowest rank) %.2f s, image transfer %.2f s, total %.2f s\n",
               MAX_IT, size, slowest, MPI_Wtime() - t_send, total);
        per_host(hosts, times, size);
        free(img);
    } else {
        MPI_Send(mine, my_rows * W, MPI_UNSIGNED_CHAR, 0, 0, MPI_COMM_WORLD);
    }
    free(mine);
    MPI_Finalize();
    return 0;
}
