/* Mandelbrot with MPI + CUDA, dynamic distribution (master-worker).
 *
 * Same scheme as mandelbrot_dynamic.c, but one worker on the machine with a
 * GPU computes on the graphics card. In its first message every worker tells
 * the master how many rows it wants per chunk (a few for a CPU, many for the
 * GPU), so the master does not need to know who is who.
 *
 * On a machine without CUDA this builds as CPU only (`make`). On the GPU
 * machine `make cuda` builds it with -DUSE_CUDA and mandelbrot_gpu.cu; there
 * the GPU is driven by the first non-master rank on that machine. Both builds
 * live at the same path (bin/mandelbrot_hybrid), so mpirun can launch "the
 * same" program everywhere while each machine runs its own build.
 *
 *   mpirun ... ./bin/mandelbrot_hybrid <max_it> <cpu_chunk> <gpu_chunk> <gpu|cpu> [double|float]
 */
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef USE_CUDA
#include "mandelbrot_gpu.h"
#endif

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

static void master(int size, unsigned char *img) {
    int *want = calloc(size, sizeof(int)); /* rows per chunk each worker asked for */
    int next = 0, active = size - 1;
    while (active > 0) {
        MPI_Status st;
        MPI_Probe(MPI_ANY_SOURCE, MPI_ANY_TAG, MPI_COMM_WORLD, &st);
        int src = st.MPI_SOURCE;
        if (st.MPI_TAG == 0) { /* hello: how many rows this worker wants */
            MPI_Recv(&want[src], 1, MPI_INT, src, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        } else {               /* finished rows; tag = first row + 1 */
            int count;
            MPI_Get_count(&st, MPI_UNSIGNED_CHAR, &count);
            MPI_Recv(img + (size_t)(st.MPI_TAG - 1) * W, count, MPI_UNSIGNED_CHAR, src, st.MPI_TAG,
                     MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        }
        int job = next < H ? next : -1;
        if (job >= 0) next += want[src];
        else active--;
        MPI_Send(&job, 1, MPI_INT, src, 0, MPI_COMM_WORLD);
    }
    free(want);
}

static void worker(int chunk, int on_gpu, int use_float, double *busy, int *rows_done) {
    unsigned char *buf = malloc((size_t)chunk * W);
    MPI_Send(&chunk, 1, MPI_INT, 0, 0, MPI_COMM_WORLD);
    for (;;) {
        int start;
        MPI_Recv(&start, 1, MPI_INT, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        if (start < 0) break;
        int rows = start + chunk <= H ? chunk : H - start;
        double t = MPI_Wtime();
#ifdef USE_CUDA
        if (on_gpu) {
            int err = gpu_rows(start, rows, W, H, MAX_IT, use_float, buf);
            if (err) {
                fprintf(stderr, "GPU error %d\n", err);
                MPI_Abort(MPI_COMM_WORLD, 1);
            }
        } else
#endif
        {
            (void)on_gpu;
            (void)use_float;
            for (int r = 0; r < rows; r++)
                for (int x = 0; x < W; x++) buf[(size_t)r * W + x] = pixel(x, start + r);
        }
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
    if (argc < 5 || size < 2) {
        if (rank == 0)
            fprintf(stderr, "usage: %s <max_it> <cpu_chunk> <gpu_chunk> <gpu|cpu> [double|float]  (2+ processes)\n",
                    argv[0]);
        MPI_Finalize();
        return 1;
    }
    MAX_IT = atoi(argv[1]);
    int cpu_chunk = atoi(argv[2]), gpu_chunk = atoi(argv[3]);
    int want_gpu = strcmp(argv[4], "gpu") == 0;
    int use_float = argc > 5 && strcmp(argv[5], "float") == 0;

    /* who drives the GPU: the first non-master rank on a machine with a CUDA build */
    MPI_Comm node;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &node);
    int local, min_world;
    MPI_Comm_rank(node, &local);
    MPI_Allreduce(&rank, &min_world, 1, MPI_INT, MPI_MIN, node);
    int gpu_local = min_world == 0 ? 1 : 0; /* if the master is here, skip it */
    int on_gpu = 0;
#ifdef USE_CUDA
    on_gpu = want_gpu && rank != 0 && local == gpu_local;
    if (on_gpu) printf("rank %d drives the GPU: %s\n", rank, gpu_name());
#endif
    (void)want_gpu;
    (void)gpu_local;

    unsigned char *img = rank == 0 ? malloc((size_t)W * H) : NULL;
    double busy = 0;
    int rows_done = 0;
    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();
    if (rank == 0) master(size, img);
    else worker(on_gpu ? gpu_chunk : cpu_chunk, on_gpu, use_float, &busy, &rows_done);
    double total = MPI_Wtime() - t0;

    /* statistics per "machine" or "machine [GPU]" */
    char label[MPI_MAX_PROCESSOR_NAME + 8] = {0};
    int hlen;
    MPI_Get_processor_name(label, &hlen);
    if (on_gpu) strcat(label, " [GPU]");
    int L = sizeof label;
    double *busies = rank == 0 ? malloc(size * sizeof(double)) : NULL;
    int *rows = rank == 0 ? malloc(size * sizeof(int)) : NULL;
    char *labels = rank == 0 ? malloc((size_t)size * L) : NULL;
    MPI_Gather(&busy, 1, MPI_DOUBLE, busies, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Gather(&rows_done, 1, MPI_INT, rows, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Gather(label, L, MPI_CHAR, labels, L, MPI_CHAR, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        FILE *f = fopen("mandelbrot.pgm", "wb");
        fprintf(f, "P5\n%d %d\n255\n", W, H);
        fwrite(img, 1, (size_t)W * H, f);
        fclose(f);
        printf("[hybrid %s%s, max_it %d, chunk cpu %d / gpu %d] %d procs: total %.2f s\n",
               argv[4], use_float ? " float" : "", MAX_IT, cpu_chunk, gpu_chunk, size, total);
        for (int r = 1; r < size; r++) {
            const char *h = labels + (size_t)r * L;
            int seen = 0;
            for (int q = 1; q < r; q++)
                if (strcmp(h, labels + (size_t)q * L) == 0) seen = 1;
            if (seen) continue;
            int n = 0, nrows = 0;
            double mn = 1e9, mx = 0;
            for (int q = 1; q < size; q++) {
                if (strcmp(h, labels + (size_t)q * L) != 0) continue;
                n++;
                nrows += rows[q];
                if (busies[q] < mn) mn = busies[q];
                if (busies[q] > mx) mx = busies[q];
            }
            printf("   %-32s %2d workers, did %4d rows (%2.0f%%), computed for %.2f .. %.2f s\n",
                   h, n, nrows, 100.0 * nrows / H, mn, mx);
        }
    }
    MPI_Comm_free(&node);
    MPI_Finalize();
    return 0;
}
