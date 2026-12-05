/* MPI ping-pong: latency and bandwidth between rank 0 and rank 1.
 *
 * Rank 0 sends a message, rank 1 sends it back; we time the round trip (RTT)
 * for several message sizes. Put the two ranks on different machines:
 *
 *   mpirun --hostfile hosts -np 2 --map-by node ./bin/pingpong [repetitions]
 */
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    int reps = argc > 1 ? atoi(argv[1]) : 200;
    int sizes[] = {1, 1024, 12000, 65536, 1 << 20};
    char *buf = malloc(1 << 20);
    double *rtt = malloc(reps * sizeof(double));
    char host[MPI_MAX_PROCESSOR_NAME], other[MPI_MAX_PROCESSOR_NAME];
    int len;
    MPI_Get_processor_name(host, &len);
    MPI_Sendrecv(host, MPI_MAX_PROCESSOR_NAME, MPI_CHAR, 1 - rank, 9,
                 other, MPI_MAX_PROCESSOR_NAME, MPI_CHAR, 1 - rank, 9, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    if (rank == 0) printf("%s <-> %s, %d repetitions per size\n", host, other, reps);

    for (int k = 0; k < 5; k++) {
        int n = sizes[k], r = n >= (1 << 20) ? reps / 10 : reps;
        for (int i = -5; i < r; i++) { /* 5 warm-up rounds */
            MPI_Barrier(MPI_COMM_WORLD);
            double t = MPI_Wtime();
            if (rank == 0) {
                MPI_Send(buf, n, MPI_CHAR, 1, 0, MPI_COMM_WORLD);
                MPI_Recv(buf, n, MPI_CHAR, 1, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            } else {
                MPI_Recv(buf, n, MPI_CHAR, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                MPI_Send(buf, n, MPI_CHAR, 0, 0, MPI_COMM_WORLD);
            }
            if (i >= 0) rtt[i] = MPI_Wtime() - t;
        }
        if (rank == 0) {
            double mn = 1e9, mx = 0, sum = 0;
            for (int i = 0; i < r; i++) {
                sum += rtt[i];
                if (rtt[i] < mn) mn = rtt[i];
                if (rtt[i] > mx) mx = rtt[i];
            }
            double avg = sum / r;
            printf("  %8d B: RTT min %7.2f  avg %7.2f  max %7.2f ms   throughput %7.1f Mbit/s\n",
                   n, mn * 1e3, avg * 1e3, mx * 1e3, 2.0 * n * 8 / avg / 1e6);
        }
    }
    MPI_Finalize();
    return 0;
}
