/*
 * matmul_mpi.c
 * Distributed-memory matrix multiplication C = A * B by row-wise decomposition.
 * Rank 0 owns the full A, B, C. Matrix B is broadcast to every process; the
 * rows of A are scattered; each process multiplies its row block by B; results
 * are gathered back to rank 0. The timed region includes the collective
 * communication, so the measured time exposes communication overhead as a
 * scalability bottleneck (the cost OpenMP avoids).
 *
 * Scatterv/Gatherv are used (not Scatter/Gather) so any process count divides
 * any N, e.g. 40 processes over N=1024.
 *
 * Usage: mpirun -np P ./matmul_mpi N [reps]
 *   N    : matrix dimension, default 1024
 *   reps : timed repetitions, default 3
 *
 * Output CSV (rank 0 only): model,N,parallelism,rep,compute_s,transfer_s,gflops,max_error
 *   model=mpi, parallelism=P, transfer_s=0 (comm time is folded into compute_s
 *   because the experiment measures end-to-end parallel solve time).
 */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <mpi.h>

static void init_matrix(float *M, int N, int seed) {
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++)
            M[i * N + j] = (float)(((i * 31 + j * 17 + seed) % 100) - 50) / 50.0f;
}

static double max_abs_err(const float *C, const float *ref, int N) {
    double m = 0.0;
    for (int idx = 0; idx < N * N; idx++) {
        double d = fabs((double)C[idx] - (double)ref[idx]);
        if (d > m) m = d;
    }
    return m;
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int N = (argc > 1) ? atoi(argv[1]) : 1024;
    int reps = (argc > 2) ? atoi(argv[2]) : 3;

    /* Row distribution: first (N % size) ranks get one extra row. */
    int *rows = (int *)malloc(size * sizeof(int));        /* rows per rank */
    int *sendcounts = (int *)malloc(size * sizeof(int));  /* elements per rank */
    int *displs = (int *)malloc(size * sizeof(int));      /* element offset */
    int base = N / size, rem = N % size, offset = 0;
    for (int r = 0; r < size; r++) {
        rows[r] = base + (r < rem ? 1 : 0);
        sendcounts[r] = rows[r] * N;
        displs[r] = offset * N;
        offset += rows[r];
    }
    int local_rows = rows[rank];

    /* Every rank needs the full B. Only rank 0 holds full A and C. */
    float *B = (float *)malloc((size_t)N * N * sizeof(float));
    float *A = NULL, *C = NULL, *ref = NULL;
    if (rank == 0) {
        A = (float *)malloc((size_t)N * N * sizeof(float));
        C = (float *)malloc((size_t)N * N * sizeof(float));
        ref = (float *)malloc((size_t)N * N * sizeof(float));
        init_matrix(A, N, 1);
        init_matrix(B, N, 2);
        /* Serial reference for the correctness check, computed off the clock. */
        for (int i = 0; i < N; i++)
            for (int j = 0; j < N; j++) {
                float sum = 0.0f;
                for (int k = 0; k < N; k++)
                    sum += A[i * N + k] * B[k * N + j];
                ref[i * N + j] = sum;
            }
    }

    float *localA = (float *)malloc((size_t)local_rows * N * sizeof(float));
    float *localC = (float *)malloc((size_t)local_rows * N * sizeof(float));

    /* r == -1 is an untimed warmup (primes connections and first-touch pages);
     * r >= 0 are the timed reps that rank 0 reports. */
    for (int r = -1; r < reps; r++) {
        MPI_Barrier(MPI_COMM_WORLD);
        double t0 = MPI_Wtime();

        /* Distribute: broadcast B, scatter row blocks of A. */
        MPI_Bcast(B, N * N, MPI_FLOAT, 0, MPI_COMM_WORLD);
        MPI_Scatterv(A, sendcounts, displs, MPI_FLOAT,
                     localA, local_rows * N, MPI_FLOAT, 0, MPI_COMM_WORLD);

        /* Local multiply: (local_rows x N) block of A times (N x N) B. */
        for (int i = 0; i < local_rows; i++)
            for (int j = 0; j < N; j++) {
                float sum = 0.0f;
                for (int k = 0; k < N; k++)
                    sum += localA[i * N + k] * B[k * N + j];
                localC[i * N + j] = sum;
            }

        /* Gather local results back into C on rank 0. */
        MPI_Gatherv(localC, local_rows * N, MPI_FLOAT,
                    C, sendcounts, displs, MPI_FLOAT, 0, MPI_COMM_WORLD);

        MPI_Barrier(MPI_COMM_WORLD);
        double t1 = MPI_Wtime();

        if (r < 0) continue;
        if (rank == 0) {
            double secs = t1 - t0;
            double gflops = 2.0 * (double)N * N * N / secs / 1e9;
            double err = max_abs_err(C, ref, N);
            printf("mpi,%d,%d,%d,%.6f,0.0,%.3f,%.3e\n",
                   N, size, r, secs, gflops, err);
            fflush(stdout);
        }
    }

    free(rows);
    free(sendcounts);
    free(displs);
    free(B);
    free(localA);
    free(localC);
    if (rank == 0) {
        free(A);
        free(C);
        free(ref);
    }

    MPI_Finalize();
    return 0;
}
