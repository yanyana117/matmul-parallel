/*
 * matmul_serial.c
 * Serial baseline for square matrix multiplication C = A * B.
 * Single-threaded reference: it is the correctness oracle for all parallel
 * versions and the denominator (T_serial) used to compute speedup.
 *
 * Usage: ./matmul_serial N [reps]
 *   N    : matrix dimension (square, N x N), default 1024
 *   reps : timed repetitions, mean is taken later, default 3
 *
 * Output: one CSV line per repetition to stdout (no header):
 *   model,N,parallelism,rep,compute_s,transfer_s,gflops,max_error
 * For the serial baseline parallelism=1 and max_error=0 (it is its own ref).
 */
#include <stdio.h>
#include <stdlib.h>
#include <omp.h>

/* Deterministic fill so every program (serial/openmp/mpi/cuda) multiplies the
 * exact same A and B. Values land in [-1, 0.98], keeping float accumulation
 * well inside single-precision range for N up to 2048. */
static void init_matrix(float *M, int N, int seed) {
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++)
            M[i * N + j] = (float)(((i * 31 + j * 17 + seed) % 100) - 50) / 50.0f;
}

/* Naive triple-nested ijk multiply. Identical inner kernel to the OpenMP
 * version (which only adds a pragma on the outer loop), so the speedup
 * comparison is fair. */
static void matmul(const float *A, const float *B, float *C, int N) {
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            float sum = 0.0f;
            for (int k = 0; k < N; k++)
                sum += A[i * N + k] * B[k * N + j];
            C[i * N + j] = sum;
        }
    }
}

int main(int argc, char **argv) {
    int N = (argc > 1) ? atoi(argv[1]) : 1024;
    int reps = (argc > 2) ? atoi(argv[2]) : 3;

    float *A = (float *)malloc((size_t)N * N * sizeof(float));
    float *B = (float *)malloc((size_t)N * N * sizeof(float));
    float *C = (float *)malloc((size_t)N * N * sizeof(float));
    if (!A || !B || !C) {
        fprintf(stderr, "serial: allocation failed for N=%d\n", N);
        return 1;
    }

    init_matrix(A, N, 1);
    init_matrix(B, N, 2);

    /* r == -1 is an untimed warmup (warm caches / first-touch pages) so the
     * reps that are reported reflect steady state. r >= 0 are the timed reps. */
    for (int r = -1; r < reps; r++) {
        double t0 = omp_get_wtime();
        matmul(A, B, C, N);
        double t1 = omp_get_wtime();
        if (r < 0) continue;
        double secs = t1 - t0;
        double gflops = 2.0 * (double)N * N * N / secs / 1e9;
        printf("serial,%d,1,%d,%.6f,0.0,%.3f,0.0\n", N, r, secs, gflops);
        fflush(stdout);
    }

    free(A);
    free(B);
    free(C);
    return 0;
}
