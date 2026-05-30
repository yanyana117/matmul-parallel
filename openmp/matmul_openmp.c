/*
 * matmul_openmp.c
 * Shared-memory parallel matrix multiplication C = A * B.
 * The outer loop over rows of C is parallelized with a single
 * "#pragma omp parallel for". All threads share A, B, C in one address space,
 * so there is no explicit data movement (contrast with MPI).
 *
 * Usage: ./matmul_openmp N [threads] [reps]
 *   N       : matrix dimension, default 1024
 *   threads : OpenMP thread count, default = omp_get_max_threads()
 *   reps    : timed repetitions, default 3
 *
 * Output CSV line(s): model,N,parallelism,rep,compute_s,transfer_s,gflops,max_error
 *   model=openmp, parallelism=threads, transfer_s=0 (shared memory).
 *   max_error is the max abs element-wise difference vs the single-thread
 *   reference; correctness passes when max_error < 1e-3.
 */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <omp.h>

static void init_matrix(float *M, int N, int seed) {
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++)
            M[i * N + j] = (float)(((i * 31 + j * 17 + seed) % 100) - 50) / 50.0f;
}

/* Parallel kernel: only the outer (row) loop is split across threads. */
static void matmul_omp(const float *A, const float *B, float *C, int N) {
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            float sum = 0.0f;
            for (int k = 0; k < N; k++)
                sum += A[i * N + k] * B[k * N + j];
            C[i * N + j] = sum;
        }
    }
}

/* Single-threaded reference used only for the correctness check. */
static void matmul_ref(const float *A, const float *B, float *C, int N) {
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++) {
            float sum = 0.0f;
            for (int k = 0; k < N; k++)
                sum += A[i * N + k] * B[k * N + j];
            C[i * N + j] = sum;
        }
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
    int N = (argc > 1) ? atoi(argv[1]) : 1024;
    int threads = (argc > 2) ? atoi(argv[2]) : omp_get_max_threads();
    int reps = (argc > 3) ? atoi(argv[3]) : 3;

    omp_set_num_threads(threads);

    float *A = (float *)malloc((size_t)N * N * sizeof(float));
    float *B = (float *)malloc((size_t)N * N * sizeof(float));
    float *C = (float *)malloc((size_t)N * N * sizeof(float));
    float *ref = (float *)malloc((size_t)N * N * sizeof(float));
    if (!A || !B || !C || !ref) {
        fprintf(stderr, "openmp: allocation failed for N=%d\n", N);
        return 1;
    }

    init_matrix(A, N, 1);
    init_matrix(B, N, 2);

    /* Reference computed once, outside the timed region. */
    matmul_ref(A, B, ref, N);

    /* r == -1 is an untimed warmup (spins up the thread team, warms caches);
     * r >= 0 are the timed reps that get reported. */
    for (int r = -1; r < reps; r++) {
        double t0 = omp_get_wtime();
        matmul_omp(A, B, C, N);
        double t1 = omp_get_wtime();
        if (r < 0) continue;
        double secs = t1 - t0;
        double gflops = 2.0 * (double)N * N * N / secs / 1e9;
        double err = max_abs_err(C, ref, N);
        printf("openmp,%d,%d,%d,%.6f,0.0,%.3f,%.3e\n",
               N, threads, r, secs, gflops, err);
        fflush(stdout);
    }

    free(A);
    free(B);
    free(C);
    free(ref);
    return 0;
}
