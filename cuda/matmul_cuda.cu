/*
 * matmul_cuda.cu
 * GPU matrix multiplication C = A * B on an NVIDIA A30 (Ampere, sm_80).
 * Two kernels:
 *   naive  - one thread computes one element of C, reading A and B straight
 *            from global memory (2N global loads per element).
 *   tiled  - shared-memory blocking: each TILE x TILE block cooperatively loads
 *            tiles of A and B into shared memory, cutting global traffic by a
 *            factor of TILE.
 *
 * Compute time (kernel only) is measured with cudaEvent. Host-to-device and
 * device-to-host copy time is measured separately and reported in transfer_s,
 * because the GPU's real cost includes moving the data across PCIe.
 *
 * Usage: ./matmul_cuda N [block] [reps] [mode]
 *   N     : matrix dimension, default 1024
 *   block : square block dim for the naive kernel, one of 8/16/32, default 16
 *   reps  : timed repetitions, default 3
 *   mode  : "naive" or "tiled", default naive (tiled forces a 16x16 block)
 *
 * Output CSV: model,N,parallelism,rep,compute_s,transfer_s,gflops,max_error
 *   model=cuda_naive or cuda_tiled, parallelism=block dim, gflops from compute_s.
 */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <cuda_runtime.h>

#define TILE 16

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t _e = (call);                                               \
        if (_e != cudaSuccess) {                                               \
            fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,      \
                    cudaGetErrorString(_e));                                   \
            exit(1);                                                           \
        }                                                                      \
    } while (0)

static void init_matrix(float *M, int N, int seed) {
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++)
            M[i * N + j] = (float)(((i * 31 + j * 17 + seed) % 100) - 50) / 50.0f;
}

/* One thread per output element, all reads from global memory. */
__global__ void matmul_naive(const float *A, const float *B, float *C, int N) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < N && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < N; k++)
            sum += A[row * N + k] * B[k * N + col];
        C[row * N + col] = sum;
    }
}

/* Shared-memory tiled kernel: each block streams TILE-wide slabs of A and B
 * through shared memory, so each global element is reused TILE times. */
__global__ void matmul_tiled(const float *A, const float *B, float *C, int N) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];
    int row = blockIdx.y * TILE + threadIdx.y;
    int col = blockIdx.x * TILE + threadIdx.x;
    float sum = 0.0f;
    for (int m = 0; m < (N + TILE - 1) / TILE; m++) {
        int aCol = m * TILE + threadIdx.x;
        int bRow = m * TILE + threadIdx.y;
        As[threadIdx.y][threadIdx.x] = (row < N && aCol < N) ? A[row * N + aCol] : 0.0f;
        Bs[threadIdx.y][threadIdx.x] = (bRow < N && col < N) ? B[bRow * N + col] : 0.0f;
        __syncthreads();
        for (int k = 0; k < TILE; k++)
            sum += As[threadIdx.y][k] * Bs[k][threadIdx.x];
        __syncthreads();
    }
    if (row < N && col < N)
        C[row * N + col] = sum;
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
    int block = (argc > 2) ? atoi(argv[2]) : 16;
    int reps = (argc > 3) ? atoi(argv[3]) : 3;
    const char *mode = (argc > 4) ? argv[4] : "naive";
    int tiled = (strcmp(mode, "tiled") == 0);
    if (tiled) block = TILE; /* tiled kernel uses a fixed TILE x TILE block */

    size_t bytes = (size_t)N * N * sizeof(float);
    float *hA = (float *)malloc(bytes);
    float *hB = (float *)malloc(bytes);
    float *hC = (float *)malloc(bytes);
    float *ref = (float *)malloc(bytes);
    if (!hA || !hB || !hC || !ref) {
        fprintf(stderr, "cuda: host allocation failed for N=%d\n", N);
        return 1;
    }
    init_matrix(hA, N, 1);
    init_matrix(hB, N, 2);

    /* CPU reference for the correctness check (off the clock). */
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++) {
            float sum = 0.0f;
            for (int k = 0; k < N; k++)
                sum += hA[i * N + k] * hB[k * N + j];
            ref[i * N + j] = sum;
        }

    float *dA, *dB, *dC;
    CUDA_CHECK(cudaMalloc(&dA, bytes));
    CUDA_CHECK(cudaMalloc(&dB, bytes));
    CUDA_CHECK(cudaMalloc(&dC, bytes));

    dim3 threads(block, block);
    dim3 grid((N + block - 1) / block, (N + block - 1) / block);

    cudaEvent_t h0, h1, k0, k1, d0, d1;
    CUDA_CHECK(cudaEventCreate(&h0)); CUDA_CHECK(cudaEventCreate(&h1));
    CUDA_CHECK(cudaEventCreate(&k0)); CUDA_CHECK(cudaEventCreate(&k1));
    CUDA_CHECK(cudaEventCreate(&d0)); CUDA_CHECK(cudaEventCreate(&d1));

    /* r == -1 is an untimed warmup so GPU context creation and first kernel
     * load do not pollute the reported reps; r >= 0 are the timed reps. */
    for (int r = -1; r < reps; r++) {
        /* Host to device transfer. */
        CUDA_CHECK(cudaEventRecord(h0));
        CUDA_CHECK(cudaMemcpy(dA, hA, bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dB, hB, bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaEventRecord(h1));

        /* Kernel compute. */
        CUDA_CHECK(cudaEventRecord(k0));
        if (tiled)
            matmul_tiled<<<grid, threads>>>(dA, dB, dC, N);
        else
            matmul_naive<<<grid, threads>>>(dA, dB, dC, N);
        CUDA_CHECK(cudaEventRecord(k1));
        CUDA_CHECK(cudaGetLastError());

        /* Device to host transfer. */
        CUDA_CHECK(cudaEventRecord(d0));
        CUDA_CHECK(cudaMemcpy(hC, dC, bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaEventRecord(d1));
        CUDA_CHECK(cudaEventSynchronize(d1));

        if (r < 0) continue;
        float h_ms = 0, k_ms = 0, d_ms = 0;
        CUDA_CHECK(cudaEventElapsedTime(&h_ms, h0, h1));
        CUDA_CHECK(cudaEventElapsedTime(&k_ms, k0, k1));
        CUDA_CHECK(cudaEventElapsedTime(&d_ms, d0, d1));

        double compute_s = k_ms / 1000.0;
        double transfer_s = (h_ms + d_ms) / 1000.0;
        double gflops = 2.0 * (double)N * N * N / compute_s / 1e9;
        double err = max_abs_err(hC, ref, N);
        printf("%s,%d,%d,%d,%.6f,%.6f,%.3f,%.3e\n",
               tiled ? "cuda_tiled" : "cuda_naive",
               N, block, r, compute_s, transfer_s, gflops, err);
        fflush(stdout);
    }

    cudaEventDestroy(h0); cudaEventDestroy(h1);
    cudaEventDestroy(k0); cudaEventDestroy(k1);
    cudaEventDestroy(d0); cudaEventDestroy(d1);
    cudaFree(dA); cudaFree(dB); cudaFree(dC);
    free(hA); free(hB); free(hC); free(ref);
    return 0;
}
