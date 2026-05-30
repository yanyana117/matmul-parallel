# Parallel Matrix Multiplication: OpenMP vs MPI vs CUDA

A controlled performance study of single-precision square matrix multiplication
(GEMM, `C = A x B`) implemented across three parallel programming models and
benchmarked on a 40-thread Xeon server with NVIDIA A30 GPUs.

The question: for a compute-bound, embarrassingly parallel workload, how do
shared-memory (OpenMP), distributed-memory (MPI), and GPU data-parallel (CUDA)
implementations compare in speedup, scalability, and the cost of their
respective overheads, and which model wins at each problem size?

## Implementations

| Version | Model | Key idea |
|---|---|---|
| `serial/`  | single-threaded baseline | correctness oracle and speedup denominator |
| `openmp/`  | shared memory | outer loop parallelized with `#pragma omp parallel for` |
| `mpi/`     | distributed memory | row-wise decomposition: `Scatterv` A, `Bcast` B, `Gatherv` C |
| `cuda/`    | GPU data parallel | naive (one thread per element) and tiled (shared-memory blocking) kernels |

All four use identical deterministic inputs, and every parallel result is
verified against the serial reference (accepted when max element-wise error
`< 1e-3`). Across all 315 measured runs the maximum observed error was `5.3e-5`.

## Results (N = 1024, serial baseline 3.81 s)

![Strong-scaling speedup](figures/fig1_speedup.png)

| Model | Best config | Time | Speedup |
|---|---|---|---|
| Serial | - | 3.81 s | 1x |
| OpenMP | 33 threads | 0.141 s | 27x |
| MPI | 38 processes | 0.481 s | 7.9x |
| CUDA naive | 32x32 block | 0.00185 s (kernel) | ~2060x |
| CUDA tiled | 16x16 block | 0.00148 s (kernel) | ~2580x |

Key findings:

- **OpenMP scales far better than MPI** (27x vs 7.9x). MPI broadcasts the full
  matrix B every solve, and that communication dominates at this problem size.
- **OpenMP efficiency flattens past ~20 threads** — the machine has 20 physical
  cores, so the remaining gains come only from hyperthreads. A super-linear
  region appears at low thread counts from cache aggregation.
- **The GPU dominates on raw kernel throughput**, but the host-device transfer
  is the real bottleneck at small sizes: PCIe transfer is 88% of end-to-end
  time at N=256, falling to 49% at N=2048 as O(N^3) compute outgrows O(N^2) data.

| Figure | Content |
|---|---|
| `figures/fig1_speedup.png` | strong-scaling speedup vs parallelism (log scale, all models) |
| `figures/fig2_runtime_vs_size.png` | runtime vs matrix size, parallelism = 8 |
| `figures/fig3_cross_model.png` | best per-model runtime at N=1024 |
| `figures/fig4_efficiency.png` | parallel efficiency E = S/p (OpenMP, MPI) |

## Build and run

Each implementation has its own Makefile:

```bash
make -C serial && make -C openmp && make -C mpi && make -C cuda
```

Run a single configuration:

```bash
./serial/matmul_serial 1024 3                 # N=1024, 3 timed reps
./openmp/matmul_openmp 1024 8 3               # N, threads, reps
mpirun -np 8 ./mpi/matmul_mpi 1024 3          # processes via mpirun
./cuda/matmul_cuda 1024 16 3 tiled           # N, block, reps, naive|tiled
```

Reproduce the full study (sweeps parallelism 1..40 and N in {256,512,1024,2048},
writes `results/data/results.csv`) and plot:

```bash
bash scripts/run_all.sh
python3 scripts/plot_results.py
```

Each program prints CSV rows:
`model,N,parallelism,rep,compute_s,transfer_s,gflops,max_error`.

## Methodology

- Timing: `omp_get_wtime()` for CPU implementations, `cudaEvent` for CUDA, with
  host-device transfer measured separately. One untimed warmup precedes 3 timed
  repetitions per configuration; the mean is reported.
- Correctness: each parallel output is checked element-wise against an
  in-process single-threaded reference.

## Environment

- Intel Xeon Gold 5215 (20 cores / 40 threads), 251 GB RAM
- 2x NVIDIA A30 (Ampere, compute capability 8.0, 24 GB)
- GCC 8.5.0, OpenMPI 4.1.4, CUDA 13.2

Developed as the final project for a graduate-level parallel computing course.
