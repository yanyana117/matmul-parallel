#!/usr/bin/env bash
#
# run_all.sh
# Build all four implementations and run the three experiments from the
# proposal, collecting every timing into one CSV. Designed to be launched
# inside tmux so it survives a dropped SSH connection.
#
#   Experiment 1 (strong scaling): N=1024, sweep parallelism 1..40 for OpenMP
#                                  and MPI; sweep CUDA naive block size {8,16,32}
#                                  plus the tiled kernel.
#   Experiment 2 (runtime vs size): parallelism fixed at 8, N in {256,512,1024,2048}.
#   Experiment 3 (cross-model):     reuses the N=1024 rows from Experiment 1;
#                                   plot_results.py picks the best config per model.
#
# Output (the data that matters - everything else is regenerated from it):
#   results/data/results.csv   raw per-rep timings + max_error for every run
#   results/data/run_all.log   full build + run log, with timestamps
#   results/data/ALL_DONE.flag written only after the whole sweep finishes
#
# Usage: bash scripts/run_all.sh
set -u

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA="$ROOT/results/data"
LOG="$DATA/run_all.log"
CSV="$DATA/results.csv"
mkdir -p "$DATA"

REPS=3
SIZES="256 512 1024 2048"
CUDA_BLOCKS="8 16 32"
# Resolve mpirun by absolute path so the script does not depend on the launching
# shell's PATH (a tmux server started before the OpenMPI path was on PATH will
# otherwise fail with "mpirun: command not found").
# MPI needs --use-hwthread-cpus because this node reports 20 physical cores as
# slots; the flag maps ranks onto all 40 hardware threads so np can reach 40.
MPIRUN_BIN="$(command -v mpirun || echo /usr/local/cadence/EMX20241/openmpi/bin/mpirun)"
MPIRUN="$MPIRUN_BIN --mca mca_base_component_show_load_errors 0 --use-hwthread-cpus"

log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

# Preserve any previous run before overwriting.
[ -f "$CSV" ] && cp "$CSV" "$CSV.bak"
rm -f "$DATA/ALL_DONE.flag"
echo "model,N,parallelism,rep,compute_s,transfer_s,gflops,max_error" > "$CSV"
: > "$LOG"

log "host=$(hostname) cores=$(nproc) reps=$REPS"
log "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"

log "=== build ==="
make -C "$ROOT/serial" >> "$LOG" 2>&1
make -C "$ROOT/openmp" >> "$LOG" 2>&1
make -C "$ROOT/mpi"    >> "$LOG" 2>&1
make -C "$ROOT/cuda"   >> "$LOG" 2>&1

# ----------------------------------------------------------------------------
# Experiment 1: strong scaling at N=1024
# ----------------------------------------------------------------------------
log "=== Experiment 1: strong scaling, N=1024, parallelism 1..40 ==="
N=1024

log "exp1 serial N=$N"
"$ROOT/serial/matmul_serial" $N $REPS >> "$CSV" 2>> "$LOG"

for p in $(seq 1 40); do
    log "exp1 openmp N=$N threads=$p"
    "$ROOT/openmp/matmul_openmp" $N $p $REPS >> "$CSV" 2>> "$LOG"
done

for p in $(seq 1 40); do
    log "exp1 mpi N=$N np=$p"
    $MPIRUN -np $p "$ROOT/mpi/matmul_mpi" $N $REPS >> "$CSV" 2>> "$LOG"
done

for b in $CUDA_BLOCKS; do
    log "exp1 cuda naive N=$N block=$b"
    "$ROOT/cuda/matmul_cuda" $N $b $REPS naive >> "$CSV" 2>> "$LOG"
done
log "exp1 cuda tiled N=$N"
"$ROOT/cuda/matmul_cuda" $N 16 $REPS tiled >> "$CSV" 2>> "$LOG"

# ----------------------------------------------------------------------------
# Experiment 2: runtime vs matrix size, parallelism fixed at 8
# ----------------------------------------------------------------------------
log "=== Experiment 2: runtime vs size, parallelism=8 ==="
P=8
for N in $SIZES; do
    log "exp2 serial N=$N"
    "$ROOT/serial/matmul_serial" $N $REPS >> "$CSV" 2>> "$LOG"
    log "exp2 openmp N=$N threads=$P"
    "$ROOT/openmp/matmul_openmp" $N $P $REPS >> "$CSV" 2>> "$LOG"
    log "exp2 mpi N=$N np=$P"
    $MPIRUN -np $P "$ROOT/mpi/matmul_mpi" $N $REPS >> "$CSV" 2>> "$LOG"
    log "exp2 cuda naive N=$N block=16"
    "$ROOT/cuda/matmul_cuda" $N 16 $REPS naive >> "$CSV" 2>> "$LOG"
    log "exp2 cuda tiled N=$N"
    "$ROOT/cuda/matmul_cuda" $N 16 $REPS tiled >> "$CSV" 2>> "$LOG"
done

# Experiment 3 needs no extra runs: the N=1024 rows from Experiment 1 already
# contain serial, every OpenMP/MPI config (so the best is present), and both
# CUDA kernels. plot_results.py selects the best config per model.

touch "$DATA/ALL_DONE.flag"
log "=== ALL DONE ==="
log "raw data: $CSV"
log "rows: $(($(wc -l < "$CSV") - 1))"
