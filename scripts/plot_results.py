#!/usr/bin/env python3
"""
plot_results.py
Generate the four project figures from results/data/results.csv.

  Figure 1  Speedup vs parallelism at N=1024 (OpenMP, MPI) + ideal-linear bound
  Figure 2  Runtime vs matrix size at parallelism=8 (all models, log-log)
  Figure 3  Cross-model best runtime at N=1024 (CUDA bars split compute+transfer)
  Figure 4  Parallel efficiency vs parallelism at N=1024 (OpenMP, MPI)

Reps are averaged per (model, N, parallelism). The script is defensive: if the
rows a figure needs are missing it skips that figure and reports it, so it can
run against a partial sweep.

Usage: python3 scripts/plot_results.py
"""
import os
import sys
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV = os.path.join(ROOT, "results", "data", "results.csv")
FIGDIR = os.path.join(ROOT, "figures")
os.makedirs(FIGDIR, exist_ok=True)

if not os.path.exists(CSV):
    sys.exit("missing %s - run scripts/run_all.sh first" % CSV)

df = pd.read_csv(CSV)
# Average the timed reps for each distinct configuration.
agg = (df.groupby(["model", "N", "parallelism"], as_index=False)
         .agg(compute_s=("compute_s", "mean"),
              transfer_s=("transfer_s", "mean")))

# Standard academic spellings for legends and labels.
LABELS = {
    "serial": "Serial",
    "openmp": "OpenMP",
    "mpi": "MPI",
    "cuda_naive": "CUDA (naive)",
    "cuda_tiled": "CUDA (tiled)",
}


def serial_time(N):
    row = agg[(agg.model == "serial") & (agg.N == N) & (agg.parallelism == 1)]
    return float(row.compute_s.iloc[0]) if len(row) else None


def model_at_N(model, N):
    """Return (parallelism, compute_s) sorted by parallelism for a model at N."""
    sub = agg[(agg.model == model) & (agg.N == N)].sort_values("parallelism")
    return sub.parallelism.to_numpy(), sub.compute_s.to_numpy()


made = []

# ---------------------------------------------------------------- Figure 1
# Strong-scaling speedup at N=1024, with the ideal linear bound as reference.
ts = serial_time(1024)
if ts is not None:
    plt.figure(figsize=(7.5, 5.5))
    plotted = False
    # CPU strong-scaling curves: speedup vs thread / process count.
    for model, marker in [("openmp", "o"), ("mpi", "s")]:
        p, t = model_at_N(model, 1024)
        if len(p):
            plt.plot(p, ts / t, marker=marker, label=LABELS[model])
            plotted = True
    # CUDA uses a different parallelism axis (block dim, swept 8/16/32), so it
    # is drawn as standalone markers, not a scaling curve. Kernel-only time,
    # matching Figure 2. A log y-axis is needed because CUDA speedup (~10^3) and
    # the CPU speedups (~10^1) differ by two orders of magnitude.
    for model, marker in [("cuda_naive", "^"), ("cuda_tiled", "D")]:
        p, t = model_at_N(model, 1024)
        if len(p):
            plt.plot(p, ts / t, marker=marker, linestyle="none", markersize=9,
                     label=LABELS[model] + ", kernel")
            plotted = True
    if plotted:
        plt.plot([1, 40], [1, 40], "k--", label="Ideal linear (S = p)")
        plt.yscale("log")
        plt.xlabel("Parallelism  (CPU: threads / processes;  CUDA: block dim)")
        plt.ylabel("Speedup  S = T_serial / T_parallel   (log scale)")
        plt.title("Figure 1: Strong-scaling speedup, N = 1024")
        plt.legend()
        plt.grid(True, which="both", alpha=0.3)
        out = os.path.join(FIGDIR, "fig1_speedup.png")
        plt.savefig(out, dpi=150, bbox_inches="tight")
        made.append(out)
    plt.close()

# ---------------------------------------------------------------- Figure 2
# Runtime vs matrix size at parallelism=8, log-log to show O(N^3) growth.
plt.figure(figsize=(7, 5))
series = [
    ("serial", 1, "Serial"),
    ("openmp", 8, "OpenMP (8 threads)"),
    ("mpi", 8, "MPI (8 processes)"),
    ("cuda_naive", 16, "CUDA (naive, kernel)"),
    ("cuda_tiled", 16, "CUDA (tiled, kernel)"),
]
plotted = False
for model, par, label in series:
    sub = agg[(agg.model == model) & (agg.parallelism == par)].sort_values("N")
    if len(sub):
        plt.plot(sub.N, sub.compute_s, marker="o", label=label)
        plotted = True
if plotted:
    plt.xscale("log", base=2)
    plt.yscale("log")
    plt.xlabel("Matrix size  N")
    plt.ylabel("Compute time (s)")
    plt.title("Figure 2: Runtime vs matrix size, parallelism = 8")
    plt.legend()
    plt.grid(True, which="both", alpha=0.3)
    out = os.path.join(FIGDIR, "fig2_runtime_vs_size.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    made.append(out)
plt.close()

# ---------------------------------------------------------------- Figure 3
# Cross-model best runtime at N=1024. CUDA bars are split into kernel compute
# and host<->device transfer so the PCIe cost is visible.
def best(model, N):
    sub = agg[(agg.model == model) & (agg.N == N)]
    if not len(sub):
        return None
    row = sub.loc[sub.compute_s.idxmin()]
    return float(row.compute_s), float(row.transfer_s), int(row.parallelism)

labels, compute, transfer = [], [], []
for model, name in [("serial", "Serial"), ("openmp", "OpenMP\n(best)"),
                    ("mpi", "MPI\n(best)"), ("cuda_naive", "CUDA\n(naive)"),
                    ("cuda_tiled", "CUDA\n(tiled)")]:
    b = best(model, 1024)
    if b is not None:
        labels.append(name)
        compute.append(b[0])
        transfer.append(b[1])
if labels:
    x = np.arange(len(labels))
    w = 0.38
    # Log y-axis so all magnitudes (serial ~10^0 s down to CUDA ~10^-3 s) are
    # visible. Bars are grouped, not stacked: stacking is invalid on a log axis
    # (heights do not add linearly and log(0) is undefined). CPU models have no
    # transfer, so their transfer entry is NaN and simply draws no bar.
    tvals = [t if t > 0 else np.nan for t in transfer]
    allpos = compute + [t for t in transfer if t > 0]
    plt.figure(figsize=(8, 5))
    plt.bar(x - w / 2, compute, w, label="Compute (kernel)")
    plt.bar(x + w / 2, tvals, w, label="Host-device transfer")
    plt.yscale("log")
    plt.ylim(min(allpos) / 3.0, max(allpos) * 3.0)
    plt.xticks(x, labels)
    plt.ylabel("Time (s)   (log scale)")
    plt.title("Figure 3: Best per-model runtime at N = 1024")
    plt.legend()
    plt.grid(True, axis="y", which="both", alpha=0.3)
    for i, c in enumerate(compute):
        plt.text(x[i] - w / 2, c, "%.3g" % c, ha="center", va="bottom", fontsize=7)
    for i, t in enumerate(transfer):
        if t > 0:
            plt.text(x[i] + w / 2, t, "%.3g" % t, ha="center", va="bottom", fontsize=7)
    out = os.path.join(FIGDIR, "fig3_cross_model.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    made.append(out)
plt.close()

# ---------------------------------------------------------------- Figure 4
# Parallel efficiency E = S / p at N=1024.
if ts is not None:
    plt.figure(figsize=(7, 5))
    plotted = False
    ymax = 1.0
    for model, marker in [("openmp", "o"), ("mpi", "s")]:
        p, t = model_at_N(model, 1024)
        if len(p):
            eff = (ts / t) / p
            plt.plot(p, eff, marker=marker, label=LABELS[model])
            ymax = max(ymax, float(eff.max()))
            plotted = True
    if plotted:
        plt.axhline(1.0, color="k", linestyle="--", label="Ideal (E = 1)")
        plt.xlabel("Parallelism (threads / processes)")
        plt.ylabel("Parallel efficiency  E = S / p")
        plt.title("Figure 4: Parallel efficiency, N = 1024")
        # Auto-fit the top so super-linear (E>1) points are not clipped.
        plt.ylim(0, ymax * 1.08)
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.figtext(0.5, -0.03,
                    "CUDA is omitted: efficiency E = S/p (speedup per processor) "
                    "is a CPU / MPI metric and is undefined for the GPU. "
                    "CUDA appears in Figures 1-3.",
                    ha="center", fontsize=8)
        out = os.path.join(FIGDIR, "fig4_efficiency.png")
        plt.savefig(out, dpi=150, bbox_inches="tight")
        made.append(out)
    plt.close()

if made:
    print("wrote:")
    for m in made:
        print("  " + m)
else:
    print("no figures written - is results.csv populated?")
