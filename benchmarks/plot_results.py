#!/usr/bin/env python3
import csv
import os
import matplotlib.pyplot as plt
import numpy as np

CSV_PATH = "benchmarks/raw_timings.csv"
OUT_DIR = "benchmarks/plots"
os.makedirs(OUT_DIR, exist_ok=True)

rows = []
with open(CSV_PATH, newline="") as f:
    reader = csv.DictReader(f)
    for r in reader:
        r["L"] = int(r["L"])
        r["threads"] = int(r["threads"])
        for col in ["beta_s", "attraction_s", "centers_s", "bh_repulsion_s", "assemble_s", "total_s", "Z_rel_err", "Frep_rel_err"]:
            r[col] = float(r[col])
        rows.append(r)

graphs = list(dict.fromkeys(r["graph"] for r in rows))
max_t = max(r["threads"] for r in rows)

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 9,
})

impl_labels = [
    ("seq", 1, "Sequential"),
    ("pthreads", max_t, f"Pthreads (T={max_t})"),
    ("omp", max_t, f"OpenMP (T={max_t})"),
    ("cilk", max_t, f"OpenCilk (W={max_t})"),
]
colors = ["#4c566a", "#5e81ac", "#a3be8c", "#d08770"]

x = np.arange(len(graphs))
width = 0.19

fig, ax = plt.subplots(figsize=(7.5, 4.0))
for idx, (impl, t, label) in enumerate(impl_labels):
    vals = []
    for g in graphs:
        match = [r["total_s"] for r in rows if r["graph"] == g and r["impl"] == impl and r["threads"] == t]
        vals.append(match[0] if match else 0.0)
    bars = ax.bar(x + (idx - 1.5) * width, vals, width, label=label, color=colors[idx])
    for b in bars:
        h = b.get_height()
        ax.annotate(f"{h:.2f}",
                    xy=(b.get_x() + b.get_width() / 2, h),
                    xytext=(0, 2), textcoords="offset points",
                    ha="center", va="bottom", fontsize=7.5)

ax.set_ylabel("Total Time (seconds)")
ax.set_title("Graph t-SNE Total Execution Time Across Datasets")
ax.set_xticks(x)
ax.set_xticklabels(graphs)
ax.grid(axis="y", linestyle="--", alpha=0.4)
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "total_time_comparison.png"), dpi=300)
plt.close(fig)

target_graph = "coPapersDBLP" if "coPapersDBLP" in graphs else graphs[-1]
phases = [
    ("beta_s", "Beta (Binary Search)", "#5e81ac"),
    ("attraction_s", "Attraction", "#88c0d0"),
    ("centers_s", "Centers of Mass", "#ebcb8b"),
    ("bh_repulsion_s", "BH Repulsion", "#bf616a"),
    ("assemble_s", "Assemble", "#b48ead"),
]

fig, ax = plt.subplots(figsize=(7.2, 4.0))
x_impl = np.arange(len(impl_labels))
bottom = np.zeros(len(impl_labels))

for col, pname, pcolor in phases:
    vals = []
    for impl, t, _ in impl_labels:
        match = [r[col] for r in rows if r["graph"] == target_graph and r["impl"] == impl and r["threads"] == t]
        vals.append(match[0] if match else 0.0)
    vals = np.array(vals)
    ax.bar(x_impl, vals, width=0.48, bottom=bottom, label=pname, color=pcolor)
    bottom += vals

ax.set_ylabel("Execution Time (seconds)")
ax.set_title(f"Phase Breakdown on {target_graph}")
ax.set_xticks(x_impl)
ax.set_xticklabels([lbl for _, _, lbl in impl_labels])
ax.grid(axis="y", linestyle="--", alpha=0.4)
ax.legend(loc="upper right")
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "phase_breakdown.png"), dpi=300)
plt.close(fig)

fig, ax = plt.subplots(figsize=(7.2, 3.8))
par_impls = [("pthreads", "Pthreads", "#5e81ac"), ("omp", "OpenMP", "#a3be8c"), ("cilk", "OpenCilk", "#d08770")]

for idx, (impl, label, color) in enumerate(par_impls):
    speedups = []
    for g in graphs:
        seq_t = [r["total_s"] for r in rows if r["graph"] == g and r["impl"] == "seq"][0]
        par_t = [r["total_s"] for r in rows if r["graph"] == g and r["impl"] == impl and r["threads"] == max_t][0]
        speedups.append(seq_t / par_t if par_t > 0 else 0.0)
    bars = ax.bar(x + (idx - 1) * 0.24, speedups, 0.24, label=f"{label} (T={max_t})", color=color)
    for b in bars:
        h = b.get_height()
        ax.annotate(f"{h:.2f}x",
                    xy=(b.get_x() + b.get_width() / 2, h),
                    xytext=(0, 2), textcoords="offset points",
                    ha="center", va="bottom", fontsize=8)

ax.axhline(1.0, color="#4c566a", linestyle=":", linewidth=1.2, label="Sequential Baseline (1.0x)")
ax.set_ylabel("Speedup (T_seq / T_parallel)")
ax.set_title(f"Parallel Speedup Over Sequential (T = {max_t})")
ax.set_xticks(x)
ax.set_xticklabels(graphs)
ax.grid(axis="y", linestyle="--", alpha=0.4)
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "speedup_comparison.png"), dpi=300)
plt.close(fig)

print(f"Generated plots in {OUT_DIR}/")
