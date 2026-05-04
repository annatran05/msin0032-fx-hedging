"""
run_figures_dprime.py
======================
Generates Policy D' supplementary figures for the dissertation.

Produces:
  fig5b_dprime_c_grid.png  - Policy D' c-grid Expected Shortfall sweep,
                              alongside Policy A and B reference lines and
                              the Policy D best k-grid result for context
  fig4b_dprime_pnl.png     - Window-level PnL distribution comparison adding
                              Policy D' (best c=0.6) to A, B, D

Depends on:
  results/window_pnl.csv                  (from run_egarch.py)
  results/window_pnl_with_dprime.csv      (from run_policy_d_prime.py)
  results/results_policy_d_prime.json     (from run_policy_d_prime.py)
  results/results_inference.json          (from run_inference.py)

Usage:
  python run_figures_dprime.py

Random seed: 42.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RESULTS_DIR = Path("results")
FIGURES_DIR = Path("figures")
FIGURES_DIR.mkdir(exist_ok=True)

# Consistent colour palette with the existing figures
COLOR_A     = "#1f77b4"   # blue   = static 50%
COLOR_B     = "#2ca02c"   # green  = naive 100%
COLOR_D     = "#d62728"   # red    = Policy D
COLOR_DP    = "#9467bd"   # purple = Policy D'
COLOR_GRID  = "#7f7f7f"   # grey   = grid points / reference

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def figure5b_dprime_c_grid():
    """Policy D' c-grid sweep showing ES across {0.6, 0.8, 1.0, 1.2, 1.5}.
    
    Plotted alongside Policy A, B reference lines so the reader can see how
    the continuous specification's ES sits relative to the static benchmarks.
    """
    print("Building fig5b_dprime_c_grid.png ...")
    
    json_path = RESULTS_DIR / "results_policy_d_prime.json"
    if not json_path.exists():
        print(f"  ERROR: {json_path} not found. Run run_policy_d_prime.py first.")
        return
    
    with open(json_path) as f:
        dp = json.load(f)
    
    grid = dp["policy_dprime_grid"]
    c_vals = [row["c"] for row in grid]
    es_vals = [row["es_bps"] for row in grid]
    hr_vals = [row["mean_hr"] for row in grid]
    es_A = dp["reference_policies"]["A"]["es_bps"]
    es_B = dp["reference_policies"]["B"]["es_bps"]
    es_D = dp["reference_policies"]["D_best"]["es_bps"]
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2),
                                     gridspec_kw={"width_ratios": [1.4, 1]})
    
    # Left: ES sweep
    ax1.plot(c_vals, es_vals, "o-", color=COLOR_DP, linewidth=2,
              markersize=8, label="Policy D' grid", zorder=3)
    ax1.axhline(es_A, color=COLOR_A, linestyle="--", linewidth=1.5,
                 label=f"Policy A (static 50%): {es_A:.1f} bps", zorder=2)
    ax1.axhline(es_B, color=COLOR_B, linestyle="--", linewidth=1.5,
                 label=f"Policy B (naive 100%): {es_B:.1f} bps", zorder=2)
    ax1.axhline(es_D, color=COLOR_D, linestyle=":", linewidth=1.5, alpha=0.8,
                 label=f"Policy D best (k=0.10): {es_D:.1f} bps", zorder=2)
    
    # Annotate the best-c point
    best_idx = int(np.argmin(es_vals))
    ax1.annotate(
        f"  best c = {c_vals[best_idx]}\n  ES = {es_vals[best_idx]:.2f} bps\n  mean h = {hr_vals[best_idx]:.3f}",
        xy=(c_vals[best_idx], es_vals[best_idx]),
        xytext=(c_vals[best_idx] + 0.05, es_vals[best_idx] + 35),
        fontsize=9, color=COLOR_DP,
        arrowprops=dict(arrowstyle="->", color=COLOR_DP, lw=1, alpha=0.6))
    
    ax1.set_xlabel("Calibration constant c (Policy D' grid)")
    ax1.set_ylabel("Expected Shortfall (basis points)")
    ax1.set_title("Policy D' Expected Shortfall across the c-grid")
    ax1.set_xticks(c_vals)
    ax1.set_xticklabels([f"{c:.1f}" for c in c_vals])
    ax1.legend(loc="upper left", framealpha=0.9)
    ax1.grid(True, alpha=0.25, linestyle=":")
    ax1.set_ylim(bottom=0)
    
    # Right: mean hedge ratio across c
    ax2.plot(c_vals, hr_vals, "s-", color=COLOR_DP, linewidth=2,
              markersize=7, zorder=3)
    ax2.axhline(1.0, color=COLOR_B, linestyle="--", linewidth=1.5,
                 alpha=0.7, label="Policy B (h=1.00)", zorder=2)
    ax2.axhline(0.5, color=COLOR_A, linestyle="--", linewidth=1.5,
                 alpha=0.7, label="Policy A (h=0.50)", zorder=2)
    ax2.set_xlabel("Calibration constant c")
    ax2.set_ylabel("Mean hedge ratio across windows")
    ax2.set_title("Policy D' mean hedge ratio")
    ax2.set_xticks(c_vals)
    ax2.set_xticklabels([f"{c:.1f}" for c in c_vals])
    ax2.set_ylim(0.4, 1.05)
    ax2.legend(loc="lower left", framealpha=0.9)
    ax2.grid(True, alpha=0.25, linestyle=":")
    
    fig.suptitle("Policy D' c-grid sweep: Expected Shortfall and mean hedge ratio",
                  fontsize=12, y=1.00)
    plt.tight_layout()
    
    out_path = FIGURES_DIR / "fig5b_dprime_c_grid.png"
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  Saved {out_path}")


def figure4b_dprime_pnl():
    """Per-window PnL distribution comparison adding Policy D' to A, B, D."""
    print("Building fig4b_dprime_pnl.png ...")
    
    csv_path = RESULTS_DIR / "window_pnl_with_dprime.csv"
    if not csv_path.exists():
        print(f"  ERROR: {csv_path} not found. Run run_policy_d_prime.py first.")
        return
    
    df = pd.read_csv(csv_path)
    
    # Convert to bps
    pA  = df["pnl_A"].values * 10000
    pB  = df["pnl_B"].values * 10000
    pD  = df["pnl_D_best"].values * 10000
    pDp = df["pnl_Dprime_best"].values * 10000  # Policy D' at best c=0.6
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5),
                                     gridspec_kw={"width_ratios": [1.4, 1]})
    
    # Left: kernel-density-like overlapping histograms
    bins = np.linspace(min(pA.min(), pB.min(), pD.min(), pDp.min()) - 5,
                        max(pA.max(), pB.max(), pD.max(), pDp.max()) + 5, 60)
    ax1.hist(pA,  bins=bins, alpha=0.45, color=COLOR_A,  label="Policy A (static 50%)",  density=True)
    ax1.hist(pB,  bins=bins, alpha=0.45, color=COLOR_B,  label="Policy B (naive 100%)",  density=True)
    ax1.hist(pD,  bins=bins, alpha=0.45, color=COLOR_D,  label="Policy D (k=0.10)",       density=True)
    ax1.hist(pDp, bins=bins, alpha=0.45, color=COLOR_DP, label="Policy D' (c=0.6)",       density=True)
    ax1.set_xlabel("Per-window PnL (basis points)")
    ax1.set_ylabel("Density")
    ax1.set_title("Per-window PnL distribution: four policies")
    ax1.legend(loc="upper left", framealpha=0.9)
    ax1.grid(True, alpha=0.25, linestyle=":")
    
    # Right: box plot showing 5%-tail clearly
    box_data = [pA, pB, pD, pDp]
    box_labels = ["A", "B", "D", "D'"]
    box_colors = [COLOR_A, COLOR_B, COLOR_D, COLOR_DP]
    bp = ax2.boxplot(box_data, labels=box_labels, patch_artist=True, widths=0.55,
                       showfliers=True, flierprops={"marker": ".", "markersize": 3,
                                                       "markerfacecolor": "grey",
                                                       "markeredgecolor": "grey", "alpha": 0.5})
    for patch, color in zip(bp["boxes"], box_colors):
        patch.set_facecolor(color); patch.set_alpha(0.55)
    for median in bp["medians"]:
        median.set_color("black"); median.set_linewidth(1.3)
    ax2.set_ylabel("Per-window PnL (basis points)")
    ax2.set_title("PnL distribution by policy")
    ax2.axhline(0, color="black", linewidth=0.6, alpha=0.5)
    ax2.grid(True, alpha=0.25, linestyle=":", axis="y")
    
    fig.suptitle("Per-window PnL distribution: Policy D' added", fontsize=12, y=1.00)
    plt.tight_layout()
    
    out_path = FIGURES_DIR / "fig4b_dprime_pnl.png"
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  Saved {out_path}")


def main():
    print("=" * 72)
    print("run_figures_dprime.py — Policy D' supplementary figures")
    print("=" * 72)
    figure5b_dprime_c_grid()
    figure4b_dprime_pnl()
    print()
    print("Done. Two new figures saved in figures/:")
    print("  fig5b_dprime_c_grid.png")
    print("  fig4b_dprime_pnl.png")
    print()
    print("These can be referenced from the dissertation in §5.2 (descriptive")
    print("Policy D' results) using \\includegraphics{fig5b_dprime_c_grid.png}")
    print("and in §5.3 alongside the existing PnL distribution figure.")


if __name__ == "__main__":
    main()
