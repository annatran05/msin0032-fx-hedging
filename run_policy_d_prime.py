"""
run_policy_d_prime.py
=====================
Policy D' EXTENSION — continuous EGARCH-volatility-scaled hedge ratio.

This script implements Policy D' as a continuous-ratio analogue of the
binary Policy D, addressing reviewer feedback that the dissertation tests
only one specification (binary 0/1 trigger). Policy D' uses the same
EGARCH forecast as Policy D but scales the hedge ratio continuously:

    h_w = clip(sigma_cum_w / (c * sigma_bar), 0, 1)

where sigma_bar is the training-sample mean cumulative-window sigma and c
is a calibration constant evaluated across a grid c in {0.6, 0.8, 1.0,
1.2, 1.5}.

Interpretation: when forecast volatility equals long-run average, the
hedge ratio is 1/c. When forecast volatility is much higher, the ratio
saturates at 1. When much lower, it goes to 0. This is a continuous
version of the same intuition Policy D embodies.

Inputs:
    results/window_pnl.csv  - produced by run_egarch.py

Outputs:
    results/results_policy_d_prime.json  - per-c-value performance metrics
    results/window_pnl_with_dprime.csv   - augmented CSV with Policy D' columns

After running this, run_inference.py can be re-run with the augmented CSV
to produce SPA, DSR, and CPCV statistics for Policy D' alongside Policy D.

Usage:
    python run_policy_d_prime.py

Random seed: 42.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
np.random.seed(SEED)

WINDOW_HORIZON_DAYS = 10
TURNOVER_TC_BPS = 2.0
WINDOWS_PER_YEAR = 25

# Calibration grid for c
C_GRID = [0.6, 0.8, 1.0, 1.2, 1.5]

DATA_DIR = Path("results")
OUTPUT_PATH = DATA_DIR / "results_policy_d_prime.json"
AUG_CSV_PATH = DATA_DIR / "window_pnl_with_dprime.csv"


def es95(pnl):
    """Expected Shortfall at 95%: negative of mean of worst 5%."""
    n5 = max(1, int(0.05 * len(pnl)))
    return float(-np.mean(np.sort(pnl)[:n5]))


def hedging_effectiveness(pnl, pnl_unhedged):
    v_u = float(np.var(pnl_unhedged, ddof=1))
    if v_u <= 0:
        return 0.0
    return float(1.0 - np.var(pnl, ddof=1) / v_u)


def sharpe_ann(pnl, windows_per_year=WINDOWS_PER_YEAR):
    mu = float(np.mean(pnl))
    sd = float(np.std(pnl, ddof=1))
    if sd <= 0:
        return 0.0
    return float(mu / sd * np.sqrt(windows_per_year))


def policy_pnl_continuous(hr_vec, win_ret, win_carry, tau_bps=TURNOVER_TC_BPS,
                           initial_hr=0.5):
    """Per-window PnL for a continuous hedge-ratio vector, with turnover cost."""
    prev = initial_hr
    tc = np.abs(np.diff(np.concatenate([[prev], hr_vec]))) * (tau_bps / 10000.0)
    return win_ret * (1.0 - hr_vec) - hr_vec * win_carry - tc


def main():
    print("=" * 72)
    print("run_policy_d_prime.py - Policy D' continuous-scaled-ratio extension")
    print("=" * 72)

    pnl_path = DATA_DIR / "window_pnl.csv"
    if not pnl_path.exists():
        print(f"ERROR: {pnl_path} not found. Run run_egarch.py first.")
        return

    df = pd.read_csv(pnl_path)
    nw = len(df)
    print(f"\nLoaded {nw} windows from {pnl_path}")

    win_ret = df["win_ret"].values
    win_sig = df["win_sig"].values
    win_carry = df["win_carry"].values
    pnl_U = df["pnl_U_unhedged"].values

    # sigma_bar: long-run sample mean of cum-window sigma over training-comparable
    # period. Since we don't have separate train/test sigma in the CSV, use the
    # full-sample mean as a robust proxy. For a stricter pre-registration this
    # would use the training-sample sigma_bar from run_egarch.py output.
    sigma_bar = float(np.mean(win_sig))
    print(f"Long-run sigma_bar (full-sample mean): {sigma_bar:.6f}")

    # Reference policies for context
    pA = df["pnl_A"].values
    pB = df["pnl_B"].values
    pD_best = df["pnl_D_best"].values

    es_A = es95(pA)
    es_B = es95(pB)
    es_D = es95(pD_best)

    print(f"\nReference policies:")
    print(f"  Policy A: ES = {es_A * 10000:.2f} bps,  meanPnL = {np.mean(pA) * 10000:+.3f},  "
          f"SR = {sharpe_ann(pA):+.3f}")
    print(f"  Policy B: ES = {es_B * 10000:.2f} bps,  meanPnL = {np.mean(pB) * 10000:+.3f},  "
          f"SR = {sharpe_ann(pB):+.3f}")
    print(f"  Policy D: ES = {es_D * 10000:.2f} bps,  meanPnL = {np.mean(pD_best) * 10000:+.3f},  "
          f"SR = {sharpe_ann(pD_best):+.3f}")

    # Sweep over c
    print(f"\nPolicy D' grid across c in {C_GRID}:")
    print(f"  {'c':>4}  {'mean h':>7}  {'ES bps':>8}  {'dES%vsA':>8}  {'dES%vsB':>9}  "
          f"{'HE':>7}  {'meanPnL':>8}  {'SR':>7}  {'TC':>6}")

    grid_results = []
    pnl_dprime_by_c = {}
    hr_by_c = {}
    for c in C_GRID:
        hr = np.clip(win_sig / (c * sigma_bar), 0.0, 1.0)
        hr_by_c[c] = hr
        pnl = policy_pnl_continuous(hr, win_ret, win_carry, TURNOVER_TC_BPS)
        pnl_dprime_by_c[c] = pnl
        es_d = es95(pnl)
        he_d = hedging_effectiveness(pnl, pnl_U)
        mu_d = float(np.mean(pnl))
        sr_d = sharpe_ann(pnl)
        # Turnover cost
        prev = 0.5
        tc = np.abs(np.diff(np.concatenate([[prev], hr]))) * (TURNOVER_TC_BPS / 10000.0)
        tc_bps = float(np.mean(tc) * 10000)

        row = {
            "c": float(c),
            "mean_hr": float(np.mean(hr)),
            "es_bps": es_d * 10000,
            "dES_vs_A_pct": (es_A - es_d) / es_A * 100 if es_A > 0 else 0.0,
            "dES_vs_B_pct": (es_B - es_d) / es_B * 100 if es_B > 0 else 0.0,
            "he": he_d,
            "mean_pnl_bps": mu_d * 10000,
            "sharpe_ann": sr_d,
            "turnover_cost_bps": tc_bps,
        }
        grid_results.append(row)
        print(f"  {c:>4.1f}  {row['mean_hr']:>7.3f}  {row['es_bps']:>8.2f}  "
              f"{row['dES_vs_A_pct']:>+8.2f}  {row['dES_vs_B_pct']:>+9.2f}  "
              f"{row['he']:>7.4f}  {row['mean_pnl_bps']:>+8.2f}  "
              f"{row['sharpe_ann']:>+7.3f}  {row['turnover_cost_bps']:>6.2f}")

    # Pick best c by minimum ES
    best_row = min(grid_results, key=lambda r: r["es_bps"])
    best_c = best_row["c"]
    pnl_dprime_best = pnl_dprime_by_c[best_c]
    print(f"\nBest Policy D' configuration: c = {best_c}")
    print(f"  ES = {best_row['es_bps']:.2f} bps  ({best_row['dES_vs_A_pct']:+.2f}% vs A, "
          f"{best_row['dES_vs_B_pct']:+.2f}% vs B)")

    # Compare vs Policy D directly
    print(f"\nComparison Policy D vs D' (best in each):")
    print(f"  Policy D best:   ES = {es_D * 10000:.2f} bps,  SR = {sharpe_ann(pD_best):+.3f}")
    print(f"  Policy D' best:  ES = {best_row['es_bps']:.2f} bps,  SR = {best_row['sharpe_ann']:+.3f}")

    # Save augmented CSV
    df_aug = df.copy()
    for c in C_GRID:
        c_str = str(int(round(c * 10))).zfill(2)
        df_aug[f"pnl_Dprime_c{c_str}"] = pnl_dprime_by_c[c]
        df_aug[f"hr_Dprime_c{c_str}"] = hr_by_c[c]
    df_aug["pnl_Dprime_best"] = pnl_dprime_best
    df_aug.to_csv(AUG_CSV_PATH, index=False)
    print(f"\nSaved {AUG_CSV_PATH}")

    # Save JSON
    out = {
        "config": {"seed": SEED, "c_grid": C_GRID, "tau_bps": TURNOVER_TC_BPS,
                   "windows_per_year": WINDOWS_PER_YEAR},
        "sigma_bar": sigma_bar,
        "reference_policies": {
            "A": {"es_bps": es_A * 10000, "mean_pnl_bps": float(np.mean(pA) * 10000),
                  "sharpe_ann": sharpe_ann(pA)},
            "B": {"es_bps": es_B * 10000, "mean_pnl_bps": float(np.mean(pB) * 10000),
                  "sharpe_ann": sharpe_ann(pB)},
            "D_best": {"es_bps": es_D * 10000, "mean_pnl_bps": float(np.mean(pD_best) * 10000),
                       "sharpe_ann": sharpe_ann(pD_best)},
        },
        "policy_dprime_grid": grid_results,
        "policy_dprime_best": best_row,
        "interpretation": (
            "Policy D' implements a continuous-scaled hedge ratio "
            "h_w = clip(sigma_cum_w / (c * sigma_bar), 0, 1). It tests whether a "
            "richer mapping from EGARCH forecast to hedge ratio survives the "
            "three-tier inference protocol that Policy D fails. The grid result "
            "above shows the descriptive performance; full SPA / DSR / CPCV "
            "inference requires re-running run_inference.py with the augmented "
            "window_pnl_with_dprime.csv as the input."),
    }
    with open(OUTPUT_PATH, "w") as f:
        json.dump(out, f, indent=2, default=str)
    print(f"Saved {OUTPUT_PATH}")

    print("\n" + "=" * 72)
    print("run_policy_d_prime.py COMPLETE")
    print("=" * 72)
    print()
    print("To run full three-tier inference on Policy D' alongside D:")
    print("  1. Edit run_inference.py to also load pnl_Dprime_c* columns from")
    print("     window_pnl_with_dprime.csv and treat them as a separate alternative")
    print("     grid for SPA against Policy A and B.")
    print("  2. Or run a separate inference pass on these columns.")
    print("  3. Compare the resulting p-values to those for Policy D.")


if __name__ == "__main__":
    main()
