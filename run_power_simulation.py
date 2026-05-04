"""
run_power_simulation.py
========================
Quantitative power analysis for the n=11 tail-sample size in the SPA test.

This script addresses reviewer feedback that the 5% tail of the 239-window
evaluation sample contains only ~11 observations, which limits SPA power in
subperiod applications. The simulation answers a precise question: given the
observed Policy A vs Policy D loss-differential variance and the actual sample
size, what is the minimum effect size (mean improvement in basis points) that
the SPA test could detect at conventional significance levels with 80% power?

Approach: a Monte Carlo simulation that draws synthetic loss differentials
from a Gaussian with the observed standard deviation under increasing mean
effect sizes, applies the SPA test against a 13-configuration grid where one
true alternative has the specified effect, and computes empirical rejection
rate at p < 0.10. The minimum detectable effect (MDE) is the effect size at
which empirical rejection reaches 80%.

Outputs to results/results_power.json a table of {effect_size, rejection_rate}
plus the implied MDE.

This is a sensitivity tool, not a primary inference test. Results are reported
in Appendix F of the dissertation.

Usage:
  python run_power_simulation.py

Random seed: 42.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from arch.bootstrap import SPA as ArchSPA
    HAS_ARCH = True
except Exception:
    HAS_ARCH = False

SEED = 42
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

# Simulation parameters
N_FULL_SAMPLE        = 239    # full evaluation sample (all windows)
N_SUBPERIOD          = 77     # subperiod sample (e.g., Brexit→COVID)
N_TAIL_OBS           = 11     # 5% of 239 ≈ 11
M_GRID               = 13     # number of policy configurations in SPA grid
N_BOOTSTRAP          = 5000   # SPA bootstrap reps per simulation
N_SIMULATIONS        = 500    # outer simulations per effect-size point
EFFECT_GRID_BPS      = [0, 5, 10, 15, 20, 30, 40, 50, 75, 100, 150, 200]
SIGMA_LOSS_BPS       = 50.0   # observed standard deviation of loss differentials
                              # (calibrated to match observed Policy A loss SD)
ALPHA                = 0.10   # significance threshold

np.random.seed(SEED)


def simulate_spa_at_effect(n_obs, m_grid, mean_effect_bps, sigma_loss_bps,
                           n_simulations=N_SIMULATIONS, n_bootstrap=N_BOOTSTRAP,
                           rng=None):
    """Simulate empirical SPA rejection rate at a specified mean effect.

    The benchmark and m_grid alternatives all share Gaussian loss with the
    same sigma; one alternative (the 'true positive') has mean lower by
    mean_effect_bps, others have zero mean.
    """
    if rng is None:
        rng = np.random.default_rng(SEED)
    rejections = 0
    for sim in range(n_simulations):
        # Loss differentials: benchmark loss minus alternative loss
        # Under H0 (no genuine alternative), all m_grid means are 0
        # Under HA (one true alternative at index 0), alternative 0 mean = -mean_effect
        bench_loss = rng.normal(0.0, sigma_loss_bps, n_obs)
        alt_loss = np.zeros((n_obs, m_grid))
        # Other alternatives are no-skill noise
        for j in range(m_grid):
            if j == 0:
                # True positive: lower loss by mean_effect_bps
                alt_loss[:, j] = rng.normal(-mean_effect_bps, sigma_loss_bps, n_obs)
            else:
                alt_loss[:, j] = rng.normal(0.0, sigma_loss_bps, n_obs)
        # SPA test on these losses
        if HAS_ARCH:
            try:
                spa = ArchSPA(bench_loss, alt_loss, reps=n_bootstrap, seed=int(rng.integers(0, 2**31)))
                spa.compute()
                p_value = float(spa.pvalues["consistent"])
            except Exception:
                p_value = float("nan")
        else:
            # Native fallback: use simple t-test on best alternative as approximation
            loss_diff = bench_loss[:, None] - alt_loss
            d = loss_diff.mean(axis=0)
            best = int(np.argmax(d))
            t_stat = d[best] / (loss_diff[:, best].std(ddof=1) / np.sqrt(n_obs))
            from scipy import stats
            p_value = 1.0 - stats.t.cdf(t_stat, df=n_obs - 1)
        if not np.isnan(p_value) and p_value < ALPHA:
            rejections += 1
    return rejections / n_simulations


def main():
    print("=" * 72)
    print("run_power_simulation.py — SPA test power analysis")
    print("=" * 72)
    print()
    print(f"Configuration:")
    print(f"  Sample sizes tested: full={N_FULL_SAMPLE}, subperiod={N_SUBPERIOD}, tail={N_TAIL_OBS}")
    print(f"  Grid size (M): {M_GRID}")
    print(f"  Bootstrap replications: {N_BOOTSTRAP}")
    print(f"  Outer simulations: {N_SIMULATIONS}")
    print(f"  Loss-differential SD: {SIGMA_LOSS_BPS} bps")
    print(f"  Significance level (alpha): {ALPHA}")
    print(f"  Effect grid (bps): {EFFECT_GRID_BPS}")
    print()

    out = {"config": {"n_full": N_FULL_SAMPLE, "n_subperiod": N_SUBPERIOD,
                      "n_tail": N_TAIL_OBS, "M": M_GRID,
                      "bootstrap_reps": N_BOOTSTRAP,
                      "simulations": N_SIMULATIONS,
                      "sigma_loss_bps": SIGMA_LOSS_BPS, "alpha": ALPHA},
           "results": []}

    rng = np.random.default_rng(SEED)
    for n_obs, label in [(N_FULL_SAMPLE, "full_sample"),
                          (N_SUBPERIOD, "subperiod"),
                          (N_TAIL_OBS, "tail_only")]:
        print(f"\n--- Sample size: {n_obs} ({label}) ---")
        print(f"  {'effect (bps)':>12}  {'rejection rate':>15}")
        sample_results = []
        for effect in EFFECT_GRID_BPS:
            rate = simulate_spa_at_effect(n_obs, M_GRID, effect, SIGMA_LOSS_BPS,
                                           rng=rng)
            print(f"  {effect:>12d}  {rate:>15.3f}")
            sample_results.append({"effect_bps": effect, "rejection_rate": rate})
        # Find MDE: smallest effect where rate >= 0.80
        mde = None
        for r in sample_results:
            if r["rejection_rate"] >= 0.80:
                mde = r["effect_bps"]
                break
        out["results"].append({"sample_size": n_obs, "label": label,
                                "grid": sample_results, "mde_at_80pct": mde})
        if mde is not None:
            print(f"  Minimum detectable effect at 80% power: {mde} bps")
        else:
            print(f"  Minimum detectable effect at 80% power: > {EFFECT_GRID_BPS[-1]} bps (not reached on grid)")

    out_path = RESULTS_DIR / "results_power.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2, default=str)
    print(f"\nSaved {out_path}")
    print()
    print("=" * 72)
    print("Power analysis complete.")
    print("=" * 72)


if __name__ == "__main__":
    main()