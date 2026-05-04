"""
run_inference.py
=================
Three-tier post-selection inference for the rewritten dissertation.

This is the inference harness that loads per-window PnL vectors from
run_egarch.py and produces every statistic the Results chapter cites:

TIER 1  Hansen (2005) Superior Predictive Ability test with 5,000
        stationary-bootstrap replications (Politis-Romano 1994). THREE
        pairwise comparisons are reported:
            A-vs-B  benchmark = A (static 50%), alternatives = {B, B} trivial
                    -> degenerate to a paired-sample one-sided test
            A-vs-D  benchmark = A, alternatives = Policy D grid (13 values of k)
            B-vs-D  benchmark = B, alternatives = Policy D grid (13 values of k)
        Subperiod SPA within each partition is also reported.

TIER 2  Deflated Sharpe Ratio (Bailey & Lopez de Prado 2014) for POLICY D ONLY.
        Policy B has no configurations to search over, so DSR does not apply
        to B; Policy A is the benchmark.

TIER 3  Combinatorial Purged Cross-Validation (Bailey et al. 2017, Lopez de
        Prado 2018) for POLICY D ONLY. Group boundaries are placed at the
        three structural-break dates (Brexit 2016-06-23, COVID 2020-03-23,
        mini-budget 2022-09-23) with equal-length fills in between. 10-day
        embargo (matching the window horizon) prevents train-test leakage.
        Probability of Backtest Overfitting (PBO) reported on 15 splits.

COST-BENEFIT  Three pairwise decision frames (A->B, A->D, B->D), each with
        tail-risk benefit and mean-PnL component decomposed separately, and
        three correction columns (uncorrected, SPA-corrected, PBO-corrected)
        plus a joint-correction column that compounds (1 - SPA) * (1 - PBO).

Output files:
  results/results_inference.json
  results/results_costbenefit.csv
  figures/fig6_cpcv.png

Usage:
  python run_inference.py

Random seed: 42 (every stochastic step; guaranteed reproducibility)
"""
import json
import sys
from pathlib import Path
from itertools import combinations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

# Prefer the arch-package SPA class for a well-tested implementation; fall back
# to our own vetted stationary-bootstrap SPA if not available.
try:
    from arch.bootstrap import SPA as ArchSPA
    HAS_ARCH_SPA = True
except Exception:
    HAS_ARCH_SPA = False

# ============================================================
# Configuration
# ============================================================
SEED                 = 42
BOOTSTRAP_REPS       = 5000
WINDOWS_PER_YEAR     = 25          # ~ 250 business days / 10-day windows
NOTIONAL_USD_M       = 155.0       # GBP-attributable JPMorgan AOCI (JPM 10-K 2024)
SR_11_7_COST_USD     = 100_000     # 5-year amortisation of ~$500k one-off validation
MONITORING_COST_USD  = 100_000     # ongoing model-risk monitoring
INFRASTRUCTURE_USD   = 200_000     # data feed + forecast service + dashboard

SUB1_END = "2019-07-01"
SUB2_END = "2022-07-01"

# Structural-break dates for CPCV group boundaries
BREAK_DATES = ["2016-06-23", "2020-03-23", "2022-09-23"]

# CPCV parameters
CPCV_N_GROUPS  = 6
CPCV_K_TEST    = 2       # N choose K = 15 splits
CPCV_EMBARGO   = 1       # 1 window (= 10 days) embargo

DATA_DIR    = Path("data")
RESULTS_DIR = Path("results")
FIGURES_DIR = Path("figures")
RESULTS_DIR.mkdir(exist_ok=True)
FIGURES_DIR.mkdir(exist_ok=True)

np.random.seed(SEED)

# ============================================================
# Helpers
# ============================================================
def es95(pnl):
    n5 = max(1, int(0.05 * len(pnl)))
    return float(-np.mean(np.sort(pnl)[:n5]))

def sharpe_ann(pnl, windows_per_year=WINDOWS_PER_YEAR):
    mu = float(np.mean(pnl)); sd = float(np.std(pnl, ddof=1))
    if sd <= 0: return 0.0
    return float(mu / sd * np.sqrt(windows_per_year))

def stationary_bootstrap_indices(n, block_len, rng):
    """Politis-Romano (1994) stationary bootstrap indices."""
    idx = np.empty(n, dtype=int)
    i = 0
    while i < n:
        start = int(rng.integers(0, n))
        # geometric block length with mean block_len
        blk = int(rng.geometric(1.0 / block_len))
        for k in range(blk):
            if i >= n: break
            idx[i] = (start + k) % n
            i += 1
    return idx

# ============================================================
# 1. SPA test (pairwise: benchmark vs each of M alternatives)
# ============================================================
def run_spa_pairwise(pnl_benchmark, pnl_alt_matrix, reps=BOOTSTRAP_REPS, seed=SEED):
    """Hansen (2005) SPA test.

    pnl_benchmark: (n,) per-window PnL of the benchmark policy.
    pnl_alt_matrix: (n, M) per-window PnL of M alternative policies.

    Returns a dict with p_lower, p_consistent, p_upper p-values.

    The test evaluates the null: no alternative has strictly smaller expected
    LOSS (= -PnL) than the benchmark. We transform PnL -> loss and hand off to
    arch's SPA if available; otherwise run our own stationary-bootstrap SPA.
    """
    n, M = pnl_alt_matrix.shape
    if n <= 1 or M <= 0:
        return {"p_lower": float("nan"), "p_consistent": float("nan"),
                "p_upper": float("nan"), "n_obs": n, "M_alts": M, "backend": "none"}

    loss_bench = -pnl_benchmark
    loss_alts  = -pnl_alt_matrix

    if HAS_ARCH_SPA:
        spa = ArchSPA(loss_bench, loss_alts, reps=reps, seed=seed)
        spa.compute()
        return {
            "p_lower":      float(spa.pvalues["lower"]),
            "p_consistent": float(spa.pvalues["consistent"]),
            "p_upper":      float(spa.pvalues["upper"]),
            "n_obs": n, "M_alts": M, "backend": "arch.bootstrap.SPA",
        }

    # Fall-back implementation (Hansen 2005, equations 3-4, with recentering)
    loss_diff = loss_bench.reshape(-1, 1) - loss_alts            # (n, M); positive -> alt better
    dbar = loss_diff.mean(axis=0)
    var_d = loss_diff.var(axis=0, ddof=1)
    # SPA recentering threshold (Hansen 2005 eq. 4)
    # Consistent: g_i = 0 if dbar_i >= -sqrt( var/n * 2 log log n )
    thresh = np.sqrt(var_d / n * 2.0 * np.log(np.log(max(n, 3))))
    g = np.maximum(0.0, -dbar - thresh)
    best_i = int(np.argmax(dbar))
    denom = float(np.sqrt(var_d[best_i]))
    T_obs = float(np.sqrt(n) * max(dbar[best_i] / denom, 0.0) if denom > 0 else 0.0)

    # Stationary bootstrap with optimal block length ~ n^{1/3}
    block_len = max(2, int(round(n ** (1.0 / 3.0))))
    rng = np.random.default_rng(seed)
    T_star = np.zeros(reps)
    for b in range(reps):
        idx = stationary_bootstrap_indices(n, block_len, rng)
        ld_b = loss_diff[idx]
        d_b = ld_b.mean(axis=0)
        v_b = ld_b.var(axis=0, ddof=1)
        d_recentred = d_b - dbar + g
        i_star = int(np.argmax(d_recentred))
        denom_b = float(np.sqrt(v_b[i_star]))
        T_star[b] = np.sqrt(n) * max(d_recentred[i_star] / denom_b, 0.0) if denom_b > 0 else 0.0
    p_cons = float(np.mean(T_star >= T_obs))
    return {
        "p_lower":      p_cons,                       # conservative equivalent in simple case
        "p_consistent": p_cons,
        "p_upper":      p_cons,
        "n_obs": n, "M_alts": M, "backend": "native_stationary_bootstrap",
        "T_obs": T_obs,
    }

# ============================================================
# 2. Deflated Sharpe Ratio (Bailey & Lopez de Prado 2014)
# ============================================================
EULER_GAMMA = 0.5772156649015329

def deflated_sharpe(pnl_best, all_sharpes, n_obs):
    """Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio.

    pnl_best     : (n,) PnL of the selected-best configuration
    all_sharpes  : (N,) Sharpe ratios of every tested configuration
    n_obs        : number of observations per Sharpe (T)

    Returns a dict with sharpe_hat, SR_0_null_max, z-statistic, DSR probability,
    skewness, and kurtosis (non-excess).

    Formulae:
        SR_0 = sqrt(V[SR]) * [(1 - gamma_E) * Phi^{-1}(1 - 1/N)
                            + gamma_E * Phi^{-1}(1 - 1/(N*e))]
        z     = (SR_hat - SR_0) * sqrt(T - 1)
              / sqrt(1 - g3 * SR_hat + (g4 - 1)/4 * SR_hat^2)
        DSR   = Phi(z)
    """
    N = len(all_sharpes)
    V = float(np.var(all_sharpes, ddof=1)) if N > 1 else 0.0
    sr_hat = sharpe_ann(pnl_best)
    g3 = float(stats.skew(pnl_best))
    g4 = float(stats.kurtosis(pnl_best, fisher=False))     # full kurtosis

    # SR_0: expected maximum of N independent SRs under the null of no skill
    if N >= 2 and V > 0:
        q1 = stats.norm.ppf(1 - 1.0 / N)
        q2 = stats.norm.ppf(1 - 1.0 / (N * np.e))
        sr0 = np.sqrt(V) * ((1 - EULER_GAMMA) * q1 + EULER_GAMMA * q2)
    else:
        sr0 = 0.0
    T = n_obs
    numer = (sr_hat - sr0) * np.sqrt(max(T - 1, 1))
    denom_sq = 1 - g3 * sr_hat + (g4 - 1.0) / 4.0 * sr_hat ** 2
    denom = np.sqrt(max(denom_sq, 1e-9))
    z = float(numer / denom) if denom > 0 else 0.0
    dsr = float(stats.norm.cdf(z))
    return {
        "sharpe_hat":     sr_hat,
        "N_configs":      N,
        "var_sharpe_across_configs": V,
        "skewness":       g3,
        "kurtosis_full":  g4,
        "SR_0_null_max":  float(sr0),
        "z_statistic":    z,
        "DSR":            dsr,
    }

# ============================================================
# 3. Combinatorial Purged Cross-Validation (CPCV)
# ============================================================
def build_cpcv_groups(window_dates, n_groups, break_dates):
    """Construct N_GROUPS non-overlapping groups by placing break dates
    at group boundaries, then filling equal-length intervals in between."""
    nw = len(window_dates)
    ts = pd.to_datetime(window_dates)
    # Map break dates to nearest window index
    bk_idx = []
    for d in break_dates:
        dt = pd.Timestamp(d)
        pos = int(np.argmin(np.abs(ts - dt)))
        bk_idx.append(pos)
    gb = sorted(set([0] + bk_idx + [nw]))
    # Split the largest gap in half until we have N_GROUPS + 1 boundaries
    while len(gb) - 1 < n_groups:
        gaps = [gb[i+1] - gb[i] for i in range(len(gb) - 1)]
        m = int(np.argmax(gaps))
        mid = (gb[m] + gb[m + 1]) // 2
        gb = sorted(set(gb + [mid]))
    # Merge adjacent minimum-sized groups if too many boundaries
    while len(gb) - 1 > n_groups:
        gaps = [gb[i+1] - gb[i] for i in range(len(gb) - 1)]
        m = int(np.argmin(gaps))
        del gb[m + 1]
    return [(gb[i], gb[i + 1]) for i in range(n_groups)]

def cpcv_pbo(pnl_matrix, window_dates, n_groups=CPCV_N_GROUPS,
             k_test=CPCV_K_TEST, embargo=CPCV_EMBARGO,
             break_dates=BREAK_DATES):
    """CPCV with purged train/test splits and embargo.
    Returns per-split ranks and the Probability of Backtest Overfitting.

    For each combination of k_test groups held out as TEST, the remaining
    (n_groups - k_test) groups form TRAIN. Selection: train_best_config =
    argmax Sharpe on training windows; the test Sharpe for that same config
    is then compared to the test-sample best-config Sharpe. PBO is the
    proportion of splits where the train-best underperforms median out-of-sample.
    """
    nw, M = pnl_matrix.shape
    groups = build_cpcv_groups(window_dates, n_groups, break_dates)
    folds = []
    for test_combo in combinations(range(n_groups), k_test):
        # Test mask
        test_mask = np.zeros(nw, dtype=bool)
        for g in test_combo:
            a, b = groups[g]
            test_mask[a:b] = True
        # Train = complement
        train_mask = ~test_mask
        # Embargo: exclude any training window within `embargo` windows of a
        # test-window boundary
        for g in test_combo:
            a, b = groups[g]
            lo = max(0, a - embargo); hi = min(nw, b + embargo)
            train_mask[lo:a] = False
            train_mask[b:hi] = False
        if train_mask.sum() < M or test_mask.sum() < 5:
            continue
        # In-sample Sharpe per configuration on training part
        train_srs = np.array([sharpe_ann(pnl_matrix[train_mask, j]) for j in range(M)])
        test_srs  = np.array([sharpe_ann(pnl_matrix[test_mask,  j]) for j in range(M)])
        # train-best config index
        train_best = int(np.argmax(train_srs))
        test_rank_of_train_best = int((test_srs > test_srs[train_best]).sum())
        is_below_median = bool(test_rank_of_train_best > (M - 1) / 2.0)
        folds.append({
            "test_groups": list(test_combo),
            "n_train": int(train_mask.sum()),
            "n_test":  int(test_mask.sum()),
            "train_best_config": train_best,
            "train_best_sharpe": float(train_srs[train_best]),
            "test_sharpe_at_train_best": float(test_srs[train_best]),
            "test_best_config": int(np.argmax(test_srs)),
            "test_best_sharpe": float(test_srs[np.argmax(test_srs)]),
            "test_rank_of_train_best_out_of_M": test_rank_of_train_best,
            "is_below_median_test": is_below_median,
        })
    n_folds = len(folds)
    pbo = float(np.mean([f["is_below_median_test"] for f in folds])) if folds else float("nan")
    return folds, pbo, groups

# ============================================================
# 4. Cost-Benefit decomposition
# ============================================================
def cost_benefit_pairwise(decision_label, pnl_cand, pnl_bench, spa_p, pbo, dsr_prob,
                          notional_usd_m=NOTIONAL_USD_M,
                          windows_per_year=WINDOWS_PER_YEAR,
                          sr117=SR_11_7_COST_USD, monit=MONITORING_COST_USD,
                          infra=INFRASTRUCTURE_USD):
    """Decision frame for "switch from bench to cand".

    Separates:
      * Tail-risk benefit       (ES95_bench - ES95_cand) * windows/year * notional
      * Mean-PnL change         (mu_cand - mu_bench) * windows/year * notional
      * Three correction levels on the tail benefit (not on the mean-PnL change,
        which is NOT a selection-biased quantity)
      * Static costs (SR 11-7, monitoring, infrastructure)

    The honest NET adds (possibly-corrected tail benefit) + mean-PnL change - costs.
    For "static-vs-static" comparisons (A -> B) there is no SPA or PBO, no SR 11-7
    cost (no model), and no DSR; we report those columns as zeros/NaN.
    """
    es_c = es95(pnl_cand); es_b = es95(pnl_bench)
    mu_c = float(np.mean(pnl_cand)); mu_b = float(np.mean(pnl_bench))

    es_reduction_per_win_bps = (es_b - es_c) * 10000.0          # positive = cand better in tail
    mu_change_per_win_bps    = (mu_c - mu_b) * 10000.0          # positive = cand earns more

    notional_usd = notional_usd_m * 1_000_000
    tail_benefit_raw_usd = es_reduction_per_win_bps / 10000.0 * windows_per_year * notional_usd
    mu_change_usd        = mu_change_per_win_bps    / 10000.0 * windows_per_year * notional_usd

    # Zero-floor the tail benefit (a correction cannot rescue a negative raw effect)
    tail_raw = max(0.0, tail_benefit_raw_usd)

    # Corrections
    p_spa_genuine = (1.0 - float(spa_p)) if spa_p == spa_p else 1.0   # NaN -> no correction
    p_pbo_survive = (1.0 - float(pbo))   if pbo == pbo else 1.0
    p_joint = max(0.0, p_spa_genuine) * max(0.0, p_pbo_survive)

    tail_spa   = tail_raw * p_spa_genuine
    tail_pbo   = tail_raw * p_pbo_survive
    tail_joint = tail_raw * p_joint

    # Costs (only applied when the candidate is a dynamic/model-based policy)
    # We infer "is model-based" from dsr_prob being a finite number (static policies
    # have no DSR since no search was performed).
    is_model_based = (dsr_prob is not None) and (dsr_prob == dsr_prob)
    tc_fixed = (sr117 + monit + infra) if is_model_based else 0.0

    return {
        "label":                          decision_label,
        "es_bench_bps":                   es_b * 10000.0,
        "es_cand_bps":                    es_c * 10000.0,
        "es_reduction_per_win_bps":       es_reduction_per_win_bps,
        "es_reduction_per_year_bps":      es_reduction_per_win_bps * windows_per_year,
        "mu_bench_bps":                   mu_b * 10000.0,
        "mu_cand_bps":                    mu_c * 10000.0,
        "mu_change_per_win_bps":          mu_change_per_win_bps,
        "mu_change_per_year_bps":         mu_change_per_win_bps * windows_per_year,
        "mu_change_usd":                  mu_change_usd,
        "spa_p":                          float(spa_p) if spa_p == spa_p else None,
        "pbo":                            float(pbo)   if pbo   == pbo   else None,
        "prob_spa_genuine":               p_spa_genuine,
        "prob_pbo_survive":               p_pbo_survive,
        "prob_joint_realised":            p_joint,
        "dsr_probability":                (float(dsr_prob) if dsr_prob == dsr_prob else None)
                                          if dsr_prob is not None else None,
        "tail_benefit_uncorrected_usd":   tail_raw,
        "tail_benefit_spa_corrected_usd": tail_spa,
        "tail_benefit_pbo_corrected_usd": tail_pbo,
        "tail_benefit_joint_corrected_usd": tail_joint,
        "sr_11_7_cost_usd":               sr117 if is_model_based else 0,
        "monitoring_cost_usd":            monit if is_model_based else 0,
        "infrastructure_cost_usd":        infra if is_model_based else 0,
        "total_deployment_cost_usd":      tc_fixed,
        "net_uncorrected_usd":            tail_raw   + mu_change_usd - tc_fixed,
        "net_spa_corrected_usd":          tail_spa   + mu_change_usd - tc_fixed,
        "net_pbo_corrected_usd":          tail_pbo   + mu_change_usd - tc_fixed,
        "net_joint_corrected_usd":        tail_joint + mu_change_usd - tc_fixed,
        "is_model_based_candidate":       is_model_based,
    }

# ============================================================
# MAIN
# ============================================================
def main():
    print("=" * 72)
    print("run_inference.py  —  Three-tier post-selection inference (A/B/D)")
    print("=" * 72)

    # --- Load per-window PnL from run_egarch.py ---
    pnl_path = RESULTS_DIR / "window_pnl.csv"
    if not pnl_path.exists():
        print(f"ERROR: {pnl_path} not found. Run run_egarch.py first.")
        sys.exit(1)
    df = pd.read_csv(pnl_path)
    nw = len(df)
    print(f"\nLoaded {nw} windows from {pnl_path}")

    # Identify Policy D k-grid columns
    d_cols = sorted([c for c in df.columns
                     if c.startswith("pnl_D_k") and not c.endswith("_best")])
    d_k_values = [int(c.split("k")[-1]) / 100.0 for c in d_cols]
    print(f"Policy D grid size: {len(d_cols)}  (k ∈ [{min(d_k_values):.2f}, {max(d_k_values):.2f}])")

    pA = df["pnl_A"].values
    pB = df["pnl_B"].values
    pD_matrix = df[d_cols].values.astype(float)         # (n, M)
    pD_best = df["pnl_D_best"].values if "pnl_D_best" in df.columns \
              else pD_matrix[:, int(np.argmin([es95(pD_matrix[:, j]) for j in range(pD_matrix.shape[1])]))]
    best_D_idx = int(np.argmin([es95(pD_matrix[:, j]) for j in range(pD_matrix.shape[1])]))
    best_k = d_k_values[best_D_idx]

    es_A = es95(pA); es_B = es95(pB); es_D = es95(pD_best)
    print(f"\n  Policy A ES = {es_A*10000:.2f} bps  mean PnL = {pA.mean()*10000:+.2f} bps/win  "
          f"SR = {sharpe_ann(pA):+.3f}")
    print(f"  Policy B ES = {es_B*10000:.2f} bps  mean PnL = {pB.mean()*10000:+.2f} bps/win  "
          f"SR = {sharpe_ann(pB):+.3f}")
    print(f"  Policy D ES = {es_D*10000:.2f} bps  mean PnL = {pD_best.mean()*10000:+.2f} bps/win  "
          f"SR = {sharpe_ann(pD_best):+.3f}  (best k = {best_k})")

    # =====================================================
    # TIER 1: Hansen SPA (three pairwise decisions)
    # =====================================================
    print("\n" + "=" * 72)
    print(f"TIER 1: HANSEN SPA TEST  ({BOOTSTRAP_REPS} bootstrap reps)")
    print("=" * 72)

    # --- A vs D: full grid of 13 D configurations ---
    spa_A_vs_D = run_spa_pairwise(pA, pD_matrix)
    print(f"\nA vs D (D grid of {len(d_cols)} alternatives):")
    print(f"  p_lower      = {spa_A_vs_D['p_lower']:.4f}")
    print(f"  p_consistent = {spa_A_vs_D['p_consistent']:.4f}")
    print(f"  p_upper      = {spa_A_vs_D['p_upper']:.4f}")
    print(f"  backend:     {spa_A_vs_D['backend']}")

    # --- B vs D: same D grid, different benchmark ---
    spa_B_vs_D = run_spa_pairwise(pB, pD_matrix)
    print(f"\nB vs D (D grid of {len(d_cols)} alternatives):")
    print(f"  p_lower      = {spa_B_vs_D['p_lower']:.4f}")
    print(f"  p_consistent = {spa_B_vs_D['p_consistent']:.4f}")
    print(f"  p_upper      = {spa_B_vs_D['p_upper']:.4f}")

    # --- A vs B: degenerate "grid of one alternative" -> reduces to a one-sided paired test ---
    # We run SPA anyway for procedural consistency, then also report the paired-DM equivalent.
    spa_A_vs_B = run_spa_pairwise(pA, pB.reshape(-1, 1))
    print(f"\nA vs B (single alternative):")
    print(f"  SPA p_consistent = {spa_A_vs_B['p_consistent']:.4f}")
    # Diebold-Mariano paired test on LOSS differences
    d_ab = (-pA) - (-pB)       # benchmark_loss - alt_loss
    dm_stat_ab = float(d_ab.mean() / np.sqrt(d_ab.var(ddof=1) / len(d_ab))) if d_ab.var(ddof=1) > 0 else 0.0
    p_ab_one_sided = float(1.0 - stats.norm.cdf(dm_stat_ab))
    print(f"  DM (paired, one-sided H1: B better): stat={dm_stat_ab:.3f}  p={p_ab_one_sided:.4f}")

    # --- Subperiod SPA (only A-v-D and B-v-D; A-v-B follows directly) ---
    dates = pd.to_datetime(df["window_start"])
    mask_s1 = dates < pd.Timestamp(SUB1_END)
    mask_s2 = (dates >= pd.Timestamp(SUB1_END)) & (dates < pd.Timestamp(SUB2_END))
    mask_s3 = dates >= pd.Timestamp(SUB2_END)

    def sub_spa(pnl_bench, pnl_alt_matrix, mask, label):
        n_sub = int(mask.sum())
        if n_sub < 20:
            return {"n": n_sub, "note": "insufficient", "p_consistent": float("nan")}
        res = run_spa_pairwise(pnl_bench[mask], pnl_alt_matrix[mask, :])
        print(f"    {label:20s}  n={n_sub:>3d}   p_cons = {res['p_consistent']:.4f}")
        return {"n": n_sub, **res}

    print("\nSubperiod SPA:")
    print("  A vs D:")
    sub_spa_A_vs_D = {
        "sub1": sub_spa(pA, pD_matrix, mask_s1.values, "Sub 1 Brexit->COVID"),
        "sub2": sub_spa(pA, pD_matrix, mask_s2.values, "Sub 2 COVID->mini-bud."),
        "sub3": sub_spa(pA, pD_matrix, mask_s3.values, "Sub 3 post-SA-CCR"),
    }
    print("  B vs D:")
    sub_spa_B_vs_D = {
        "sub1": sub_spa(pB, pD_matrix, mask_s1.values, "Sub 1 Brexit->COVID"),
        "sub2": sub_spa(pB, pD_matrix, mask_s2.values, "Sub 2 COVID->mini-bud."),
        "sub3": sub_spa(pB, pD_matrix, mask_s3.values, "Sub 3 post-SA-CCR"),
    }

    # =====================================================
    # TIER 2: Deflated Sharpe Ratio (Policy D only)
    # =====================================================
    print("\n" + "=" * 72)
    print("TIER 2: DEFLATED SHARPE RATIO (Policy D only)")
    print("=" * 72)

    all_sharpes_D = np.array([sharpe_ann(pD_matrix[:, j]) for j in range(pD_matrix.shape[1])])
    dsr_D = deflated_sharpe(pD_best, all_sharpes_D, nw)
    print(f"\n  Policy D: SR_hat = {dsr_D['sharpe_hat']:+.3f}   "
          f"SR_0 (null max) = {dsr_D['SR_0_null_max']:+.3f}")
    print(f"            skewness = {dsr_D['skewness']:+.3f}   "
          f"kurtosis = {dsr_D['kurtosis_full']:.3f}")
    print(f"            z = {dsr_D['z_statistic']:+.3f}   DSR = {dsr_D['DSR']:.4f}")

    # =====================================================
    # TIER 3: CPCV (Policy D only)
    # =====================================================
    print("\n" + "=" * 72)
    print("TIER 3: COMBINATORIAL PURGED CROSS-VALIDATION (Policy D only)")
    print("=" * 72)

    folds_D, pbo_D, groups_D = cpcv_pbo(pD_matrix, df["window_start"].values)
    print(f"\n  Group boundaries (window indices): {groups_D}")
    print(f"  Total CPCV splits: {len(folds_D)}")
    print(f"  Probability of Backtest Overfitting (PBO) = {pbo_D:.4f}")
    if pbo_D > 0.5:
        print(f"  -> Above 50% threshold: in-sample-best config is more likely than not")
        print(f"     to underperform out-of-sample.")

    # =====================================================
    # COST-BENEFIT (three pairwise decisions)
    # =====================================================
    print("\n" + "=" * 72)
    print("COST-BENEFIT (three pairwise decisions)")
    print("=" * 72)

    # For Policy A vs Policy B: no dynamic-model deployment cost, no SPA/PBO correction
    cb_AB = cost_benefit_pairwise(
        decision_label="A -> B (raise from static 50% to naive 100%)",
        pnl_cand=pB, pnl_bench=pA,
        spa_p=float("nan"), pbo=float("nan"), dsr_prob=None,  # -> is_model_based=False
    )
    # For Policy A vs Policy D: SPA_A_vs_D, PBO_D, DSR_D
    cb_AD = cost_benefit_pairwise(
        decision_label="A -> D (switch from static 50% to EGARCH trigger)",
        pnl_cand=pD_best, pnl_bench=pA,
        spa_p=spa_A_vs_D["p_consistent"], pbo=pbo_D, dsr_prob=dsr_D["DSR"],
    )
    # For Policy B vs Policy D: SPA_B_vs_D, PBO_D, DSR_D
    cb_BD = cost_benefit_pairwise(
        decision_label="B -> D (switch from naive 100% to EGARCH trigger)",
        pnl_cand=pD_best, pnl_bench=pB,
        spa_p=spa_B_vs_D["p_consistent"], pbo=pbo_D, dsr_prob=dsr_D["DSR"],
    )

    def print_cb(cb):
        print(f"\n--- {cb['label']} ---")
        print(f"  ES reduction per year:        {cb['es_reduction_per_year_bps']:+10.1f} bps")
        print(f"  Mean-PnL change per year:     {cb['mu_change_per_year_bps']:+10.1f} bps  "
              f"(${cb['mu_change_usd']:+,.0f})")
        if cb["spa_p"] is not None:
            print(f"  SPA p:                        {cb['spa_p']:.4f}  "
                  f"-> prob genuine = {cb['prob_spa_genuine']:.3f}")
            print(f"  PBO:                          {cb['pbo']:.4f}  "
                  f"-> prob OOS survive = {cb['prob_pbo_survive']:.3f}")
            print(f"  DSR:                          {cb['dsr_probability']:.4f}")
            print(f"  Joint P(benefit realised):    {cb['prob_joint_realised']:.3f}")
        print(f"  Tail benefit, uncorrected:    ${cb['tail_benefit_uncorrected_usd']:>14,.0f}")
        if cb["spa_p"] is not None:
            print(f"  Tail benefit, SPA-corrected:  ${cb['tail_benefit_spa_corrected_usd']:>14,.0f}")
            print(f"  Tail benefit, PBO-corrected:  ${cb['tail_benefit_pbo_corrected_usd']:>14,.0f}")
            print(f"  Tail benefit, joint-corr:     ${cb['tail_benefit_joint_corrected_usd']:>14,.0f}")
        print(f"  Mean-PnL component:           ${cb['mu_change_usd']:>+14,.0f}")
        print(f"  Total deployment cost:        ${cb['total_deployment_cost_usd']:>14,.0f}")
        print(f"  NET, uncorrected:             ${cb['net_uncorrected_usd']:>+14,.0f}")
        if cb["spa_p"] is not None:
            print(f"  NET, SPA-corrected:           ${cb['net_spa_corrected_usd']:>+14,.0f}")
            print(f"  NET, PBO-corrected:           ${cb['net_pbo_corrected_usd']:>+14,.0f}")
            print(f"  NET, joint-corrected:         ${cb['net_joint_corrected_usd']:>+14,.0f}")

    print_cb(cb_AB); print_cb(cb_AD); print_cb(cb_BD)

    # Flat CSV for the dissertation's table
    rows = []
    for cb in [cb_AB, cb_AD, cb_BD]:
        for k, v in cb.items():
            if k == "label": continue
            rows.append({"decision": cb["label"], "line": k, "value": v})
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "results_costbenefit.csv", index=False)
    print(f"\nSaved {RESULTS_DIR}/results_costbenefit.csv")

    # =====================================================
    # Master JSON output
    # =====================================================
    out = {
        "config": {
            "seed": SEED, "bootstrap_reps": BOOTSTRAP_REPS,
            "windows_per_year": WINDOWS_PER_YEAR,
            "notional_usd_m": NOTIONAL_USD_M,
            "cost_assumptions_usd": {
                "sr_11_7_validation_amortised_5y": SR_11_7_COST_USD,
                "monitoring": MONITORING_COST_USD,
                "infrastructure": INFRASTRUCTURE_USD,
            },
            "cpcv": {"n_groups": CPCV_N_GROUPS, "k_test": CPCV_K_TEST,
                     "embargo_windows": CPCV_EMBARGO,
                     "break_dates": BREAK_DATES},
        },
        "policies_summary": {
            "A_static_50pct": {
                "es_bps": es_A * 10000, "mean_pnl_bps": float(pA.mean() * 10000),
                "sharpe_ann": sharpe_ann(pA),
            },
            "B_naive_100pct": {
                "es_bps": es_B * 10000, "mean_pnl_bps": float(pB.mean() * 10000),
                "sharpe_ann": sharpe_ann(pB),
            },
            "D_best_k": {
                "k": best_k, "es_bps": es_D * 10000,
                "mean_pnl_bps": float(pD_best.mean() * 10000),
                "sharpe_ann": sharpe_ann(pD_best),
            },
        },
        "tier1_spa": {
            "A_vs_D_full": spa_A_vs_D,
            "B_vs_D_full": spa_B_vs_D,
            "A_vs_B_full": {**spa_A_vs_B,
                            "dm_paired_one_sided_stat": dm_stat_ab,
                            "dm_paired_one_sided_p":    p_ab_one_sided},
            "A_vs_D_subperiods": sub_spa_A_vs_D,
            "B_vs_D_subperiods": sub_spa_B_vs_D,
            "best_D_k": best_k,
        },
        "tier2_dsr": {"D": dsr_D},
        "tier3_cpcv": {
            "D": {"n_splits": len(folds_D), "pbo": pbo_D, "folds": folds_D,
                  "group_boundaries": [list(g) for g in groups_D]},
        },
        "cost_benefit": {
            "decision_A_to_B": cb_AB,
            "decision_A_to_D": cb_AD,
            "decision_B_to_D": cb_BD,
        },
    }
    with open(RESULTS_DIR / "results_inference.json", "w") as f:
        json.dump(out, f, indent=2, default=str)
    print(f"Saved {RESULTS_DIR}/results_inference.json")

    # =====================================================
    # Figure 6: CPCV scatter (Policy D only; Policy E excluded)
    # =====================================================
    fig, ax = plt.subplots(figsize=(7, 5.5))
    train_srs = [f["train_best_sharpe"] for f in folds_D]
    test_srs  = [f["test_sharpe_at_train_best"] for f in folds_D]
    ax.scatter(train_srs, test_srs, color="#1f3b64", alpha=0.8, s=55, edgecolor="white")
    # diagonal y=x
    lo = min(min(train_srs), min(test_srs)) - 0.1
    hi = max(max(train_srs), max(test_srs)) + 0.1
    ax.plot([lo, hi], [lo, hi], ls="--", color="grey", lw=1, label="y = x")
    ax.axhline(0, ls=":", color="#c62828", lw=0.8, alpha=0.7)
    ax.axvline(0, ls=":", color="#c62828", lw=0.8, alpha=0.7)
    ax.set_xlabel("In-sample Sharpe at train-best configuration")
    ax.set_ylabel("Out-of-sample Sharpe at train-best configuration")
    ax.set_title(f"Policy D CPCV: in-sample vs out-of-sample rank   (PBO = {pbo_D:.2f})")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig6_cpcv.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {FIGURES_DIR}/fig6_cpcv.png")

    print("\n" + "=" * 72)
    print("run_inference.py COMPLETE")
    print("=" * 72)
    return out

if __name__ == "__main__":
    main()
