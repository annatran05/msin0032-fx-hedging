"""
run_egarch.py
==============
Univariate EGARCH(1,1)-t analysis for the three-policy dissertation.

This is the primary analysis script. It:

  1. Loads daily GBP/EUR spot from ECB and BoE/ECB policy rates.
  2. Fits EGARCH(1,1)-t with Student-t innovations and an ARX mean-equation
     regressor on the training window (1999-01-05 to 2016-06-24).
  3. Runs Diebold–Mariano test with Harvey-Leybourne-Newbold correction under
     QLIKE loss versus a constant-variance benchmark over the evaluation
     window.
  4. Compares EGARCH vs GARCH vs GJR-GARCH on BIC.
  5. Generates one-step-ahead conditional volatility over 2016-07-01 to
     2025-11-04 using a pure rolling forecast (no look-ahead).
  6. Computes per-window quantities (return, drawdown, cum-sigma, carry) for
     239 non-overlapping 10-day windows.
  7. Evaluates the THREE dissertation policies:
        - Policy A: static 50% hedge  (JPMorgan-inferred baseline)
        - Policy B: naive 100% hedge  (Cao-Conlon canonical benchmark)
        - Policy D: EGARCH-trigger rule across a 13-value threshold grid
  8. Reports subperiod performance, trailing-RV quartile breakdown, and
     structural-break tests (Chow on variance).
  9. Writes all per-window PnL vectors to CSV for the inference script.

Output files:
  results/results_egarch.json     — every number the dissertation cites
  results/window_pnl.csv          — per-window quantities + PnL vectors
  figures/fig1_spot_price.png     — GBP/EUR spot with break dates marked
  figures/fig3_sigma.png          — EGARCH one-step-ahead volatility
  figures/fig4_pnl_distribution.png  — Policy A/B/D PnL histograms
  figures/fig5_k_sweep.png        — Policy D ES across the threshold grid

Usage:
  pip install arch>=6.2 pandas>=2.0 numpy>=1.24 scipy>=1.10 matplotlib>=3.7
  python run_egarch.py

Random seed: 42 (every stochastic step; guaranteed reproducibility)
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from arch import arch_model
from scipy import stats

# ============================================================
# Configuration
# ============================================================
SEED                = 42
WINDOW_HORIZON_DAYS = 10          # Basel VaR holding period
TURNOVER_TC_BPS     = 2.0         # bps per unit |Δhr|; sensitivity: 5, 10

# Date partition
TRAIN_START = "1999-01-05"
TRAIN_END   = "2016-06-24"        # day before Brexit referendum
EVAL_START  = "2016-07-01"        # first Monday after Brexit
EVAL_END    = "2025-11-04"
SUB1_END    = "2019-07-01"        # Brexit-aftermath ends, pre-COVID
SUB2_END    = "2022-07-01"        # COVID-period ends, pre-SA-CCR
# Structural-break dates (for annotation and the CPCV group boundaries)
BREAK_DATES = [
    ("Brexit referendum", "2016-06-23"),
    ("COVID-19 dislocation", "2020-03-23"),
    ("UK mini-budget", "2022-09-23"),
]
# EGARCH trigger grid
K_GRID = np.round(np.arange(0.10, 0.75, 0.05), 2)

# Directories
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
    """Expected Shortfall at 95%: negative of mean of worst 5%. Returns non-negative."""
    n5 = max(1, int(0.05 * len(pnl)))
    return float(-np.mean(np.sort(pnl)[:n5]))

def hedging_effectiveness(pnl, pnl_unhedged):
    """Ederington HE = 1 - Var(hedged)/Var(unhedged)."""
    v_u = float(np.var(pnl_unhedged, ddof=1))
    if v_u <= 0:
        return 0.0
    return float(1.0 - np.var(pnl, ddof=1) / v_u)

def sharpe_ann(pnl, windows_per_year=25):
    """Annualised Sharpe ratio on per-window PnL series."""
    mu = np.mean(pnl)
    sd = np.std(pnl, ddof=1)
    if sd <= 0:
        return 0.0
    return float(mu / sd * np.sqrt(windows_per_year))

def ljung_box(x, lag):
    """Ljung-Box Q-statistic. Returns (Q, p-value)."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    xm = x - x.mean()
    denom = float(np.sum(xm ** 2))
    if denom == 0:
        return 0.0, 1.0
    acfs = np.array([float(np.sum(xm[:n - k] * xm[k:]) / denom) for k in range(1, lag + 1)])
    Q = n * (n + 2) * float(np.sum(acfs ** 2 / (n - np.arange(1, lag + 1))))
    p = float(1 - stats.chi2.cdf(Q, df=lag))
    return Q, p

def chow_variance_test(y, break_idx):
    """F-test for equal variance before/after a break index."""
    y1 = y[:break_idx]; y2 = y[break_idx:]
    if len(y1) < 30 or len(y2) < 30:
        return None
    v1 = float(np.var(y1, ddof=1)); v2 = float(np.var(y2, ddof=1))
    F = max(v1, v2) / min(v1, v2)
    df1 = len(y1) - 1 if v1 > v2 else len(y2) - 1
    df2 = len(y2) - 1 if v1 > v2 else len(y1) - 1
    p = 2.0 * (1.0 - stats.f.cdf(F, df1, df2))
    return {"F": F, "p": float(min(p, 1.0)), "var_before": v1, "var_after": v2,
            "n_before": len(y1), "n_after": len(y2)}

# ============================================================
# 1. Data loading
# ============================================================
def load_data():
    print("-" * 72); print("Loading data"); print("-" * 72)
    ecb = pd.read_csv(DATA_DIR / "eurofxref-hist.csv")
    ecb["Date"] = pd.to_datetime(ecb["Date"])
    ecb = ecb.sort_values("Date").set_index("Date")
    # ECB publishes EUR-base quotes. GBP column gives GBP-per-EUR.
    # For a GBP-based Treasury hedging EUR receipts, we want EUR-per-GBP (i.e. 1/GBP).
    # r_t > 0 means sterling strengthened vs euro.
    eur_per_gbp = 1.0 / pd.to_numeric(ecb["GBP"], errors="coerce").dropna()
    logr = np.log(eur_per_gbp / eur_per_gbp.shift(1)).dropna()

    boe = pd.read_csv(DATA_DIR / "boe_bank_rate_history.csv")
    boe["date"] = pd.to_datetime(boe["date"])
    boe_rate = boe.set_index("date").sort_index()["rate"]
    ecb_r = pd.read_csv(DATA_DIR / "ECBMRRFR.csv")
    ecb_r["observation_date"] = pd.to_datetime(ecb_r["observation_date"])
    ecb_rate = ecb_r.set_index("observation_date").sort_index()["ECBMRRFR"]

    # BoE - ECB rate differential, aligned to trading days (percent units)
    rd_pct = (boe_rate.reindex(logr.index, method="ffill")
              - ecb_rate.reindex(logr.index, method="ffill")).fillna(0.0)

    print(f"Spot series:     {len(logr)} log-returns  "
          f"[{logr.index[0].date()} to {logr.index[-1].date()}]")
    print(f"Rate diff:       mean {rd_pct.mean():+.3f}%  "
          f"range [{rd_pct.min():+.2f}, {rd_pct.max():+.2f}]%")
    return eur_per_gbp, logr, rd_pct

# ============================================================
# 2. EGARCH estimation and diagnostics
# ============================================================
def fit_egarch_and_diagnose(r_train, rd_train):
    print("-" * 72); print("EGARCH(1,1)-t with ARX mean equation"); print("-" * 72)
    mod = arch_model(
        r_train * 100,              # in percent for numerical stability
        mean="ARX",
        vol="EGARCH",
        p=1, o=1, q=1,
        dist="t",
        x=pd.DataFrame({"rd": rd_train.values}, index=rd_train.index),
    )
    res = mod.fit(disp="off")
    print(res.summary())
    return res

def compare_models(r_train, rd_train):
    """Fit GARCH(1,1)-t and GJR-GARCH(1,1)-t for BIC comparison."""
    def _fit(vol_name, o):
        m = arch_model(r_train * 100, mean="ARX", vol=vol_name,
                       p=1, o=o, q=1, dist="t",
                       x=pd.DataFrame({"rd": rd_train.values}, index=rd_train.index))
        r = m.fit(disp="off")
        return float(r.loglikelihood), float(r.bic), int(len(r.params))
    ll_g, bic_g, k_g = _fit("Garch", 0)
    ll_j, bic_j, k_j = _fit("Garch", 1)
    return {
        "garch":  {"loglik": ll_g, "bic": bic_g, "k_params": k_g},
        "gjr":    {"loglik": ll_j, "bic": bic_j, "k_params": k_j},
    }

# ============================================================
# 3. One-step-ahead EGARCH recursion over evaluation window
# ============================================================
def forecast_sigma_eval(res, r_train, rd_train, r_eval, rd_eval_pct):
    """Roll the fitted EGARCH recursion forward from the last training
    observation through every day of the evaluation window. At step t we
    use only information available at t-1 (no look-ahead)."""
    p = res.params
    const = float(p["Const"])
    rd_coef = float(p["rd"])
    omega = float(p["omega"])
    alpha = float(p["alpha[1]"])
    gamma = float(p["gamma[1]"])
    beta  = float(p["beta[1]"])

    last_eps_pct = (r_train.values[-1] * 100) - const - rd_coef * rd_train.values[-1]
    last_sig_pct = float(res.conditional_volatility.values[-1])
    last_z = last_eps_pct / last_sig_pct
    log_s2 = np.log(last_sig_pct ** 2)
    log_s2 = omega + alpha * (abs(last_z) - np.sqrt(2 / np.pi)) + gamma * last_z + beta * log_s2

    n = len(r_eval)
    sigma_pct = np.zeros(n)
    sigma_pct[0] = np.sqrt(np.exp(log_s2))
    r_eval_pct = r_eval.values * 100
    for t in range(1, n):
        eps_prev = r_eval_pct[t - 1] - const - rd_coef * rd_eval_pct[t - 1]
        z_prev = eps_prev / sigma_pct[t - 1]
        log_s2 = (omega
                  + alpha * (abs(z_prev) - np.sqrt(2 / np.pi))
                  + gamma * z_prev
                  + beta * log_s2)
        sigma_pct[t] = np.sqrt(np.exp(log_s2))
    return sigma_pct / 100.0                # return-scale (decimal)

def dm_test_qlike(sigma2_model, sigma2_const, proxy):
    """Diebold-Mariano with HLN correction under QLIKE loss.
    d > 0 means the benchmark (constant var) has higher loss -> model wins."""
    qlike = lambda s2: proxy / s2 - np.log(np.clip(proxy / s2, 1e-12, None)) - 1
    d = qlike(sigma2_const) - qlike(sigma2_model)
    n = len(d)
    dmean = float(np.mean(d)); dvar = float(np.var(d, ddof=1))
    if dvar == 0:
        return 0.0, 1.0
    dm = dmean / np.sqrt(dvar / n)
    # HLN small-sample factor for h=1 one-step-ahead
    K = (n + 1 - 2 * 1 + 1 * (1 - 1) / n) / n
    dm_hln = dm * np.sqrt(max(K, 1e-12))
    p_two = 2.0 * (1.0 - stats.t.cdf(abs(dm_hln), df=n - 1))
    return float(dm_hln), float(p_two)

# ============================================================
# 4. Per-window quantities and policy PnLs
# ============================================================
def per_window_quantities(r_eval, spot_eval, sigma_eval, rd_eval_pct, H):
    nw = len(r_eval) // H
    win_ret   = np.zeros(nw)
    win_dd    = np.zeros(nw)
    win_sig   = np.zeros(nw)
    win_carry = np.zeros(nw)       # in return-scale (decimal)
    win_start_dates = []
    r_values = r_eval.values
    for w in range(nw):
        s, e = w * H, (w + 1) * H
        win_ret[w] = float(np.sum(r_values[s:e]))
        # Trailing 30-day peak for drawdown
        lb = max(0, s - 30)
        peak = float(np.max(spot_eval[lb:s + 1])) if s > 0 else float(spot_eval[0])
        win_dd[w] = max(0.0, (peak - spot_eval[s]) / peak) if peak > 0 else 0.0
        win_sig[w] = float(np.sqrt(np.sum(sigma_eval[s:e] ** 2)))
        # Carry cost: mean |rate diff| over window, times h/252, fraction scale
        win_carry[w] = float(np.mean(np.abs(rd_eval_pct[s:e])) / 100.0 * H / 252.0)
        win_start_dates.append(str(r_eval.index[s].date()))
    return win_ret, win_dd, win_sig, win_carry, win_start_dates

def policy_pnl(hr_vec, win_ret, win_carry, tau_bps=TURNOVER_TC_BPS):
    """Per-window PnL for a given hedge-ratio vector.
    First-window turnover is relative to an assumed initial ratio of 0.5
    (matches the static-50% starting position)."""
    prev = 0.5
    tc = np.abs(np.diff(np.concatenate([[prev], hr_vec]))) * (tau_bps / 10000.0)
    return win_ret * (1.0 - hr_vec) - hr_vec * win_carry - tc

def trigger_fires(win_dd, win_sig, k):
    """Policy D trigger series: 1 if drawdown exceeds k*cum-sigma, else 0."""
    return (win_dd > float(k) * win_sig).astype(float)

# ============================================================
# MAIN
# ============================================================
def main():
    print("=" * 72)
    print("run_egarch.py  —  EGARCH fitting and Policy A/B/D evaluation")
    print("=" * 72)

    eur_per_gbp, logr, rd_pct = load_data()

    # --- Partition sample ---
    r_train = logr.loc[TRAIN_START:TRAIN_END]
    rd_train = rd_pct.loc[TRAIN_START:TRAIN_END]
    r_eval  = logr.loc[EVAL_START:EVAL_END]
    rd_eval = rd_pct.loc[EVAL_START:EVAL_END]
    spot_eval = eur_per_gbp.loc[EVAL_START:EVAL_END].values[:len(r_eval)]
    rd_eval_pct = rd_eval.values[:len(r_eval)]

    n_train = len(r_train); n_eval = len(r_eval); H = WINDOW_HORIZON_DAYS
    print(f"\nTraining:  {n_train} obs  [{r_train.index[0].date()} -> {r_train.index[-1].date()}]")
    print(f"Eval:      {n_eval} obs  [{r_eval.index[0].date()} -> {r_eval.index[-1].date()}]")
    print(f"           Non-overlapping {H}-day windows: {n_eval // H}")

    # --- EGARCH fit ---
    res = fit_egarch_and_diagnose(r_train, rd_train)
    p = res.params
    egarch_params = {
        "mu": float(p["Const"]), "delta": float(p["rd"]),
        "omega": float(p["omega"]), "alpha": float(p["alpha[1]"]),
        "gamma": float(p["gamma[1]"]), "beta": float(p["beta[1]"]),
        "nu": float(p["nu"]),
    }
    egarch_se = {k: float(res.std_err[v]) for k, v in
                 [("mu","Const"),("delta","rd"),("omega","omega"),
                  ("alpha","alpha[1]"),("gamma","gamma[1]"),
                  ("beta","beta[1]"),("nu","nu")]}
    egarch_pv = {k: float(res.pvalues[v]) for k, v in
                 [("mu","Const"),("delta","rd"),("omega","omega"),
                  ("alpha","alpha[1]"),("gamma","gamma[1]"),
                  ("beta","beta[1]"),("nu","nu")]}
    egarch_fit = {"loglik": float(res.loglikelihood),
                  "aic": float(res.aic), "bic": float(res.bic),
                  "n_obs": int(res.nobs), "k_params": int(len(res.params))}
    # --- Model comparison (BIC) ---
    cmp = compare_models(r_train, rd_train)
    bic_comp = {
        "egarch": {"loglik": egarch_fit["loglik"], "bic": egarch_fit["bic"]},
        "garch":  {**cmp["garch"],
                   "dBIC": cmp["garch"]["bic"] - egarch_fit["bic"]},
        "gjr":    {**cmp["gjr"],
                   "dBIC": cmp["gjr"]["bic"] - egarch_fit["bic"]},
    }
    print(f"\nBIC:  EGARCH={egarch_fit['bic']:.2f}  "
          f"GARCH={cmp['garch']['bic']:.2f} (ΔBIC={bic_comp['garch']['dBIC']:+.2f})  "
          f"GJR={cmp['gjr']['bic']:.2f} (ΔBIC={bic_comp['gjr']['dBIC']:+.2f})")

    # --- Residual diagnostics ---
    z = res.std_resid.values
    z2 = z ** 2
    lb_z  = {f"Q{L}": ljung_box(z, L)  for L in (10, 20)}
    lb_z2 = {f"Q{L}": ljung_box(z2, L) for L in (10, 20)}
    print(f"\nLjung-Box on standardised residuals:")
    for L in (10, 20):
        Q, pv = lb_z[f"Q{L}"]; print(f"  Q({L}) on z   = {Q:.3f}   p = {pv:.4f}")
    for L in (10, 20):
        Q, pv = lb_z2[f"Q{L}"]; print(f"  Q({L}) on z^2 = {Q:.3f}   p = {pv:.4f}")

    # --- One-step-ahead sigma over eval ---
    sigma_eval = forecast_sigma_eval(res, r_train, rd_train, r_eval, rd_eval_pct)
    print(f"\nSigma (eval): mean={sigma_eval.mean():.6f}  "
          f"min={sigma_eval.min():.6f}  max={sigma_eval.max():.6f}")

    # --- Diebold-Mariano vs constant variance (QLIKE) ---
    sigma2_const = float(np.var(r_train.values, ddof=1))
    proxy = r_eval.values ** 2
    dm_stat, dm_p = dm_test_qlike(sigma_eval ** 2, sigma2_const, proxy)
    print(f"DM (QLIKE, one-step ahead):  DM-HLN = {dm_stat:.3f}   p = {dm_p:.4g}")

    # --- Per-window quantities ---
    win_ret, win_dd, win_sig, win_carry, win_dates = per_window_quantities(
        r_eval, spot_eval, sigma_eval, rd_eval_pct, H)
    nw = len(win_ret)
    print(f"\n{nw} non-overlapping {H}-day windows constructed.")
    print(f"Mean carry cost per window: {win_carry.mean()*10000:+.3f} bps")

    # --- Policy A (static 50%) ---
    hr_A = np.full(nw, 0.5)
    pnl_A = policy_pnl(hr_A, win_ret, win_carry)
    # --- Policy B (naive 100%) ---
    hr_B = np.full(nw, 1.0)
    pnl_B = policy_pnl(hr_B, win_ret, win_carry)
    # --- Unhedged reference for HE ---
    hr_U = np.zeros(nw)
    pnl_U = policy_pnl(hr_U, win_ret, win_carry)

    es_A = es95(pnl_A); he_A = hedging_effectiveness(pnl_A, pnl_U); mu_A = float(pnl_A.mean())
    es_B = es95(pnl_B); he_B = hedging_effectiveness(pnl_B, pnl_U); mu_B = float(pnl_B.mean())
    sr_A = sharpe_ann(pnl_A); sr_B = sharpe_ann(pnl_B)

    print(f"\nPolicy A (static 50%):  ES={es_A*10000:7.2f} bps   HE={he_A:.4f}   "
          f"mean PnL={mu_A*10000:+.2f} bps/win   SR={sr_A:+.3f}")
    print(f"Policy B (naive 100%):  ES={es_B*10000:7.2f} bps   HE={he_B:.4f}   "
          f"mean PnL={mu_B*10000:+.2f} bps/win   SR={sr_B:+.3f}")

    # --- Policy D: grid over k ---
    print(f"\nPolicy D grid across k ∈ {{{K_GRID[0]}, ..., {K_GRID[-1]}}}:")
    print(f"  {'k':>5}  {'ES bps':>9}  {'dES%':>8}  {'HE':>7}  "
          f"{'fires':>6}  {'meanPnL':>9}  {'SR':>7}  {'TC':>6}")
    d_grid = []
    pnl_D_by_k = {}
    fires_by_k = {}
    for k in K_GRID:
        fires = trigger_fires(win_dd, win_sig, k)
        pnl_d = policy_pnl(fires, win_ret, win_carry)
        pnl_D_by_k[float(k)] = pnl_d
        fires_by_k[float(k)] = fires
        turn_cost = TURNOVER_TC_BPS * float(np.mean(np.abs(np.diff(np.concatenate([[0.5], fires])))))
        row = {
            "k":              float(k),
            "es_bps":         es95(pnl_d) * 10000,
            "dES_vs_A_pct":   (es_A - es95(pnl_d)) / es_A * 100 if es_A > 0 else 0.0,
            "dES_vs_B_pct":   (es_B - es95(pnl_d)) / es_B * 100 if es_B > 0 else 0.0,
            "he":             hedging_effectiveness(pnl_d, pnl_U),
            "mean_pnl_bps":   float(pnl_d.mean() * 10000),
            "sharpe_ann":     sharpe_ann(pnl_d),
            "n_fires":        int(fires.sum()),
            "fire_frac":      float(fires.mean()),
            "turnover_cost_bps": turn_cost,
        }
        d_grid.append(row)
        print(f"  {k:>5.2f}  {row['es_bps']:>9.2f}  {row['dES_vs_A_pct']:>+8.2f}  "
              f"{row['he']:>7.4f}  {row['n_fires']:>6d}  "
              f"{row['mean_pnl_bps']:>+9.2f}  {row['sharpe_ann']:>+7.3f}  "
              f"{row['turnover_cost_bps']:>6.2f}")

    best_d = min(d_grid, key=lambda r: r["es_bps"])
    best_k = best_d["k"]
    pnl_D = pnl_D_by_k[best_k]
    es_D = es95(pnl_D); he_D = hedging_effectiveness(pnl_D, pnl_U)
    mu_D = float(pnl_D.mean()); sr_D = sharpe_ann(pnl_D)
    print(f"\nBest Policy D: k = {best_k}   ES = {es_D*10000:.2f} bps   "
          f"dES_vs_A = {best_d['dES_vs_A_pct']:+.2f}%   dES_vs_B = {best_d['dES_vs_B_pct']:+.2f}%")

    # --- Subperiod analysis for Policies A, B, D(best) ---
    win_ts = pd.to_datetime(win_dates)
    mask_s1 = win_ts < pd.Timestamp(SUB1_END)
    mask_s2 = (win_ts >= pd.Timestamp(SUB1_END)) & (win_ts < pd.Timestamp(SUB2_END))
    mask_s3 = win_ts >= pd.Timestamp(SUB2_END)

    def sub_stats(mask, name):
        n = int(mask.sum())
        if n < 10:
            return {"name": name, "n_windows": n, "insufficient": True}
        return {
            "name":          name,
            "n_windows":     n,
            "es_A_bps":      es95(pnl_A[mask]) * 10000,
            "es_B_bps":      es95(pnl_B[mask]) * 10000,
            "es_D_bps":      es95(pnl_D[mask]) * 10000,
            "dED_vs_A_pct":  (es95(pnl_A[mask]) - es95(pnl_D[mask])) / es95(pnl_A[mask]) * 100
                             if es95(pnl_A[mask]) > 0 else 0,
            "dED_vs_B_pct":  (es95(pnl_B[mask]) - es95(pnl_D[mask])) / es95(pnl_B[mask]) * 100
                             if es95(pnl_B[mask]) > 0 else 0,
            "mu_A_bps":      float(pnl_A[mask].mean() * 10000),
            "mu_B_bps":      float(pnl_B[mask].mean() * 10000),
            "mu_D_bps":      float(pnl_D[mask].mean() * 10000),
        }
    subperiods = {
        "sub1_brexit_to_covid":    sub_stats(mask_s1, "Sub 1 (Brexit->COVID)"),
        "sub2_covid_to_minibudget": sub_stats(mask_s2, "Sub 2 (COVID->mini-budget)"),
        "sub3_post_saccr":         sub_stats(mask_s3, "Sub 3 (post-SA-CCR)"),
    }
    print(f"\nSubperiod breakdown:")
    for key, s in subperiods.items():
        if s.get("insufficient"):
            print(f"  {s['name']}: n={s['n_windows']} (insufficient)"); continue
        print(f"  {s['name']:32s}  n={s['n_windows']:>3d}  "
              f"ES_A={s['es_A_bps']:>6.1f}  ES_D={s['es_D_bps']:>6.1f}  "
              f"ΔD-vs-A={s['dED_vs_A_pct']:>+6.2f}%  ΔD-vs-B={s['dED_vs_B_pct']:>+6.2f}%")

    # --- Trailing-RV quartiles ---
    full_r = logr.loc[:EVAL_END]
    eval_start_loc = full_r.index.get_loc(r_eval.index[0])
    trail_rv = np.zeros(nw)
    for w in range(nw):
        idx = eval_start_loc + w * H
        lb = max(0, idx - 60)
        trail_rv[w] = float(np.std(full_r.values[lb:idx], ddof=1) * np.sqrt(252) * 100)
    q_edges = np.percentile(trail_rv, [0, 25, 50, 75, 100])
    quartiles = []
    for q in range(4):
        lo, hi = q_edges[q], q_edges[q + 1]
        mask = ((trail_rv >= lo) & (trail_rv <= hi)) if q == 3 \
               else ((trail_rv >= lo) & (trail_rv < hi))
        n_q = int(mask.sum())
        if n_q < 5: continue
        esA_q = es95(pnl_A[mask]); esD_q = es95(pnl_D[mask])
        quartiles.append({
            "quartile": q + 1,
            "rv_lo_pct": float(lo), "rv_hi_pct": float(hi),
            "n": n_q,
            "es_A_bps": esA_q * 10000, "es_D_bps": esD_q * 10000,
            "dED_vs_A_pct": (esA_q - esD_q) / esA_q * 100 if esA_q > 0 else 0.0,
            "mu_D_bps": float(pnl_D[mask].mean() * 10000),
        })

    # --- Transaction-cost sensitivity on Policy D ---
    tc_sens = {}
    for tau_alt in [2.0, 5.0, 10.0]:
        fires = fires_by_k[best_k]
        tc = np.abs(np.diff(np.concatenate([[0.5], fires]))) * (tau_alt / 10000.0)
        pnl_alt = win_ret * (1 - fires) - fires * win_carry - tc
        tc_sens[f"tau_{int(tau_alt)}bps"] = {
            "es_bps": es95(pnl_alt) * 10000,
            "dES_vs_A_pct": (es_A - es95(pnl_alt)) / es_A * 100 if es_A > 0 else 0.0,
            "dES_vs_B_pct": (es_B - es95(pnl_alt)) / es_B * 100 if es_B > 0 else 0.0,
        }

    # --- Structural-break tests ---
    full_for_chow = logr.loc["2000-01-01":].values
    full_idx      = logr.loc["2000-01-01":].index
    break_results = {}
    for label, date_str in BREAK_DATES:
        tgt = pd.Timestamp(date_str)
        ib = int(full_idx.get_indexer([tgt], method="nearest")[0])
        ch = chow_variance_test(full_for_chow, ib)
        if ch is not None:
            break_results[label.lower().replace(" ", "_").replace("-", "_")] = {
                "date": date_str, "break_idx": ib, **ch
            }
            print(f"  Chow variance break at {label} ({date_str}):  "
                  f"F={ch['F']:.3f}  p={ch['p']:.2e}  "
                  f"var_before={ch['var_before']:.6f}  var_after={ch['var_after']:.6f}")

    # --- Break-search grid (monthly candidates between 2002 and 2022) ---
    print(f"\nGrid search for data-optimal variance break (monthly, 2002-2022)...")
    cand = pd.date_range("2002-01-01", "2022-12-31", freq="MS")
    grid_F = []
    for dt in cand:
        if dt <= full_idx[50] or dt >= full_idx[-50]:
            continue
        ib = int(full_idx.get_indexer([dt], method="nearest")[0])
        ch = chow_variance_test(full_for_chow, ib)
        if ch: grid_F.append({"date": str(dt.date()), "F": ch["F"], "p": ch["p"], "idx": ib})
    grid_F_sorted = sorted(grid_F, key=lambda r: -r["F"])
    best_break = grid_F_sorted[0] if grid_F_sorted else None
    if best_break:
        print(f"  Data-optimal break: {best_break['date']}  F={best_break['F']:.3f}  p={best_break['p']:.2e}")

    # --- Persist per-window PnL vectors (every k value, plus A and B) ---
    pnl_df = pd.DataFrame({
        "window_start": win_dates,
        "win_ret": win_ret,
        "win_dd": win_dd,
        "win_sig": win_sig,
        "win_carry": win_carry,
        "win_trail_rv_pct": trail_rv,
        "pnl_A": pnl_A,
        "pnl_B": pnl_B,
        "pnl_U_unhedged": pnl_U,
    })
    for k in K_GRID:
        pnl_df[f"pnl_D_k{int(k*100):03d}"] = pnl_D_by_k[float(k)]
        pnl_df[f"fires_k{int(k*100):03d}"] = fires_by_k[float(k)]
    pnl_df["pnl_D_best"] = pnl_D
    pnl_df.to_csv(RESULTS_DIR / "window_pnl.csv", index=False)
    print(f"\nSaved per-window PnL vectors to {RESULTS_DIR}/window_pnl.csv")

    # --- Assemble master results JSON ---
    out = {
        "config": {
            "seed": SEED, "window_horizon_days": H, "tau_bps": TURNOVER_TC_BPS,
            "train_range": [TRAIN_START, TRAIN_END],
            "eval_range":  [EVAL_START, EVAL_END],
            "subperiod_ends": [SUB1_END, SUB2_END],
            "k_grid": [float(k) for k in K_GRID],
        },
        "sample": {
            "n_train": n_train, "n_eval": n_eval, "n_windows": nw,
            "mean_carry_bps": float(win_carry.mean() * 10000),
        },
        "egarch_fit": {
            "params": egarch_params, "se": egarch_se, "pvalues": egarch_pv,
            "stats": egarch_fit,
        },
        "model_comparison_bic": bic_comp,
        "residual_diagnostics": {
            "lb_z":  {f"Q{L}": {"stat": lb_z[f"Q{L}"][0],  "p": lb_z[f"Q{L}"][1]}  for L in (10,20)},
            "lb_z2": {f"Q{L}": {"stat": lb_z2[f"Q{L}"][0], "p": lb_z2[f"Q{L}"][1]} for L in (10,20)},
        },
        "diebold_mariano": {"statistic": dm_stat, "p_value": dm_p,
                            "loss_function": "QLIKE",
                            "benchmark": "training-sample constant variance"},
        "policies": {
            "A_static_50pct": {"es_bps": es_A * 10000, "he": he_A,
                               "mean_pnl_bps": mu_A * 10000,
                               "sharpe_ann": sr_A, "turnover_cost_bps": 0.0},
            "B_naive_100pct": {"es_bps": es_B * 10000, "he": he_B,
                               "mean_pnl_bps": mu_B * 10000,
                               "sharpe_ann": sr_B, "turnover_cost_bps": 0.0,
                               "dES_vs_A_pct": (es_A - es_B) / es_A * 100 if es_A > 0 else 0},
            "D_best": {**best_d, "es_bps_dec": es_D, "mu_D_bps_dec": mu_D,
                       "sharpe_ann": sr_D},
        },
        "policy_d_grid": d_grid,
        "subperiods_abd": subperiods,
        "trailing_rv_quartiles_ad": quartiles,
        "tc_sensitivity_d": tc_sens,
        "structural_breaks_chow": break_results,
        "break_search_grid_top5": grid_F_sorted[:5] if grid_F_sorted else None,
        "break_search_data_optimal": best_break,
    }

    out_path = RESULTS_DIR / "results_egarch.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2, default=str)
    print(f"\nSaved {out_path}")

    # --- Figures ---
    generate_figures(eur_per_gbp, r_eval, sigma_eval, pnl_A, pnl_B, pnl_D,
                     es_A, es_B, es_D, best_k, d_grid)

    print("\n" + "=" * 72)
    print("run_egarch.py COMPLETE")
    print("=" * 72)
    return out


# ============================================================
# Figures
# ============================================================
def generate_figures(eur_per_gbp, r_eval, sigma_eval, pnl_A, pnl_B, pnl_D,
                     es_A, es_B, es_D, best_k, d_grid):
    plt.rcParams.update({"font.size": 10, "figure.dpi": 110})

    # fig1: spot price history with break markers and subperiod shading
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(eur_per_gbp.index, eur_per_gbp.values, lw=0.8, color="#1f3b64")
    ylim = ax.get_ylim()
    for label, d in BREAK_DATES:
        ax.axvline(pd.Timestamp(d), color="#c62828", ls="--", lw=0.9, alpha=0.7)
        ax.annotate(label, xy=(pd.Timestamp(d), ylim[1] * 0.97),
                    rotation=90, fontsize=8, ha="right", va="top",
                    color="#c62828", alpha=0.85)
    ax.axvspan(pd.Timestamp(EVAL_START), pd.Timestamp(SUB1_END), alpha=0.07, color="#2ca02c")
    ax.axvspan(pd.Timestamp(SUB1_END), pd.Timestamp(SUB2_END), alpha=0.07, color="#ff7f0e")
    ax.axvspan(pd.Timestamp(SUB2_END), pd.Timestamp(EVAL_END), alpha=0.07, color="#9467bd")
    ax.set_xlabel("Date"); ax.set_ylabel("EUR per GBP")
    ax.set_title("Daily GBP/EUR spot rate, 1999–2025")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig1_spot_price.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved fig1_spot_price.png")

    # fig3: sigma forecast over eval
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ann_vol = sigma_eval * np.sqrt(252) * 100
    ax.plot(r_eval.index, ann_vol, lw=0.8, color="#1f3b64")
    for label, d in BREAK_DATES:
        if pd.Timestamp(EVAL_START) <= pd.Timestamp(d) <= pd.Timestamp(EVAL_END):
            ax.axvline(pd.Timestamp(d), color="#c62828", ls="--", lw=0.8, alpha=0.6)
    ax.axvspan(pd.Timestamp(EVAL_START), pd.Timestamp(SUB1_END), alpha=0.07, color="#2ca02c")
    ax.axvspan(pd.Timestamp(SUB1_END), pd.Timestamp(SUB2_END), alpha=0.07, color="#ff7f0e")
    ax.axvspan(pd.Timestamp(SUB2_END), pd.Timestamp(EVAL_END), alpha=0.07, color="#9467bd")
    ax.set_xlabel("Date"); ax.set_ylabel("Annualised volatility (%)")
    ax.set_title("EGARCH one-step-ahead conditional volatility, 2016–2025")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig3_sigma.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved fig3_sigma.png")

    # fig4: PnL histograms for A, B, D-best
    fig, ax = plt.subplots(figsize=(9.5, 4.5))
    bins = np.linspace(min(pnl_A.min(), pnl_B.min(), pnl_D.min()) * 10000,
                       max(pnl_A.max(), pnl_B.max(), pnl_D.max()) * 10000, 40)
    ax.hist(pnl_A * 10000, bins=bins, alpha=0.45, label="Policy A (static 50%)", color="#4a86c6")
    ax.hist(pnl_B * 10000, bins=bins, alpha=0.45, label="Policy B (naive 100%)", color="#5aa469")
    ax.hist(pnl_D * 10000, bins=bins, alpha=0.45, label=f"Policy D (k={best_k})", color="#c67a4a")
    ax.axvline(-es_A * 10000, ls="--", color="#1f3b64", lw=1, label=f"ES_A = {es_A*10000:.1f} bps")
    ax.axvline(-es_B * 10000, ls="--", color="#2a6a3a", lw=1, label=f"ES_B = {es_B*10000:.1f} bps")
    ax.axvline(-es_D * 10000, ls="--", color="#c25a1a", lw=1, label=f"ES_D = {es_D*10000:.1f} bps")
    ax.set_xlabel("Window P&L (bps)"); ax.set_ylabel("Number of windows")
    ax.set_title("Policy A / B / D P&L distributions, 239 evaluation windows")
    ax.legend(fontsize=9, loc="upper left"); ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig4_pnl_distribution.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved fig4_pnl_distribution.png")

    # fig5: k-sweep
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ks = [r["k"] for r in d_grid]
    es = [r["es_bps"] for r in d_grid]
    ax.plot(ks, es, "o-", color="#1f3b64", markersize=6)
    ax.axhline(es_A * 10000, ls="--", color="#1f77b4", label=f"Policy A ES = {es_A*10000:.1f} bps")
    ax.axhline(es_B * 10000, ls="--", color="#2ca02c", label=f"Policy B ES = {es_B*10000:.1f} bps")
    ax.axvline(best_k, ls=":", color="#c67a4a", alpha=0.7, label=f"Best k = {best_k}")
    ax.set_xlabel("Threshold k"); ax.set_ylabel("ES95 (bps per window)")
    ax.set_title("Policy D Expected Shortfall across threshold grid")
    ax.legend(fontsize=9); ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig5_k_sweep.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved fig5_k_sweep.png")


if __name__ == "__main__":
    main()
