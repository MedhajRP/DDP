"""Pre-written analysis for the Phase-2 confirmatory experiment (PHASE2_PROTOCOL.md).

This script is committed BEFORE any Phase-2 run, so the analysis cannot be changed after the
results are seen. It does exactly what sections 4-7 of the protocol say:

  primary   : 4 exact two-sided sign tests (VI-t vs GP and Laplace-t vs GP, on Branin and Camel,
              10% symmetric contamination, mu_obs incumbent), Holm over the 4 at alpha = 0.05
  ties      : |d_s| <= 1e-12 is a tie and is dropped from the sign test (the count is reported)
  failures  : a run that failed (column 'failed' not empty, or non-finite regret) counts as a
              LOSS for that method: d_s = +inf if the robust run failed, -inf if the GP run
              failed, a tie if both failed. Failed runs are never re-run with other seeds.
  effect    : win rate with an exact 95% interval, median paired difference with a 95% percentile-bootstrap interval
  secondary : Wilcoxon signed-rank p (descriptive only), 90th-percentile regret, loss rate,
              and the primary test repeated without 'unreliable' runs (sensitivity only)

Usage:
  py phase2_analysis.py                       # Phase-2 results: results/bo_final_phase2.csv
  py phase2_analysis.py --dry-run             # checks the code on the Phase-1 file (seeds 0-19);
                                              # prints only, writes nothing, NOT a Phase-2 result
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
NOISE, INCUMBENT, ALPHA, TIE_TOL = "sym10", "mu_obs", 0.05, 1e-12
TESTS = [("H1", "branin", "VI-t"), ("H1", "camel", "VI-t"),
         ("H2", "branin", "Laplace-t"), ("H2", "camel", "Laplace-t")]
PHASE2_SEEDS = list(range(100, 180))
N_BOOT, BOOT_SEED = 10_000, 20261211


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def paired_differences(df, problem, robust):
    """d_s = regret(robust, s) - regret(GP, s) with the failure rule of the protocol."""
    sub = df[(df.problem == problem) & (df.noise == NOISE) & (df.incumbent == INCUMBENT)]
    a = sub[sub.model == robust].set_index("seed")
    b = sub[sub.model == "GP"].set_index("seed")
    seeds = sorted(set(a.index) | set(b.index))
    d, n_fail_a, n_fail_b = [], 0, 0
    for s in seeds:
        fa = s not in a.index or bool(a.loc[s, "failed_run"])
        fb = s not in b.index or bool(b.loc[s, "failed_run"])
        n_fail_a += fa
        n_fail_b += fb
        if fa and fb:
            d.append(0.0)
        elif fa:
            d.append(np.inf)
        elif fb:
            d.append(-np.inf)
        else:
            d.append(a.loc[s, "regret"] - b.loc[s, "regret"])
    return np.array(seeds), np.array(d), n_fail_a, n_fail_b


def sign_test(d):
    nz = d[np.abs(d) > TIE_TOL]
    wins = int((nz < 0).sum())
    p = binomtest(wins, len(nz), 0.5).pvalue if len(nz) else 1.0
    return wins, len(nz), len(d) - len(nz), p


def win_rate_ci(wins, n):
    """Exact (Clopper-Pearson) 95% interval for theta = P(robust wins a non-tied seed)."""
    if n == 0:
        return np.nan, np.nan
    ci = binomtest(wins, n, 0.5).proportion_ci(0.95, method="exact")
    return float(ci.low), float(ci.high)


def boot_median_ci(d, rng):
    """Failed runs enter as +inf / -inf, so they count in the median like a very bad regret."""
    idx = rng.integers(0, len(d), (N_BOOT, len(d)))
    meds = np.median(d[idx], axis=1)
    return float(np.median(d)), float(np.quantile(meds, 0.025)), float(np.quantile(meds, 0.975))


def analyse(df, expected_seeds):
    df = df.copy()
    failed = df["failed"].notna() if "failed" in df else pd.Series(False, index=df.index)
    df["failed_run"] = failed | ~np.isfinite(df["regret"].astype(float))
    rel = df["reliability_flag"] if "reliability_flag" in df else pd.Series("none", index=df.index)
    df["unreliable"] = rel.eq("unreliable")
    rng = np.random.default_rng(BOOT_SEED)
    rows = []
    for hyp, problem, robust in TESTS:
        seeds, d, fa, fb = paired_differences(df, problem, robust)
        missing = sorted(set(expected_seeds) - set(seeds))
        wins, n_used, ties, p = sign_test(d)
        med, lo, hi = boot_median_ci(d, rng)
        w_lo, w_hi = win_rate_ci(wins, n_used)
        fin = d[np.isfinite(d) & (np.abs(d) > TIE_TOL)]
        p_w = wilcoxon(fin).pvalue if len(fin) > 0 else np.nan
        # sensitivity: drop seeds where either run is 'unreliable'
        sub = df[(df.problem == problem) & (df.noise == NOISE) & (df.incumbent == INCUMBENT)]
        bad = set(sub[sub.unreliable & sub.model.isin([robust, "GP"])].seed)
        keep = np.array([s not in bad for s in seeds])
        w2, n2, t2, p2 = sign_test(d[keep])
        r_a = df[(df.problem == problem) & (df.noise == NOISE) & (df.incumbent == INCUMBENT)
                 & (df.model == robust)].regret
        r_b = df[(df.problem == problem) & (df.noise == NOISE) & (df.incumbent == INCUMBENT)
                 & (df.model == "GP")].regret
        rows.append(dict(hypothesis=hyp, problem=problem, robust=robust, seeds=len(seeds),
                         missing_seeds=len(missing), failed_robust=fa, failed_gp=fb, ties=ties,
                         n_used=n_used, robust_wins=wins, win_rate=wins / n_used if n_used else np.nan,
                         win_ci_lo=w_lo, win_ci_hi=w_hi,
                         p_sign=p, median_d=med, ci_lo=lo, ci_hi=hi, loss_rate=float(np.mean(d > TIE_TOL)),
                         q90_robust=float(np.quantile(r_a, 0.9)), q90_gp=float(np.quantile(r_b, 0.9)),
                         p_wilcoxon_descriptive=p_w, unreliable_seeds_dropped=int((~keep).sum()),
                         p_sign_without_unreliable=p2))
    res = pd.DataFrame(rows)
    res["p_sign_holm"] = holm(res.p_sign)
    res["reject_H0"] = res.p_sign_holm < ALPHA
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=os.path.join(HERE, "results", "bo_final_phase2.csv"))
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    pd.set_option("display.width", 200)
    if a.dry_run:
        df = pd.read_csv(os.path.join(HERE, "results", "bo_final.csv"), float_precision="round_trip")
        res = analyse(df, list(range(20)))
        print("DRY RUN on the Phase-1 file (seeds 0-19). This only checks that the code works.")
        print("It is NOT a Phase-2 result and nothing is written.\n")
        print(res.round(4).to_string(index=False))
        return
    df = pd.read_csv(a.input, float_precision="round_trip")
    extra = sorted(set(df.seed) - set(PHASE2_SEEDS))
    if extra:
        raise SystemExit(f"input contains seeds outside the registered range 100-179: {extra[:5]}")
    res = analyse(df, PHASE2_SEEDS)
    res.to_csv(os.path.join(HERE, "results", "phase2_primary.csv"), index=False)
    print(res.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
