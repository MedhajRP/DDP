"""Pre-written analysis for the Phase-2 confirmatory experiment (PHASE2_PROTOCOL.md).

This script is committed BEFORE any Phase-2 run, so the analysis cannot be changed after the
results are seen. It does exactly what sections 4-6 of the protocol say:

  input     : exactly 480 run records, one for each registered (problem, model, seed) with
              noise sym10 and incumbent mu_obs. The script stops with an error, and gives no
              result, if a record is missing, a key is duplicated, a setting is not registered,
              a run has no regret and no recorded failure, or a diagnostic is missing.
  primary   : 4 exact two-sided sign tests (VI-t vs GP and Laplace-t vs GP, on Branin and Camel,
              10% symmetric contamination, mu_obs incumbent), Holm over the 4 at alpha = 0.05
  estimand  : theta = P(d_s < -1e-12 | |d_s| > 1e-12). |d_s| <= 1e-12 is a tie and is dropped
              from the sign test (the count is reported), so theta depends on this tolerance.
  failures  : a run with a recorded failure (column 'failed' not empty) counts as a LOSS for that
              method: d_s = +inf if the robust run failed, -inf if the GP run failed, a tie if
              both failed. Failed runs are never re-run with other seeds. A missing record is
              not a failure: it stops the analysis.
  effect    : win rate with an exact 95% interval, median paired difference with a 95%
              percentile-bootstrap interval. Both intervals are marginal (per test, not
              adjusted for the 4 tests); only the Holm p-values control the family-wise error.
  secondary : Wilcoxon signed-rank p (descriptive only, finite non-tied d_s only), 90th-percentile
              regret with failed runs as +inf, loss rate, and the primary test repeated without
              'unreliable' runs (sensitivity only)

Infinite values:
  - median of d_s: the usual median. If the two middle values are -inf and +inf it is undefined
    and reported as NaN.
  - bootstrap interval: order statistics of the 10,000 bootstrap medians (no interpolation). If the
    point median or any bootstrap median is undefined, the interval is reported as NaN and the
    number of undefined bootstrap medians is reported.
  - 90th-percentile regret: order statistic (no interpolation) with failed runs as +inf, so it is
    +inf when more than 10% of the runs of that method failed.

Usage:
  py phase2_analysis.py                       # Phase-2 results: results/bo_final_phase2.csv
  py phase2_analysis.py --dry-run             # checks the code on the Phase-1 file (seeds 0-19);
                                              # prints only, writes nothing
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
NOISE, INCUMBENT, ALPHA, TIE_TOL = "sym10", "mu_obs", 0.05, 1e-12
PROBLEMS = ("branin", "camel")
MODELS = ("GP", "Laplace-t", "VI-t")
TESTS = [("H1", "branin", "VI-t"), ("H1", "camel", "VI-t"),
         ("H2", "branin", "Laplace-t"), ("H2", "camel", "Laplace-t")]
PHASE2_SEEDS = list(range(100, 180))
N_RECORDS = len(PROBLEMS) * len(MODELS) * len(PHASE2_SEEDS)   # 480
KEY = ["problem", "noise", "model", "incumbent", "seed"]
FLAGS = ("none", "caution", "unreliable")
# diagnostics that every run that did not fail must have (PHASE2_PROTOCOL.md section 8)
DIAGNOSTICS = {"GP": [], "Laplace-t": ["n_fallback", "min_eig_B"],
               "VI-t": ["n_vi_not_converged", "n_vi_elbo_decrease"]}
N_BOOT, BOOT_SEED = 10_000, 20261211


class DataError(ValueError):
    """The input is not the registered Phase-2 data set; no result is computed."""


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def validate(df, seeds, check_diagnostics=True):
    """Check that df is exactly the registered data set. Raises DataError otherwise."""
    need = KEY + ["regret"]
    if check_diagnostics:
        need += ["reliability_flag"] + sorted({c for cols in DIAGNOSTICS.values() for c in cols})
    absent = [c for c in need if c not in df.columns]
    if absent:
        raise DataError(f"missing columns: {absent}")
    df = df.copy()
    if df["seed"].isna().any() or not np.all(np.mod(df["seed"].astype(float), 1) == 0):
        raise DataError("seed column has missing or non-integer values")
    df["seed"] = df["seed"].astype(int)

    bad = (~df.problem.isin(PROBLEMS) | (df.noise != NOISE) | ~df.model.isin(MODELS)
           | (df.incumbent != INCUMBENT) | ~df.seed.isin(seeds))
    if bad.any():
        raise DataError(f"{int(bad.sum())} records with unregistered settings, e.g. "
                        f"{df.loc[bad, KEY].iloc[0].to_dict()}")
    dup = df.duplicated(KEY, keep=False)
    if dup.any():
        raise DataError(f"{int(dup.sum())} records with a duplicated key, e.g. "
                        f"{df.loc[dup, KEY].iloc[0].to_dict()}")
    have = set(map(tuple, df[["problem", "model", "seed"]].itertuples(index=False)))
    missing = [(p, m, s) for p in PROBLEMS for m in MODELS for s in seeds if (p, m, s) not in have]
    if missing:
        raise DataError(f"{len(missing)} registered records are missing, e.g. {missing[0]}")
    expected = len(PROBLEMS) * len(MODELS) * len(seeds)
    if len(df) != expected:
        raise DataError(f"{len(df)} records, expected exactly {expected}")

    failed = df["failed"].fillna("").astype(str).str.strip().ne("") if "failed" in df \
        else pd.Series(False, index=df.index)
    df["failed_run"] = failed
    regret = pd.to_numeric(df["regret"], errors="coerce")
    no_regret = ~failed & ~np.isfinite(regret)
    if no_regret.any():
        raise DataError(f"{int(no_regret.sum())} runs have no finite regret and no recorded "
                        f"failure, e.g. {df.loc[no_regret, KEY].iloc[0].to_dict()}")
    df["regret"] = regret.where(~failed, np.nan)

    if check_diagnostics:
        ok = ~failed
        flag_bad = ok & ~df["reliability_flag"].isin(FLAGS)
        if flag_bad.any():
            raise DataError(f"{int(flag_bad.sum())} runs without a valid reliability_flag, e.g. "
                            f"{df.loc[flag_bad, KEY].iloc[0].to_dict()}")
        for model, cols in DIAGNOSTICS.items():
            for c in cols:
                rows = ok & (df.model == model)
                v = pd.to_numeric(df.loc[rows, c], errors="coerce")
                if (~np.isfinite(v)).any():
                    raise DataError(f"{int((~np.isfinite(v)).sum())} {model} runs without the "
                                    f"diagnostic '{c}'")
    df["unreliable"] = df["reliability_flag"].eq("unreliable") if "reliability_flag" in df \
        else False
    return df


def paired_differences(df, problem, robust):
    """d_s = regret(robust, s) - regret(GP, s) with the failure rule of the protocol."""
    sub = df[df.problem == problem]
    a = sub[sub.model == robust].set_index("seed").sort_index()
    b = sub[sub.model == "GP"].set_index("seed").sort_index()
    seeds = a.index.to_numpy()
    fa, fb = a.failed_run.to_numpy(), b.failed_run.to_numpy()
    d = a.regret.to_numpy() - b.regret.to_numpy()
    d = np.where(fa & fb, 0.0, np.where(fa, np.inf, np.where(fb, -np.inf, d)))
    return seeds, d, int(fa.sum()), int(fb.sum())


def sign_test(d):
    """Exact two-sided sign test on the non-tied d_s. All ties: n = 0 and p = 1."""
    nz = d[np.abs(d) > TIE_TOL]
    wins = int((nz < 0).sum())
    p = binomtest(wins, len(nz), 0.5).pvalue if len(nz) else 1.0
    return wins, len(nz), len(d) - len(nz), p


def win_rate_ci(wins, n):
    """Exact (Clopper-Pearson) 95% interval for theta; marginal, not adjusted for 4 tests."""
    if n == 0:
        return np.nan, np.nan
    ci = binomtest(wins, n, 0.5).proportion_ci(0.95, method="exact")
    return float(ci.low), float(ci.high)


def medians(x):
    """Row-wise median of a 2-D array that may contain +-inf. NaN where it is undefined
    (two middle values -inf and +inf)."""
    x = np.sort(x, axis=-1)
    n = x.shape[-1]
    if n % 2:
        return x[..., n // 2]
    lo, hi = x[..., n // 2 - 1], x[..., n // 2]
    with np.errstate(invalid="ignore"):
        return np.where(lo == hi, lo, (lo + hi) / 2)


def boot_median_ci(d, rng):
    """Median of d_s and a 95% percentile-bootstrap interval (marginal). Failed runs enter as
    +inf / -inf. Returns (median, lo, hi, number of undefined bootstrap medians)."""
    med = float(medians(d[None, :])[0])
    idx = rng.integers(0, len(d), (N_BOOT, len(d)))
    meds = medians(d[idx])
    n_undef = int(np.isnan(meds).sum())
    if np.isnan(med) or n_undef:
        return med, np.nan, np.nan, n_undef
    lo, hi = np.quantile(meds, [0.025, 0.975], method="inverted_cdf")
    return med, float(lo), float(hi), 0


def q90(regret, failed):
    """90th-percentile regret with failed runs as +inf (order statistic, no interpolation)."""
    r = np.where(failed, np.inf, regret)
    return float(np.quantile(r, 0.9, method="inverted_cdf"))


def analyse(df, expected_seeds, check_diagnostics=True):
    df = validate(df, expected_seeds, check_diagnostics)
    rng = np.random.default_rng(BOOT_SEED)
    rows = []
    for hyp, problem, robust in TESTS:
        seeds, d, fa, fb = paired_differences(df, problem, robust)
        wins, n_used, ties, p = sign_test(d)
        med, lo, hi, n_undef = boot_median_ci(d, rng)
        w_lo, w_hi = win_rate_ci(wins, n_used)
        fin = d[np.isfinite(d) & (np.abs(d) > TIE_TOL)]
        p_w = wilcoxon(fin).pvalue if len(fin) > 0 else np.nan
        # sensitivity: drop seeds where either run is 'unreliable'
        sub = df[df.problem == problem]
        bad = set(sub[sub.unreliable & sub.model.isin([robust, "GP"])].seed)
        keep = np.array([s not in bad for s in seeds])
        w2, n2, t2, p2 = sign_test(d[keep])
        r_a = sub[sub.model == robust]
        r_b = sub[sub.model == "GP"]
        rows.append(dict(hypothesis=hyp, problem=problem, robust=robust, seeds=len(seeds),
                         failed_robust=fa, failed_gp=fb, ties=ties,
                         n_used=n_used, robust_wins=wins, win_rate=wins / n_used if n_used else np.nan,
                         win_ci_lo=w_lo, win_ci_hi=w_hi,
                         p_sign=p, median_d=med, ci_lo=lo, ci_hi=hi, boot_undefined=n_undef,
                         loss_rate=float(np.mean(d > TIE_TOL)),
                         q90_robust=q90(r_a.regret.to_numpy(), r_a.failed_run.to_numpy()),
                         q90_gp=q90(r_b.regret.to_numpy(), r_b.failed_run.to_numpy()),
                         p_wilcoxon_descriptive=p_w, wilcoxon_n=len(fin),
                         unreliable_seeds_dropped=int((~keep).sum()),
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
        df = df[(df.noise == NOISE) & (df.incumbent == INCUMBENT)]
        res = analyse(df, list(range(20)), check_diagnostics=False)
        print("DRY RUN on the Phase-1 file (seeds 0-19). This only checks that the code works.")
        print("The Phase-1 file has no per-fit diagnostics, so the diagnostics check is skipped here.")
        print("It is NOT a Phase-2 result and nothing is written.\n")
        print(res.round(4).to_string(index=False))
        return
    df = pd.read_csv(a.input, float_precision="round_trip")
    try:
        res = analyse(df, PHASE2_SEEDS)
    except DataError as e:
        raise SystemExit(f"phase2_analysis: input rejected, no result computed: {e}")
    res.to_csv(os.path.join(HERE, "results", "phase2_primary.csv"), index=False)
    print(res.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
