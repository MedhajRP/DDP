"""Pre-written analysis for the Phase-2 confirmatory experiment (PHASE2_PROTOCOL.md).

This script is committed BEFORE any Phase-2 run, so the analysis cannot be changed after the
results are seen. It does exactly what sections 4-6 of the protocol say. The record format is
PHASE2_SCHEMA.md; the registered jobs and the reliability rules are in phase2_registry.py, the
module that run_bo.py also uses to produce the records.

  input     : results/bo_final_phase2.csv, exactly 480 run records, one for each registered
              (problem, model, seed) with noise sym10, incumbent mu_obs and the 10 + 40 budget,
              and results/bo_curves_phase2.csv, the 41 per-fit rows of every successful run.
              The script stops with an error, and gives no result, if a record is missing, a key
              is duplicated, a setting is not registered, or a record breaks the schema: a status
              other than 'success' / 'failure', a failure without a failure_reason, a success
              with a failure_reason or without a finite nonnegative regret, a failure with a
              regret, any other result or diagnostics, a diagnostic count that is not an integer
              from 0 to 41, a value of a diagnostic that does not apply to the model, a
              reliability_flag that does not follow the thresholds of section 8, or run-level
              diagnostics that do not agree with the per-fit rows.
  primary   : 4 exact two-sided sign tests (VI-t vs GP and Laplace-t vs GP, on Branin and Camel,
              10% symmetric contamination, mu_obs incumbent), Holm over the 4 at alpha = 0.05
  estimand  : theta = P(d_s < -1e-12 | |d_s| > 1e-12). |d_s| <= 1e-12 is a tie and is dropped
              from the sign test (the count is reported), so theta depends on this tolerance.
  failures  : a run with status 'failure' (it raised an error; failure_reason says which) counts
              as a LOSS for that method: d_s = +inf if the robust run failed, -inf if the GP run
              failed, a tie if both failed. Failed runs are never re-run with other seeds. A
              missing record is not a failure: it stops the analysis.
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
                                              # and results/bo_curves_phase2.csv
  py phase2_analysis.py --dry-run             # checks the code on the Phase-1 file (seeds 0-19);
                                              # prints only, writes nothing
"""
import argparse
import math
import os

import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon

import phase2_registry as reg

HERE = os.path.dirname(os.path.abspath(__file__))
NOISE, INCUMBENT, ALPHA, TIE_TOL = reg.NOISE, reg.INCUMBENT, 0.05, 1e-12
PROBLEMS = reg.PROBLEMS
MODELS = ("GP", "Laplace-t", "VI-t")
TESTS = [("H1", "branin", "VI-t"), ("H1", "camel", "VI-t"),
         ("H2", "branin", "Laplace-t"), ("H2", "camel", "Laplace-t")]
PHASE2_SEEDS = list(reg.SEEDS)
N_RECORDS = reg.N_RECORDS                                      # 480
KEY = ["problem", "noise", "model", "incumbent", "seed"]
FLAGS = reg.FLAGS
# run-level diagnostics that every successful run has (PHASE2_PROTOCOL.md section 8,
# PHASE2_SCHEMA.md); values that do not apply to a model are empty (counts: empty or 0)
RUN_DIAGNOSTICS = list(reg.ALL_RUN_COUNTS) + ["min_eig_B"]
# descriptive results (PHASE2_SCHEMA.md section 3): only a successful run may have them
RESULT_COLUMNS = ["rmse", "nlpd_f", "cov_f", "width_f", "regret_naive", "regret_oracle", "sigma",
                  "n_outliers", "wall", "fit_time"]
FIT_COLUMNS = list(reg.ALL_FIT_INDICATORS) + ["min_eig_B", "fit_flag"]
N_BOOT, BOOT_SEED = 10_000, 20261211
assert set(MODELS) == set(reg.MODELS.values())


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


def _empty(s):
    """True where a cell is empty: missing, or text that is only white space."""
    return s.isna() | s.astype(str).str.strip().eq("")


def _number(s):
    """Numeric values; a cell that is not a number becomes NaN (and is then rejected)."""
    return pd.to_numeric(s, errors="coerce")


def _is_count(v, high):
    """Finite integer from 0 to high."""
    return np.isfinite(v) & (v == np.floor(v)) & (v >= 0) & (v <= high)


def _reject(what, df, mask, cols=KEY):
    raise DataError(f"{int(mask.sum())} {what}, e.g. {df.loc[mask, cols].iloc[0].to_dict()}")


def validate(df, seeds, fits=None, check_diagnostics=True):
    """Check that df (run records) and fits (per-fit rows) are exactly the registered data set in
    the format of PHASE2_SCHEMA.md. Raises DataError otherwise. Returns the run records with the
    columns failed_run and unreliable added."""
    if "failed" in df.columns:
        raise DataError("column 'failed' of the old record format: a failure is recorded with "
                        "status = 'failure' and a failure_reason (PHASE2_SCHEMA.md)")
    need = KEY + ["status", "failure_reason", "n_init", "n_iter", "regret"]
    if check_diagnostics:
        need += ["reliability_flag"] + RUN_DIAGNOSTICS
    absent = [c for c in need if c not in df.columns]
    if absent:
        raise DataError(f"missing columns: {absent}")
    df = df.reset_index(drop=True).copy()
    seed = _number(df["seed"])
    if not (np.isfinite(seed) & (seed == np.floor(seed))).all():
        raise DataError("seed column has missing or non-integer values")
    df["seed"] = seed.astype(int)

    bad = (~df.problem.isin(PROBLEMS) | (df.noise != NOISE) | ~df.model.isin(MODELS)
           | (df.incumbent != INCUMBENT) | ~df.seed.isin(seeds))
    if bad.any():
        raise DataError(f"{int(bad.sum())} records with unregistered settings, e.g. "
                        f"{df.loc[bad, KEY].iloc[0].to_dict()}")
    for c, v in (("n_init", reg.N_INIT), ("n_iter", reg.N_ITER)):
        bad = _number(df[c]).ne(v)
        if bad.any():
            _reject(f"records with an unregistered budget ({c} is not {v})", df, bad, KEY + [c])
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

    # status and failure: explicit, and never inferred from other columns
    bad = ~df["status"].isin(reg.STATUSES)
    if bad.any():
        _reject("records whose status is not 'success' or 'failure'", df, bad, KEY + ["status"])
    failed = df["status"].eq("failure")
    no_reason = _empty(df["failure_reason"])
    if (failed & no_reason).any():
        _reject("failed runs without a failure_reason", df, failed & no_reason)
    if (~failed & ~no_reason).any():
        _reject("successful runs with a failure_reason (contradictory record)", df, ~failed & ~no_reason)
    regret = _number(df["regret"])
    bad = failed & ~_empty(df["regret"])
    if bad.any():
        _reject("failed runs with a regret (contradictory record)", df, bad)
    for c in RESULT_COLUMNS:
        if c in df.columns:
            bad = failed & ~_empty(df[c])
            if bad.any():
                _reject(f"failed runs with a value of {c} (contradictory record)", df, bad, KEY + [c])
    bad = ~failed & ~np.isfinite(regret)
    if bad.any():
        _reject("successful runs without a finite regret", df, bad)
    bad = ~failed & (regret < -reg.REGRET_TOL)
    if bad.any():
        _reject("successful runs with a negative regret", df, bad, KEY + ["regret"])
    df["failed_run"] = failed
    df["regret"] = regret.where(~failed, np.nan)

    if check_diagnostics:
        _check_run_diagnostics(df, failed)
        if fits is None:
            raise DataError("the per-fit rows (results/bo_curves_phase2.csv) are missing; they are "
                            "needed to check the reliability flags")
        _check_fit_rows(df, fits, failed)
    df["unreliable"] = df["reliability_flag"].eq("unreliable") if "reliability_flag" in df \
        else False
    return df


def _check_run_diagnostics(df, failed):
    """Run-level diagnostics and flag of each record (PHASE2_SCHEMA.md, run records)."""
    filled = pd.concat([~_empty(df[c]) for c in ["reliability_flag"] + RUN_DIAGNOSTICS],
                       axis=1).any(axis=1)
    if (failed & filled).any():
        _reject("failed runs with a reliability_flag or diagnostics (a failed run has no result)",
                df, failed & filled)
    ok = ~failed
    bad = ok & ~df["reliability_flag"].isin(FLAGS)
    if bad.any():
        _reject("successful runs without a valid reliability_flag", df, bad, KEY + ["reliability_flag"])
    eig = _number(df["min_eig_B"])
    for model in MODELS:
        rows = ok & df.model.eq(model)
        for c in reg.ALL_RUN_COUNTS:
            v = _number(df[c])
            if c in reg.RUN_COUNTS[model]:
                bad = rows & ~_is_count(v, reg.N_FITS)
                what = (f"{model} runs with an invalid count {c} (it must be an integer from 0 to "
                        f"{reg.N_FITS}, the number of fits of a run)")
            else:
                bad = rows & ~(_empty(df[c]) | v.eq(0))
                what = f"{model} runs with a value of {c}, which does not apply to {model} (empty or 0)"
            if bad.any():
                _reject(what, df, bad, KEY + [c])
        if model == "Laplace-t":
            bad, what = rows & ~np.isfinite(eig), "Laplace-t runs without a finite min_eig_B"
        else:
            bad = rows & ~_empty(df["min_eig_B"])
            what = f"{model} runs with a value of min_eig_B, which does not apply to {model} (empty)"
        if bad.any():
            _reject(what, df, bad, KEY + ["min_eig_B"])
    counts = {c: _number(df[c]).fillna(0) for c in reg.ALL_RUN_COUNTS}
    expected = pd.Series(None, index=df.index, dtype=object)
    for i in df.index[ok]:
        m = df.at[i, "model"]
        expected[i] = reg.run_flag(m, min_eig_B=float(eig[i]) if m == "Laplace-t" else math.nan,
                                   **{c: counts[c][i] for c in reg.ALL_RUN_COUNTS})
    bad = ok & df["reliability_flag"].ne(expected)
    if bad.any():
        _reject("runs whose reliability_flag does not follow the thresholds of PHASE2_PROTOCOL.md "
                "section 8", df, bad, KEY + ["reliability_flag"] + RUN_DIAGNOSTICS)


def _check_fit_rows(df, fits, failed):
    """Per-fit rows (PHASE2_SCHEMA.md, per-fit rows): exactly iter 0-40 for every successful run
    and none for anything else, valid indicators, fit flags that follow the thresholds, and
    run-level values equal to the counts, minimum and worst flag of the run's fits."""
    absent = [c for c in KEY + ["iter"] + FIT_COLUMNS if c not in fits.columns]
    if absent:
        raise DataError(f"per-fit rows: missing columns: {absent}")
    f = fits.reset_index(drop=True).copy()
    for c in ("seed", "iter"):
        v = _number(f[c])
        bad = ~(np.isfinite(v) & (v == np.floor(v)))
        if bad.any():
            _reject(f"per-fit rows with a missing or non-integer {c}", f, bad, KEY + ["iter"])
        f[c] = v.astype(int)
    ok_keys = set(map(tuple, df.loc[~failed, KEY].itertuples(index=False)))
    bad = pd.Series([k not in ok_keys for k in f[KEY].itertuples(index=False)], index=f.index)
    if bad.any():
        _reject("per-fit rows that do not belong to a successful registered run", f, bad, KEY + ["iter"])
    bad = f.duplicated(KEY + ["iter"], keep=False)
    if bad.any():
        _reject("duplicated per-fit rows", f, bad, KEY + ["iter"])
    bad = (f.iter < 0) | (f.iter > reg.N_ITER)
    if bad.any():
        _reject(f"per-fit rows with an iter outside 0-{reg.N_ITER}", f, bad, KEY + ["iter"])
    n_rows = f.groupby(KEY).size().to_dict()
    short = sorted(k for k in ok_keys if n_rows.get(k, 0) != reg.N_FITS)
    if short:
        raise DataError(f"{len(short)} successful runs do not have exactly {reg.N_FITS} per-fit rows "
                        f"(iter 0-{reg.N_ITER}), e.g. {dict(zip(KEY, short[0]))}")

    eig = _number(f["min_eig_B"])
    ind = {}
    for model in MODELS:
        rows = f.model.eq(model)
        for c in reg.ALL_FIT_INDICATORS:
            v = _number(f[c])
            if c in reg.FIT_INDICATORS[model]:
                bad, what = rows & ~v.isin([0, 1]), f"{model} per-fit rows with an invalid {c} (0 or 1)"
            else:
                bad = rows & ~(_empty(f[c]) | v.eq(0))
                what = f"{model} per-fit rows with a value of {c}, which does not apply to {model}"
            if bad.any():
                _reject(what, f, bad, KEY + ["iter", c])
        if model == "Laplace-t":
            bad, what = rows & ~np.isfinite(eig), "Laplace-t per-fit rows without a finite min_eig_B"
        else:
            bad = rows & ~_empty(f["min_eig_B"])
            what = f"{model} per-fit rows with a value of min_eig_B, which does not apply to {model}"
        if bad.any():
            _reject(what, f, bad, KEY + ["iter", "min_eig_B"])
    for c in reg.ALL_FIT_INDICATORS:
        ind[c] = _number(f[c]).fillna(0)
    bad = ~f["fit_flag"].isin(FLAGS)
    if bad.any():
        _reject("per-fit rows without a valid fit_flag", f, bad, KEY + ["iter", "fit_flag"])
    eig_a, ind_a = eig.to_numpy(float), {c: v.to_numpy(float) for c, v in ind.items()}
    expected = [reg.fit_flag(m, min_eig_B=eig_a[i] if m == "Laplace-t" else math.nan,
                             **{c: ind_a[c][i] for c in reg.ALL_FIT_INDICATORS})
                for i, m in enumerate(f.model.to_numpy())]
    bad = f["fit_flag"].ne(pd.Series(expected, index=f.index))
    if bad.any():
        _reject("per-fit rows whose fit_flag does not follow the thresholds of PHASE2_PROTOCOL.md "
                "section 8", f, bad, KEY + ["iter", "fit_flag"] + list(reg.ALL_FIT_INDICATORS) + ["min_eig_B"])

    agg = pd.DataFrame({reg.COUNT_OF[c]: ind[c] for c in reg.ALL_FIT_INDICATORS})
    agg["min_eig_B"] = eig
    agg["flag_rank"] = f["fit_flag"].map(FLAGS.index)
    agg[KEY] = f[KEY]
    g = agg.groupby(KEY).agg({**{c: "sum" for c in reg.ALL_RUN_COUNTS}, "min_eig_B": "min",
                              "flag_rank": "max"})
    run = df.loc[~failed].set_index(KEY)
    g = g.reindex(run.index)
    model = pd.Series(run.index.get_level_values("model"), index=run.index)
    bad = pd.Series(False, index=run.index)
    for c in reg.ALL_RUN_COUNTS:
        applies = model.map(lambda m: c in reg.RUN_COUNTS[m])
        bad |= applies & _number(run[c]).ne(g[c])
    same_eig = np.isclose(_number(run["min_eig_B"]), g["min_eig_B"], rtol=1e-12, atol=0.0)
    bad |= model.eq("Laplace-t") & ~pd.Series(same_eig, index=run.index)
    bad |= run["reliability_flag"].ne(g["flag_rank"].map(lambda k: FLAGS[int(k)]))
    if bad.any():
        raise DataError(f"{int(bad.sum())} runs whose run-level diagnostics do not agree with their "
                        f"per-fit rows (counts, smallest min_eig_B, worst fit_flag), e.g. "
                        f"{dict(zip(KEY, bad[bad].index[0]))}")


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


def analyse(df, expected_seeds, fits=None, check_diagnostics=True):
    df = validate(df, expected_seeds, fits, check_diagnostics)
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
    ap.add_argument("--input", default=os.path.join(HERE, "results", f"bo_final{reg.TAG}.csv"))
    ap.add_argument("--curves", default=os.path.join(HERE, "results", f"bo_curves{reg.TAG}.csv"))
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    pd.set_option("display.width", 200)
    if a.dry_run:
        df = pd.read_csv(os.path.join(HERE, "results", "bo_final.csv"), float_precision="round_trip")
        df = df[(df.noise == NOISE) & (df.incumbent == INCUMBENT)]
        # The Phase-1 file predates the record schema. It has no failed run (run_bo.py wrote a
        # 'failed' column only when a run failed, and there is none) and all its runs used the
        # 10 + 40 budget, so these columns are added here, for the dry run only.
        if "failed" in df.columns:
            raise SystemExit("phase2_analysis: the Phase-1 file has a 'failed' column; dry run stopped")
        df = df.assign(status="success", failure_reason="", n_init=reg.N_INIT, n_iter=reg.N_ITER)
        res = analyse(df, list(range(20)), check_diagnostics=False)
        print("DRY RUN on the Phase-1 file (seeds 0-19). This only checks that the code works.")
        print("The Phase-1 file has no per-fit diagnostics, so the diagnostics check is skipped here.")
        print("It is NOT a Phase-2 result and nothing is written.\n")
        print(res.round(4).to_string(index=False))
        return
    df = pd.read_csv(a.input, float_precision="round_trip")
    if not os.path.exists(a.curves):
        raise SystemExit(f"phase2_analysis: input rejected, no result computed: {a.curves} is missing")
    fits = pd.read_csv(a.curves, float_precision="round_trip")
    try:
        res = analyse(df, PHASE2_SEEDS, fits)
    except DataError as e:
        raise SystemExit(f"phase2_analysis: input rejected, no result computed: {e}")
    res.to_csv(os.path.join(HERE, "results", "phase2_primary.csv"), index=False)
    print(res.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
