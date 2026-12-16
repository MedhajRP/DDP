"""Synthetic tests of phase2_analysis.py (no BO run is needed).  Run:  py -m pytest -q"""
import numpy as np
import pandas as pd
import pytest

import phase2_analysis as pa


def make_data(seed=0):
    """A complete synthetic Phase-2 data set: 480 records, no failures, all diagnostics."""
    rng = np.random.default_rng(seed)
    rows = []
    for p in pa.PROBLEMS:
        for m in pa.MODELS:
            for s in pa.PHASE2_SEEDS:
                rows.append(dict(problem=p, noise=pa.NOISE, model=m, incumbent=pa.INCUMBENT,
                                 seed=s, regret=float(rng.exponential()), failed=None,
                                 reliability_flag="none", n_fallback=0, min_eig_B=0.5,
                                 n_vi_not_converged=0, n_vi_elbo_decrease=0))
    df = pd.DataFrame(rows)
    df.loc[df.model != "Laplace-t", ["n_fallback", "min_eig_B"]] = np.nan
    df.loc[df.model != "VI-t", ["n_vi_not_converged", "n_vi_elbo_decrease"]] = np.nan
    return df


def row(df, problem, model, seed):
    return (df.problem == problem) & (df.model == model) & (df.seed == seed)


def result(res, problem, robust):
    return res[(res.problem == problem) & (res.robust == robust)].iloc[0]


def test_complete_data_is_accepted():
    res = pa.analyse(make_data(), pa.PHASE2_SEEDS)
    assert len(res) == 4
    assert (res.seeds == 80).all() and (res.ties == 0).all()


def test_missing_record_is_rejected():
    df = make_data()
    df = df[~row(df, "camel", "GP", 137)]
    with pytest.raises(pa.DataError, match="missing"):
        pa.analyse(df, pa.PHASE2_SEEDS)


def test_extra_record_is_rejected():
    df = make_data()
    extra = df[row(df, "branin", "GP", 100)].assign(noise="sym20")
    with pytest.raises(pa.DataError, match="unregistered"):
        pa.analyse(pd.concat([df, extra]), pa.PHASE2_SEEDS)
    extra = df[row(df, "branin", "GP", 100)].assign(seed=180)
    with pytest.raises(pa.DataError, match="unregistered"):
        pa.analyse(pd.concat([df, extra]), pa.PHASE2_SEEDS)


def test_duplicate_record_is_rejected():
    df = make_data()
    with pytest.raises(pa.DataError, match="duplicated"):
        pa.analyse(pd.concat([df, df[row(df, "branin", "VI-t", 150)]]), pa.PHASE2_SEEDS)
    df.loc[row(df, "branin", "VI-t", 151), "seed"] = 150     # 480 records, one key twice
    with pytest.raises(pa.DataError, match="duplicated"):
        pa.analyse(df, pa.PHASE2_SEEDS)


def test_missing_regret_without_recorded_failure_is_rejected():
    df = make_data()
    df.loc[row(df, "branin", "GP", 120), "regret"] = np.nan
    with pytest.raises(pa.DataError, match="no recorded"):
        pa.analyse(df, pa.PHASE2_SEEDS)


def test_all_ties():
    df = make_data()
    gp = df[(df.problem == "branin") & (df.model == "GP")].set_index("seed").regret
    vi = (df.problem == "branin") & (df.model == "VI-t")
    df.loc[vi, "regret"] = df.loc[vi, "seed"].map(gp).to_numpy()
    r = result(pa.analyse(df, pa.PHASE2_SEEDS), "branin", "VI-t")
    assert r.ties == 80 and r.n_used == 0 and r.p_sign == 1.0
    assert np.isnan(r.win_rate) and np.isnan(r.win_ci_lo) and np.isnan(r.win_ci_hi)
    assert r.median_d == 0.0 and r.loss_rate == 0.0


def test_unilateral_failures():
    df = make_data()
    df.loc[row(df, "camel", "Laplace-t", 100), ["failed", "regret"]] = ["LinAlgError()", np.nan]
    df.loc[row(df, "camel", "GP", 101), ["failed", "regret"]] = ["LinAlgError()", np.nan]
    seeds, d, fa, fb = pa.paired_differences(pa.validate(df, pa.PHASE2_SEEDS), "camel", "Laplace-t")
    assert d[seeds == 100][0] == np.inf and d[seeds == 101][0] == -np.inf
    assert (fa, fb) == (1, 1)
    r = result(pa.analyse(df, pa.PHASE2_SEEDS), "camel", "Laplace-t")
    assert r.failed_robust == 1 and r.failed_gp == 1 and r.n_used == 80
    assert r.wilcoxon_n == 78 and np.isfinite(r.q90_robust)


def test_simultaneous_failure_is_a_tie():
    df = make_data()
    for m in ("VI-t", "GP"):
        df.loc[row(df, "camel", m, 110), ["failed", "regret"]] = ["RuntimeError()", np.nan]
    r = result(pa.analyse(df, pa.PHASE2_SEEDS), "camel", "VI-t")
    assert r.failed_robust == 1 and r.failed_gp == 1 and r.ties == 1 and r.n_used == 79


def test_failed_run_needs_no_diagnostics():
    df = make_data()
    df.loc[row(df, "branin", "Laplace-t", 100),
           ["failed", "regret", "reliability_flag", "min_eig_B"]] = ["ValueError()", np.nan, np.nan, np.nan]
    pa.analyse(df, pa.PHASE2_SEEDS)


def test_many_failures_give_infinite_tail_and_undefined_median():
    df = make_data()
    for s in pa.PHASE2_SEEDS[:40]:
        df.loc[row(df, "branin", "VI-t", s), ["failed", "regret"]] = ["RuntimeError()", np.nan]
    for s in pa.PHASE2_SEEDS[40:]:
        df.loc[row(df, "branin", "GP", s), ["failed", "regret"]] = ["RuntimeError()", np.nan]
    r = result(pa.analyse(df, pa.PHASE2_SEEDS), "branin", "VI-t")
    assert r.q90_robust == np.inf and r.q90_gp == np.inf
    assert np.isnan(r.median_d) and np.isnan(r.ci_lo) and np.isnan(r.ci_hi)
    assert r.boot_undefined > 0 and r.robust_wins == 40 and r.p_sign == 1.0


@pytest.mark.parametrize("column", ["reliability_flag", "min_eig_B", "n_vi_not_converged"])
def test_missing_diagnostic_column_is_rejected(column):
    with pytest.raises(pa.DataError, match="missing columns"):
        pa.analyse(make_data().drop(columns=column), pa.PHASE2_SEEDS)


@pytest.mark.parametrize("model,column,value", [("Laplace-t", "min_eig_B", np.nan),
                                                ("Laplace-t", "n_fallback", np.nan),
                                                ("VI-t", "n_vi_elbo_decrease", np.nan),
                                                ("GP", "reliability_flag", np.nan),
                                                ("GP", "reliability_flag", "ok")])
def test_missing_diagnostic_value_is_rejected(model, column, value):
    df = make_data()
    df.loc[row(df, "camel", model, 179), column] = value
    with pytest.raises(pa.DataError):
        pa.analyse(df, pa.PHASE2_SEEDS)
