"""Synthetic tests of phase2_analysis.py and of the record schema (PHASE2_SCHEMA.md).
No BO run is needed.  Run:  py -m pytest -q"""
import numpy as np
import pandas as pd
import pytest

import phase2_analysis as pa
import phase2_registry as reg

SEEDS = pa.PHASE2_SEEDS
COUNTS = list(reg.ALL_RUN_COUNTS)


def make_data(seed=0):
    """A complete synthetic Phase-2 data set in the format run_bo.py writes: 480 successful
    records, flag 'none', n_fallback = 0 for every model, other diagnostics only where they apply."""
    rng = np.random.default_rng(seed)
    rows = []
    for p in pa.PROBLEMS:
        for m in pa.MODELS:
            for s in SEEDS:
                rows.append(dict(problem=p, noise=pa.NOISE, model=m, incumbent=pa.INCUMBENT, seed=s,
                                 status="success", failure_reason=np.nan, n_init=reg.N_INIT,
                                 n_iter=reg.N_ITER, regret=float(rng.exponential()),
                                 reliability_flag="none", n_fallback=0, min_eig_B=0.5,
                                 n_vi_not_converged=0, n_vi_elbo_decrease=0, n_vi_search_max_inner=0))
    df = pd.DataFrame(rows).astype(object)     # object columns: tests may put any value in a cell
    df.loc[df.model != "Laplace-t", "min_eig_B"] = np.nan
    df.loc[df.model != "VI-t", ["n_vi_not_converged", "n_vi_elbo_decrease", "n_vi_search_max_inner"]] = np.nan
    return df


def threshold_flags(f):
    """The table of PHASE2_PROTOCOL.md section 8, written out again independently of
    phase2_registry.py: Laplace-t unreliable if a fallback or min eig(B) < 1e-4, caution if
    1e-4 <= min eig(B) < 1e-2; VI-t unreliable if not converged or an ELBO decrease at the fitted
    hyperparameters, caution if a search loop stopped at max_inner; GP none."""
    lap, vi, eig = f.model.eq("Laplace-t"), f.model.eq("VI-t"), f.min_eig_B
    unreliable = (lap & ((f.fallback > 0) | (eig < 1e-4))) | (vi & ((f.vi_not_converged > 0)
                                                                     | (f.vi_elbo_decrease > 0)))
    caution = (lap & (eig < 1e-2)) | (vi & (f.vi_search_max_inner > 0))
    return np.where(unreliable, "unreliable", np.where(caution, "caution", "none"))


def make_fits(df):
    """Per-fit rows that agree with the run-level values of df: for each count n, the first n of
    the 41 fits have the indicator 1; every fit of a Laplace-t run has the run's min_eig_B."""
    ok = df[df.status.eq("success")].reset_index(drop=True)
    f = ok.loc[ok.index.repeat(reg.N_FITS), pa.KEY + ["min_eig_B"] + COUNTS].reset_index(drop=True)
    f["iter"] = np.tile(np.arange(reg.N_FITS), len(ok))
    for c in reg.ALL_FIT_INDICATORS:
        n = pd.to_numeric(f[reg.COUNT_OF[c]], errors="coerce")
        n = n.where(np.isfinite(n) & (n == np.floor(n)), 0)
        applies = f.model.map(lambda m: c in reg.FIT_INDICATORS[m])
        f[c] = np.where(applies, (f.iter < n).astype(float), np.nan)
    f["min_eig_B"] = pd.to_numeric(f["min_eig_B"], errors="coerce").where(f.model.eq("Laplace-t"))
    f["fit_flag"] = threshold_flags(f)
    return f.drop(columns=COUNTS)


def analyse(df, fits=None):
    return pa.analyse(df, SEEDS, make_fits(df) if fits is None else fits)


def row(df, problem, model, seed):
    return (df.problem == problem) & (df.model == model) & (df.seed == seed)


def fail(df, problem, model, seed, reason="RuntimeError('mock')"):
    """Record a run as failed, as run_bo.py does: status, reason and nothing else."""
    m = row(df, problem, model, seed)
    df.loc[m, "status"] = "failure"
    df.loc[m, "failure_reason"] = reason
    df.loc[m, ["regret", "reliability_flag"] + pa.RUN_DIAGNOSTICS] = np.nan


def result(res, problem, robust):
    return res[(res.problem == problem) & (res.robust == robust)].iloc[0]


# ---------------------------------------------------------------- complete data, registry ----
def test_complete_data_is_accepted():
    res = analyse(make_data())
    assert len(res) == 4
    assert (res.seeds == 80).all() and (res.ties == 0).all()


def test_missing_record_is_rejected():
    df = make_data()
    df = df[~row(df, "camel", "GP", 137)]
    with pytest.raises(pa.DataError, match="missing"):
        analyse(df)


def test_extra_record_is_rejected():
    df = make_data()
    extra = df[row(df, "branin", "GP", 100)].assign(noise="sym20")
    with pytest.raises(pa.DataError, match="unregistered"):
        analyse(pd.concat([df, extra]))
    extra = df[row(df, "branin", "GP", 100)].assign(seed=180)
    with pytest.raises(pa.DataError, match="unregistered"):
        analyse(pd.concat([df, extra]))


def test_duplicate_record_is_rejected():
    df = make_data()
    with pytest.raises(pa.DataError, match="duplicated"):
        analyse(pd.concat([df, df[row(df, "branin", "VI-t", 150)]]))
    df.loc[row(df, "branin", "VI-t", 151), "seed"] = 150     # 480 records, one key twice
    with pytest.raises(pa.DataError, match="duplicated"):
        analyse(df)


@pytest.mark.parametrize("column,value", [("n_init", 5), ("n_iter", 60), ("n_iter", np.nan)])
def test_unregistered_budget_is_rejected(column, value):
    df = make_data()
    df.loc[row(df, "camel", "VI-t", 120), column] = value
    with pytest.raises(pa.DataError, match="unregistered budget"):
        analyse(df)


# ---------------------------------------------------------------- status and failures --------
def test_success_without_finite_regret_is_rejected():
    df = make_data()
    df.loc[row(df, "branin", "GP", 120), "regret"] = np.nan
    with pytest.raises(pa.DataError, match="without a finite regret"):
        analyse(df)


@pytest.mark.parametrize("status,reason,regret,match", [
    ("failed", "RuntimeError()", np.nan, "status is not"),          # unknown status word
    (np.nan, "RuntimeError()", np.nan, "status is not"),            # no status
    (" success", np.nan, 0.3, "status is not"),                     # not the exact word
    ("failure", np.nan, np.nan, "without a failure_reason"),
    ("failure", "   ", np.nan, "without a failure_reason"),         # white space is not a reason
    ("success", "RuntimeError()", 0.3, "successful runs with a failure_reason"),
    ("failure", "RuntimeError()", 0.3, "failed runs with a regret"),
    ("success", np.nan, "abc", "without a finite regret"),
    ("success", np.nan, np.inf, "without a finite regret"),
    ("success", np.nan, -0.1, "negative regret"),
])
def test_ambiguous_or_contradictory_status_is_rejected(status, reason, regret, match):
    df = make_data()
    m = row(df, "camel", "Laplace-t", 140)
    if status == "failure":                     # a failed run has no result
        df.loc[m, ["reliability_flag"] + pa.RUN_DIAGNOSTICS] = np.nan
    df.loc[m, "status"] = status
    df.loc[m, "failure_reason"] = reason
    df.loc[m, "regret"] = regret
    with pytest.raises(pa.DataError, match=match):
        analyse(df)


def test_old_failed_column_is_rejected():
    df = make_data()
    df["failed"] = np.nan                       # even an empty 'failed' column is ambiguous
    with pytest.raises(pa.DataError, match="old record format"):
        analyse(df)


def test_rounding_size_negative_regret_is_accepted():
    df = make_data()
    df.loc[row(df, "branin", "GP", 100), "regret"] = -1e-13
    analyse(df)


@pytest.mark.parametrize("column,value", [("reliability_flag", "none"), ("n_fallback", 0),
                                          ("min_eig_B", 0.5)])
def test_failed_run_with_a_result_is_rejected(column, value):
    df = make_data()
    fail(df, "branin", "Laplace-t", 100)
    df.loc[row(df, "branin", "Laplace-t", 100), column] = value
    with pytest.raises(pa.DataError, match="failed runs with a reliability_flag or diagnostics"):
        analyse(df)


def test_failed_run_with_a_descriptive_result_is_rejected():
    """The descriptive columns are for successful runs only (PHASE2_SCHEMA.md, section 3)."""
    df = make_data()
    columns = ["rmse", "nlpd_f", "cov_f", "width_f", "regret_naive", "regret_oracle", "sigma",
               "n_outliers", "wall", "fit_time"]
    df[columns] = 0.5
    fail(df, "branin", "Laplace-t", 100)
    m = row(df, "branin", "Laplace-t", 100)
    fits = make_fits(df)
    df.loc[m, columns] = np.nan
    pa.validate(df, SEEDS, fits)                # empty for the failed run: accepted
    for c in columns:
        bad = df.copy()
        bad.loc[m, c] = 0.5
        with pytest.raises(pa.DataError, match=f"failed runs with a value of {c} "):
            pa.validate(bad, SEEDS, fits)


def test_failed_run_has_no_diagnostics_and_no_per_fit_rows():
    df = make_data()
    fail(df, "branin", "Laplace-t", 100)
    analyse(df)
    fits = make_fits(make_data())               # also has the 41 rows of the failed run
    with pytest.raises(pa.DataError, match="do not belong to a successful registered run"):
        analyse(df, fits)


# ---------------------------------------------------------------- registered statistics ------
def test_all_ties():
    df = make_data()
    gp = df[(df.problem == "branin") & (df.model == "GP")].set_index("seed").regret
    vi = (df.problem == "branin") & (df.model == "VI-t")
    df.loc[vi, "regret"] = df.loc[vi, "seed"].map(gp).to_numpy()
    r = result(analyse(df), "branin", "VI-t")
    assert r.ties == 80 and r.n_used == 0 and r.p_sign == 1.0
    assert np.isnan(r.win_rate) and np.isnan(r.win_ci_lo) and np.isnan(r.win_ci_hi)
    assert r.median_d == 0.0 and r.loss_rate == 0.0


def test_unilateral_failures():
    df = make_data()
    fail(df, "camel", "Laplace-t", 100, "LinAlgError()")
    fail(df, "camel", "GP", 101, "LinAlgError()")
    seeds, d, fa, fb = pa.paired_differences(pa.validate(df, SEEDS, make_fits(df)), "camel", "Laplace-t")
    assert d[seeds == 100][0] == np.inf and d[seeds == 101][0] == -np.inf
    assert (fa, fb) == (1, 1)
    r = result(analyse(df), "camel", "Laplace-t")
    assert r.failed_robust == 1 and r.failed_gp == 1 and r.n_used == 80
    assert r.wilcoxon_n == 78 and np.isfinite(r.q90_robust)


def test_simultaneous_failure_is_a_tie():
    df = make_data()
    for m in ("VI-t", "GP"):
        fail(df, "camel", m, 110)
    r = result(analyse(df), "camel", "VI-t")
    assert r.failed_robust == 1 and r.failed_gp == 1 and r.ties == 1 and r.n_used == 79


def test_many_failures_give_infinite_tail_and_undefined_median():
    df = make_data()
    for s in SEEDS[:40]:
        fail(df, "branin", "VI-t", s)
    for s in SEEDS[40:]:
        fail(df, "branin", "GP", s)
    r = result(analyse(df), "branin", "VI-t")
    assert r.q90_robust == np.inf and r.q90_gp == np.inf
    assert np.isnan(r.median_d) and np.isnan(r.ci_lo) and np.isnan(r.ci_hi)
    assert r.boot_undefined > 0 and r.robust_wins == 40 and r.p_sign == 1.0


# Results of phase2_analysis.py at commit b9bf1c4 (before the schema changes) on the data set
# below, written there in the old format (column 'failed'). The registered sign test, Holm
# correction, tie tolerance, failure rule and secondary results must not change.
REFERENCE = {
    ("branin", "VI-t"): dict(seeds=80.0, failed_robust=2.0, failed_gp=1.0, ties=3.0, n_used=77.0, robust_wins=37.0, win_rate=0.4805194805194805, win_ci_lo=0.365177379323903, win_ci_hi=0.5974051997854767, p_sign=0.8198929037490488, median_d=0.004941801241868798, ci_lo=-0.06602250076111904, ci_hi=0.24396425533690155, boot_undefined=0.0, loss_rate=0.5, q90_robust=2.404260036632838, q90_gp=2.0324979242828944, p_wilcoxon_descriptive=0.5446806043947, wilcoxon_n=76.0, unreliable_seeds_dropped=0.0, p_sign_without_unreliable=0.8198929037490488, p_sign_holm=0.9429197395918112),  # noqa: E501
    ("camel", "VI-t"): dict(seeds=80.0, failed_robust=0.0, failed_gp=1.0, ties=0.0, n_used=80.0, robust_wins=45.0, win_rate=0.5625, win_ci_lo=0.44699757138818225, win_ci_hi=0.6732360465661158, p_sign=0.31430657986393706, median_d=-0.04998102591805895, ci_lo=-0.2460562072942557, ci_hi=0.2204105607657122, boot_undefined=0.0, loss_rate=0.4375, q90_robust=2.252283837193505, q90_gp=2.4228521874097395, p_wilcoxon_descriptive=0.7656182612459874, wilcoxon_n=79.0, unreliable_seeds_dropped=1.0, p_sign_without_unreliable=0.2604255258972435, p_sign_holm=0.9429197395918112),  # noqa: E501
    ("branin", "Laplace-t"): dict(seeds=80.0, failed_robust=0.0, failed_gp=1.0, ties=0.0, n_used=80.0, robust_wins=45.0, win_rate=0.5625, win_ci_lo=0.44699757138818225, win_ci_hi=0.6732360465661158, p_sign=0.31430657986393706, median_d=-0.039520490520401005, ci_lo=-0.21667868721736497, ci_hi=0.04249323579126707, boot_undefined=0.0, loss_rate=0.4375, q90_robust=1.4444573010986226, q90_gp=2.0324979242828944, p_wilcoxon_descriptive=0.18537161294465043, wilcoxon_n=79.0, unreliable_seeds_dropped=1.0, p_sign_without_unreliable=0.3681876338306311, p_sign_holm=0.9429197395918112),  # noqa: E501
    ("camel", "Laplace-t"): dict(seeds=80.0, failed_robust=1.0, failed_gp=1.0, ties=0.0, n_used=80.0, robust_wins=46.0, win_rate=0.575, win_ci_lo=0.45938881143093124, win_ci_hi=0.6848902345479384, p_sign=0.21851803947870374, median_d=-0.22141989014748165, ci_lo=-0.4971483489204437, ci_hi=0.04821295750451551, boot_undefined=0.0, loss_rate=0.425, q90_robust=2.4519332794882964, q90_gp=2.4228521874097395, p_wilcoxon_descriptive=0.19106077779456687, wilcoxon_n=78.0, unreliable_seeds_dropped=0.0, p_sign_without_unreliable=0.21851803947870374, p_sign_holm=0.874072157914815),  # noqa: E501
}


def reference_data():
    """Fixed synthetic data with ties, unilateral and simultaneous failures and unreliable runs."""
    rng = np.random.default_rng(20261217)
    rows = []
    for p in ("branin", "camel"):
        for m in ("GP", "Laplace-t", "VI-t"):
            for s in SEEDS:
                rows.append(dict(problem=p, noise="sym10", model=m, incumbent="mu_obs", seed=s,
                                 status="success", failure_reason=np.nan, n_init=reg.N_INIT,
                                 n_iter=reg.N_ITER, regret=float(rng.exponential(1.0 if m == "GP" else 0.8)),
                                 reliability_flag="none"))
    df = pd.DataFrame(rows).astype(object)
    gp_b = df[(df.problem == "branin") & (df.model == "GP")].set_index("seed").regret
    for s in (100, 101):                                        # exact ties
        df.loc[row(df, "branin", "VI-t", s), "regret"] = gp_b[s]
    for p, m, s in [("camel", "Laplace-t", 105), ("camel", "GP", 106), ("branin", "VI-t", 107),
                    ("branin", "VI-t", 108), ("branin", "GP", 108)]:
        m_ = row(df, p, m, s)
        df.loc[m_, ["status", "failure_reason", "regret", "reliability_flag"]] = \
            ["failure", "RuntimeError()", np.nan, np.nan]
    for p, m, s in [("branin", "Laplace-t", 110), ("camel", "VI-t", 111)]:
        df.loc[row(df, p, m, s), "reliability_flag"] = "unreliable"
    return df


def test_registered_statistics_are_unchanged():
    res = pa.analyse(reference_data(), SEEDS, check_diagnostics=False)
    assert len(res) == 4
    for (problem, robust), ref in REFERENCE.items():
        r = result(res, problem, robust)
        for col, v in ref.items():
            np.testing.assert_allclose(float(getattr(r, col)), v, rtol=1e-12, atol=0, err_msg=col)
    assert list(res.reject_H0) == [False] * 4


# ---------------------------------------------------------------- run-level diagnostics ------
@pytest.mark.parametrize("column", ["reliability_flag", "min_eig_B", "n_vi_not_converged",
                                    "n_vi_search_max_inner", "status", "failure_reason"])
def test_missing_column_is_rejected(column):
    df = make_data()
    fits = make_fits(df)
    with pytest.raises(pa.DataError, match="missing columns"):
        analyse(df.drop(columns=column), fits)


@pytest.mark.parametrize("model,column,value", [("Laplace-t", "min_eig_B", np.nan),
                                                ("Laplace-t", "min_eig_B", np.inf),
                                                ("Laplace-t", "n_fallback", np.nan),
                                                ("VI-t", "n_vi_elbo_decrease", np.nan),
                                                ("GP", "reliability_flag", np.nan),
                                                ("GP", "reliability_flag", "ok")])
def test_missing_diagnostic_value_is_rejected(model, column, value):
    df = make_data()
    df.loc[row(df, "camel", model, 179), column] = value
    with pytest.raises(pa.DataError):
        analyse(df)


@pytest.mark.parametrize("model,column,value", [
    ("Laplace-t", "n_fallback", -1), ("Laplace-t", "n_fallback", 2.5), ("Laplace-t", "n_fallback", 42),
    ("Laplace-t", "n_fallback", np.inf), ("Laplace-t", "n_fallback", "one"),
    ("VI-t", "n_vi_not_converged", -1), ("VI-t", "n_vi_elbo_decrease", 0.5),
    ("VI-t", "n_vi_search_max_inner", 42), ("VI-t", "n_vi_search_max_inner", np.inf),
    ("VI-t", "n_vi_not_converged", "2 fits"),
])
def test_invalid_count_is_rejected(model, column, value):
    df = make_data()
    df.loc[row(df, "branin", model, 130), column] = value
    with pytest.raises(pa.DataError, match="invalid count"):
        analyse(df)


@pytest.mark.parametrize("model,column,value,flag", [("Laplace-t", "n_fallback", 41, "unreliable"),
                                                     ("VI-t", "n_vi_search_max_inner", 41, "caution"),
                                                     ("VI-t", "n_vi_not_converged", 41, "unreliable")])
def test_count_at_its_bound_is_accepted(model, column, value, flag):
    df = make_data()
    m = row(df, "branin", model, 130)
    df.loc[m, column] = value
    df.loc[m, "reliability_flag"] = flag
    analyse(df)


@pytest.mark.parametrize("model,column,value", [("GP", "n_fallback", 1), ("GP", "min_eig_B", 0.5),
                                                ("GP", "n_vi_search_max_inner", 3),
                                                ("VI-t", "n_fallback", 2), ("VI-t", "min_eig_B", 0.2),
                                                ("Laplace-t", "n_vi_not_converged", 1),
                                                ("Laplace-t", "n_vi_elbo_decrease", "x")])
def test_diagnostic_of_another_model_is_rejected(model, column, value):
    df = make_data()
    df.loc[row(df, "camel", model, 101), column] = value
    with pytest.raises(pa.DataError, match="does not apply"):
        analyse(df)


@pytest.mark.parametrize("model,column", [("GP", "n_fallback"), ("VI-t", "n_fallback"),
                                          ("GP", "n_vi_elbo_decrease"), ("Laplace-t", "n_vi_not_converged")])
def test_count_of_another_model_may_be_empty_or_zero(model, column):
    df = make_data()
    for value in (0, np.nan):
        df.loc[row(df, "camel", model, 101), column] = value
        analyse(df)


@pytest.mark.parametrize("model,values,flag", [
    ("Laplace-t", dict(min_eig_B=5e-5), "caution"),            # should be unreliable
    ("Laplace-t", dict(min_eig_B=5e-3), "none"),               # should be caution
    ("Laplace-t", dict(min_eig_B=5e-3), "unreliable"),         # should be caution
    ("Laplace-t", dict(n_fallback=1), "caution"),              # should be unreliable
    ("Laplace-t", dict(), "caution"),                          # should be none
    ("VI-t", dict(n_vi_not_converged=1), "caution"),           # should be unreliable
    ("VI-t", dict(n_vi_elbo_decrease=2), "none"),              # should be unreliable
    ("VI-t", dict(n_vi_search_max_inner=1), "none"),           # should be caution
    ("VI-t", dict(n_vi_search_max_inner=1), "unreliable"),     # should be caution
    ("GP", dict(), "caution"),                                 # GP is always none
])
def test_flag_that_does_not_follow_the_thresholds_is_rejected(model, values, flag):
    df = make_data()
    m = row(df, "branin", model, 160)
    for c, v in values.items():
        df.loc[m, c] = v
    fits = make_fits(df)                        # per-fit rows agree with the counts
    df.loc[m, "reliability_flag"] = flag
    with pytest.raises(pa.DataError, match="does not follow the thresholds"):
        analyse(df, fits)


@pytest.mark.parametrize("model,values,flag", [
    ("Laplace-t", dict(min_eig_B=5e-5), "unreliable"),
    ("Laplace-t", dict(min_eig_B=1e-4), "caution"),            # boundary: 1e-4 <= eig < 1e-2
    ("Laplace-t", dict(min_eig_B=1e-2), "none"),               # boundary
    ("Laplace-t", dict(min_eig_B=-0.3, n_fallback=2), "unreliable"),
    ("VI-t", dict(n_vi_not_converged=1), "unreliable"),
    ("VI-t", dict(n_vi_elbo_decrease=3, n_vi_search_max_inner=5), "unreliable"),
    ("VI-t", dict(n_vi_search_max_inner=1), "caution"),
])
def test_flag_that_follows_the_thresholds_is_accepted(model, values, flag):
    df = make_data()
    m = row(df, "branin", model, 160)
    for c, v in values.items():
        df.loc[m, c] = v
    df.loc[m, "reliability_flag"] = flag
    r = result(analyse(df), "branin", model)
    assert r.unreliable_seeds_dropped == (flag == "unreliable")


# ---------------------------------------------------------------- per-fit evidence -----------
def edited_fits(df, edit):
    fits = make_fits(df)
    edit(fits)
    return fits


def at(fits, problem, model, seed, it=None):
    m = row(fits, problem, model, seed)
    return m if it is None else m & (fits.iter == it)


def _set(fits, mask, **values):
    for c, v in values.items():
        fits.loc[mask, c] = v


@pytest.mark.parametrize("edit,match", [
    # per-fit indicators that disagree with the run-level counts (run flag still 'none')
    (lambda f: _set(f, at(f, "camel", "Laplace-t", 150, 7), fallback=1.0, fit_flag="unreliable"),
     "do not agree with their per-fit rows"),
    (lambda f: _set(f, at(f, "camel", "VI-t", 150, 0), vi_search_max_inner=1.0, fit_flag="caution"),
     "do not agree with their per-fit rows"),
    (lambda f: _set(f, at(f, "camel", "Laplace-t", 150, 3), min_eig_B=0.4),     # smaller minimum
     "do not agree with their per-fit rows"),
    # a fit flag that does not follow the thresholds for its own values
    (lambda f: _set(f, at(f, "camel", "Laplace-t", 150, 3), min_eig_B=5e-3), "fit_flag does not follow"),
    (lambda f: _set(f, at(f, "camel", "GP", 150, 3), fit_flag="caution"), "fit_flag does not follow"),
    (lambda f: _set(f, at(f, "camel", "VI-t", 150, 3), fit_flag="bad"), "without a valid fit_flag"),
    # invalid per-fit values
    (lambda f: _set(f, at(f, "camel", "VI-t", 150, 3), vi_not_converged=2.0), "invalid vi_not_converged"),
    (lambda f: _set(f, at(f, "camel", "Laplace-t", 150, 3), fallback=-1.0), "invalid fallback"),
    (lambda f: _set(f, at(f, "camel", "GP", 150, 3), min_eig_B=0.5), "does not apply"),
    (lambda f: _set(f, at(f, "camel", "Laplace-t", 150, 3), min_eig_B=np.nan), "without a finite min_eig_B"),
])
def test_per_fit_rows_must_support_the_run_values(edit, match):
    df = make_data()
    with pytest.raises(pa.DataError, match=match):
        analyse(df, edited_fits(df, edit))


def test_run_flag_needs_its_per_fit_evidence():
    """Run values that follow the thresholds but have no per-fit evidence are rejected."""
    df = make_data()
    m = row(df, "branin", "Laplace-t", 170)
    fits = make_fits(df)                        # no fallback in any fit
    df.loc[m, ["n_fallback", "reliability_flag"]] = [1, "unreliable"]
    with pytest.raises(pa.DataError, match="do not agree with their per-fit rows"):
        analyse(df, fits)


@pytest.mark.parametrize("change,match", [
    ("drop", "do not have exactly 41 per-fit rows"),
    ("duplicate", "duplicated per-fit rows"),
    ("iter41", "iter outside 0-40"),
    ("unregistered", "do not belong to a successful registered run"),
    ("no_file", "per-fit rows .* are missing"),
    ("no_column", "per-fit rows: missing columns"),
])
def test_per_fit_rows_must_cover_every_fit_of_every_successful_run(change, match):
    df = make_data()
    fits = make_fits(df)
    one = at(fits, "branin", "VI-t", 100, 40)
    if change == "drop":
        fits = fits[~one]
    elif change == "duplicate":
        fits = pd.concat([fits, fits[one]])
    elif change == "iter41":
        fits.loc[one, "iter"] = 41
    elif change == "unregistered":
        fits = pd.concat([fits, fits[one].assign(seed=180)])
    elif change == "no_file":
        fits = None
    elif change == "no_column":
        fits = fits.drop(columns="fit_flag")
    with pytest.raises(pa.DataError, match=match):
        pa.analyse(df, SEEDS, fits)
