"""Tests of the Phase-2 side of run_bo.py: the job registry, the job selection and protection of
existing results, the records it writes, and the diagnostic recording in robustbo/bo.py.

No benchmark BO job is run. run_bo.py is tested with its BO function replaced by a mock; the
diagnostics are tested on single model fits to small synthetic data and on a 2-iteration loop on
a synthetic 1-D toy function.  Run:  py -m pytest -q"""
import pickle

import numpy as np
import pandas as pd
import pytest

import phase2_analysis as pa
import phase2_registry as reg
import run_bo
from robustbo import NOISES, PROBLEMS, ExactGP, LaplaceStudentTGP, VIStudentTGP
from robustbo.acquisition import INCUMBENTS
from robustbo.benchmarks import Problem
from robustbo.bo import DIAGNOSTIC_KEYS, fit_diagnostics
from robustbo.bo import run_bo as real_run_bo
from robustbo.models import MODEL_LABELS

PHASE2 = ["--first-seed", "100", "--seeds", "80", "--noises", "sym10", "--incumbents", "mu_obs",
          "--tag", "_phase2"]
PHASE1_COLUMNS = ["problem", "noise", "model", "incumbent", "seed", "rmse", "nlpd_f", "cov_f",
                  "width_f", "regret", "regret_naive", "regret_oracle", "sigma", "n_outliers", "wall",
                  "fit_time", "n_fallback"]          # the columns of the stored results/bo_final.csv
VI_KEYS = ("vi_not_converged", "vi_elbo_decrease", "vi_search_max_inner")


@pytest.fixture
def results(tmp_path, monkeypatch):
    """run_bo.py writes to an empty temporary results folder, never to results/."""
    d = tmp_path / "results"
    monkeypatch.setattr(run_bo, "RESULTS", str(d))
    return d


def boom(*args, **kwargs):
    raise AssertionError("a BO job was started")


def fake_run_bo(problem, noise, model_name, incumbent, seed, n_init=10, n_iter=40):
    """Stands in for robustbo.bo.run_bo: a history with the same keys and made-up numbers."""
    if (problem.pid, model_name, seed) == (PROBLEMS["camel"].pid, "vi", 123):
        raise RuntimeError("mock failure")
    n = n_iter + 1
    rng = np.random.default_rng([seed, problem.pid, run_bo.MODEL_ORDER.index(model_name)])
    regret = np.sort(rng.exponential(size=n))[::-1]
    h = dict(regret=regret, regret_naive=regret + 0.1, regret_oracle=0.5 * regret,
             sigma=np.full(n, 0.5), fit_time=np.full(n, 0.01), fallback=np.zeros(n))
    h.update({k: np.full(n, np.nan) for k in DIAGNOSTIC_KEYS})
    if model_name == "laplace":
        h["min_eig_B"] = 0.2 + rng.random(n)
        if seed == 101:
            h["fallback"][5] = 1.0
        if seed == 102:
            h["min_eig_B"][7] = 5e-3
    if model_name == "vi":
        h.update({k: np.zeros(n) for k in VI_KEYS})
        if seed == 103:
            h["vi_search_max_inner"][3] = 1.0
        if seed == 104:
            h["vi_elbo_decrease"][40] = 1.0
    return dict(history=h, final=dict(rmse=1.0, nlpd_f=1.0, cov_f=0.9, width_f=1.0),
                is_outlier=np.zeros(n_init + n_iter, bool))


# ---------------------------------------------------------------- registry -------------------
def test_registry_matches_the_protocol():
    jobs = reg.registered_jobs()
    assert len(jobs) == len(set(jobs)) == reg.N_RECORDS == 480
    assert {j[4] for j in jobs} == set(range(100, 180))
    assert {j[0] for j in jobs} == {"branin", "camel"} and {j[2] for j in jobs} == {"laplace", "vi", "gp"}
    assert {j[1] for j in jobs} == {"sym10"} and {j[3] for j in jobs} == {"mu_obs"}
    assert {(j[5], j[6]) for j in jobs} == {(10, 40)} and reg.N_FITS == 41
    assert reg.MODELS == {m: MODEL_LABELS[m] for m in reg.MODELS}
    assert reg.NOISE in run_bo.BO_NOISES and reg.INCUMBENT in INCUMBENTS
    assert set(reg.PROBLEMS) <= set(PROBLEMS)
    assert reg.registered_keys() == {(p, n, MODEL_LABELS[m], i, s) for p, n, m, i, s, _, _ in jobs}
    assert not set(reg.SEEDS) & set(range(30))          # Phase 1 used seeds 0-29


@pytest.mark.parametrize("model,kw,flag", [
    ("Laplace-t", dict(min_eig_B=0.5), "none"), ("Laplace-t", dict(min_eig_B=1e-2), "none"),
    ("Laplace-t", dict(min_eig_B=9.99e-3), "caution"), ("Laplace-t", dict(min_eig_B=1e-4), "caution"),
    ("Laplace-t", dict(min_eig_B=9.99e-5), "unreliable"),
    ("Laplace-t", dict(min_eig_B=0.5, fallback=1), "unreliable"),
    ("VI-t", dict(), "none"), ("VI-t", dict(vi_search_max_inner=1), "caution"),
    ("VI-t", dict(vi_not_converged=1), "unreliable"), ("VI-t", dict(vi_elbo_decrease=1), "unreliable"),
    ("VI-t", dict(vi_elbo_decrease=1, vi_search_max_inner=1), "unreliable"), ("GP", dict(), "none"),
])
def test_fit_flag_follows_the_protocol_table(model, kw, flag):
    assert reg.fit_flag(model, **kw) == flag


def test_worst_flag_and_run_flag():
    assert reg.worst(["none", "caution", "none"]) == "caution"
    assert reg.worst(["caution", "unreliable", "none"]) == "unreliable"
    assert reg.worst(["none"]) == "none"
    assert reg.run_flag("Laplace-t", n_fallback=3, min_eig_B=0.5) == "unreliable"
    assert reg.run_flag("Laplace-t", n_fallback=0, min_eig_B=5e-3) == "caution"
    assert reg.run_flag("VI-t", n_vi_search_max_inner=2) == "caution"
    assert reg.run_flag("VI-t", n_vi_not_converged=1, n_vi_search_max_inner=2) == "unreliable"
    with pytest.raises(ValueError):
        reg.worst([])
    with pytest.raises(ValueError):
        reg.fit_flag("Laplace-t", min_eig_B=float("nan"))


# ---------------------------------------------------------------- job selection --------------
def test_phase2_selection_is_exactly_the_registered_jobs():
    jobs = run_bo.build_jobs(100, 80, ["branin", "camel"], ["sym10"], ["mu_obs"], 10, 40)
    assert jobs == reg.registered_jobs()
    assert run_bo.check_selection(jobs, "_phase2") is True


def test_phase1_selection_is_unchanged(results):
    old = [(p, nz, m, inc, s, 10, 40) for s in range(20) for p in PROBLEMS for nz in run_bo.BO_NOISES
           for m in ("laplace", "vi", "gp") for inc in INCUMBENTS]   # run_bo.py before this change
    assert run_bo.main(["--dry-run"]) == old and len(old) == 2520
    assert run_bo.check_selection(old, "") is False


def test_dry_run_lists_the_480_jobs_and_runs_nothing(results, monkeypatch, capsys):
    monkeypatch.setattr(run_bo, "run_bo", boom)
    jobs = run_bo.main(PHASE2 + ["--dry-run"])
    out = capsys.readouterr().out
    assert "jobs       : 480 (480 unique)" in out and "seeds      : 100-179 (80 seeds)" in out
    assert "exactly the 480 registered Phase-2 jobs" in out
    assert len(jobs) == len(set(jobs)) == 480 and not results.exists()


def phase2_with(*args):
    """PHASE2 with some options replaced: phase2_with("--seeds", "79")."""
    argv = list(PHASE2)
    for opt, value in zip(args[::2], args[1::2]):
        i = argv.index(opt)
        j = i + 1
        while j < len(argv) and not argv[j].startswith("--"):
            j += 1
        argv[i + 1:j] = value if isinstance(value, list) else [value]
    return argv


@pytest.mark.parametrize("argv,match", [
    (PHASE2[:-2], "seeds 100-179 are reserved"),                            # no tag
    (phase2_with("--tag", "_other"), "seeds 100-179 are reserved"),
    (phase2_with("--seeds", "79"), "--tag _phase2 is reserved"),             # a registered seed missing
    (phase2_with("--noises", ["sym10", "sym20"]), "--tag _phase2 is reserved"),
    (phase2_with("--incumbents", ["mu_obs", "y_best"]), "--tag _phase2 is reserved"),
    (phase2_with("--first-seed", "0"), "--tag _phase2 is reserved"),         # Phase-1 seeds
    (PHASE2 + ["--problems", "branin"], "--tag _phase2 is reserved"),
    (PHASE2 + ["--n-iter", "30"], "--tag _phase2 is reserved"),
    (PHASE2 + ["--n-init", "5"], "--tag _phase2 is reserved"),
    (["--first-seed", "150", "--seeds", "1", "--tag", "_x"], "seeds 100-179 are reserved"),
    (["--first-seed", "90", "--seeds", "20", "--tag", "_x"], "seeds 100-179 are reserved"),
    (phase2_with("--noises", ["sym10", "sym10"]), "duplicates"),
    (PHASE2 + ["--seeds", "0"], "must be"),
])
def test_selection_that_breaks_the_registry_is_refused(argv, match, results, monkeypatch):
    monkeypatch.setattr(run_bo, "run_bo", boom)
    with pytest.raises(SystemExit, match=match):
        run_bo.main(argv + ["--workers", "1"])
    assert not results.exists()


def test_existing_output_is_never_overwritten(results, monkeypatch):
    monkeypatch.setattr(run_bo, "run_bo", boom)
    results.mkdir()
    for name in ("bo_final_phase2.csv", "bo_curves_phase2.csv"):
        path = results / name
        path.write_text("keep")
        with pytest.raises(SystemExit, match="never overwritten"):
            run_bo.main(PHASE2 + ["--workers", "1"])
        assert path.read_text() == "keep"
        path.unlink()
    phase1 = results / "bo_final.csv"                     # the stored Phase-1 file, tag ""
    phase1.write_text("phase 1")
    with pytest.raises(SystemExit, match="never overwritten"):
        run_bo.main(["--workers", "1"])
    assert phase1.read_text() == "phase 1"


def test_checkpoint_of_another_job_list_is_not_resumed(results, monkeypatch):
    monkeypatch.setattr(run_bo, "run_bo", boom)
    results.mkdir()
    ck = results / "bo_checkpoint_phase2.pkl"
    with open(ck, "wb") as fh:                            # the old format: {job: result}
        pickle.dump({("branin", "sym10", "gp", "mu_obs", 0, 10, 40): ({}, [])}, fh)
    with pytest.raises(SystemExit, match="older format"):
        run_bo.main(PHASE2 + ["--workers", "1"])
    other = run_bo.build_jobs(100, 79, ["branin", "camel"], ["sym10"], ["mu_obs"], 10, 40)
    run_bo.save_checkpoint(str(ck), other, {})
    with pytest.raises(SystemExit, match="another job list"):
        run_bo.main(PHASE2 + ["--workers", "1"])


def test_checkpoint_of_the_same_job_list_is_resumed(results, monkeypatch, capsys):
    calls = []

    def counting(*args, **kwargs):
        calls.append(args)
        return fake_run_bo(*args, **kwargs)

    monkeypatch.setattr(run_bo, "run_bo", counting)
    jobs = reg.registered_jobs()
    results.mkdir()
    run_bo.save_checkpoint(str(results / "bo_checkpoint_phase2.pkl"), jobs,
                           {j: run_bo.job(j) for j in jobs[:6]})
    calls.clear()
    run_bo.main(PHASE2 + ["--dry-run"])
    assert "matches this job list, 6 runs done" in capsys.readouterr().out
    run_bo.main(PHASE2 + ["--workers", "1"])
    assert len(calls) == 474
    assert len(pd.read_csv(results / "bo_final_phase2.csv")) == 480


# ---------------------------------------------------------------- records (run_bo -> analysis) --
def test_mocked_phase2_run_gives_records_that_the_analysis_accepts(results, monkeypatch):
    monkeypatch.setattr(run_bo, "run_bo", fake_run_bo)
    run_bo.main(PHASE2 + ["--workers", "1"])
    final = pd.read_csv(results / "bo_final_phase2.csv", float_precision="round_trip")
    fits = pd.read_csv(results / "bo_curves_phase2.csv", float_precision="round_trip")
    assert len(final) == 480 and not final.duplicated(pa.KEY).any()
    assert set(map(tuple, final[pa.KEY].itertuples(index=False))) == reg.registered_keys()
    assert len(fits) == 479 * reg.N_FITS                   # every successful run, iter 0-40
    assert len(pa.analyse(final, pa.PHASE2_SEEDS, fits)) == 4

    def rec(problem, model, seed):
        return final[(final.problem == problem) & (final.model == model) & (final.seed == seed)].iloc[0]

    failed = rec("camel", "VI-t", 123)
    assert failed.status == "failure" and "mock failure" in failed.failure_reason
    assert np.isnan(failed.regret) and pd.isna(failed.reliability_flag)
    assert rec("branin", "Laplace-t", 101).reliability_flag == "unreliable"
    assert rec("branin", "Laplace-t", 101).n_fallback == 1
    assert rec("branin", "Laplace-t", 102).reliability_flag == "caution"
    assert rec("branin", "VI-t", 103).reliability_flag == "caution"
    assert rec("branin", "VI-t", 103).n_vi_search_max_inner == 1
    assert rec("camel", "VI-t", 104).reliability_flag == "unreliable"
    assert (final[final.model == "GP"].reliability_flag == "none").all()
    assert (final[final.status == "success"].n_fallback.notna()).all()   # 0 for GP and VI-t
    with open(results / "bo_checkpoint_phase2.pkl", "rb") as fh:
        assert pickle.load(fh)["format"] == run_bo.CHECKPOINT_FORMAT


def test_all_480_jobs_failing_is_written_and_analysed(results, monkeypatch, capsys):
    """Every registered job fails: both files still have all their columns (the per-fit file is
    header-only), the summary does not stop, and the analysis gives 80 ties per comparison."""
    monkeypatch.setattr(run_bo, "run_bo", fake_run_bo)
    ok_run, ok_fits = run_bo.job(("branin", "sym10", "vi", "mu_obs", 100, 10, 40))   # successful

    def always_fails(*args, **kwargs):
        raise RuntimeError("mock failure")

    monkeypatch.setattr(run_bo, "run_bo", always_fails)
    run_bo.main(PHASE2 + ["--workers", "1"])
    out = capsys.readouterr().out
    assert "failed runs: 480" in out and "no regret values" in out

    final = pd.read_csv(results / "bo_final_phase2.csv", float_precision="round_trip")
    fits = pd.read_csv(results / "bo_curves_phase2.csv", float_precision="round_trip")
    assert list(final.columns) == run_bo.RUN_COLUMNS == list(ok_run)      # same as a successful run
    assert list(fits.columns) == run_bo.CURVE_COLUMNS == list(ok_fits[0])
    assert len(final) == 480 and not final.duplicated(pa.KEY).any()
    assert set(map(tuple, final[pa.KEY].itertuples(index=False))) == reg.registered_keys()
    assert (final.status == "failure").all() and final.failure_reason.str.contains("mock failure").all()
    assert final[run_bo.RUN_COLUMNS[9:]].isna().all().all()               # rmse to reliability_flag
    assert len(fits) == 0

    res = pa.analyse(final, pa.PHASE2_SEEDS, fits)
    assert len(res) == 4
    assert (res.failed_robust == 80).all() and (res.failed_gp == 80).all()
    assert (res.ties == 80).all() and (res.n_used == 0).all()
    assert (res.p_sign == 1.0).all() and (res.p_sign_holm == 1.0).all() and not res.reject_H0.any()
    assert (res.q90_robust == np.inf).all() and (res.q90_gp == np.inf).all()


def test_job_record_keeps_the_phase1_columns(monkeypatch):
    """clean_checkout_audit.py calls run_bo.job with this 7-tuple and compares every stored
    column of results/bo_final.csv; these columns, and n_fallback = 0 for GP and VI-t, stay."""
    monkeypatch.setattr(run_bo, "run_bo", fake_run_bo)
    for m in ("gp", "laplace", "vi"):
        final, curves = run_bo.job(("branin", "gaussian", m, "y_best", 0, 10, 40))
        assert set(PHASE1_COLUMNS) <= set(final)
        assert final["n_fallback"] == 0 and final["status"] == "success"
        assert [c["iter"] for c in curves] == list(range(41))
        assert {"regret", "regret_naive", "regret_oracle"} <= set(curves[0])


# ---------------------------------------------------------------- diagnostic recording -------
def data_2d(n=15, seed=1):
    rng = np.random.default_rng(seed)
    X = rng.random((n, 2))
    y = np.sin(3 * X[:, 0]) * np.cos(2 * X[:, 1]) + 0.05 * rng.standard_normal(n)
    y[2] += 3.0
    return X, y


@pytest.mark.parametrize("cls", [LaplaceStudentTGP, VIStudentTGP, ExactGP])
def test_recording_the_diagnostics_changes_no_fit(cls):
    """Two models fitted in the same sequence (with warm starts, as in the BO loop), one with the
    diagnostics recorded after each fit and one without, give bit-identical fits."""
    X, y = data_2d()
    grid = np.random.default_rng(5).random((60, 2))
    a = cls(2, rng=np.random.default_rng(3), n_restarts=1)
    b = cls(2, rng=np.random.default_rng(3), n_restarts=1)
    for n in (12, 15):
        n_inner = len(getattr(a, "inner_log", ()))
        a.fit(X[:n], y[:n])
        d = fit_diagnostics(a, n_inner)
        b.fit(X[:n], y[:n])
        assert np.array_equal(a.theta, b.theta)
        for u, v in zip(a.predict_f(grid), b.predict_f(grid)):
            assert np.array_equal(u, v)
        if cls is LaplaceStudentTGP:
            assert np.isfinite(d["min_eig_B"]) and all(np.isnan(d[k]) for k in VI_KEYS)
            if not a.fallback:                 # B = L^T (K^-1 + W) L is positive definite
                assert d["min_eig_B"] > 0
        elif cls is VIStudentTGP:
            assert np.isnan(d["min_eig_B"]) and all(d[k] in (0.0, 1.0) for k in VI_KEYS)
            assert d["vi_not_converged"] == float(not a.inner_log[-1]["converged"])
        else:
            assert all(np.isnan(v) for v in d.values())


def test_vi_diagnostics_separate_the_fitted_loop_from_the_search():
    m = VIStudentTGP(2)
    m.inner_log = [dict(converged=True, n_decrease=0), dict(converged=False, n_decrease=0),   # fit 1
                   dict(converged=True, n_decrease=0), dict(converged=True, n_decrease=2)]    # fit 2
    d = fit_diagnostics(m, 2)                  # fit 2: search converged, fitted loop decreased
    assert (d["vi_not_converged"], d["vi_elbo_decrease"], d["vi_search_max_inner"]) == (0.0, 1.0, 0.0)
    d = fit_diagnostics(m, 0)                  # loops 0-2 as the search: one stopped at max_inner
    assert d["vi_search_max_inner"] == 1.0
    m.inner_log.append(dict(converged=False, n_decrease=0))
    assert fit_diagnostics(m, 4)["vi_not_converged"] == 1.0


def test_vi_inner_loop_stopped_at_max_inner_is_recorded():
    X, y = data_2d()
    m = VIStudentTGP(2, rng=np.random.default_rng(3), n_restarts=0, max_inner=1)
    m.fit(X, y)
    d = fit_diagnostics(m, 0)
    assert d["vi_not_converged"] == float(not m.inner_log[-1]["converged"])
    assert d["vi_search_max_inner"] == float(any(not e["converged"] for e in m.inner_log[:-1]))
    assert d["vi_search_max_inner"] == 1.0     # one inner step cannot converge from the start


def test_bo_loop_records_the_diagnostics_of_every_fit():
    """2 BO iterations on a synthetic 1-D toy function (not a benchmark, not a registered job):
    the history has one value of every diagnostic per fit, and run_bo.py turns it into per-fit
    rows and a run flag."""
    toy = Problem("toy", lambda X: np.sum((X - 0.3) ** 2, axis=1), np.array([[0.0, 1.0]]), 0.0, 99)
    for name in ("laplace", "vi", "gp"):
        r = real_run_bo(toy, NOISES["gaussian"], name, "mu_obs", seed=0, n_init=4, n_iter=2)
        h = r["history"]
        assert all(len(h[k]) == 3 for k in DIAGNOSTIC_KEYS + ("fallback", "regret"))
        label = MODEL_LABELS[name]
        rows = run_bo.fit_rows(label, h)
        d = run_bo.run_diagnostics(label, rows)
        assert len(rows) == 3 and d["reliability_flag"] in reg.FLAGS
        if name == "laplace":
            assert np.isfinite(h["min_eig_B"]).all() and d["min_eig_B"] == h["min_eig_B"].min()
        elif name == "vi":
            assert all(set(h[k]) <= {0.0, 1.0} for k in VI_KEYS)
        else:
            assert all(np.isnan(h[k]).all() for k in DIAGNOSTIC_KEYS) and d["reliability_flag"] == "none"
