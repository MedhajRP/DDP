"""Study B - Bayesian optimisation under matched settings, and the registered Phase-2 runs.

problem x noise x surrogate {GP, Laplace-t, VI-t} x EI incumbent
{y_best, mu_obs, mu_global} x seed. For a given (problem, seed) all cells share the initial
design, the noise sequence (indexed by evaluation number) and the algorithmic RNG seed.

Usage:
  py run_bo.py [--first-seed 0] [--seeds 20] [--problems ...] [--noises ...] [--incumbents ...]
               [--n-init 10] [--n-iter 40] [--workers 11] [--tag ""] [--dry-run]
  Without the selection options the job list is the Phase-1 Study B list (2,520 runs).
  The registered Phase-2 runs (PHASE2_PROTOCOL.md section 9; not run yet):
      py run_bo.py --first-seed 100 --seeds 80 --noises sym10 --incumbents mu_obs --tag _phase2
  --dry-run checks the selection and the output paths and lists the jobs; it runs no BO job and
  writes nothing.

Output (record format: PHASE2_SCHEMA.md):
  results/bo_final{tag}.csv   one record per run: key, status, failure_reason, budget, metrics,
                              regret, run-level diagnostics and reliability_flag
  results/bo_curves{tag}.csv  one row per fit (iter 0..n_iter): regret and the per-fit diagnostics

Protection of existing results (nothing is run or written if a check fails):
  * an existing output file is never overwritten;
  * a checkpoint is resumed only if it was written for exactly the same job list;
  * seeds 100-179 are reserved for the registered Phase-2 jobs: a selection that uses them must be
    exactly the 480 registered jobs (phase2_registry.py) with --tag _phase2, and --tag _phase2 is
    refused for any other selection. So Phase-2 runs cannot write to or resume from Phase-1 files.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import pickle
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

import phase2_registry as reg
from robustbo import MODEL_LABELS, NOISES, PROBLEMS
from robustbo.acquisition import INCUMBENTS
from robustbo.bo import run_bo

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
BO_NOISES = ("gaussian", "student_t", "sym05", "sym10", "sym20", "down10", "down20")
MODEL_ORDER = ("laplace", "vi", "gp")
CHECKPOINT_FORMAT = 2          # {"format": 2, "jobs": [...], "done": {job: (record, fit rows)}}
# Columns of the two output files, in this order. They are always written in full, also when some or
# all runs failed (a failed run leaves its result columns empty and has no per-fit rows).
KEY_COLUMNS = ["problem", "noise", "model", "incumbent", "seed"]
RUN_COLUMNS = KEY_COLUMNS + [
    "status", "failure_reason", "n_init", "n_iter", "rmse", "nlpd_f", "cov_f", "width_f", "regret",
    "regret_naive", "regret_oracle", "sigma", "n_outliers", "wall", "fit_time", "n_fallback",
    "min_eig_B", "n_vi_not_converged", "n_vi_elbo_decrease", "n_vi_search_max_inner",
    "reliability_flag"]
CURVE_COLUMNS = KEY_COLUMNS + [
    "iter", "regret", "regret_naive", "regret_oracle", "fallback", "vi_not_converged",
    "vi_elbo_decrease", "vi_search_max_inner", "min_eig_B", "fit_flag"]


class SelectionError(ValueError):
    """The selected jobs, output files or checkpoint are not allowed; nothing is run or written."""


# ---------------------------------------------------------------- one run -------------------
def fit_rows(label, h):
    """Per-fit diagnostics of one run: the indicators that apply to the model (0/1), min eig(B)
    for Laplace-t, NaN for the others, and the flag of each fit."""
    rows = []
    for t in range(len(h["regret"])):
        r = dict.fromkeys(reg.ALL_FIT_INDICATORS + ("min_eig_B",), np.nan)
        for c in reg.FIT_INDICATORS[label]:
            r[c] = int(h[c][t])
        if label == "Laplace-t":
            r["min_eig_B"] = float(h["min_eig_B"][t])
        flag_args = {c: r[c] for c in reg.FIT_INDICATORS[label]}
        r["fit_flag"] = reg.fit_flag(label, min_eig_B=r["min_eig_B"], **flag_args)
        rows.append(r)
    return rows


def run_diagnostics(label, fits):
    """Run-level values from the per-fit rows: counts over the fits, the smallest min eig(B), and
    the worst flag of the fits (PHASE2_PROTOCOL.md section 8)."""
    d = dict.fromkeys(("min_eig_B",) + reg.ALL_RUN_COUNTS[1:], np.nan)
    if label == "Laplace-t":
        d["min_eig_B"] = min(f["min_eig_B"] for f in fits)
    for c in reg.FIT_INDICATORS[label]:
        if c != "fallback":                      # n_fallback is written for every model below
            d[reg.COUNT_OF[c]] = int(sum(f[c] for f in fits))
    d["reliability_flag"] = reg.worst(f["fit_flag"] for f in fits)
    return d


def job(args):
    pkey, nkey, mname, inc, seed, n_init, n_iter = args
    t0 = time.perf_counter()
    label = MODEL_LABELS[mname]
    key = dict(problem=pkey, noise=nkey, model=label, incumbent=inc, seed=seed)
    try:
        r = run_bo(PROBLEMS[pkey], NOISES[nkey], mname, inc, seed, n_init=n_init, n_iter=n_iter)
    except Exception as exc:                      # recorded as a failure, never dropped
        return dict(key, status="failure", failure_reason=repr(exc), n_init=n_init, n_iter=n_iter), []
    h = r["history"]
    fits = fit_rows(label, h)
    final = dict(key, status="success", failure_reason="", n_init=n_init, n_iter=n_iter,
                 **r["final"], regret=h["regret"][-1], regret_naive=h["regret_naive"][-1],
                 regret_oracle=h["regret_oracle"][-1], sigma=h["sigma"][-1],
                 n_outliers=int(r["is_outlier"].sum()), wall=time.perf_counter() - t0,
                 fit_time=float(h["fit_time"].mean()), n_fallback=int(h["fallback"].sum()),
                 **run_diagnostics(label, fits))
    curves = [dict(key, iter=t, regret=h["regret"][t], regret_naive=h["regret_naive"][t],
                   regret_oracle=h["regret_oracle"][t], **fits[t]) for t in range(len(h["regret"]))]
    return final, curves


def job_keyed(args):
    return args, job(args)


# ---------------------------------------------------------------- selection and checks ------
def build_jobs(first_seed, n_seeds, problems, noises, incumbents, n_init, n_iter):
    return [(p, nz, m, inc, s, n_init, n_iter)
            for s in range(first_seed, first_seed + n_seeds) for p in problems for nz in noises
            for m in MODEL_ORDER for inc in incumbents]


def output_paths(tag):
    return dict(final=os.path.join(RESULTS, f"bo_final{tag}.csv"),
                curves=os.path.join(RESULTS, f"bo_curves{tag}.csv"),
                checkpoint=os.path.join(RESULTS, f"bo_checkpoint{tag}.pkl"))


def rel(path):
    try:
        return os.path.relpath(path, HERE).replace(os.sep, "/")
    except ValueError:                            # another drive (Windows)
        return path


def check_selection(jobs, tag):
    """Returns True if jobs are exactly the registered Phase-2 jobs; raises SelectionError if the
    selection is empty, has duplicates, or breaks the Phase-2 seed/tag reservation."""
    if not jobs:
        raise SelectionError("no job is selected")
    if len(set(jobs)) != len(jobs):
        raise SelectionError(f"the job list has duplicates ({len(jobs)} jobs, {len(set(jobs))} unique)")
    registered = reg.registered_jobs()
    is_phase2 = len(jobs) == len(registered) and set(jobs) == set(registered)
    if tag == reg.TAG and not is_phase2:
        extra, missing = len(set(jobs) - set(registered)), len(set(registered) - set(jobs))
        raise SelectionError(f"--tag {reg.TAG} is reserved for the {len(registered)} registered Phase-2 "
                             f"jobs; this selection has {extra} unregistered jobs and misses "
                             f"{missing} registered ones")
    if any(j[4] in reg.SEEDS for j in jobs) and not (is_phase2 and tag == reg.TAG):
        raise SelectionError(f"seeds {reg.SEEDS[0]}-{reg.SEEDS[-1]} are reserved for the registered "
                             f"Phase-2 jobs, which must be run exactly as registered with --tag {reg.TAG}")
    return is_phase2


def check_outputs(paths):
    for k in ("final", "curves"):
        if os.path.exists(paths[k]):
            raise SelectionError(f"{rel(paths[k])} exists, and existing results are never "
                                 f"overwritten (use a new --tag)")


def load_checkpoint(path, jobs):
    """The finished runs of a checkpoint written for exactly this job list ({} if none)."""
    if not os.path.exists(path):
        return {}
    with open(path, "rb") as fh:
        ck = pickle.load(fh)
    if not (isinstance(ck, dict) and ck.get("format") == CHECKPOINT_FORMAT):
        raise SelectionError(f"{rel(path)} is a checkpoint of an older format and is not resumed "
                             f"(use a new --tag)")
    if ck["jobs"] != list(jobs):
        raise SelectionError(f"{rel(path)} was written for another job list and is not resumed "
                             f"(use a new --tag)")
    return ck["done"]


def save_checkpoint(path, jobs, done):
    with open(path + ".tmp", "wb") as fh:
        pickle.dump(dict(format=CHECKPOINT_FORMAT, jobs=list(jobs), done=done), fh)
    os.replace(path + ".tmp", path)


def write_new_csv(df, path):
    with open(path, "x", newline="") as fh:     # "x": fails if the file appeared meanwhile
        df.to_csv(fh, index=False)


def results_iter(todo, workers):
    if workers == 1:                              # in-process (also used by the mocked tests)
        for j in todo:
            yield job_keyed(j)
        return
    with Pool(workers) as pool:
        yield from pool.imap_unordered(job_keyed, todo)


def describe(jobs, paths, is_phase2, n_done):
    seeds = sorted({j[4] for j in jobs})
    print("DRY RUN: no BO job is run and nothing is written.")
    print(f"  jobs       : {len(jobs)} ({len(set(jobs))} unique)")
    print(f"  seeds      : {seeds[0]}-{seeds[-1]} ({len(seeds)} seeds)")
    for name, i in (("problems", 0), ("noises", 1), ("incumbents", 3)):
        print(f"  {name:11s}: {', '.join(dict.fromkeys(j[i] for j in jobs))}")
    print(f"  models     : {', '.join(MODEL_LABELS[m] for m in dict.fromkeys(j[2] for j in jobs))}")
    n_init, n_iter = jobs[0][5], jobs[0][6]
    print(f"  budget     : {n_init} initial points + {n_iter} EI steps ({n_iter + 1} fits per run)")
    print(f"  outputs    : {rel(paths['final'])}, {rel(paths['curves'])} (new files)")
    ck = rel(paths["checkpoint"])
    print(f"  checkpoint : {ck} " + (f"(matches this job list, {n_done} runs done)" if n_done
                                     else "(none, or empty)"))
    print("  registry   : " + (f"exactly the {reg.N_RECORDS} registered Phase-2 jobs (phase2_registry.py)"
                               if is_phase2 else "not the Phase-2 selection"))


# ---------------------------------------------------------------- main ----------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--first-seed", type=int, default=0)
    ap.add_argument("--seeds", type=int, default=20, help="number of seeds, from --first-seed on")
    ap.add_argument("--n-init", type=int, default=10)
    ap.add_argument("--n-iter", type=int, default=40)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--problems", nargs="+", choices=list(PROBLEMS), default=list(PROBLEMS))
    ap.add_argument("--noises", nargs="+", choices=BO_NOISES, default=list(BO_NOISES))
    ap.add_argument("--incumbents", nargs="+", choices=INCUMBENTS, default=list(INCUMBENTS))
    ap.add_argument("--tag", default="")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    jobs = build_jobs(a.first_seed, a.seeds, a.problems, a.noises, a.incumbents, a.n_init, a.n_iter)
    paths = output_paths(a.tag)
    try:
        if a.first_seed < 0 or a.seeds < 1 or a.n_init < 1 or a.n_iter < 0 or a.workers < 1:
            raise SelectionError("--first-seed must be >= 0, --seeds, --n-init and --workers >= 1, "
                                 "--n-iter >= 0")
        is_phase2 = check_selection(jobs, a.tag)
        check_outputs(paths)
        done = load_checkpoint(paths["checkpoint"], jobs)
    except SelectionError as exc:
        raise SystemExit(f"run_bo: {exc}. Nothing was run or written.")
    if a.dry_run:
        describe(jobs, paths, is_phase2, len(done))
        return jobs

    os.makedirs(RESULTS, exist_ok=True)
    todo = [j for j in jobs if j not in done]
    print(f"{len(done)} runs already done, {len(todo)} to go", flush=True)
    t0 = time.time()
    for i, (j, res) in enumerate(results_iter(todo, a.workers), 1):
        done[j] = res
        if i % 25 == 0 or i == len(todo):
            save_checkpoint(paths["checkpoint"], jobs, done)
            print(f"{len(done)}/{len(jobs)} runs  {time.time() - t0:.0f}s", flush=True)
    finals = [done[j][0] for j in jobs]
    curves = [c for j in jobs for c in done[j][1]]
    check_outputs(paths)
    df = pd.DataFrame(finals, columns=RUN_COLUMNS)
    write_new_csv(df, paths["final"])
    write_new_csv(pd.DataFrame(curves, columns=CURVE_COLUMNS), paths["curves"])
    print("failed runs:", int(df.status.eq("failure").sum()))
    if df["regret"].notna().any():
        print(df.groupby(["problem", "noise", "model", "incumbent"])["regret"].median().unstack().round(3))
    else:
        print("no regret values (every run failed)")
    return jobs


if __name__ == "__main__":
    main()
