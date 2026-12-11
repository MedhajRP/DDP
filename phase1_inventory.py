"""Phase-1 inventory: version status, failures and adverse outcomes of every stored run.

This script does NOT fit any model and does NOT run any BO. It only reads the stored result
files and the Git history, so it can be re-run in a few seconds.

It writes
  results/run_status_studyB.csv : one row for each of the 2,520 Study B runs, with
        - the code version of the stored value (all stored values are legacy, 4814dca code),
        - whether a corrected-code value exists (only for VI-t, results/vi_corrected_runs.csv),
        - whether the run is legacy-only,
        - its reliability flag (results/reliability_flags.csv),
        - whether it was screened with the Laplace-t Hessian rule (it was not, see below).
  audit/phase1_inventory.txt    : the commit history of main, the counts behind the
        statements in PHASE1_ACCEPTANCE.md, the list of the 646 legacy-only VI-t runs by cell,
        the failure / fallback / flag counts, and every cell where a robust model is worse
        than the GP.

Usage: py phase1_inventory.py
"""
import os
import subprocess

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
LEGACY = "4814dca63cd5dc0e4a50fb119bc061a8c4f1efd0"
CORRECTED = "48d12de979cc4d89c2ff17c7b9c8bf86b5e47df7"
KEY = ["problem", "noise", "model", "incumbent", "seed"]

# What each Phase-1 commit on main is.
ROLES = {
    "bd188d9": "first upload; its robustbo/ code produced the stored Study A and Study B results",
    "4814dca": "LEGACY reference code (old VI-t stopping rule); same robustbo/ as bd188d9",
    "48d12de": "CORRECTED code (VI-t stopping rule fixed, ELBO traces, opt_log); .pyc removed",
    "1334bb4": "adds the clean-checkout audit of 48d12de only (no code change)",
    "3e64e8c": "reconciliation: release table, reliability flags, 34 extra VI-t reruns (no model code change)",
    "13c25c5": "adds the clean-checkout audit of 3e64e8c only (no code change)",
    "f22ac0b": "sign test added, deterministic PDFs, hand-edited text outputs fixed (no model code change)",
}


def git(*args):
    return subprocess.run(["git", *args], cwd=HERE, capture_output=True, text=True).stdout.strip()


def main():
    out = []
    log = out.append

    # ------------------------------------------------------------------ 1. commits
    log("Phase-1 inventory (phase1_inventory.py; reads stored files only, no model is fitted)")
    log("=" * 96)
    log("1. Phase-1 commits on branch main (oldest first)")
    # Only the fixed, already-pushed Phase-1 commits are listed, so that this file is the same
    # when it is regenerated from any later commit (later commits: see `git log`).
    for short, role in ROLES.items():
        full, date = git("log", "-1", "--format=%H|%ad", "--date=format:%Y-%m-%d %H:%M", short).split("|")
        log(f"   {full}  {date}  {role}")
    model_code_changes = git("log", "--reverse", "--format=%h", "f22ac0b", "--", "robustbo").split()
    log(f"   commits that change robustbo/ (the model code): {', '.join(model_code_changes)}")
    log("   -> the model code of every later commit is the same as in 48d12de; only scripts,")
    log("      documentation and audit files changed after that.")
    log("   Note: the README section 'Revision (review of 31 October)' refers to an audit of commit")
    log("   118736c. That commit was made locally, audited, and then replaced by f22ac0b before")
    log("   pushing, so 118736c is not on main. Its code is the same as f22ac0b (only README.md and")
    log("   audit/ differ), but it cannot be checked out from GitHub. The audit of the final")
    log("   pushed commit (audit/clean_<commit>/) replaces it as the evidence.")

    # ------------------------------------------------------------------ 2. Study B run status
    fin = pd.read_csv(os.path.join(RES, "bo_final.csv"), float_precision="round_trip")
    vi = pd.read_csv(os.path.join(RES, "vi_corrected_runs.csv"), float_precision="round_trip")
    vi["model"] = "VI-t"
    flags = pd.read_csv(os.path.join(RES, "reliability_flags.csv"))
    flags = flags[flags.study == "B"][KEY + ["level", "reasons"]]

    st = fin[KEY + ["regret", "n_fallback"]].rename(columns={"regret": "stored_regret"})
    st["stored_value_code"] = "legacy (4814dca)"
    st = st.merge(vi[["problem", "noise", "model", "incumbent", "seed", "regret", "source"]]
                  .rename(columns={"regret": "corrected_regret", "source": "corrected_source"}),
                  on=KEY, how="left")
    st = st.merge(flags.rename(columns={"level": "reliability_flag", "reasons": "flag_reason"}),
                  on=KEY, how="left")
    st["reliability_flag"] = st["reliability_flag"].fillna("none")
    st["flag_reason"] = st["flag_reason"].fillna("")
    st["failed"] = "no" if "failed" not in fin else np.where(fin["failed"].notna(), "yes", "no")

    def status(r):
        if r.model != "VI-t":
            return "same under both versions"           # only the VI-t stopping rule changed
        if pd.isna(r.corrected_regret):
            return "legacy only"
        if abs(r.corrected_regret - r.stored_regret) <= 1e-12:
            return "legacy + corrected (equal)"
        return "legacy + corrected (changed)"

    st["version_status"] = st.apply(status, axis=1)
    st["corrected_minus_stored"] = st.corrected_regret - st.stored_regret
    st["hessian_screened"] = np.where(st.model == "Laplace-t", "no (min eig(B) not recorded in Study B)",
                                      "not applicable")
    cols = KEY + ["stored_regret", "stored_value_code", "version_status", "corrected_regret",
                  "corrected_minus_stored", "corrected_source", "failed", "n_fallback",
                  "reliability_flag", "flag_reason", "hessian_screened"]
    st = st[cols].sort_values(KEY)
    st.to_csv(os.path.join(RES, "run_status_studyB.csv"), index=False)

    log("")
    log("2. Study B runs by code-version status (results/run_status_studyB.csv)")
    log(f"   stored runs: {len(st)} (expected 2 problems x 7 noises x 3 models x 3 incumbents x 20 seeds = 2520)")
    tab = st.groupby(["model", "version_status"]).size()
    for (m, s), n in tab.items():
        log(f"   {m:10s} {s:32s} {n:5d}")
    n_vi = (st.model == "VI-t").sum()
    n_cor = st.version_status.str.startswith("legacy + corrected").sum()
    n_leg = (st.version_status == "legacy only").sum()
    log(f"   VI-t: {n_vi} runs = {n_cor} with a corrected-code value + {n_leg} legacy only")
    assert n_cor + n_leg == n_vi
    ch = st[st.version_status == "legacy + corrected (changed)"]
    log(f"   changed by the correction: {len(ch)} runs, max |final regret change| "
        f"{ch.corrected_minus_stored.abs().max():.1e}")
    for r in ch.itertuples():
        log(f"      {r.problem}/{r.noise}/{r.model}/{r.incumbent}/seed {r.seed}: "
            f"{r.stored_regret:.6f} -> {r.corrected_regret:.6f}")
    log("   Legacy-only VI-t runs per cell (number of seeds out of 20 that have only the legacy value):")
    lo = st[st.version_status == "legacy only"]
    cell = lo.groupby(["problem", "noise", "incumbent"]).seed.agg(["count", "min", "max"])
    for (p, nz, inc), r in cell.iterrows():
        log(f"      {p:7s} {nz:10s} {inc:10s} {int(r['count']):3d}  (seeds {int(r['min'])}-{int(r['max'])})")
    full = st[(st.model == "VI-t")].groupby(["problem", "noise", "incumbent"]).corrected_regret.count()
    log(f"   VI-t cells with all 20 seeds corrected: "
        f"{', '.join('/'.join(k) for k, v in full.items() if v == 20)}")

    # ------------------------------------------------------------------ 3. failures
    reg = pd.read_csv(os.path.join(RES, "regression.csv"))
    sa_flags = pd.read_csv(os.path.join(RES, "reliability_flags.csv"))
    sa_flags = sa_flags[sa_flags.study == "A"]
    hess = pd.read_csv(os.path.join(RES, "laplace_studyA_hessian.csv"))
    eig_col = [c for c in hess.columns if "eig" in c.lower()][0]
    log("")
    log("3. Failures, fallbacks and flags (nothing is removed from any table or test)")
    log(f"   Study A fits stored: {len(reg)} (expected 2 x 8 noises x 30 seeds x 3 models = 1440); "
        f"rows with a missing value: {int(reg.isna().any(axis=1).sum())}")
    log(f"   Study B runs that raised an exception: {(st.failed == 'yes').sum()} of {len(st)} "
        f"(run_bo.py records a 'failed' column when this happens; bo_final.csv has none)")
    log(f"   Study B runs with a Laplace-t covariance fallback: {(st.n_fallback > 0).sum()} "
        f"(total fallback fits: {int(st.n_fallback.sum())})")
    log(f"   Study A Laplace-t fits with min eig(B) < 1e-2: {(hess[eig_col] < 1e-2).sum()} of {len(hess)}; "
        f"< 1e-4: {(hess[eig_col] < 1e-4).sum()}")
    log("   Study A reliability flags (fits; a fit counts once, with its worst flag):")
    for (m, lv), n in sa_flags.groupby(["model", "level"]).size().items():
        log(f"      {m:10s} {lv:10s} {n:4d}")
    log("   Study B reliability flags (runs):")
    for (m, lv), n in st[st.reliability_flag != "none"].groupby(["model", "reliability_flag"]).size().items():
        log(f"      {m:10s} {lv:10s} {n:4d}")
    log(f"   Study B Laplace-t runs NOT screened with the Hessian rule: {(st.model == 'Laplace-t').sum()} "
        "(min eig(B) was not recorded during Study B; screening needs a re-run, which is on hold)")
    log("   All flagged runs stay in every table, test and figure. The flags are reported next to")
    log("   the results; they are not used to drop runs.")

    # ------------------------------------------------------------------ 4. adverse outcomes
    c = pd.read_csv(os.path.join(RES, "bo_contrasts.csv"))
    s = c[(c.family == "surrogate") & (c.B == "GP")].copy()
    log("")
    log(f"4. Where a robust surrogate is worse than the GP (same incumbent, {len(s)} contrasts, legacy values)")
    worse = s[(s.med_diff > 0) | (s.loss >= 0.5) | (s.q90_A > s.q90_B) | (s.max_A > s.max_B)]
    log(f"   median favours GP: {(s.med_diff > 0).sum()}; robust loses in >= half the seeds: "
        f"{(s.loss >= 0.5).sum()}; higher 90th-percentile regret: {(s.q90_A > s.q90_B).sum()}; "
        f"higher worst-seed regret: {(s.max_A > s.max_B).sum()}; at least one of these: {len(worse)}")
    log("   problem noise      robust     incumbent  med d     loss  q90 robust/GP     max robust/GP")
    for r in worse.sort_values(["problem", "noise", "held_fixed", "A"]).itertuples():
        log(f"   {r.problem:7s} {r.noise:10s} {r.A:10s} {r.held_fixed:10s} {r.med_diff:+.4f}  "
            f"{r.loss:.2f}  {r.q90_A:6.3f}/{r.q90_B:6.3f}   {r.max_A:6.3f}/{r.max_B:6.3f}")

    with open(os.path.join(HERE, "audit", "phase1_inventory.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
