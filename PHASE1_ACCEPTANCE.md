# Phase-1 acceptance package

This file answers the Phase-1 acceptance queries. Everything here is built from the stored results, the Git history and `phase1_inventory.py`, which only reads stored files and writes `results/run_status_studyB.csv` and `audit/phase1_inventory.txt`.

The audited version of this package is commit a0d31ed25b51cd14883ab49fea4cae03f773e025 (short a0d31ed). Its clean-checkout audit is in `audit/clean_a0d31ed/`, which was added in the next commit, 89e86eb. The first version of this package, commit 38d6e59, and its audit in `audit/clean_38d6e59/` (commit 5407d85) are replaced by a0d31ed and its audit.

Note: all clean-checkout runs mentioned here were run by me on my own laptop. They are my execution evidence, not an independent replication. Section 2 gives the commands so that the check can be repeated on another machine.


## Item 1. Version-pinned reconciliation of source and results

### 1.1 Code versions

| Commit | Date | What it is |
|---|---|---|
| bd188d9 | 13 Oct | first upload; its `robustbo/` code produced the stored Study A and Study B results |
| 4814dca | 21 Oct | legacy reference code (old VI-t stopping rule); `robustbo/` is the same as in bd188d9 |
| 48d12de | 25 Oct | corrected code (VI-t stopping rule fixed, ELBO traces, opt_log); .pyc files removed |
| 1334bb4 | 25 Oct | adds the clean-checkout audit of 48d12de only |
| 3e64e8c | 30 Oct | reconciliation: release table, reliability flags, 34 extra VI-t reruns |
| 13c25c5 | 30 Oct | adds the clean-checkout audit of 3e64e8c only |
| f22ac0b | 15 Nov | sign test added, PDFs made deterministic, hand-edited text outputs fixed |
| a0d31ed | 11 Dec | this package: this file, the Phase-2 protocol, the inventory, power and analysis scripts, requirements.txt |

The other commits of this package on main are: 38d6e59 (first version of the package), 5407d85 (clean-checkout audit of 38d6e59, `audit/clean_38d6e59/`), 0c4ba65 (change to section 10 of the protocol), and 89e86eb (clean-checkout audit of a0d31ed, `audit/clean_a0d31ed/`, and the commit references in this file and the README). None of them changes `robustbo/`.

The model code (`robustbo/`) was changed only in bd188d9, 4814dca and 48d12de. All later commits change only scripts, documentation and audit files, so the model code of every later commit is the same as the corrected code of 48d12de. The full hashes of the commits up to f22ac0b are in `audit/phase1_inventory.txt`.

One correction about the history. The README section "Revision (review of 31 October)" pointed to an audit of commit 118736c. I made and audited that commit locally, but I then replaced it with f22ac0b before pushing. So 118736c is not on GitHub and cannot be checked out. Its code is the same as f22ac0b (only README.md and audit/ differ), but the evidence should point to a commit that exists on main. For this reason I ran a new clean-checkout audit of the pushed commit of this package (section 2).

### 1.2 Which outputs are legacy and which are corrected

All stored results (`results/regression.csv`, `bo_final.csv`, `bo_curves.csv`) were produced by the legacy code. They are the reported results and I have not overwritten them. Outputs derived from them (paired tests, contrasts, tables, regret figures) are legacy-derived. The posterior checks, fixed-data runs, reliability flags and `vi_corrected_runs.csv` come from the corrected code. The full list is in the README section "Code versions and release table" and in `audit/release_table.txt`.

Only the VI-t stopping rule changed between the two versions. So GP and Laplace-t numbers are the same under both versions, and only VI-t numbers can differ.

### 1.3 Status of every Study B run, including the 646 legacy-only VI-t runs

`results/run_status_studyB.csv` has one row for each of the 2,520 stored Study B runs. For each run it gives the stored value, the code that produced it, whether a corrected-code value exists, the reliability flag, and whether it was screened with the Laplace-t Hessian rule.

| Model | Status | Runs |
|---|---|---|
| GP | same under both versions | 840 |
| Laplace-t | same under both versions | 840 |
| VI-t | legacy value and corrected value, equal | 190 |
| VI-t | legacy value and corrected value, different | 4 |
| VI-t | legacy value only | 646 |

So 194 of the 840 VI-t runs have a corrected-code value and 646 have only the legacy value.

- Which runs are legacy-only: seeds 3 to 19 of every VI-t cell, except the four cells used by the selected contrasts (sym10 with y_best and with mu_obs, on both problems), where all 20 seeds were re-run. The list by cell is in section 2 of `audit/phase1_inventory.txt`.
- Effect of the correction where it was checked: 4 of the 194 runs change, all on Branin, by at most 3.9e-3 in final regret. The 14 selected contrasts are fully on corrected values and do not change (smallest Holm p = 0.0591 in both versions).
- What this means for the 646 runs: I expect the change to be small there as well, but this is not shown. Any statement about VI-t outside the four sym10 cells is a statement about the legacy implementation, and I have written it that way in the README.


## Item 2. Clean-checkout run of the 22 tests and a targeted reproducibility check

### 2.1 What I ran

After committing this package I ran

    py clean_checkout_audit.py --commit a0d31ed

The script clones the repository into a new folder, checks out the commit, and then, using only the code of that commit:

1. records the environment (Python, package versions, `pip freeze`, Git settings);
2. computes three checksums for every tracked file (byte equality with the Git blob, Git's normalised comparison, and equality after CRLF to LF);
3. runs all 22 tests;
4. re-runs 12 Study A fits and 6 Study B runs (GP, Laplace-t and VI-t, including the one run with a Laplace-t covariance fallback) and compares 1,008 stored values with the new values;
5. re-runs every derived-output script and compares each output with the committed file.

The report is in `audit/clean_a0d31ed/clean_run_report.txt`. Result (exit code 0):

- Checkout: HEAD of the clone is a0d31ed and `git status` was clean.
- Files: all 113 tracked files are equal to the commit in Git's normalised comparison. 9 are byte-equal; the other 104 differ only by CRLF line endings (see 2.3 a).
- Tests: 22 passed.
- Re-executed runs: 1,008 stored values compared, 988 bit-identical. The 20 others are all in the one VI-t run changed by the stopping-rule correction (max difference 7.1e-4, see 2.3 c). This is the same result as for 48d12de.
- Derived outputs: all 23 regenerated outputs, including the 7 PDFs, are byte-equal to the checked-out files. `git status` was clean after regeneration.

### 2.2 How someone else can repeat it

On any computer with Git and Python 3.12:

    git clone https://github.com/MedhajRP/DDP DDP_check
    cd DDP_check
    git checkout a0d31ed
    python -m venv .venv
    .venv\Scripts\activate          (Linux / macOS: source .venv/bin/activate)
    python -m pip install -r requirements.txt
    python -m pytest -v -p no:cacheprovider
    python clean_checkout_audit.py --commit HEAD

The last command makes a second clone next to `DDP_check` and writes a new `audit/clean_<hash>/` folder inside `DDP_check`. The expected result is 22 passed, and 988 of 1,008 re-executed values equal to the stored values, for the reason given in 2.3 (c).

### 2.3 Explanation of the discrepancies

These are all the differences that have appeared in the audits so far, and the reason for each one.

a. Line endings. With `core.autocrlf = true` (the default of Git for Windows), text files are stored in Git with LF and written to disk with CRLF. Then `git status` and `git hash-object` say the files are unchanged, but the bytes are different. In every audit all tracked files were equal after CRLF to LF conversion.

b. Reading CSV files. With the default pandas parser a stored float can come back 1 unit in the last place (ulp) different. This was the cause of the 1e-16 differences in the first audit. The audit now reads with `float_precision="round_trip"`, and the difference is 0.

c. The VI-t stopping rule. The corrected code gives different values for one of the six audited BO runs (branin / sym10 / VI-t / mu_obs / seed 0): 20 of the 1,008 values, largest difference 7.1e-4. This is the real effect of the correction. It is the reason the corrected code is not bit-identical to the legacy results. With the legacy commit 4814dca, all 1,008 values are bit-identical.

d. Hand-edited generated files. In earlier commits I had edited a few header lines of generated text files by hand (`verify_gp.txt`, `calibration_check_summary.txt`, and later one word in `regression_branin.tex` and `bo_contrasts_summary.txt`). Regenerating them gave a different line. This was my mistake. Since f22ac0b the scripts print exactly the stored text, and I no longer edit generated files.

e. PDF creation time. PDFs used to contain the time they were made, so they could not be compared byte-wise. Since f22ac0b every figure is saved without a creation time and the audit compares PDFs byte-wise.

f. Other computers. The checks above were run with the package versions in `requirements.txt`, one BLAS thread, on Windows. On a computer with a different NumPy or BLAS build, the last digits of a result can differ. In BO, a tiny difference can change which point EI picks, and then the whole run goes a different way (I saw this in October when I replaced `inv()` by a Cholesky inverse). So on another computer I expect the 22 tests to pass (they use tolerances), but I cannot promise bit-identical BO runs. If they differ, the size of the difference should be compared with the seed-to-seed spread, not with zero.


## Item 3. Numerical problems, fallback rules, calibration limits and bad outcomes

No run has been removed from any table, test or figure. The flags below are reported next to the results. They are never used to drop runs.

### 3.1 Runs that failed or were incomplete

- Study A: 1,440 of 1,440 fits are stored, with no missing values.
- Study B: 2,520 of 2,520 runs are stored. `run_bo.py` records a `failed` column if a run raises an error, and there is no such column, so 0 runs failed.
- L-BFGS-B reports convergence in 99 to 100 percent of hyperparameter starts. The problems below are about local optima and badly determined posteriors, not crashes.

### 3.2 Problems with the posterior approximations

| Problem | How it is detected | How often | What the code does | Reliability flag |
|---|---|---|---|---|
| Laplace-t covariance fallback | the Newton mode is not a strict maximum, so K^-1 + W is not positive definite | 1 of all Study B fits (camel / student_t / mu_obs / seed 5); 0 in Study A | uses W clipped at 0 for the predictive covariance and counts it in n_fallback | unreliable |
| Laplace-t near-singular Hessian | smallest eigenvalue of B = I + L^T W L | Study A: 59 of 480 fits below 1e-2, 9 below 1e-4 | nothing; the fallback counter does not see these | caution (below 1e-2), unreliable (below 1e-4) |
| VI-t inner loop not converged or ELBO going down | ELBO trace of every inner loop | Study A: at the fitted hyperparameters all 480 fits converge with no ELBO decrease; during the hyperparameter search 4 fits had one inner loop stopped at max_inner and 2 had an ELBO decrease. Study B: 5 runs with one inner loop stopped at max_inner | since 48d12de the loop does not stop on an ELBO decrease | unreliable (Study A), caution (Study B) |
| VI-t second fixed point | cold-started inner loop ends in another fixed point | 1 of 480 Study A fits | keeps the warm-started (higher ELBO) one | caution |
| Laplace-t two modes | warm and cold mode searches end in different modes | 3 of 80 sensitivity datasets | keeps the warm-started mode | caution |
| Worse hyperparameter optimum | 2 vs 15 restarts on 80 datasets | worse by more than 0.1 nats: GP 8, Laplace-t 23, VI-t 12 of 80 | uses the best of the starts it ran | caution, or unreliable if RMSE or coverage changes a lot |
| Jitter sensitivity | variance with jitter 1e-6 vs 1e-8 | Laplace-t 7, VI-t 2 of 80 | jitter 1e-6 everywhere | unreliable |

Why this matters. In the one fallback run, the clipped-W variance and the variance at the polished mode differ by a factor of 224 (median over the grid), and re-running that BO run with the polished posterior gives final regret 0.0662 instead of 0.0029. The 59 near-singular Laplace-t fits have much wider intervals (median width 176 vs 10 on Branin), so their higher coverage comes from inflated intervals. Not all Laplace-t intervals are equally trustworthy.

Totals of flagged fits and runs (from `results/reliability_flags_summary.txt`):

- Study A: GP 5 unreliable and 3 caution (of 80 checked), Laplace-t 35 unreliable and 45 caution (of 480), VI-t 13 unreliable and 2 caution (of 480).
- Study B: 1 unreliable run (the fallback run) and 5 caution runs (VI-t).

What is still not checked. min eig(B) was not recorded during Study B, so none of the 840 Laplace-t BO runs has been screened with the Hessian rule. The restart, jitter and mode checks were only done on 80 sensitivity datasets. "Not flagged" therefore does not mean "checked and fine". Screening Study B would need a re-run, which is on hold. In Phase 2, min eig(B) will be recorded for every fit (see the protocol).

### 3.3 Calibration limits

- Latent 95 percent coverage is below the nominal level for all three models: about 80 to 89 percent on Branin and 64 to 74 percent on Camel.
- The coverage code is correct: on data drawn from the assumed GP with the true hyperparameters, coverage is 0.955.
- Using hyperparameters estimated from 500 points instead of from 30 noisy points raises GP coverage a lot (Branin 0.892 to 0.935, Camel 0.668 to 0.887). The remaining shortfall on Camel is mostly near the boundary (0.806 vs 0.933 inside), which suggests that the stationary kernel does not fit Camel well.
- These are diagnostics, not a split of the shortfall into causes. The effects do not add up (Camel: +0.188 together vs +0.377 summed).
- The Student-t likelihood does not uniformly improve calibration: Laplace-t is closer to 0.95 than the GP in 9 of 16 settings and VI-t in only 2 of 16.

### 3.4 Bad outcomes for the robust methods

Out of the 84 robust-vs-GP contrasts at the same incumbent (legacy values), the robust model is worse by at least one measure in 40:

- the median paired difference favours the GP in 16;
- the robust model loses in at least half of the seeds in 22;
- the robust model has the higher 90th-percentile regret in 21;
- the robust model has the higher worst-seed regret in 23.

Every one of these 40 cells is listed in section 4 of `audit/phase1_inventory.txt`.

On one fixed Camel dataset, both robust surrogates treated a real high value at a corner as an outlier and then recommended that point, giving regret 107.7.


## Item 4. Corrected statistical interpretation

1. All Phase-1 BO results are exploratory. The 14 "selected" contrasts were chosen after I had already seen the regret tables, so they are not preregistered hypotheses.

2. Wilcoxon results. With the two-sided Wilcoxon signed-rank test, 5 of the 14 selected contrasts have nominal p < 0.05 and none has Holm(14) p < 0.05 (smallest 0.0591, VI-t vs GP on Branin with mu_obs).

3. Sign-test result. The exact sign test was added afterwards as a sensitivity check. On the same 14 contrasts it gives nominal p < 0.05 in 6 and Holm(14) p < 0.05 in one: Camel, Laplace-t, mu_obs vs y_best, 17 of 20 seeds favourable, p = 0.00258, Holm p = 0.0361. The Wilcoxon test gives 0.0073 and 0.0875 for the same contrast.
   - The two tests ask different questions. The sign test asks whether a win and a loss are equally likely. The Wilcoxon test can be read as a test of a zero median only if the paired differences are symmetric, and here they are skewed (many differences near 0, a few large ones).
   - The sign-test result is post hoc, was found after a change of test, and is only one contrast out of 14. It is not confirmatory evidence. It only shows that the conclusion depends on which estimand and test are chosen, and this is why Phase 2 fixes both in advance.

4. No superiority claim. Phase 1 does not show that a robust BO method is better than GP-BO. The other results are also exploratory:
   - the 2 Holm-significant results among the 252 contrasts;
   - the 5 Holm-significant results among the 112 comparisons with GP + y_best;
   - the 2 Holm-significant fixed-data contrasts.

   They only describe the stated benchmarks and seeds. The Study B differences compare whole BO policies (surrogate, chosen points and recommendation together). They do not show that the acquisition path alone causes the gains.

5. GP with Student-t noise is not a stable-process prior. Both robust models in this repository use a Gaussian-process prior for the unknown function f and a Student-t distribution for the observation noise:

       f ~ GP(0, k),    y_i = f(x_i) + e_i,    e_i ~ Student-t(nu = 4, scale s), independent.

   The heavy tail is only in the noise, so a single large y_i can be explained as one large noise value, but the function itself is still Gaussian.
   In an alpha-stable process prior, f itself has stable finite-dimensional distributions, with infinite variance when alpha < 2. Such a prior is not implemented, and no Phase-1 result says anything about it. The mathematical roadmap towards stable-process surrogates is in `PHASE2_PROTOCOL.md`, section 10.