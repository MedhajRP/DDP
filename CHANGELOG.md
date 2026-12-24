# Change log

## 24 December 2026: output files when every job fails

This version replaces a8b1604. It is not the `phase2-freeze` tag. I did not run any BO job or `clean_checkout_audit.py`, and no stored file in `results/`, `audit/`, `figures/` or `tables/` was changed.

- `run_bo.py`: if every job failed, the run file had only the columns of a failed record, the per-fit file had no header, and the summary stopped with a `KeyError` for `regret`. Both files are now always written with all their columns (`RUN_COLUMNS`, `CURVE_COLUMNS`), so the per-fit file is header-only in this case, and the summary prints a message when there are no regret values. When only some runs fail, the files have the same columns and values as before.
- `tests/test_run_bo.py`: one new test in which all 480 registered jobs fail (mocked), from the written files to the analysis (42 tests; 164 in total). The earlier tests are not changed.
- `phase2_analysis.py`, `phase2_registry.py` and `robustbo/` are not changed.

## 22 December 2026: corrections to the version of 21 December

This version replaces 884a60d. It is not the `phase2-freeze` tag. I did not run any BO job or `clean_checkout_audit.py`, and no stored file in `results/`, `audit/`, `figures/` or `tables/` was changed.

- `phase2_analysis.py`: a failed run with a value in a descriptive column (`rmse` to `fit_time`) is now rejected. `PHASE2_SCHEMA.md` already allowed these columns for successful runs only, but the check was missing. The statistics code is not changed.
- `tests/test_phase2_analysis.py`: one new test for this (100 tests; 163 in total).
- `VERIFY_MANIFEST.md`: the virtual environment is now made outside the clone, because inside it `git status` in step 5 was not empty. Step 5 now looks for changed or deleted stored files, since test logs are added to `audit/`. The full commit hash is written in the file.
- `PHASE2_PROTOCOL.md` section 8 and `VERIFY_MANIFEST.md`: the six-run check is part of the freeze stage and has not been done yet.

## 21 December 2026: Phase-2 run selection, diagnostics and record format

Previous commit: 08dd430 (b9bf1c4 and its clean-checkout audit). This commit is not the `phase2-freeze` tag.

I did not run any BO job, I did not use the Phase-2 seeds (100 to 179), and I did not refit any model on benchmark data. No file in `results/`, `audit/`, `figures/` or `tables/` was changed.

### 1. Run selection and diagnostics

- `run_bo.py`
  - New options `--first-seed`, `--noises` and `--incumbents`, next to the old `--seeds`, `--problems` and `--tag`. Without them the job list is the same Phase-1 Study B list as before (there is a test for this).
  - `--dry-run` checks the selection, the output files and the checkpoint, and prints the job list. It does not run any job or write any file.
  - Old results are protected: an existing output file is never overwritten (the script stops before running anything), and a checkpoint is only resumed if it was written for exactly the same job list. Seeds 100 to 179 can only be run as exactly the 480 jobs of the protocol with `--tag _phase2`, and `--tag _phase2` cannot be used for anything else.
  - The records now follow `PHASE2_SCHEMA.md`: `status` (`success` / `failure`), `failure_reason`, `n_init`, `n_iter`, the diagnostics of the run and `reliability_flag`. The per-fit diagnostics and `fit_flag` go to `bo_curves{tag}.csv`. The Phase-1 columns and `n_fallback = 0` for GP and VI-t are kept, so `clean_checkout_audit.py` still compares the same stored values.
  - With `--workers 1` the jobs run in the same process (the tests use this).
- `robustbo/bo.py`: new function `fit_diagnostics`, called after every fit. It records min eig(B) for Laplace-t, and for VI-t whether the inner loop at the fitted hyperparameters did not converge or had an ELBO decrease, and whether an inner loop of the hyperparameter search stopped at max_inner. It only reads the fitted model.
- `phase2_registry.py` (new): the 480 Phase-2 jobs, the budget, the thresholds and the flag rules, in one place. Both `run_bo.py` and `phase2_analysis.py` use it.

### 2. Record format

- `PHASE2_SCHEMA.md` (new): the columns, types, allowed values and consistency rules of the run records and the per-fit rows.
- `phase2_analysis.py`: the input check now follows the schema. A failed run needs `status = failure` and a `failure_reason`. The old `failed` column and records that contradict themselves are rejected. Counts must be integers from 0 to 41. A diagnostic of another model must be empty (counts: empty or 0). Flags must follow the section-8 thresholds and agree with the per-fit rows (new option `--curves`, default `results/bo_curves_phase2.csv`). The statistics code is not changed: the dry run on the Phase-1 file gives exactly the same output as at b9bf1c4, and a test checks that the results on fixed synthetic data (ties, one-sided and two-sided failures, unreliable runs) are the same as at b9bf1c4.

### 3. Tests

162 tests (before: 40). `tests/test_models.py` is not changed (22 tests).

- `tests/test_phase2_analysis.py` (99 tests): the 18 earlier tests, moved to the new record format (some renamed or extended), and new tests for invalid counts, counts at their limits, diagnostics of another model, flags that do not follow the thresholds, flags without per-fit evidence, missing or extra per-fit rows, unclear or contradictory failure records, a wrong budget, and the unchanged statistics.
- `tests/test_run_bo.py` (41 tests, new): the job list against the protocol, the flag rules, the 480-job selection, the unchanged Phase-1 selection, the dry run, refused selections (wrong job list, reserved seeds), no overwriting, the checkpoint checks, a mocked run of the 480 jobs whose records the analysis accepts, the Phase-1 columns of a record, and the diagnostic recording: fits with and without it are exactly the same, the VI-t inner loops are sorted correctly, and a 2-iteration loop on a synthetic 1-D toy function records every fit. No benchmark BO job is run.

### 4. Documents

- `PHASE2_PROTOCOL.md`: sections 5, 8 and 9 name the new fields and options and point to the schema (the rules are not changed). Section 8 says that the no-change check is only at unit level so far, and that the six-run check comes before the freeze. Section 10.3 (a) says that the posterior-moment threshold is for 0 < alpha < 2, and treats alpha = 2 on its own.
- `README.md`: run options and protection of results, the test count, the file list, and a short section on these changes.
- `VERIFY_MANIFEST.md` (new): the environment and the commands to check this version.
