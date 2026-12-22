# Phase-2 record schema

This is the format of the Phase-2 run records. `run_bo.py` writes them and `phase2_analysis.py` reads them. Both scripts take the registered jobs and the reliability rules from one module, `phase2_registry.py`. The schema changes no rule of `PHASE2_PROTOCOL.md`: the estimand, the sign test, the Holm correction, the 1e-12 tie tolerance and the failure rule (sections 4 to 6) are as registered. It fixes how the records are written and which records the analysis accepts.

No Phase-2 run has been made. The schema is tested on synthetic records only (`tests/test_phase2_analysis.py`, `tests/test_run_bo.py`).

## 1. Files

| File | Content |
|---|---|
| `results/bo_final_phase2.csv` | One run record per registered job: exactly 480 records. |
| `results/bo_curves_phase2.csv` | One per-fit row for every fit of every successful run: 41 rows per run (`iter` 0 to 40). A failed run has no per-fit rows. |

An empty cell is a missing value (empty in the CSV, NaN when read).

## 2. Registered jobs (`phase2_registry.py`)

| Item | Registered value |
|---|---|
| `problem` | `branin`, `camel` |
| `noise` | `sym10` |
| `model` | `GP`, `Laplace-t`, `VI-t` (the `run_bo.py` names are `gp`, `laplace`, `vi`) |
| `incumbent` | `mu_obs` |
| `seed` | 100 to 179 |
| `n_init`, `n_iter` | 10 and 40, so every run has 41 fits: one before each of the 40 EI steps and one after the last evaluation |

The key of a record is (`problem`, `noise`, `model`, `incumbent`, `seed`). 2 problems x 3 models x 80 seeds = 480 keys.

## 3. Run record (`bo_final_phase2.csv`)

| Column | Type | Rule |
|---|---|---|
| `problem`, `noise`, `model`, `incumbent`, `seed` | key | A registered value; `seed` is an integer. Every registered key appears exactly once. |
| `status` | text | Exactly `success` or `failure`. |
| `failure_reason` | text | `failure`: not empty (and not only white space); `run_bo.py` writes the error the run raised (its `repr`). `success`: empty. |
| `n_init`, `n_iter` | integer | 10 and 40. |
| `regret` | number | `success`: finite and at least -1e-12. It is the simple regret f(x_hat) - f*, which is nonnegative; the tolerance only allows for the rounding of the stored f*. `failure`: empty. |
| `rmse`, `nlpd_f`, `cov_f`, `width_f`, `regret_naive`, `regret_oracle`, `sigma`, `n_outliers`, `wall`, `fit_time` | number | `success` only. Descriptive, as in Phase 1; not used by the primary analysis. |
| `n_fallback` | count | `Laplace-t`: number of fits that used the covariance fallback, an integer from 0 to 41. `GP`, `VI-t`: 0 or empty (`run_bo.py` writes 0, as it always has, so the stored Phase-1 values are still reproduced). |
| `min_eig_B` | number | `Laplace-t`: the smallest min eig(B) over the 41 fits; finite (it can be negative in a fit where the fallback was used). `GP`, `VI-t`: empty. |
| `n_vi_not_converged` | count | `VI-t`: number of fits whose inner loop at the fitted hyperparameters stopped at max_inner without converging, 0 to 41. `GP`, `Laplace-t`: empty or 0. |
| `n_vi_elbo_decrease` | count | `VI-t`: number of fits whose inner loop at the fitted hyperparameters had an ELBO decrease, 0 to 41. Others: empty or 0. |
| `n_vi_search_max_inner` | count | `VI-t`: number of fits in which an inner loop of the hyperparameter search stopped at max_inner, 0 to 41. Others: empty or 0. |
| `reliability_flag` | text | `success`: `none`, `caution` or `unreliable`. It must be the flag that the rules of section 5 give for the run values, and the worst `fit_flag` of the run's 41 per-fit rows. `GP` is always `none`. `failure`: empty. |

A failed run has no result: `regret`, the descriptive columns (`rmse` to `fit_time`), `reliability_flag` and every diagnostic are empty. A count is a finite integer from 0 to 41, because each count is a number of fits.

## 4. Per-fit row (`bo_curves_phase2.csv`)

| Column | Type | Rule |
|---|---|---|
| key columns | key | The key of a successful run record. |
| `iter` | integer | 0 to 40; each (key, `iter`) once, so every successful run has exactly the 41 rows 0 to 40. |
| `regret`, `regret_naive`, `regret_oracle` | number | Regret after this fit (descriptive). |
| `fallback` | 0 / 1 | `Laplace-t`: 1 if this fit used the covariance fallback. Others: empty or 0. |
| `min_eig_B` | number | `Laplace-t`: min eig(B) of this fit, finite. Others: empty. |
| `vi_not_converged` | 0 / 1 | `VI-t`: 1 if the inner loop at the fitted hyperparameters stopped at max_inner. Others: empty or 0. |
| `vi_elbo_decrease` | 0 / 1 | `VI-t`: 1 if that inner loop had an ELBO decrease. Others: empty or 0. |
| `vi_search_max_inner` | 0 / 1 | `VI-t`: 1 if an inner loop of the hyperparameter search stopped at max_inner. Others: empty or 0. |
| `fit_flag` | text | `none`, `caution` or `unreliable`: the rules of section 5 applied to this fit. |

The run values are derived from these rows: `n_fallback` and the three VI counts are the sums of the indicators, `min_eig_B` is the smallest per-fit value, and `reliability_flag` is the worst `fit_flag`.

Definitions (`robustbo/bo.py`, `fit_diagnostics`; it only reads the fitted model):

- min eig(B): the smallest eigenvalue of B = I + L^T W L, where L is the Cholesky factor of K (with jitter) and W = -d^2 log p(y | f) / df^2 at the reported mode, not clipped. This is the Phase-1 definition (`posterior_checks.min_eig_b`).
- Fallback: the predictive covariance was computed with W clipped at 0 (`LaplaceStudentTGP.compute_posterior`).
- VI-t inner loop at the fitted hyperparameters: the last inner loop of the fit, because `BaseGP.fit` ends with `compute_posterior` at the fitted hyperparameters. The inner loop stops early only when it converges, so "did not converge" means "stopped at max_inner = 500". An ELBO decrease is a step that lowered the ELBO by more than the convergence tolerance (`n_decrease > 0`).
- Search: all other inner loops of the fit, made while L-BFGS-B searched the hyperparameters.

## 5. Flag rules (`PHASE2_PROTOCOL.md` section 8; `phase2_registry.fit_flag`)

| Model | `unreliable` | `caution` | otherwise |
|---|---|---|---|
| Laplace-t | fallback used, or min eig(B) < 1e-4 | 1e-4 <= min eig(B) < 1e-2 | `none` |
| VI-t | inner loop at the fitted hyperparameters not converged, or with an ELBO decrease | an inner loop of the search stopped at max_inner | `none` |
| GP | never | never | `none` |

The run flag is the worst of the 41 fit flags. Applying the same rules to the run values (a count > 0, the smallest min eig(B)) gives the same flag, because every rule is a threshold on a minimum or on "at least one fit".

## 6. What `phase2_analysis.py` rejects

It stops with an error and computes no result if:

- a column is missing, or the old `failed` column is present (a failure must be recorded with `status` and `failure_reason`, not inferred from a non-empty text);
- a seed is not an integer, a setting or the budget is not registered, a key is duplicated, a registered record is missing, or there are not exactly 480 records;
- `status` is not exactly `success` or `failure`; a failure has no `failure_reason`; a success has a `failure_reason`; a failure has a `regret`; a success has no finite `regret`, or a regret below -1e-12;
- a failed run has a value in a descriptive column, a `reliability_flag` or a diagnostic;
- a successful run has a `reliability_flag` that is not `none`, `caution` or `unreliable`, a count that is not an integer from 0 to 41, a value of a diagnostic that does not apply to its model, or (Laplace-t) no finite `min_eig_B`;
- a `reliability_flag` is not the flag that the rules of section 5 give for the run values;
- the per-fit file is missing or lacks a column; a per-fit row does not belong to a successful registered run; a (key, `iter`) appears twice; `iter` is outside 0 to 40; a successful run does not have exactly 41 rows;
- a per-fit value is invalid (an indicator that is not 0 or 1, a value of a diagnostic that does not apply, a Laplace-t `min_eig_B` that is not finite), or a `fit_flag` is not the flag of its own values;
- a run value is not the sum, minimum or worst flag of the run's per-fit rows.

## 7. What `run_bo.py` does

- A successful run is written with `status = success`, an empty `failure_reason`, its regret, every diagnostic that applies to its model, the per-fit rows and the run flag. A run that raises an error is written with `status = failure`, the error as `failure_reason`, and nothing else. A failed run is never re-run or dropped.
- The 480 registered jobs (seeds 100 to 179) can only be run as exactly the registered list with `--tag _phase2`, which writes to the new files of section 1. `--tag _phase2` is refused for any other selection.
- An existing output file is never overwritten: `run_bo.py` stops before running anything. A checkpoint is resumed only if it was written for exactly the same job list.
- `--dry-run` checks all of this and lists the jobs, without running any job or writing any file.
- For Phase-1 selections the job list and the stored Phase-1 columns are unchanged (`clean_checkout_audit.py` re-executes `run_bo.job` and compares every stored column); the records only gain the new columns.
