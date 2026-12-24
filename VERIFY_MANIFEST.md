# How to check this version

The commands below check the code of this version on another machine. None of them runs a BO job, uses the Phase-2 seeds or writes a file to the repository.

## Code

- Repository: https://github.com/MedhajRP/DDP
- Commit: `9b876d109e214144d3052b51adda78828caf7afa`. A commit cannot contain its own hash, so the next commit wrote it here and added the test log `audit/tests_9b876d1/`; it changes nothing else. It is not the `phase2-freeze` tag.

## My environment

| Item | Value |
|---|---|
| OS | Windows 11 (10.0.26300), 12 CPUs |
| Python | 3.12.10 (on my laptop this is `py -3.12`; plain `py` starts another version that does not have these packages) |
| Packages | numpy 1.26.4, scipy 1.13.1, pandas 2.2.2, matplotlib 3.9.0, scikit-learn 1.9.0, pytest 9.1.1 (`requirements.txt`) |
| Threads | `run_bo.py` sets OMP/OPENBLAS/MKL threads to 1; the tests do not depend on this |

The full `pip freeze` of my run is saved with the test log (`audit/tests_9b876d1/environment.txt`).

## Commands

Use Python 3.12 for `python` (for example `py -3.12` on Windows).

```bash
git clone https://github.com/MedhajRP/DDP.git ddp-check
cd ddp-check
git checkout 9b876d109e214144d3052b51adda78828caf7afa
python -m venv ../ddp-check-env # outside the clone, so that step 5 prints nothing; then activate it
python -m pip install -r requirements.txt

# 1. all tests (synthetic data only; about 1.5 minutes)
PYTHONDONTWRITEBYTECODE=1 python -m pytest -v -p no:cacheprovider

# 2. the Phase-2 job list (dry run: no job is run, nothing is written)
python run_bo.py --first-seed 100 --seeds 80 --noises sym10 --incumbents mu_obs --tag _phase2 --dry-run

# 3. selections that must be refused (each one stops with exit code 1)
python run_bo.py --first-seed 100 --seeds 80 --noises sym10 --incumbents mu_obs --dry-run
python run_bo.py --first-seed 100 --seeds 79 --noises sym10 --incumbents mu_obs --tag _phase2 --dry-run
python run_bo.py --dry-run

# 4. the Phase-2 analysis on the stored Phase-1 file (prints only)
python phase2_analysis.py --dry-run

# 5. nothing was written, and no stored file of 08dd430 is changed or deleted
git status --short
git diff --stat --no-renames --diff-filter=MD 08dd430 HEAD -- results audit figures tables
```

In Windows PowerShell, run `$env:PYTHONDONTWRITEBYTECODE = "1"` before step 1 instead of the prefix.

## What you should see

1. `164 passed`: 22 in `tests/test_models.py`, 100 in `tests/test_phase2_analysis.py`, 42 in `tests/test_run_bo.py`. The test in which all 480 jobs fail is `test_all_480_jobs_failing_is_written_and_analysed`.
2. The dry run prints:

   ```text
   DRY RUN: no BO job is run and nothing is written.
     jobs       : 480 (480 unique)
     seeds      : 100-179 (80 seeds)
     problems   : branin, camel
     noises     : sym10
     incumbents : mu_obs
     models     : Laplace-t, VI-t, GP
     budget     : 10 initial points + 40 EI steps (41 fits per run)
     outputs    : results/bo_final_phase2.csv, results/bo_curves_phase2.csv (new files)
     checkpoint : results/bo_checkpoint_phase2.pkl (none, or empty)
     registry   : exactly the 480 registered Phase-2 jobs (phase2_registry.py)
   ```

3. The three commands stop with exit code 1. Their messages are, in order: `seeds 100-179 are reserved for the registered Phase-2 jobs ...`; `--tag _phase2 is reserved for the 480 registered Phase-2 jobs; this selection has 0 unregistered jobs and misses 6 registered ones`; `results/bo_final.csv exists, and existing results are never overwritten (use a new --tag)`. Each one ends with `Nothing was run or written.`
4. The same table as at b9bf1c4 (exactly the same output). The Holm-adjusted p-values on the Phase-1 seeds 0-19 are 0.1242 (Branin, VI-t), 0.0473 (Camel, VI-t), 0.1242 (Branin, Laplace-t) and 0.1242 (Camel, Laplace-t). This only checks that the code works. It is not a Phase-2 result.
5. Both commands print nothing.

## What this does not check

No BO job is run. The check that the diagnostic recording does not change any number of a real run (re-running the six BO runs of the clean-checkout audit, `PHASE2_PROTOCOL.md` section 8) and `clean_checkout_audit.py` are part of the freeze stage, and were not run. In this version it is only checked at unit level: model fits with and without the recording are exactly the same (`tests/test_run_bo.py`).
