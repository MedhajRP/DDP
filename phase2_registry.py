"""Registered Phase-2 jobs and reliability rules, used by both run_bo.py and phase2_analysis.py.

run_bo.py builds and checks its Phase-2 job list here, and phase2_analysis.py accepts only
records of these jobs, so the two scripts cannot disagree. The settings are those of PHASE2_PROTOCOL.md
sections 3 and 8; the record format is described in PHASE2_SCHEMA.md. Nothing here runs a model.
"""
import math

PROBLEMS = ("branin", "camel")
NOISE = "sym10"
INCUMBENT = "mu_obs"
MODELS = {"laplace": "Laplace-t", "vi": "VI-t", "gp": "GP"}   # run_bo.py name -> record label
SEEDS = tuple(range(100, 180))                                # never used in Phase 1
N_INIT, N_ITER = 10, 40
N_FITS = N_ITER + 1            # one surrogate fit before each of the 40 EI steps, plus the final fit
TAG = "_phase2"                # output files results/bo_final_phase2.csv, bo_curves_phase2.csv
N_RECORDS = len(PROBLEMS) * len(MODELS) * len(SEEDS)          # 480

STATUSES = ("success", "failure")
FLAGS = ("none", "caution", "unreliable")                     # increasing severity
EIG_UNRELIABLE, EIG_CAUTION = 1e-4, 1e-2   # Laplace-t: smallest eigenvalue of B = I + L^T W L
REGRET_TOL = 1e-12             # f* is stored to 15-16 digits, so f(x_hat) - f* >= -REGRET_TOL

# Per-fit indicators (0 or 1; results/bo_curves_phase2.csv) and the run-level values derived from
# them (results/bo_final_phase2.csv). A value that does not apply to a model is empty (or 0 for a
# count, as run_bo.py has always written n_fallback = 0 for GP and VI-t runs).
FIT_INDICATORS = {"Laplace-t": ("fallback",),
                  "VI-t": ("vi_not_converged", "vi_elbo_decrease", "vi_search_max_inner"),
                  "GP": ()}
RUN_COUNTS = {"Laplace-t": ("n_fallback",),
              "VI-t": ("n_vi_not_converged", "n_vi_elbo_decrease", "n_vi_search_max_inner"),
              "GP": ()}
ALL_FIT_INDICATORS = ("fallback", "vi_not_converged", "vi_elbo_decrease", "vi_search_max_inner")
ALL_RUN_COUNTS = ("n_fallback", "n_vi_not_converged", "n_vi_elbo_decrease", "n_vi_search_max_inner")
COUNT_OF = dict(zip(ALL_FIT_INDICATORS, ALL_RUN_COUNTS))      # per-fit indicator -> run count


def registered_jobs():
    """The 480 registered jobs as run_bo.py job tuples, in run_bo.py's order:
    (problem, noise, model, incumbent, seed, n_init, n_iter)."""
    return [(p, NOISE, m, INCUMBENT, s, N_INIT, N_ITER)
            for s in SEEDS for p in PROBLEMS for m in MODELS]


def registered_keys():
    """The 480 registered record keys (problem, noise, model label, incumbent, seed)."""
    return {(p, n, MODELS[m], inc, s) for p, n, m, inc, s, _, _ in registered_jobs()}


def worst(flags):
    """The most severe of a run's per-fit flags (PHASE2_PROTOCOL.md section 8)."""
    flags = list(flags)
    if not flags:
        raise ValueError("a run has at least one fit")
    return max(flags, key=FLAGS.index)


def fit_flag(model, fallback=0, min_eig_B=math.nan, vi_not_converged=0, vi_elbo_decrease=0,
             vi_search_max_inner=0):
    """Flag of one fit from its diagnostics (PHASE2_PROTOCOL.md section 8):
      Laplace-t  unreliable: covariance fallback used, or min eig(B) < 1e-4
                 caution   : 1e-4 <= min eig(B) < 1e-2
      VI-t       unreliable: inner loop at the fitted hyperparameters not converged, or with an
                             ELBO decrease
                 caution   : an inner loop of the hyperparameter search stopped at max_inner
      GP         none (no rule applies)
    """
    if model == "Laplace-t":
        if not math.isfinite(min_eig_B):
            raise ValueError("a Laplace-t fit needs a finite min eig(B)")
        if fallback or min_eig_B < EIG_UNRELIABLE:
            return "unreliable"
        return "caution" if min_eig_B < EIG_CAUTION else "none"
    if model == "VI-t":
        if vi_not_converged or vi_elbo_decrease:
            return "unreliable"
        return "caution" if vi_search_max_inner else "none"
    if model == "GP":
        return "none"
    raise ValueError(f"unknown model {model!r}")


def run_flag(model, n_fallback=0, min_eig_B=math.nan, n_vi_not_converged=0, n_vi_elbo_decrease=0,
             n_vi_search_max_inner=0):
    """Flag of a run from its run-level values (counts over the fits, min eig(B) = smallest over
    the fits). It equals the worst per-fit flag, because each rule is a threshold on a minimum or
    on 'at least one fit'."""
    return fit_flag(model, fallback=n_fallback > 0, min_eig_B=min_eig_B,
                    vi_not_converged=n_vi_not_converged > 0, vi_elbo_decrease=n_vi_elbo_decrease > 0,
                    vi_search_max_inner=n_vi_search_max_inner > 0)
