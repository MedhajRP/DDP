"""Bayesian-optimisation loop with matched (common-random-number) experimental settings.

For a given (problem, seed):
  * the initial Latin-hypercube design is identical for every model, incumbent and noise setting;
  * the noise sequence eps_1, eps_2, ... (indexed by evaluation number, not by x) is identical
    for every model and incumbent;
  * the algorithmic RNG (hyperparameter restarts, Sobol candidates) starts from the same state.

The history also records, for every fit, the numerical-reliability diagnostics of
PHASE2_PROTOCOL.md section 8 (fit_diagnostics). They only read the fitted model, so they change
no number of the run.
"""
import time

import numpy as np
from scipy.stats import qmc

from .acquisition import propose
from .laplace_gp import LaplaceStudentTGP
from .metrics import latent_metrics, regrets
from .noise import PURPOSE_ALG, PURPOSE_DESIGN, PURPOSE_NOISE, rng_for
from .models import make_model
from .vi_gp import VIStudentTGP

DIAGNOSTIC_KEYS = ("min_eig_B", "vi_not_converged", "vi_elbo_decrease", "vi_search_max_inner")


def fit_diagnostics(model, n_inner_before=0):
    """Diagnostics of the fit just made (PHASE2_PROTOCOL.md section 8). Reads the model only.

      min_eig_B            Laplace-t: smallest eigenvalue of B = I + L^T W L with the unclipped W at
                           the reported mode (the definition of posterior_checks.min_eig_b)
      vi_not_converged     VI-t: 1 if the inner loop at the fitted hyperparameters stopped at
                           max_inner without converging, else 0
      vi_elbo_decrease     VI-t: 1 if that inner loop had an ELBO decrease, else 0
      vi_search_max_inner  VI-t: 1 if an inner loop of the hyperparameter search stopped at
                           max_inner, else 0

    n_inner_before is len(model.inner_log) before the fit (VI-t). The inner loops of this fit are
    model.inner_log[n_inner_before:]; the last one is the loop at the fitted hyperparameters
    (BaseGP.fit ends with compute_posterior), the others belong to the search. The VI inner loop
    stops early only when it converges, so 'not converged' means 'stopped at max_inner'.
    Diagnostics that do not apply to the model are NaN.
    """
    d = dict.fromkeys(DIAGNOSTIC_KEYS, np.nan)
    if isinstance(model, LaplaceStudentTGP):
        s = model._post
        W = -s["derivs"][2]
        B = np.eye(model.n) + s["L"].T @ (W[:, None] * s["L"])
        d["min_eig_B"] = float(np.linalg.eigvalsh(B).min())
    elif isinstance(model, VIStudentTGP):
        loops = model.inner_log[n_inner_before:]
        fitted, search = loops[-1], loops[:-1]
        d["vi_not_converged"] = float(not fitted["converged"])
        d["vi_elbo_decrease"] = float(fitted["n_decrease"] > 0)
        d["vi_search_max_inner"] = float(any(not e["converged"] for e in search))
    return d


def initial_design(problem, seed, n_init):
    rng = rng_for(seed, problem, PURPOSE_DESIGN)
    return qmc.LatinHypercube(problem.dim, seed=rng).random(n_init)


def noise_sequence(problem, noise, seed, n_total):
    return noise.sample(rng_for(seed, problem, PURPOSE_NOISE), n_total)


def run_bo(problem, noise, model_name, incumbent, seed, n_init=10, n_iter=40,
           n_restarts=1, n_cand=1024, nu=4.0):
    X = initial_design(problem, seed, n_init)
    eps, is_out = noise_sequence(problem, noise, seed, n_init + n_iter)
    f_vals = problem.f_unit(X)
    y = f_vals + eps[:n_init]
    rng_alg = rng_for(seed, problem, PURPOSE_ALG)
    model = make_model(model_name, problem.dim, rng=rng_alg, n_restarts=n_restarts, nu=nu)

    hist = {k: [] for k in ("regret", "regret_naive", "regret_oracle", "eta", "sigma",
                            "ell_min", "fit_time", "acq_time", "fallback") + DIAGNOSTIC_KEYS}
    for t in range(n_iter + 1):
        n_inner = len(getattr(model, "inner_log", ()))
        t0 = time.perf_counter()
        model.fit(X, y)
        t1 = time.perf_counter()
        hist["fallback"].append(float(getattr(model, "fallback", False)))
        for k, v in fit_diagnostics(model, n_inner).items():
            hist[k].append(v)
        for k, v in regrets(model, X, y, f_vals, problem.f_opt).items():
            hist[k].append(v)
        hist["sigma"].append(model.sigma)
        hist["ell_min"].append(float(model.lengthscales.min()))
        hist["fit_time"].append(t1 - t0)
        if t == n_iter:
            hist["eta"].append(np.nan)
            hist["acq_time"].append(0.0)
            break
        x_next, eta, _ = propose(model, X, y, incumbent, rng_alg, n_cand=n_cand)
        hist["eta"].append(eta)
        hist["acq_time"].append(time.perf_counter() - t1)
        f_next = problem.f_unit(x_next)
        X = np.vstack([X, x_next])
        f_vals = np.append(f_vals, f_next)
        y = np.append(y, f_next + eps[n_init + t])

    grid = problem.grid(30)
    final = latent_metrics(model, grid, problem.f_unit(grid))
    return {"history": {k: np.asarray(v) for k, v in hist.items()}, "final": final,
            "X": X, "y": y, "f": f_vals, "is_outlier": is_out}
