# Phase-2 prospective protocol

Status: planning only.

## 1. Scientific question

In Phase 1, at 10% symmetric contamination, the BO policies that combine a Student-t likelihood surrogate with the posterior-mean incumbent mu_obs often had lower final regret than the exact-GP policy with the same incumbent. However:

- the setting and contrasts were chosen after seeing the results;
- only 20 seeds were used;
- none of these contrasts survived Holm correction with the Wilcoxon test.

The Phase-2 question is therefore a confirmation question on fresh seeds:

    At 10% symmetric contamination with the mu_obs incumbent, does the VI-t BO policy (H1)
    or the Laplace-t BO policy (H2) beat the exact-GP BO policy with the same incumbent more
    often than it loses, in final simple regret after 50 evaluations, on Branin and on
    Six-Hump Camel?

## 2. Contribution, and what it is not

- What it is: a preregistered, multiplicity-controlled test, on new seeds, of the main exploratory pattern of Phase 1. It also has numerical reliability rules fixed in advance. If the result is positive, it is the first confirmatory evidence in this project. If it is negative, it stops us from building on a pattern that was only noise.
- What it is not: it is not a new BO method. The robust models are still GP priors with a Student-t observation likelihood, not Student-t or stable-process priors. A rejection would be evidence about the whole policy (surrogate, chosen points and recommendation together) in this one setting. It would not show that the acquisition path alone causes the gain, and it would not generalise to other benchmarks or contamination levels.
- The methodological contribution of the DDP is meant to come from the stable-process surrogate work in section 10. This experiment gives the fixed, verified baseline that the stable models will later be compared with.


## 3. Fixed experimental settings

Everything is as in Phase 1 Study B, with no change of code except the diagnostics in section 8.

| Item | Value |
|---|---|
| Problems | Branin and Six-Hump Camel, both scaled to [0, 1]^2 |
| Noise | sym10: with probability 0.10 the noise is N(0, (20 x 0.5)^2), otherwise N(0, 0.5^2) |
| Policies | GP + mu_obs, Laplace-t + mu_obs, VI-t + mu_obs (Student-t with nu = 4, as in Phase 1) |
| Budget | 10 Latin-hypercube points + 40 EI evaluations = 50 evaluations |
| EI | xi = 0; 1,024 Sobol candidates, then L-BFGS-B from the 5 best; 1 random hyperparameter restart plus the default and warm starts |
| Recommendation | x_hat = argmin over evaluated points of the posterior mean |
| Primary outcome | final simple regret r = f(x_hat) - f* after 50 evaluations |
| Seeds | 100 to 179 (80 seeds), the same seeds for all three policies |
| Pairing | common random numbers: for a given seed and problem, all policies get the same initial design, the same noise sequence (indexed by evaluation number) and the same algorithm random stream (`robustbo/noise.py`, `rng_for`) |

Seeds 100 to 179 have never been used. Phase 1 used seeds 0 to 29 (Study A, calibration and posterior checks) and 0 to 19 (Study B). `calibration_check.py` also used seed 1000 for its 500-point design and SeedSequence keys starting with [seed, 99] for its GP-prior control.

Total: 2 problems x 3 policies x 80 seeds = 480 BO runs.


## 4. Estimand and hypotheses

For each seed s and each pair (robust policy R, GP policy):

    d_s = regret(R, s) - regret(GP, s)          (negative d_s means R is better)

Estimand: theta = P(d_s < -1e-12 | |d_s| > 1e-12), the probability that the robust policy wins a seed that is not a tie. A tie is defined by the tolerance 1e-12 (section 5), so theta is defined relative to this tolerance and not to exact equality. A seed where both runs failed is a tie. theta = 1/2 is the same as "the median of d_s is 0" when there are no ties.

Four primary tests, all two-sided:

| Test | Problem | Comparison | H0 | H1 |
|---|---|---|---|---|
| H1-Branin | Branin | VI-t vs GP | theta = 1/2 | theta not 1/2 |
| H1-Camel | Camel | VI-t vs GP | theta = 1/2 | theta not 1/2 |
| H2-Branin | Branin | Laplace-t vs GP | theta = 1/2 | theta not 1/2 |
| H2-Camel | Camel | Laplace-t vs GP | theta = 1/2 | theta not 1/2 |

Test: exact two-sided sign test (binomial test with p = 1/2 on the number of seeds with d_s < 0).

Effect sizes reported with each test: the win rate (the estimate of theta) with an exact 95% interval, and the median of d_s with a 95% bootstrap interval. These intervals are marginal: each one has 95% coverage for its own test only and is not adjusted for the four tests. Only the Holm-adjusted p-values (section 6) control the family-wise error.

Why the sign test and not the Wilcoxon signed-rank test: the Wilcoxon test can be read as a test of a zero median only if the distribution of d_s is symmetric. In Phase 1 the paired differences were clearly skewed (many near 0 and a few large ones), so this assumption is not reasonable. The sign test needs no symmetry assumption, and its estimand (how often the robust policy wins) is easy to explain. The cost is lower power, which is accounted for in section 7.

Why these four tests and not more: two robust approximations against the one baseline, on the two benchmarks already used. Fewer tests means less multiplicity correction and a clear question.


## 5. Ties and failures

- Tie: |d_s| <= 1e-12. Ties are dropped from the sign test, and their number is reported. If more than 10% of the seeds in a test are ties, I will say so next to the result, because the power in section 7 was computed for at most 10% ties.
- Failed run: a run that raised an error. `run_bo.py` records it with `status = failure` and the error in `failure_reason` (record format: `PHASE2_SCHEMA.md`). It is kept and counted as a loss for the method that failed: d_s = +infinity if the robust run failed, -infinity if the GP run failed, and a tie if both failed. A failed run is never re-run with a different seed and is never removed.
- Missing record: a registered run that has no record at all. This is not a failure. `phase2_analysis.py` stops with an error and gives no result if any of the following holds: the input does not have exactly 480 records, one for each registered problem, policy and seed; a key is duplicated; a record has a setting that is not registered (another noise, incumbent, policy, problem, seed or budget); or a record breaks the record format of `PHASE2_SCHEMA.md`, for example a status that is not `success` or `failure`, a failure without a reason, a successful run without a finite regret, or diagnostics of section 8 that are missing, out of range or inconsistent with the flag rules or with the per-fit rows.
- Infinite d_s: the sign test counts +infinity as a loss and -infinity as a win. The median of d_s is undefined if its two middle values are -infinity and +infinity, and it is then reported as undefined. The bootstrap interval uses order statistics of the bootstrap medians, without interpolation, and it is reported as undefined if the median or any bootstrap median is undefined. The Wilcoxon p-value uses only the finite, non-tied d_s, and the number used is reported.
- Tail quantiles: the 90th-percentile regret of a policy counts its failed runs as +infinity and is taken as an order statistic, so it is +infinity if more than 10% of its runs failed.
- Unreliable run: kept in the primary analysis. As a sensitivity analysis only, the sign test is repeated without the seeds where either run is unreliable. The primary conclusion is the one with all runs.


## 6. Multiplicity

Holm's step-down method over the four primary tests, family-wise error rate alpha = 0.05. A test is called significant only if its Holm-adjusted p-value is below 0.05.

All secondary results have no multiplicity correction and are labelled exploratory:

- the Wilcoxon p-value, reported only as a description;
- the tail quantiles;
- the sensitivity analysis;
- the regret curves.


## 7. Sample size and power (prospective)

The sample size is fixed from a smallest effect of interest, not from the Phase-1 win rates.

- Smallest effect of interest: theta = 0.70, i.e. the robust policy wins 7 seeds out of 10. I chose this because a smaller advantage (for example 6 out of 10) would not be a useful reason for a user to switch away from the simpler GP. It is also lower than the exploratory Phase-1 win rates (0.75 to 0.80). Those rates came from selected, post hoc contrasts.
- Level: Holm's first step compares the smallest p-value with 0.05/4 = 0.0125. The power at alpha = 0.0125 is therefore a lower bound for each test.
- Calculation: exact binomial power of the two-sided sign test (`phase2_power.py`; it uses no Phase-1 regret value).

| Seeds | Power at theta = 0.70, no ties | Power at theta = 0.70, 10% ties | Power at theta = 0.65, no ties |
|---|---|---|---|
| 40 | 0.44 | 0.41 | 0.21 |
| 60 | 0.67 | 0.64 | 0.35 |
| 80 | 0.86 | 0.80 | 0.55 |
| 100 | 0.95 | 0.90 | 0.70 |

The smallest number of seeds with power of at least 0.80 at theta = 0.70 is 70 with no ties and 80 with 10% ties. So the earlier proposal of 80 seeds is kept. For theta = 0.65 the power is only 0.55, so a negative result would not rule out a smaller advantage. I will say this if no test rejects.

## 8. Numerical reliability rules

The flag rules are the Phase-1 rules (README "Limitations", `posterior_checks.py`). They are applied to every fit of every Phase-2 run, not only to a sample.

| Model | Unreliable | Caution |
|---|---|---|
| Laplace-t | covariance fallback used; min eig(B) < 1e-4 | 1e-4 <= min eig(B) < 1e-2 |
| VI-t | inner loop at the fitted hyperparameters not converged, or with an ELBO decrease | inner loop stopped at max_inner during the hyperparameter search |

A run gets the worst flag of its 41 fits. If L-BFGS-B fails for every hyperparameter start, the fit raises an error, and the run counts as a failed run (section 5), not as a flagged one.

To apply these rules to every fit, Phase 2 uses two changes that only record diagnostics and select the runs (see `CHANGELOG.md`; the record format is in `PHASE2_SCHEMA.md`):

1. The BO history stores the diagnostics of the table for every fit (`robustbo/bo.py`, `fit_diagnostics`): for Laplace-t, min eig(B) and whether the fallback was used; for VI-t, whether the inner loop at the fitted hyperparameters did not converge (`vi_not_converged`) or had an ELBO decrease (`vi_elbo_decrease`), and whether an inner loop of the hyperparameter search stopped at max_inner (`vi_search_max_inner`). The 41 per-fit rows of each run, each with its flag, go to `bo_curves_phase2.csv`. The run record in `bo_final_phase2.csv` has `min_eig_B` (smallest over the 41 fits) and `n_fallback` for Laplace-t; `n_vi_not_converged`, `n_vi_elbo_decrease` and `n_vi_search_max_inner` for VI-t, each a number of fits from 0 to 41; and `reliability_flag`, the worst flag of the 41 fits, for every run. `phase2_analysis.py` requires these values for every run that did not fail, and checks each flag against the thresholds and against the per-fit rows.
2. `run_bo.py` has the options `--first-seed`, `--noises`, `--incumbents` and `--tag`, and `--dry-run`. The 480 registered jobs are listed once, in `phase2_registry.py`, which both `run_bo.py` and `phase2_analysis.py` use. Seeds 100 to 179 can only be run as exactly these 480 jobs with `--tag _phase2`, so the outputs go to new files. An existing output file is never overwritten, and a checkpoint is resumed only if it was written for the same job list.

These changes must not change any number. So far this is checked only at unit level, with no benchmark BO job: models fitted with and without the recording are exactly the same, and a 2-iteration loop on a synthetic 1-D toy function checks that every fit is recorded (`tests/test_run_bo.py`). Re-running the six BO runs of the clean-checkout audit and comparing them with the corrected-code values is part of the freeze stage and has not been done yet.


## 9. Fixed code version and reproducibility plan

Fixed code version:

- All Phase-2 runs use one commit, tagged `phase2-freeze`. It contains the changes of section 8, this protocol and `phase2_analysis.py`. The code is not changed after this tag. The tag has not been set yet.

Reproducibility plan:

1. Run, with the tagged code:

       py run_bo.py --first-seed 100 --seeds 80 --noises sym10 --incumbents mu_obs --tag _phase2 --dry-run
       py run_bo.py --first-seed 100 --seeds 80 --noises sym10 --incumbents mu_obs --tag _phase2

   The dry run checks the selection and lists the 480 jobs without running them. The outputs go to new files (`results/bo_final_phase2.csv`, `bo_curves_phase2.csv`). No Phase-1 file is overwritten.
2. Run `py phase2_analysis.py` as committed. It reads both files and writes `results/phase2_primary.csv`.
3. Record the environment: `requirements.txt`, `pip freeze` and one BLAS thread. Here `py` means the Python 3.12 environment of `VERIFY_MANIFEST.md` (`py -3.12` on my machine, where plain `py` starts another version).
4. Run `py clean_checkout_audit.py` on the commit with the Phase-2 results and commit its report. The report contains the tests, a re-execution of selected runs compared with the stored values, and the checksums.


## 10. Mathematical roadmap towards stable-process surrogates

This is theory work. It needs no BO simulation, only small numerical checks like `verify_gp.py`. Any BO experiment with a stable model will need its own protocol later.

### 10.1 Notation and the three formulations

An alpha-stable random variable S ~ S_alpha(sigma, beta, mu) has characteristic function

    alpha not 1:  E exp(i t S) = exp( -sigma^alpha |t|^alpha (1 - i beta sign(t) tan(pi alpha / 2)) + i mu t ),
    alpha = 1:    E exp(i t S) = exp( -sigma |t| (1 + i beta (2/pi) sign(t) log|t|) + i mu t ),

with 0 < alpha <= 2, sigma > 0, -1 <= beta <= 1. The first formula cannot be used at alpha = 1, because tan(pi alpha / 2) is infinite there, so alpha = 1 needs the second formula. This is the parameterization of Samorodnitsky and Taqqu (Nolan's S1). In it the location is not continuous in alpha at alpha = 1 when beta is not 0. For the symmetric case (beta = 0) both formulas give exp(-sigma^alpha |t|^alpha + i mu t), so there is no problem there. I will use S1 everywhere and set it explicitly in `scipy.stats.levy_stable`, so that the numerical checks use the same parameterization as the derivations.

alpha = 2 is the Gaussian case. For alpha < 2 the variance is infinite, and for alpha <= 1 the mean does not exist either. Apart from alpha = 2, 1 (Cauchy) and 1/2 (Levy), there is no closed-form density, so densities must be computed numerically.

There are three different ways to use stable laws in a surrogate:

- (A) Stable-process prior for f (the analogue of a Student-t process prior).
- (B) GP prior for f with stable observation noise (the analogue of what Phase 1 implemented with Student-t noise).
- (C) Genuinely non-Gaussian stable processes built from stable random measures.

### 10.2 Step 1: the Student-t process as the reference case

A Student-t process can be written as f = sqrt(V) G, where G ~ GP(0, k) and V is one inverse-gamma random scale shared by the whole function.

Covariance versus scale matrix. Two parameterizations are used, and they must not be mixed:

- Scale-matrix form: V ~ InvGamma(nu/2, nu/2). Then K is the scale matrix of f, and the covariance of f is nu/(nu - 2) K, which exists only for nu > 2. Given n observations, the predictive is multivariate t with nu + n degrees of freedom, mean k*^T K^-1 y and scale matrix (nu + beta) / (nu + n) times the GP posterior covariance, where beta = y^T K^-1 y.
- Covariance form (Shah, Wilson and Ghahramani, 2014): V ~ InvGamma(nu/2, (nu - 2)/2), so that K is the covariance of f. This needs nu > 2. The predictive covariance is the GP posterior covariance multiplied by (nu + beta - 2) / (nu + n - 2).

The two forms give the same model when nu > 2 (the scale matrix is (nu - 2)/nu times the covariance). For the stable case below the variance is infinite, so only the scale-matrix form makes sense there, and every comparison with the Student-t process (for example the check at alpha = 1, where nu = 1) has to use the scale-matrix form.

Shared scale. These formulas hold when the noise is included in the kernel, so that the noise is multiplied by the same V as the function: y = sqrt(V) (G(x) + noise). This is the shared-scale model. With the usual independent additive noise, y = f(x) + e with e ~ N(0, s^2 I) independent of V, the formulas above do not hold (see 10.3 (f)).

In the shared-scale model the posterior mean is exactly the GP mean, and a single outlier changes only the predictive scale, everywhere, through beta. So a Student-t process prior is not robust to individual outliers in its posterior mean. Whether the predictive distribution or the BO policy is affected is a different question (10.3 (g)).

### 10.3 Step 2: sub-Gaussian alpha-stable process prior (formulation A)

Define f = sqrt(A) G, where G ~ GP(0, k) and A is an independent, totally right-skewed positive (alpha/2)-stable variable. Every finite-dimensional vector of f is then sub-Gaussian symmetric alpha-stable with "shape matrix" K. This is the same structure as the Student-t process, with a stable mixing law instead of an inverse-gamma one. Conditioning on A gives a GP, so:

    p(f* | y) = integral of N(f*; m*, A S*) p(A | y) dA,
    m* = k*^T K^-1 y,   S* = k** - k*^T K^-1 k*,
    p(A | y) proportional to A^(-n/2) exp(-beta / (2A)) g(A),   beta = y^T K^-1 y,

where g is the density of A. Things to prove and check:

Here K is a scale (shape) matrix, not a covariance, and the formulas are for the shared-scale model of 10.2 (noise included in K and multiplied by A).

- (a) Moments after conditioning, for 0 < alpha < 2. Assume y is not 0 and K is positive definite, so beta > 0. Everything in (a), including the threshold k < (n + alpha)/2, is for 0 < alpha < 2 under these assumptions: the argument uses the power tail of g and the index alpha/2 < 1, which hold only for alpha < 2. alpha = 2 is treated separately at the end of (a). The argument has three parts:
  - Large A: g(A) behaves like c A^(-1-alpha/2) for some constant c > 0. Then A^k p(A | y) behaves like A^(k-1-(n+alpha)/2), so E[A^k | y] is finite if and only if k < (n + alpha)/2.
  - Near A = 0: exp(-beta / (2A)) goes to 0 faster than any power of A, and g(A) also goes to 0 faster than any power (the density of a positive stable variable with index alpha/2 < 1 has a tail of the form exp(-c A^(-alpha/(2-alpha))) at 0). So there is no problem at A = 0, and all negative moments E[A^(-k) | y] are finite.
  - The normalizing constant of p(A | y) is finite for every n >= 1 by the same two bounds.

  So E[A | y] is finite exactly when n + alpha > 2, and E[sqrt(A) | y] exactly when n + alpha > 1. The predictive mean of f* exists for n >= 1, and its predictive variance E[A | y] S* exists when n + alpha > 2, i.e. for n >= 2, or for n = 1 with alpha > 1. This holds although the prior has infinite variance. With independent additive noise (f), p(A | y) is proportional to N(y; 0, A K + s^2 I) g(A). It has the same A^(-n/2) behaviour for large A, so the same conditions hold, and near A = 0 the likelihood tends to N(y; 0, s^2 I), which is finite.

  alpha = 2 is a separate case. A positive stable law of index alpha/2 = 1 is a point mass, so A = c is a constant (c = 1 with the normalisation E exp(-s A) = exp(-s^(alpha/2))). Then f = sqrt(c) G is a GP, p(A | y) is the point mass at c, and E[A^k | y] = c^k is finite for every n >= 1 and every k. The threshold k < (n + alpha)/2 does not apply at alpha = 2.
- (b) In the shared-scale model the posterior mean equals the GP mean, as in 10.2. So formulation A only changes the uncertainty scale, through beta, and does not by itself make the posterior mean robust to individual outliers. I expect this to be a clear negative result. It is worth stating, because "stable-process surrogate" could easily be misunderstood as "robust surrogate".
- (c) Expected Improvement. EI(x) = integral of EI_Gauss(m*, A S*; eta) p(A | y) dA. This is a 1-D integral and is finite under (a). It can be computed by quadrature, with g from `scipy.stats.levy_stable`.
- (d) Checks with known answers: alpha = 2 must give the GP; alpha = 1 gives A = a Levy (inverse-gamma with shape 1/2) variable, so f is a multivariate Cauchy, i.e. a Student-t process with nu = 1 in the scale-matrix form of 10.2 (the covariance form does not exist for nu = 1). The scale of A must be chosen so that the two match. These two cases will be unit tests, like `test_robust_reduces_to_gp_for_large_nu`.
- (e) Estimating alpha and the kernel hyperparameters: the marginal likelihood is a 1-D integral over A, so it can be maximised numerically. How well alpha can be identified from one function with small n is an open question.
- (f) Independent additive noise. If y = sqrt(A) G(x) + e with e ~ N(0, s^2 I) independent of A, then given A the model is a GP with covariance A K + s^2 I. The posterior mean given A is A k*^T (A K + s^2 I)^-1 y, which depends on A. So the posterior mean is the 1-D integral of this over p(A | y), it is not the GP mean, and it has no closed form. The statements in (b) and 10.2 are only for the shared-scale model.
- (g) Kinds of robustness. I will keep three questions apart, and every claim will say which one it is about:
  - posterior-mean robustness: the change of the posterior mean stays bounded when one y_i goes to infinity;
  - predictive robustness: the change of the predictive distribution (its scale and quantiles) stays bounded;
  - BO-policy robustness: the points chosen by EI and the recommended point do not change much.

  In the shared-scale model the posterior mean is not robust (b), but the predictive scale changes everywhere through beta. Since EI depends on the predictive scale, the BO policy can still change after one outlier even though the posterior mean does not. In formulation A, (b) is a statement about the posterior mean only.

### 10.4 Step 3: GP prior with stable observation noise (formulation B)

Write each noise term as e_i = sqrt(A_i) Z_i, with independent positive (alpha/2)-stable A_i and standard normal Z_i. Then e_i is symmetric alpha-stable. Here every observation has its own scale A_i, so a single outlier can be explained by a large A_i without moving the whole posterior. This is the mechanism that makes the Student-t likelihood robust, since Student-t noise is the same construction with inverse-gamma A_i. Work items:

- Inference by data augmentation: alternate between the GP posterior given the A_i (exact Gaussian algebra) and the distribution of each A_i given its residual r_i, which is proportional to A_i^(-1/2) exp(-r_i^2 / (2 A_i)) g(A_i). Unlike the inverse-gamma case this is not a standard distribution. It needs either a 1-D numerical expectation of 1/A_i (for an EM or mean-field VI scheme like the current VI-t) or a rejection or slice sampler (for Gibbs sampling).
- Laplace's method is harder than for the Student-t, because the log-density of the noise has no closed form and is not concave. The VI or EM route is the natural first choice.
- Verification as in Phase 1: compare with the Student-t VI-t at matching tail behaviour, check the alpha -> 2 limit, check the gradient by finite differences, and do the 1-D test with injected outliers (as in `verify_gp.py`).
- Theory question: does the posterior mean down-weight a single large residual (bounded influence) for alpha < 2, as for the Student-t? Both noises have polynomial tails, so I expect a similar redescending effect, but this has to be shown. This is posterior-mean robustness (10.3 (g)). The effect of an outlier on the predictive intervals and on the points EI chooses has to be checked separately.

### 10.5 Step 4: non-sub-Gaussian stable processes (formulation C, longer term)

General stable processes are written as f(x) = integral of h(x, u) M(du), where M is an alpha-stable random measure. Examples are stable moving averages and Levy-stable motion. They are not scale mixtures of one GP, so steps 2 and 3 do not cover them. Their conditional distributions are not available in closed form. The usual tool is the LePage series f(x) = sum over j of Gamma_j^(-1/alpha) eps_j h(x, U_j), truncated and sampled by MCMC. I would only start it if steps 2 and 3 show that the simpler forms are not enough. I list it so that the scope of "stable-process surrogate" is clear.

### 10.6 Main references

- Samorodnitsky, G. and Taqqu, M. S. (1994). Stable Non-Gaussian Random Processes. Chapman and Hall.
- Shah, A., Wilson, A. G. and Ghahramani, Z. (2014). Student-t processes as alternatives to Gaussian processes. AISTATS.
- Jylanki, P., Vanhatalo, J. and Vehtari, A. (2011). Robust Gaussian process regression with a Student-t likelihood. JMLR.
