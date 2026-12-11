# Phase-2 prospective protocol (draft for approval, 11 December 2026)

Status: planning only. No Phase-2 run has been made. Following your mail of 8 December, I will not start any run until (1) Phase 1 is accepted and (2) this protocol is approved. Any change after approval will be written as a dated amendment before running (section 12).

Files that belong to this protocol:

- `phase2_power.py`: sample-size calculation; output in `results/phase2_power.txt`.
- `phase2_analysis.py`: the complete primary and secondary analysis, written before any data exist. It can be checked with `py phase2_analysis.py --dry-run`, which runs it on the Phase-1 file only to see that the code works. That dry run is not a result.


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

- What it is: a preregistered, multiplicity-controlled test, on new seeds, of the main exploratory pattern of Phase 1. It also has numerical reliability rules fixed in advance. If the result is positive, it is the first confirmatory evidence in this project. If it is negative, it stops us from building Phase 3 on a pattern that was only noise.
- What it is not: it is not a new BO method. The robust models are still GP priors with a Student-t observation likelihood, not Student-t or stable-process priors. A rejection would be evidence about the whole policy (surrogate, chosen points and recommendation together) in this one setting. It would not show that the acquisition path alone causes the gain, and it would not generalise to other benchmarks or contamination levels.
- The methodological contribution of the DDP is meant to come from the stable-process surrogate work in section 11. This experiment gives the fixed, verified baseline that the stable models will later be compared with.


## 3. Fixed experimental settings

Everything is as in Phase 1 Study B, with no change of code except the diagnostics in section 9.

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

Total: 2 problems x 3 policies x 80 seeds = 480 BO runs. Using the Phase-1 median run times (GP 8 s, VI-t 16 s, Laplace-t 52 s) this is about 12,000 CPU seconds, or about 20 to 30 minutes with 11 workers.


## 4. Estimand and hypotheses

For each seed s and each pair (robust policy R, GP policy):

    d_s = regret(R, s) - regret(GP, s)          (negative d_s means R is better)

Estimand: theta = P(d_s < 0 | d_s is not 0), the probability that the robust policy wins a non-tied seed. theta = 1/2 is the same as "the median of d_s is 0" when there are no ties.

Four primary tests, all two-sided:

| Test | Problem | Comparison | H0 | H1 |
|---|---|---|---|---|
| H1-Branin | Branin | VI-t vs GP | theta = 1/2 | theta not 1/2 |
| H1-Camel | Camel | VI-t vs GP | theta = 1/2 | theta not 1/2 |
| H2-Branin | Branin | Laplace-t vs GP | theta = 1/2 | theta not 1/2 |
| H2-Camel | Camel | Laplace-t vs GP | theta = 1/2 | theta not 1/2 |

Test: exact two-sided sign test (binomial test with p = 1/2 on the number of seeds with d_s < 0).

Why the sign test and not the Wilcoxon signed-rank test: the Wilcoxon test can be read as a test of a zero median only if the distribution of d_s is symmetric. In Phase 1 the paired differences were clearly skewed (many near 0 and a few large ones), so this assumption is not reasonable. The sign test needs no symmetry assumption, and its estimand (how often the robust policy wins) is easy to explain. The cost is lower power, which is accounted for in section 8.

Why these four tests and not more: two robust approximations against the one baseline, on the two benchmarks already used. The incumbent comparisons (mu_obs vs y_best), other noise settings and the fixed-data analysis are not tested in Phase 2. Fewer tests means less multiplicity correction and a clear question.


## 5. Effect sizes reported with each test

- Win rate (the estimate of theta) with an exact 95% Clopper-Pearson interval.
- Median of d_s with a 95% percentile-bootstrap interval (10,000 resamples of seeds, fixed bootstrap seed 20261211).
- Loss rate, and the 90th-percentile regret of each policy (the adverse tail).


## 6. Ties and failures

- Tie: |d_s| <= 1e-12. Ties are dropped from the sign test, and their number is reported. If more than 10% of the seeds in a test are ties, I will say so next to the result, because the power in section 8 was computed for at most 10% ties.
- Failed run: a run that raises an error or gives a non-finite regret. It is kept and counted as a loss for the method that failed: d_s = +infinity if the robust run failed, -infinity if the GP run failed, and a tie if both failed. A failed run is never re-run with a different seed and is never removed.
- Unreliable run (rules in section 9): kept in the primary analysis. As a sensitivity analysis only, the sign test is repeated without the seeds where either run is unreliable. The primary conclusion is the one with all runs.


## 7. Multiplicity

Holm's step-down method over the four primary tests, family-wise error rate alpha = 0.05. A test is called significant only if its Holm-adjusted p-value is below 0.05.

All secondary results have no multiplicity correction and are labelled exploratory:

- the Wilcoxon p-value, reported only as a description;
- the tail quantiles;
- the sensitivity analysis;
- the regret curves.

No other test will be called confirmatory.


## 8. Sample size and power (prospective)

The sample size is fixed from a smallest effect of interest, not from the Phase-1 win rates.

- Smallest effect of interest: theta = 0.70, i.e. the robust policy wins 7 seeds out of 10. I chose this because a smaller advantage (for example 6 out of 10) would not be a useful reason for a user to switch away from the simpler GP. It is also lower than the exploratory Phase-1 win rates (0.75 to 0.80). Those rates came from selected, post hoc contrasts, so they are probably too optimistic, and I do not use them.
- Level: Holm's first step compares the smallest p-value with 0.05/4 = 0.0125. The power at alpha = 0.0125 is therefore a lower bound for each test.
- Calculation: exact binomial power of the two-sided sign test (`phase2_power.py`; it uses no Phase-1 regret value).

| Seeds | Power at theta = 0.70, no ties | Power at theta = 0.70, 10% ties | Power at theta = 0.65, no ties |
|---|---|---|---|
| 40 | 0.44 | 0.41 | 0.21 |
| 60 | 0.67 | 0.64 | 0.35 |
| 80 | 0.86 | 0.80 | 0.55 |
| 100 | 0.95 | 0.90 | 0.70 |

The smallest number of seeds with power of at least 0.80 at theta = 0.70 is 70 with no ties and 80 with 10% ties. So the earlier proposal of 80 seeds is kept, now with this prospective reason. For theta = 0.65 the power is only 0.55, so a negative result would not rule out a smaller advantage. I will say this if no test rejects.

The 80 seeds are also cheap (section 3), so compute time is not a reason to use fewer.


## 9. Numerical reliability rules

The flag rules are the Phase-1 rules (README "Limitations", `posterior_checks.py`). They are applied to every fit of every Phase-2 run, not only to a sample.

| Model | Unreliable | Caution |
|---|---|---|
| Laplace-t | covariance fallback used; min eig(B) < 1e-4 | 1e-4 <= min eig(B) < 1e-2 |
| VI-t | inner loop at the fitted hyperparameters not converged, or with an ELBO decrease | inner loop stopped at max_inner during the hyperparameter search |

A run gets the worst flag of its 41 fits. If L-BFGS-B fails for every hyperparameter start, the fit raises an error, and the run counts as a failed run (section 6), not as a flagged one.

To apply these rules to every fit, Phase 2 needs two small changes that only record diagnostics:

1. Store min eig(B) of every Laplace-t fit, and the number of VI-t inner loops that did not converge or had an ELBO decrease, in the BO history. These go into new columns of `bo_final_phase2.csv`.
2. Add a `--first-seed` option to `run_bo.py`, so that seeds 100 to 179 can be run. Also add a `--noises`/`--incumbents`/`--tag` selection, so that only the 480 planned runs are made and they go to new files.

These changes must not change any number. Before freezing, I will check this by re-running the six BO runs of the clean-checkout audit and comparing them with the corrected-code values.


## 10. Fixed code version and reproducibility plan

1. Make the two changes in section 9, plus tests for them. Run the 22 old tests and the new tests.
2. Commit and add the Git tag `phase2-freeze`. Run `py clean_checkout_audit.py --commit phase2-freeze` and commit the report.
3. Send you the tag hash, the audit and this protocol (with any amendment) for approval.
4. Only after approval run:

       py run_bo.py --first-seed 100 --seeds 80 --noises sym10 --incumbents mu_obs --tag _phase2

   The outputs are new files (`results/bo_final_phase2.csv`, `bo_curves_phase2.csv`). No Phase-1 file is overwritten. No run is made on seeds 100 to 179 before this step, not even a pilot.
5. Run `py phase2_analysis.py` exactly as committed. It writes `results/phase2_primary.csv`.
6. Report all four tests with their effect sizes, the number of ties, failures and flagged runs, and then the secondary results, labelled exploratory.
7. Run a clean-checkout audit of the commit with the Phase-2 results. Record the environment (`requirements.txt`, `pip freeze`, one BLAS thread).

Seeds 100 to 179 have never been used. Phase 1 used seeds 0 to 29 (Study A, calibration and posterior checks) and 0 to 19 (Study B). `calibration_check.py` also used seed 1000 for its 500-point design and SeedSequence keys starting with [seed, 99] for its GP-prior control.

Interpretation fixed in advance:

- If a test rejects with theta above 1/2, I will write "in this setting the robust policy wins more often than the GP policy". This is a statement about the policy, not about the surrogate alone.
- If a test rejects with theta below 1/2, the GP policy is better in this setting, and this is reported in the same way.
- If a test does not reject, I will write that there is no evidence of a difference at this power. I will not claim the methods are equivalent.


## 11. Mathematical roadmap towards stable-process surrogates

This is theory work. It needs no BO simulation, only small numerical checks like `verify_gp.py`. Any BO experiment with a stable model will need its own protocol later.

### 11.1 Notation and the three formulations

An alpha-stable random variable S has characteristic function

    E exp(i t S) = exp( -sigma^alpha |t|^alpha (1 - i beta sign(t) tan(pi alpha / 2)) + i mu t ),   0 < alpha <= 2.

alpha = 2 is the Gaussian case. For alpha < 2 the variance is infinite, and for alpha <= 1 the mean does not exist either. Apart from alpha = 2, 1 (Cauchy) and 1/2 (Levy), there is no closed-form density, so densities must be computed numerically.

Following the distinction in your first mail, there are three different ways to use stable laws in a surrogate:

- (A) Stable-process prior for f (the analogue of a Student-t process prior).
- (B) GP prior for f with stable observation noise (the analogue of what Phase 1 implemented with Student-t noise).
- (C) Genuinely non-Gaussian stable processes built from stable random measures.

### 11.2 Step 1: the Student-t process as the reference case

A Student-t process can be written as f = sqrt(V) G, where G ~ GP(0, k) and V is one inverse-gamma random scale shared by the whole function. Given n observations y (noise included in the kernel), the posterior predictive is again multivariate t (Shah, Wilson and Ghahramani, 2014):

- its mean is the GP posterior mean k*^T K^-1 y;
- its scale is the GP posterior covariance multiplied by (nu + beta - 2) / (nu + n - 2), where beta = y^T K^-1 y.

So a single outlier changes the predictive variance everywhere, but the posterior mean is exactly the GP mean. This is the precise reason why a Student-t process prior is not robust to individual outliers. I will write out this derivation in full, since it is the template for the stable case.

### 11.3 Step 2: sub-Gaussian alpha-stable process prior (formulation A)

Define f = sqrt(A) G, where G ~ GP(0, k) and A is an independent, totally right-skewed positive (alpha/2)-stable variable (Samorodnitsky and Taqqu, 1994, Section 2.5). Every finite-dimensional vector of f is then sub-Gaussian symmetric alpha-stable with "shape matrix" K. This is the same structure as the Student-t process, with a stable mixing law instead of an inverse-gamma one. Conditioning on A gives a GP, so:

    p(f* | y) = integral of N(f*; m*, A S*) p(A | y) dA,
    m* = k*^T K^-1 y,   S* = k** - k*^T K^-1 k*,
    p(A | y) proportional to A^(-n/2) exp(-beta / (2A)) g(A),   beta = y^T K^-1 y,

where g is the density of A. Things to prove and check:

- (a) Moments after conditioning. g(A) behaves like A^(-1-alpha/2) for large A. Then p(A | y) behaves like A^(-1-(n+alpha)/2), so E[A | y] is finite when n + alpha > 2. This means the predictive mean and variance are finite once there are at least 2 observations, although the prior has infinite variance. I need to make this argument rigorous, including the behaviour near A = 0.
- (b) Posterior mean equals the GP mean, as in 11.2. So formulation A only changes the uncertainty scale, through beta, and does not by itself give robustness to individual outliers. I expect this to be a clear negative result. It is worth stating, because "stable-process surrogate" could easily be misunderstood as "robust surrogate".
- (c) Expected Improvement. EI(x) = integral of EI_Gauss(m*, A S*; eta) p(A | y) dA. This is a 1-D integral and is finite under (a). It can be computed by quadrature, with g from `scipy.stats.levy_stable` or from Zolotarev's integral formula.
- (d) Checks with known answers: alpha = 2 must give the GP; alpha = 1 gives A = a Levy (inverse-gamma with shape 1/2) variable, so f is a multivariate Cauchy, i.e. a Student-t process with nu = 1. These two cases will be unit tests, like `test_robust_reduces_to_gp_for_large_nu`.
- (e) Estimating alpha and the kernel hyperparameters: the marginal likelihood is a 1-D integral over A, so it can be maximised numerically. How well alpha can be identified from one function with small n is an open question.

### 11.4 Step 3: GP prior with stable observation noise (formulation B)

Write each noise term as e_i = sqrt(A_i) Z_i, with independent positive (alpha/2)-stable A_i and standard normal Z_i. Then e_i is symmetric alpha-stable. Here every observation has its own scale A_i, so a single outlier can be explained by a large A_i without moving the whole posterior. This is the mechanism that makes the Student-t likelihood robust, since Student-t noise is the same construction with inverse-gamma A_i. Work items:

- Inference by data augmentation: alternate between the GP posterior given the A_i (exact Gaussian algebra) and the distribution of each A_i given its residual r_i, which is proportional to A_i^(-1/2) exp(-r_i^2 / (2 A_i)) g(A_i). Unlike the inverse-gamma case this is not a standard distribution. It needs either a 1-D numerical expectation of 1/A_i (for an EM or mean-field VI scheme like the current VI-t) or a rejection or slice sampler (for Gibbs sampling).
- Laplace's method is harder than for the Student-t, because the log-density of the noise has no closed form and is not concave. The VI or EM route is the natural first choice.
- Verification as in Phase 1: compare with the Student-t VI-t at matching tail behaviour, check the alpha -> 2 limit, check the gradient by finite differences, and do the 1-D test with injected outliers (as in `verify_gp.py`).
- Theory question: does the posterior mean down-weight a single large residual (bounded influence) for alpha < 2, as for the Student-t? Both noises have polynomial tails, so I expect a similar redescending effect, but this has to be shown.

### 11.5 Step 4: non-sub-Gaussian stable processes (formulation C, longer term)

General stable processes are written as f(x) = integral of h(x, u) M(du), where M is an alpha-stable random measure. Examples are stable moving averages and Levy-stable motion. They are not scale mixtures of one GP, so steps 2 and 3 do not cover them. Their conditional distributions are not available in closed form. The usual tool is the LePage series f(x) = sum over j of Gamma_j^(-1/alpha) eps_j h(x, U_j), truncated and sampled by MCMC. This is clearly harder. I would only start it if steps 2 and 3 show that the simpler forms are not enough. I list it so that the scope of "stable-process surrogate" is clear.

### 11.6 Where this leads for BO

Formulation A only rescales uncertainty, while formulation B changes how individual observations are weighted. The Phase-2 experiment tests a Student-t version of B against the GP. A later stable-noise BO study (B with alpha estimated) would use the same fixed settings, seeds policy, sign test and reliability rules as this protocol, so that the results can be compared directly. The theory part of the DDP contribution would be steps 2(a) to 2(c) and the bounded-influence question in step 3.

### 11.7 Main references

- Samorodnitsky, G. and Taqqu, M. S. (1994). Stable Non-Gaussian Random Processes. Chapman and Hall.
- Shah, A., Wilson, A. G. and Ghahramani, Z. (2014). Student-t processes as alternatives to Gaussian processes. AISTATS.
- Nolan, J. P. (2020). Univariate Stable Distributions. Springer.
- Rasmussen, C. E. and Williams, C. K. I. (2006). Gaussian Processes for Machine Learning. MIT Press.
- Jylanki, P., Vanhatalo, J. and Vehtari, A. (2011). Robust Gaussian process regression with a Student-t likelihood. JMLR.


## 12. Amendments

Any change to sections 3 to 10 after approval will be written here, with the date and the reason, before any Phase-2 run. Any change made after the results are seen will be reported as exploratory.


## 13. Effort estimate and proposed dates

These dates depend on when Phase 1 is accepted and this protocol is approved. The midterm (deadline 15 December) is separate and comes first.

| Step | Effort | Proposed date |
|---|---|---|
| Phase-1 verification package (`PHASE1_ACCEPTANCE.md`, inventory, clean-checkout audit) | done | sent 11 December |
| This protocol, power calculation and analysis script | done | sent 11 December |
| Corrections asked for after your review of the package and protocol | 1 to 2 days | within 3 days of your comments |
| Code freeze for Phase 2 (section 9 diagnostics, tests, tag, audit) | 2 days | within 1 week after approval |
| Phase-2 runs and pre-written analysis | 1 day (runs take under 1 hour) | only after you approve the frozen tag |
| Phase-2 write-up | 2 to 3 days | 1 week after the runs |
| Roadmap step 1 and step 2 (Student-t process derivation; sub-Gaussian stable prior: conditional law, moments, EI, unit tests) | about 3 weeks | end of January 2027 |
| Roadmap step 3 (GP with stable noise: inference and verification) | about 4 weeks | end of February 2027 |
