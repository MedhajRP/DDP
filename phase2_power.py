"""Prospective sample-size calculation for the Phase-2 sign test (planning only, no BO runs).

The planned primary test is the exact two-sided sign test on matched seeds. For one test:
  - n = number of seeds, t = expected fraction of ties (d_s = 0, dropped),
  - under H1 the probability that the robust policy wins a non-tied seed is p1,
  - the test rejects when the exact two-sided binomial p-value is <= alpha.

With Holm over 4 tests, the first (smallest) p-value is compared with 0.05/4 = 0.0125, so the
power at alpha = 0.0125 is a lower bound for the power of each test under Holm. That is the
value used here.

The power is computed exactly from the binomial distribution. It does NOT use the Phase-1
regret values, so it does not depend on the exploratory (selected, post hoc) results.

Usage: py phase2_power.py
Writes results/phase2_power.txt
"""
import os
from functools import lru_cache

import numpy as np
from scipy.stats import binom, binomtest

HERE = os.path.dirname(os.path.abspath(__file__))
ALPHA = 0.05 / 4
P1_GRID = (0.60, 0.65, 0.70, 0.75, 0.80)
N_GRID = (20, 40, 60, 80, 100, 120)
TIE_GRID = (0.0, 0.05, 0.10)


@lru_cache(maxsize=None)
def reject_region(m, alpha=ALPHA):
    """Numbers of robust wins k (out of m non-tied seeds) for which the exact test rejects.
    Under H0 (p = 1/2) the two-sided exact p-value is min(1, 2 * min(P(K <= k), P(K >= k)))."""
    k = np.arange(m + 1)
    p = np.minimum(1.0, 2 * np.minimum(binom.cdf(k, m, 0.5), binom.sf(k - 1, m, 0.5)))
    return p <= alpha


def _check_against_scipy():
    for m in (5, 20, 47, 80):
        ref = np.array([binomtest(k, m, 0.5).pvalue <= ALPHA for k in range(m + 1)])
        assert (ref == reject_region(m)).all(), m


def power(n, p1, ties=0.0, alpha=ALPHA):
    """Exact power: the number of non-tied seeds m is Binomial(n, 1 - ties)."""
    total = 0.0
    for m in range(n + 1):
        pm = binom.pmf(m, n, 1 - ties)
        if pm < 1e-12 or m == 0:
            continue
        rej = reject_region(m, alpha)
        if not rej.any():
            continue
        total += pm * binom.pmf(np.arange(m + 1), m, p1)[rej].sum()
    return total


def smallest_n(p1, target=0.80, ties=0.0):
    for n in range(10, 400):
        if power(n, p1, ties) >= target:
            return n
    return None


def main():
    _check_against_scipy()          # the fast rejection region equals scipy's binomtest
    out = ["Phase-2 sample size: exact two-sided sign test, alpha = 0.05/4 = 0.0125 (Holm, first step)",
           "p1 = probability that the robust policy has the lower final regret on a non-tied seed",
           "ties = expected fraction of seeds with d_s = 0 (dropped from the test)",
           "Power does not use any Phase-1 regret value.", ""]
    for t in TIE_GRID:
        out.append(f"Power, ties = {t:.2f}")
        out.append("   n   " + "  ".join(f"p1={p:.2f}" for p in P1_GRID))
        for n in N_GRID:
            out.append(f"{n:4d}   " + "  ".join(f"  {power(n, p, t):.3f} " for p in P1_GRID))
        out.append("")
    out.append("Smallest n with power >= 0.80 (and >= 0.90) at alpha = 0.0125, ties = 0 / 0.10:")
    for p in P1_GRID:
        out.append(f"   p1 = {p:.2f}: n80 = {smallest_n(p, 0.80, 0.0)} / {smallest_n(p, 0.80, 0.10)},   "
                   f"n90 = {smallest_n(p, 0.90, 0.0)} / {smallest_n(p, 0.90, 0.10)}")
    out.append("")
    out.append("Chosen design: p1 = 0.70 is the smallest effect of interest (the robust policy wins 7 of")
    out.append("10 seeds). It is fixed before any Phase-2 run and is lower than the exploratory Phase-1 win")
    out.append("rates (0.75-0.80), which are selected and post hoc and therefore likely too optimistic.")
    out.append(f"   power at n = 80, p1 = 0.70: ties 0 -> {power(80, 0.70):.3f}, ties 0.10 -> {power(80, 0.70, 0.10):.3f}")
    out.append(f"   power at n = 80, p1 = 0.65: ties 0 -> {power(80, 0.65):.3f}  (smaller effect, for reference)")
    with open(os.path.join(HERE, "results", "phase2_power.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
