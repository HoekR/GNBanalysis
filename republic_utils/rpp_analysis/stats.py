"""Statistical helpers for RPP analysis.

Provides stabilized effect sizes, Poisson residuals, Fisher exact test wrapper,
and simple Beta-Binomial posterior summaries.
"""
from __future__ import annotations

from typing import Tuple
import math
import numpy as np
import scipy.stats as stats


def lfc_k(observed: float, expected: float, k: float = 0.5) -> float:
    """Log2 fold change with pseudo-count k to stabilise small expected values."""
    return math.log2((observed + k) / (expected + k))


def poisson_z(observed: float, expected: float) -> float:
    """Approximate z-score under Poisson assumption.

    Use when expected is not too small (e.g., >= 5). Returns signed z.
    """
    if expected <= 0:
        return float('nan')
    return (observed - expected) / math.sqrt(expected)


def fisher_pvalue(a: int, b: int, c: int, d: int) -> float:
    """Two-sided Fisher exact test p-value for 2x2 table [[a,b],[c,d]]."""
    table = [[int(a), int(b)], [int(c), int(d)]]
    _, p = stats.fisher_exact(table, alternative='two-sided')
    return float(p)


def beta_posterior_mean_ci(successes: int, trials: int, a: float = 1.0, b: float = 1.0, ci: float = 0.95) -> Tuple[float, float, float]:
    """Return posterior mean and (lower, upper) equal-tailed credible interval for Beta(a,b) prior.

    successes: observed successes
    trials: total trials
    """
    ap = a + successes
    bp = b + trials - successes
    mean = ap / (ap + bp)
    lower = stats.beta.ppf((1 - ci) / 2, ap, bp)
    upper = stats.beta.ppf(1 - (1 - ci) / 2, ap, bp)
    return float(mean), float(lower), float(upper)


__all__ = ["lfc_k", "poisson_z", "fisher_pvalue", "beta_posterior_mean_ci"]
