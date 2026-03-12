"""Statistical analysis for experiment comparison.

Phase 0: Basic p-value and effect size
Phase 1: BH FDR correction, bootstrap CIs, Cohen's d, multi-seed confirmation
"""
import math
from typing import Optional
from dataclasses import dataclass


@dataclass
class StatResult:
    """Result of statistical comparison."""
    p_value: float
    effect_size: float  # Cohen's d
    ci_lower: float
    ci_upper: float
    significant: bool
    method: str = "welch_t"


def welch_t_test(
    group_a: list[float],
    group_b: list[float],
    alpha: float = 0.05,
) -> StatResult:
    """Welch's t-test for unequal variances.

    Compares two groups of metric values.
    """
    n_a, n_b = len(group_a), len(group_b)

    if n_a < 2 or n_b < 2:
        return StatResult(
            p_value=1.0, effect_size=0.0,
            ci_lower=0.0, ci_upper=0.0,
            significant=False, method="insufficient_data"
        )

    mean_a = sum(group_a) / n_a
    mean_b = sum(group_b) / n_b

    var_a = sum((x - mean_a) ** 2 for x in group_a) / (n_a - 1)
    var_b = sum((x - mean_b) ** 2 for x in group_b) / (n_b - 1)

    se = math.sqrt(var_a / n_a + var_b / n_b) if (var_a / n_a + var_b / n_b) > 0 else 1e-10
    t_stat = (mean_b - mean_a) / se

    # Welch-Satterthwaite degrees of freedom
    num = (var_a / n_a + var_b / n_b) ** 2
    denom = (var_a / n_a) ** 2 / (n_a - 1) + (var_b / n_b) ** 2 / (n_b - 1)
    df = num / denom if denom > 0 else 1

    # Approximate p-value using normal distribution for simplicity
    # (scipy would give exact t-distribution p-value)
    p_value = _approx_t_pvalue(abs(t_stat), df)

    # Cohen's d
    pooled_std = math.sqrt(((n_a - 1) * var_a + (n_b - 1) * var_b) / (n_a + n_b - 2))
    cohens_d = (mean_b - mean_a) / pooled_std if pooled_std > 0 else 0.0

    # Confidence interval for the difference
    t_crit = _approx_t_critical(alpha, df)
    diff = mean_b - mean_a
    ci_lower = diff - t_crit * se
    ci_upper = diff + t_crit * se

    return StatResult(
        p_value=min(1.0, p_value),
        effect_size=round(cohens_d, 4),
        ci_lower=round(ci_lower, 4),
        ci_upper=round(ci_upper, 4),
        significant=p_value < alpha,
    )


def bh_fdr_correction(p_values: list[float], alpha: float = 0.05) -> list[bool]:
    """Benjamini-Hochberg FDR correction for multiple comparisons.

    Returns list of booleans indicating significance after correction.
    """
    m = len(p_values)
    if m == 0:
        return []

    # Sort p-values with original indices
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])

    significant = [False] * m
    for rank, (orig_idx, p) in enumerate(indexed, 1):
        threshold = alpha * rank / m
        if p <= threshold:
            significant[orig_idx] = True
        else:
            break

    return significant


def bootstrap_ci(
    values: list[float],
    n_bootstrap: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
) -> tuple[float, float]:
    """Bootstrap confidence interval for the mean."""
    import random
    rng = random.Random(seed)
    n = len(values)
    if n == 0:
        return (0.0, 0.0)

    means = []
    for _ in range(n_bootstrap):
        sample = [rng.choice(values) for _ in range(n)]
        means.append(sum(sample) / n)

    means.sort()
    lower_idx = int((1 - ci) / 2 * n_bootstrap)
    upper_idx = int((1 + ci) / 2 * n_bootstrap) - 1

    return (round(means[lower_idx], 6), round(means[upper_idx], 6))


def _approx_t_pvalue(t: float, df: float) -> float:
    """Approximate two-tailed p-value for t-distribution.

    Uses normal approximation for large df, conservative estimate for small df.
    """
    if df > 30:
        # Normal approximation
        return 2 * _normal_cdf(-abs(t))
    else:
        # Conservative approximation
        return 2 * _normal_cdf(-abs(t) * math.sqrt(df / (df + t * t / 3)))


def _normal_cdf(x: float) -> float:
    """Approximate standard normal CDF."""
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def _approx_t_critical(alpha: float, df: float) -> float:
    """Approximate t critical value."""
    # Use normal approximation for simplicity
    from math import sqrt
    z = _normal_ppf(1 - alpha / 2)
    # Adjust for df
    if df > 30:
        return z
    return z * (1 + 1 / (4 * df))


def _normal_ppf(p: float) -> float:
    """Approximate inverse normal CDF (percent point function)."""
    # Rational approximation (Abramowitz and Stegun)
    if p <= 0:
        return -10.0
    if p >= 1:
        return 10.0
    if p < 0.5:
        return -_rational_approx(math.sqrt(-2 * math.log(p)))
    else:
        return _rational_approx(math.sqrt(-2 * math.log(1 - p)))


def _rational_approx(t: float) -> float:
    """Helper for inverse normal CDF."""
    c0, c1, c2 = 2.515517, 0.802853, 0.010328
    d1, d2, d3 = 1.432788, 0.189269, 0.001308
    return t - (c0 + c1 * t + c2 * t * t) / (1 + d1 * t + d2 * t * t + d3 * t * t * t)
