"""Statistical helpers: Wilson intervals and two-proportion z-tests (Plan 2.3)."""
from __future__ import annotations
from math import sqrt
import numpy as np
from scipy.stats import norm


def wilson_ci(k: float, n: float, conf: float = 0.95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if n is None or n <= 0:
        return (float("nan"), float("nan"))
    z = norm.ppf(1 - (1 - conf) / 2)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def wilson_bounds(k, n, conf: float = 0.95):
    """Vectorised Wilson bounds; returns (lo, hi) arrays (NaN where n == 0)."""
    k = np.asarray(k, dtype=float)
    n = np.asarray(n, dtype=float)
    z = norm.ppf(1 - (1 - conf) / 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = k / n
        denom = 1 + z * z / n
        centre = (p + z * z / (2 * n)) / denom
        half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    lo = np.where(n > 0, np.clip(centre - half, 0, 1), np.nan)
    hi = np.where(n > 0, np.clip(centre + half, 0, 1), np.nan)
    return lo, hi


def two_proportion_ztest(k1, n1, k2, n2, conf: float = 0.95) -> dict:
    """Pooled two-proportion z-test of H0: p1 == p2 (two-sided).

    Returns diff = p1 - p2, z, p_value and an unpooled Wald CI for the difference.
    """
    if n1 <= 0 or n2 <= 0:
        return dict(diff=np.nan, z=np.nan, p_value=np.nan, ci=(np.nan, np.nan))
    p1, p2 = k1 / n1, k2 / n2
    pp = (k1 + k2) / (n1 + n2)
    se0 = sqrt(pp * (1 - pp) * (1 / n1 + 1 / n2))
    z = (p1 - p2) / se0 if se0 > 0 else 0.0
    p_val = 2 * (1 - norm.cdf(abs(z)))
    zc = norm.ppf(1 - (1 - conf) / 2)
    se1 = sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
    return dict(diff=p1 - p2, z=z, p_value=p_val, ci=((p1 - p2) - zc * se1, (p1 - p2) + zc * se1))
