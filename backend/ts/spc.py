"""Statistical process control for reject rates: p-chart and EWMA (Plan 2.2)."""
from __future__ import annotations
import numpy as np
import pandas as pd


def baseline_rate(k, n, baseline_n: int) -> float:
    k, n = np.asarray(k, float)[:baseline_n], np.asarray(n, float)[:baseline_n]
    return float(k.sum() / n.sum())


def p_chart(k, n, baseline_n: int, L: float = 3.0) -> pd.DataFrame:
    """Variable-width p-chart. Centre line from Phase-I baseline (first `baseline_n` points,
    which the caller must have verified to be in control)."""
    k, n = np.asarray(k, float), np.asarray(n, float)
    pbar = baseline_rate(k, n, baseline_n)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = k / n
        sd = np.sqrt(pbar * (1 - pbar) / n)
    ucl, lcl = pbar + L * sd, np.clip(pbar - L * sd, 0, None)
    return pd.DataFrame({"p": p, "cl": pbar, "ucl": ucl, "lcl": lcl,
                         "alarm": (p > ucl) | (p < lcl)})


def ewma_chart(k, n, baseline_n: int, lam: float = 0.2, L: float = 3.0) -> pd.DataFrame:
    """EWMA on the reject proportion with exact time-varying limits for unequal n:
    Var(z_t) = (1-lam)^2 Var(z_{t-1}) + lam^2 * pbar(1-pbar)/n_t."""
    k, n = np.asarray(k, float), np.asarray(n, float)
    pbar = baseline_rate(k, n, baseline_n)
    z, var = pbar, 0.0
    zs, ucl, lcl = [], [], []
    for ki, ni in zip(k, n):
        p = ki / ni if ni > 0 else pbar
        z = lam * p + (1 - lam) * z
        var = (1 - lam) ** 2 * var + lam ** 2 * pbar * (1 - pbar) / max(ni, 1)
        zs.append(z); ucl.append(pbar + L * np.sqrt(var)); lcl.append(max(pbar - L * np.sqrt(var), 0))
    zs, ucl, lcl = map(np.array, (zs, ucl, lcl))
    return pd.DataFrame({"ewma": zs, "cl": pbar, "ucl": ucl, "lcl": lcl,
                         "alarm": (zs > ucl) | (zs < lcl)})
