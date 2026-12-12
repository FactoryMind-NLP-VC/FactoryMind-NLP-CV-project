"""Change-point detection: PELT / BinSeg (ruptures) and one-sided CUSUM, with delay scoring (Plan 2.2)."""
from __future__ import annotations
import numpy as np
import ruptures as rpt


def _sigma(x: np.ndarray) -> float:
    d = np.diff(x)
    return float(1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2)) or float(np.std(x)) or 1e-9


def detect_pelt(x, pen_scale: float = 3.0, min_size: int = 6, model: str = "l2") -> list[int]:
    """PELT with a BIC-style penalty scaled by the robust noise variance. Returns CP indices
    (first index of the new segment), excluding the series end."""
    x = np.asarray(x, float)
    pen = pen_scale * np.log(len(x)) * _sigma(x) ** 2
    bkps = rpt.Pelt(model=model, min_size=min_size, jump=1).fit(x.reshape(-1, 1)).predict(pen=pen)
    return [b for b in bkps if b < len(x)]


def detect_binseg(x, n_bkps: int | None = None, pen_scale: float = 3.0, min_size: int = 6) -> list[int]:
    x = np.asarray(x, float)
    algo = rpt.Binseg(model="l2", min_size=min_size, jump=1).fit(x.reshape(-1, 1))
    bkps = algo.predict(n_bkps=n_bkps) if n_bkps else algo.predict(pen=pen_scale * np.log(len(x)) * _sigma(x) ** 2)
    return [b for b in bkps if b < len(x)]


def cusum(x, baseline_n: int, k: float = 0.5, h: float = 5.0, two_sided: bool = True) -> list[dict]:
    """Tabular CUSUM on standardised values (baseline mean/sd from first `baseline_n` points).
    Returns alarms: {alarm_idx, est_start_idx, direction}; statistic resets after each alarm."""
    x = np.asarray(x, float)
    mu, sd = x[:baseline_n].mean(), x[:baseline_n].std(ddof=1) or 1e-9
    z = (x - mu) / sd
    sp = sn = 0.0; last0p = last0n = 0; out = []
    for i, zi in enumerate(z):
        sp = max(0.0, sp + zi - k); sn = max(0.0, sn - zi - k)
        if sp == 0: last0p = i
        if sn == 0: last0n = i
        if sp > h:
            out.append(dict(alarm_idx=i, est_start_idx=last0p + 1, direction="up")); sp = 0.0; last0p = i
        elif two_sided and sn > h:
            out.append(dict(alarm_idx=i, est_start_idx=last0n + 1, direction="down")); sn = 0.0; last0n = i
    return out


def detection_delays(true_starts, detected, true_ends=(), tol_before: int = 3, max_after: int = 96) -> dict:
    """Match each injected start to the first detection in [start - tol_before, start + max_after].
    delay = detection - start (can be slightly negative within tolerance). Detections within
    tolerance of an injected END are counted as end-of-incident detections, not false alarms."""
    detected = sorted(int(d) for d in detected)
    delays, missed, used = [], 0, set()
    for s in true_starts:
        hit = next((d for d in detected if s - tol_before <= d <= s + max_after and d not in used), None)
        if hit is None: missed += 1; delays.append(None)
        else: used.add(hit); delays.append(hit - int(s))
    ends = [int(e) for e in true_ends]
    starts = [int(x) for x in true_starts]
    # unmatched detections inside an incident window (repeat alarms) or at its end are not false alarms
    inside = lambda d: any(s0 - tol_before <= d <= e0 + 12 for s0, e0 in zip(starts, ends)) if ends else False
    false_alarms = [d for d in detected if d not in used and not inside(d)]
    got = [d for d in delays if d is not None]
    return dict(delays=delays, detected=len(got), missed=missed, false_alarms=len(false_alarms),
                mean_delay=float(np.mean(got)) if got else None,
                median_delay=float(np.median(got)) if got else None)
