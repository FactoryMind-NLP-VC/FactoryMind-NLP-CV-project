"""SQL reject-rate analytics: bucketed timeline with Wilson bands, SPC/PELT overlays, and
pre/during/post incident comparison that holds SKU and shift constant (Plan 2.3)."""
from __future__ import annotations
import numpy as np
import pandas as pd
from ..ts.stats import wilson_bounds, wilson_ci, two_proportion_ztest
from ..ts import spc, changepoint
from scipy.stats import norm

BUCKETS = {
    "1h": "substr(timestamp_utc,1,13)",
    "day": "substr(timestamp_utc,1,10)",
    "shift": "substr(timestamp_utc,1,10) || '-' || COALESCE(shift,'?')",
}


def quality_timeline(conn, tenant_id, line_id, bucket="1h", t_from=None, t_to=None, sku=None,
                     conf=0.95, baseline_buckets=None, baseline_frac=0.2) -> dict:
    expr = BUCKETS[bucket]
    where, args = ["tenant_id=?", "line_id=?", "timestamp_utc IS NOT NULL"], [tenant_id, line_id]
    for cond, val in [("timestamp_utc>=?", t_from), ("timestamp_utc<=?", t_to), ("sku=?", sku)]:
        if val: where.append(cond); args.append(val)
    rows = conn.execute(
        f"SELECT {expr} AS bucket, MIN(timestamp_utc) AS t, SUM(produced) AS n, SUM(rejected) AS k, "
        f"SUM(join_quality='exact_timestamp') AS n_exact, COUNT(*) AS n_events "
        f"FROM quality_event WHERE {' AND '.join(where)} GROUP BY bucket ORDER BY t", args).fetchall()
    df = pd.DataFrame([dict(r) for r in rows])
    excluded = conn.execute("SELECT ts_flag, COUNT(*) c FROM quality_event WHERE tenant_id=? AND line_id=? "
                            "AND ts_flag IN ('missing_timestamp','out_of_order','assumed_utc') GROUP BY ts_flag",
                            (tenant_id, line_id)).fetchall()
    out = dict(bucket=bucket, conf=conf, flags={r["ts_flag"]: r["c"] for r in excluded},
               note="Rows with missing timestamps are excluded from the timeline; out_of_order/assumed_utc rows are included but flagged.")
    inc = conn.execute("SELECT investigation_id, title, window_start, window_end, cause_family FROM investigation "
                       "WHERE tenant_id=? AND line_id=?", (tenant_id, line_id)).fetchall()
    out["incident_windows"] = [dict(r) for r in inc]
    if df.empty:
        out["points"] = []; return out
    lo, hi = wilson_bounds(df["k"], df["n"], conf)
    df["rate"], df["wilson_lo"], df["wilson_hi"] = df["k"] / df["n"], lo, hi
    b = baseline_buckets or max(10, int(len(df) * baseline_frac))
    b = min(b, len(df))
    out["baseline_buckets"] = b
    if len(df) >= 20:
        pc, ew = spc.p_chart(df["k"], df["n"], b), spc.ewma_chart(df["k"], df["n"], b)
        df["p_alarm"], df["ewma_alarm"] = pc["alarm"].to_numpy(), ew["alarm"].to_numpy()
        df["ucl"], df["cl"] = pc["ucl"].to_numpy(), pc["cl"].to_numpy()
        df["ewma"], df["ewma_ucl"] = ew["ewma"].to_numpy(), ew["ucl"].to_numpy()
        cps = changepoint.detect_pelt(df["rate"].to_numpy())
        out["pelt_changepoints"] = [dict(idx=int(i), t=df["t"].iloc[i]) for i in cps]
    else:
        out["pelt_changepoints"] = []; out["note"] += " Fewer than 20 buckets: SPC and PELT skipped."
    out["points"] = df.replace({np.nan: None}).to_dict("records")
    return out


def _period_strata(conn, tenant_id, line_id, start, end, sku, shift):
    rows = conn.execute("SELECT COALESCE(sku,'?') sku, COALESCE(shift,'?') shift, SUM(produced) n, SUM(rejected) k "
                        "FROM quality_event WHERE tenant_id=? AND line_id=? AND timestamp_utc>=? AND timestamp_utc<? "
                        "GROUP BY 1,2", (tenant_id, line_id, start, end)).fetchall()
    return {(r["sku"], r["shift"]): (r["k"], r["n"]) for r in rows if r["n"] > 0}


def compare_periods(conn, tenant_id, line_id, w_start, w_end, pre_end=None, post_start=None,
                    pre_hours=None, post_hours=None, conf=0.95) -> dict:
    """pre / during / post reject rates, direct-standardised over (SKU, shift) strata present in ALL
    three periods, with Wilson intervals (on effective n) and z-tests for during-vs-pre and post-vs-pre."""
    ws, we = pd.Timestamp(w_start, tz="UTC") if pd.Timestamp(w_start).tzinfo is None else pd.Timestamp(w_start), \
             pd.Timestamp(w_end, tz="UTC") if pd.Timestamp(w_end).tzinfo is None else pd.Timestamp(w_end)
    dur = we - ws
    pre_h = pd.Timedelta(hours=pre_hours) if pre_hours else dur
    post_h = pd.Timedelta(hours=post_hours) if post_hours else dur
    f = lambda t: t.strftime("%Y-%m-%dT%H:%M:%SZ")
    periods = {"pre": (f(ws - pre_h), f(ws)), "during": (f(ws), f(we + pd.Timedelta(seconds=1))),
               "post": (f(we + pd.Timedelta(seconds=1)), f(we + pd.Timedelta(seconds=1) + post_h))}
    strata = {p: _period_strata(conn, tenant_id, line_id, a, b, None, None) for p, (a, b) in periods.items()}
    common = set(strata["pre"]) & set(strata["during"]) & set(strata["post"])
    if not common:
        return dict(periods=periods, error="no (SKU, shift) stratum is present in all three periods")
    w = {s: sum(strata[p][s][1] for p in strata) for s in common}
    wt = sum(w.values()); w = {s: v / wt for s, v in w.items()}   # neutral pooled-volume weights
    z_crit = norm.ppf(1 - (1 - conf) / 2)
    res, var_of = {}, {}
    for p in strata:
        p_std = sum(w[s] * strata[p][s][0] / strata[p][s][1] for s in common)
        var = sum(w[s] ** 2 * (strata[p][s][0] / strata[p][s][1]) * (1 - strata[p][s][0] / strata[p][s][1]) / strata[p][s][1]
                  for s in common)
        n_raw = sum(strata[p][s][1] for s in common); k_raw = sum(strata[p][s][0] for s in common)
        n_eff = p_std * (1 - p_std) / var if var > 0 else n_raw
        lo, hi = wilson_ci(p_std * n_eff, n_eff, conf)
        res[p] = dict(rate_standardised=p_std, wilson_lo=lo, wilson_hi=hi, n=int(n_raw), rejected=int(k_raw),
                      raw_rate=k_raw / n_raw, n_effective=float(n_eff))
        var_of[p] = var
    def test(a):
        d = res[a]["rate_standardised"] - res["pre"]["rate_standardised"]
        se = np.sqrt(var_of[a] + var_of["pre"]) or np.nan
        z = d / se
        return dict(diff=d, z=float(z), p_value=float(2 * (1 - norm.cdf(abs(z)))),
                    ci=(d - z_crit * se, d + z_crit * se))
    unstrat = two_proportion_ztest(res["during"]["rejected"], res["during"]["n"], res["pre"]["rejected"], res["pre"]["n"], conf)
    return dict(periods=periods, strata_used=[list(s) for s in sorted(common)],
                strata_dropped=sorted({str(s) for p in strata for s in strata[p]} - {str(s) for s in common}),
                rates=res, during_vs_pre=test("during"), post_vs_pre=test("post"),
                during_vs_pre_unstratified=unstrat,
                method="direct standardisation over matched (SKU, shift) strata; CI from effective n; z from summed stratum variances")
