import io, os
import numpy as np, pandas as pd, pytest
from fastapi.testclient import TestClient
from backend.ts import stats, spc, changepoint, features, supervised
from backend.ts.synth_timeline import generate_timeline, make_ai4i_like


def test_wilson_known_value():
    lo, hi = stats.wilson_ci(5, 10)
    assert lo == pytest.approx(0.2366, abs=1e-3) and hi == pytest.approx(0.7634, abs=1e-3)
    assert stats.wilson_ci(0, 50)[0] == pytest.approx(0.0, abs=1e-12) and np.isnan(stats.wilson_ci(0, 0)[0])
    lo_v, hi_v = stats.wilson_bounds([5], [10]); assert lo_v[0] == pytest.approx(lo)


def test_ztest_detects_difference_and_null():
    assert stats.two_proportion_ztest(200, 1000, 100, 1000)["p_value"] < 1e-6
    assert stats.two_proportion_ztest(100, 1000, 100, 1000)["p_value"] == pytest.approx(1.0)


def test_timeline_reproducible_with_ground_truth():
    a, ia = generate_timeline(seed=1); b, ib = generate_timeline(seed=1)
    pd.testing.assert_frame_equal(a, b)
    assert len(ia) == 5 and set(ia.cause) == set(a.true_cause) - {"none"}
    assert (a.rejected <= a.produced).all() and a.in_incident.iloc[: len(a) // 6].sum() == 0


def test_changepoints_find_injected_incidents():
    tl, inc = generate_timeline(seed=42)
    rate = (tl.rejected / tl.produced).to_numpy()
    r = changepoint.detection_delays(inc.start_idx, changepoint.detect_pelt(rate), inc.end_idx)
    assert r["detected"] >= 4 and r["false_alarms"] <= 2


def test_spc_quiet_in_baseline_loud_in_incident():
    tl, _ = generate_timeline(seed=42); base = len(tl) // 6
    a = spc.p_chart(tl.rejected, tl.produced, base)["alarm"].to_numpy(); inc = tl.in_incident.to_numpy().astype(bool)
    assert a[inc].mean() > 0.5 and a[~inc][base:].mean() < 0.05


def test_no_label_leakage_in_features():
    assert not set(features.MODES + ["machine_failure", "udi", "product_id"]) & set(features.FEATURES)


def test_supervised_beats_baseline():
    df = features.add_features(make_ai4i_like(6000).rename(columns=features.RENAME))
    _, res, _ = supervised.train_machine_failure(df)
    assert res.loc["lightgbm", "pr_auc"] > res.loc["logreg", "pr_auc"] + 0.2


# ---------------- API / ingestion
@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("FM_DB", str(tmp_path / "t.db")); monkeypatch.setenv("FM_UPLOAD_DIR", str(tmp_path / "up"))
    from backend.ingestion.api import app
    return TestClient(app)


def _post(client, df, kind, tenant="demo"):
    up = client.post("/v1/uploads", data={"kind": kind}, files={"file": ("x.csv", df.to_csv(index=False), "text/csv")},
                     headers={"X-Tenant-ID": tenant}).json()
    return client.post("/v1/ingestions", json={"upload_id": up["upload_id"]}, headers={"X-Tenant-ID": tenant})


def test_ingest_flags_bad_timestamps_without_repair(client):
    tl, _ = generate_timeline(days=14)
    df = tl[["tenant_id", "line_id", "asset_id", "batch_id", "timestamp_utc", "sku", "shift", "produced", "rejected"]].copy()
    df["timestamp_utc"] = df["timestamp_utc"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    df.loc[3, "timestamp_utc"] = ""                       # missing
    df.loc[10, "timestamp_utc"] = df.loc[2, "timestamp_utc"]   # out of order (earlier than running max)
    df.loc[20, "rejected"] = df.loc[20, "produced"] + 5   # invalid counts
    r = _post(client, df, "quality_events").json()
    assert r["flags"]["missing_timestamp"] == 1 and r["flags"]["out_of_order"] >= 1 and r["flags"]["invalid_counts"] == 1
    q = client.get("/v1/lines/LINE-1/quality", headers={"X-Tenant-ID": "demo"}).json()
    assert q["flags"]["missing_timestamp"] == 1 and q["points"]


def test_tenant_isolation_and_wrong_tenant_rejected(client):
    tl, _ = generate_timeline(days=14)
    df = tl[["tenant_id", "line_id", "timestamp_utc", "produced", "rejected"]].copy()
    df["timestamp_utc"] = df["timestamp_utc"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    assert _post(client, df, "quality_events", tenant="other").status_code == 422   # rows say tenant 'demo'
    assert _post(client, df, "quality_events", tenant="demo").status_code == 200
    assert client.get("/v1/lines/LINE-1/quality", headers={"X-Tenant-ID": "other"}).json()["points"] == []


def test_end_to_end_incident_comparison_and_join_quality(client):
    tl, inc = generate_timeline(seed=42)
    q = tl[["tenant_id", "line_id", "asset_id", "batch_id", "timestamp_utc", "sku", "shift", "produced", "rejected"]].copy()
    q["timestamp_utc"] = q["timestamp_utc"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    s = tl[["tenant_id", "line_id", "asset_id", "batch_id", "timestamp_utc", "capping_torque_nm", "fill_ml"]].copy()
    s["timestamp_utc"] = q["timestamp_utc"]
    assert _post(client, q, "quality_events").json()["rows_loaded"] == len(q)
    assert _post(client, s, "signals").json()["rows_loaded"] == 2 * len(s)
    H = {"X-Tenant-ID": "demo"}
    i = inc.iloc[0]
    iid = client.post("/v1/investigations", json=dict(line_id="LINE-1", title=i.cause,
        window_start=i.start_ts.strftime("%Y-%m-%dT%H:%M:%SZ"), window_end=i.end_ts.strftime("%Y-%m-%dT%H:%M:%SZ")),
        headers=H).json()["investigation_id"]
    r = client.get(f"/v1/investigations/{iid}/reject-rates", params=dict(pre_hours=24, post_hours=24), headers=H).json()
    assert r["during_vs_pre"]["diff"] > 0.02 and r["during_vs_pre"]["p_value"] < 1e-3
    assert r["rates"]["during"]["wilson_lo"] < r["rates"]["during"]["rate_standardised"] < r["rates"]["during"]["wilson_hi"]
    pts = client.get("/v1/lines/LINE-1/quality", headers=H).json()["points"]
    assert all(p["n_exact"] == p["n_events"] for p in pts)       # every event has an exact-timestamp signal join
    assert client.get("/v1/lines/LINE-1/quality").status_code == 422   # tenant header required
