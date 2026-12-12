"""Streamlit: Screen A (Data Intake) and Screen B (Quality Timeline).
Run API:  uvicorn backend.ingestion.api:app --port 8000
Run UI:   streamlit run frontend/trends/app.py"""
import os
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

API = os.getenv("FM_API", "http://localhost:8000")
st.set_page_config(page_title="FactoryMind - Quality", layout="wide")
page = st.sidebar.radio("Screen", ["A - Data Intake", "B - Quality Timeline"])
tenant = st.sidebar.text_input("Tenant ID", "demo")
H = {"X-Tenant-ID": tenant}


def call(method, path, **kw):
    try:
        r = requests.request(method, f"{API}{path}", headers=H, timeout=60, **kw)
    except requests.RequestException as e:
        st.error(f"API unreachable: {e}"); st.stop()
    if r.status_code >= 400:
        st.error(f"{r.status_code}: {r.text}"); st.stop()
    return r.json()


if page.startswith("A"):
    st.title("Data Intake")
    st.caption("Required columns: tenant_id, line_id, timestamp_utc (+ produced, rejected for quality events). "
               "Bad timestamps are flagged, never repaired.")
    kind = st.selectbox("File kind", ["quality_events", "signals"])
    f = st.file_uploader("CSV file", type="csv")
    if f and st.button("Upload & ingest"):
        up = call("POST", "/v1/uploads", data={"kind": kind}, files={"file": (f.name, f.getvalue(), "text/csv")})
        res = call("POST", "/v1/ingestions", json={"upload_id": up["upload_id"]})
        c = st.columns(4)
        c[0].metric("Rows", res["rows_total"]); c[1].metric("Loaded", res["rows_loaded"])
        c[2].metric("Flagged", res["rows_flagged"]); c[3].metric("Rejected", res["rows_rejected"])
        if res["flags"]:
            st.warning("Data-quality flags"); st.json(res["flags"])
            st.dataframe(pd.DataFrame(call("GET", f"/v1/ingestions/{res['ingestion_id']}/flags")))
else:
    st.title("Quality Timeline")
    c = st.columns(4)
    line = c[0].text_input("Line ID", "LINE-1")
    bucket = c[1].selectbox("Bucket", ["1h", "shift", "day"])
    sku = c[2].text_input("SKU filter (optional)") or None
    conf = c[3].select_slider("Confidence", [0.90, 0.95, 0.99], 0.95)
    d = call("GET", f"/v1/lines/{line}/quality", params={k: v for k, v in dict(bucket=bucket, sku=sku, conf=conf).items() if v})
    if not d["points"]:
        st.info("No data for this line."); st.stop()
    df = pd.DataFrame(d["points"]); df["t"] = pd.to_datetime(df["t"])
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df.t, y=df.wilson_hi, line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=df.t, y=df.wilson_lo, fill="tonexty", line=dict(width=0), name=f"Wilson {int(conf*100)}% band"))
    fig.add_trace(go.Scatter(x=df.t, y=df.rate, mode="lines", name="Reject rate"))
    if "ucl" in df:
        fig.add_trace(go.Scatter(x=df.t, y=df.ucl, line=dict(dash="dot"), name="p-chart UCL"))
        for col, name, sym in [("p_alarm", "p-chart alarm", "x"), ("ewma_alarm", "EWMA alarm", "diamond")]:
            a = df[df[col] == True]
            fig.add_trace(go.Scatter(x=a.t, y=a.rate, mode="markers", name=name, marker=dict(symbol=sym, size=9)))
    for cp in d.get("pelt_changepoints", []):
        fig.add_vline(x=pd.Timestamp(cp["t"]).timestamp() * 1000, line_dash="dash", line_color="red")
    for w in d["incident_windows"]:
        fig.add_vrect(x0=w["window_start"], x1=w["window_end"], fillcolor="orange", opacity=0.15,
                      annotation_text=w["title"], annotation_position="top left")
    fig.update_layout(yaxis_tickformat=".1%", height=520, legend=dict(orientation="h"))
    st.plotly_chart(fig, use_container_width=True)
    if d["flags"]:
        st.warning(f"Timestamp flags on this line: {d['flags']}")
    st.caption(f"Baseline for SPC = first {d.get('baseline_buckets')} buckets (verify it is in control). " + d["note"])
    exact = df["n_exact"].sum() / max(df["n_events"].sum(), 1)
    st.metric("Events with exact-timestamp signal join", f"{exact:.0%}")
