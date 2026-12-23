"use client";

import React, { useEffect, useState } from "react";
import {
  Activity,
  AlertTriangle,
  Camera,
  CheckCircle2,
  Database,
  FileSpreadsheet,
  Layers,
  Play,
  ShieldCheck,
  Sparkles,
  Upload,
} from "lucide-react";
import { apiRequest } from "@/lib/api";
import { QualityChart, TimelinePoint, ChangePoint } from "./QualityChart";

const ASSETS = ["CAP-01", "CAP-02", "LBL-01", "FIL-01", "CAM-01"];
const DEFECT_CLASSES = [
  "normal",
  "cap_tilted",
  "label_skewed_wrinkled",
  "dent",
  "low_fill",
  "missing_seal",
];

// ── Overview Dashboard ───────────────────────────────────────────────────────
export function OverviewScreen({
  tenantId,
  onNavigate,
}: {
  tenantId: string;
  onNavigate: (tab: string) => void;
}) {
  const [data, setData] = useState<any>(null);
  const [err, setErr] = useState<string | null>(null);

  const load = () => {
    apiRequest("/overview", tenantId)
      .then((d) => {
        setData(d);
        setErr(null);
      })
      .catch((e) => setErr(e.message));
  };

  useEffect(() => {
    load();
  }, [tenantId]);

  const m3 = data?.member3_benchmarks || {};
  const rag = m3.rag_50_questions || {};
  const ag = m3.agent_50_scenarios || {};
  const models = data?.nlp_model_comparison || [];

  return (
    <div className="space-y-6">
      <div className="rounded-2xl border border-slate-800 bg-gradient-to-br from-slate-900/90 via-[#0d1526] to-slate-950 p-6">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div>
            <span className="inline-flex items-center gap-1.5 rounded-full border border-emerald-500/30 bg-emerald-500/10 px-3 py-1 text-xs font-medium text-emerald-300">
              <ShieldCheck className="h-3.5 w-3.5" /> Software-First · Evidence-Grounded · Human-Reviewed
            </span>
            <h2 className="mt-3 text-2xl font-bold tracking-tight text-white">
              FactoryMind v2 — Multimodal Investigation Workspace
            </h2>
            <p className="mt-1 max-w-2xl text-sm text-slate-400">
              Combines Computer Vision defect heatmaps (Member 1), SQLite reject-rate &amp; PELT change-point
              analytics (Member 2), and bilingual EN/AR/Arabizi NLP, Hybrid RAG &amp; Guardrailed Agent (Member 3).
            </p>
          </div>
          <button
            onClick={() => onNavigate("D")}
            className="inline-flex items-center gap-2 rounded-xl bg-sky-500 px-4 py-2.5 text-sm font-semibold text-slate-950 shadow-lg shadow-sky-500/20 transition hover:bg-sky-400"
          >
            <Sparkles className="h-4 w-4" /> Start AI Investigation
          </button>
        </div>

        {/* Guided 4-step workflow */}
        <div className="mt-6 grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
          {[
            { step: "1", tab: "A", title: "Seed or Upload Data", desc: "Load production & reject counts into SQLite", icon: Database },
            { step: "2", tab: "B", title: "Inspect Quality Spikes", desc: "View Wilson bands & red PELT change points", icon: Activity },
            { step: "3", tab: "E", title: "Inspect Product Photo", desc: "Score image defects & save visual evidence", icon: Camera },
            { step: "4", tab: "D", title: "Ask Agent & Sign Off", desc: "Get cited root-cause + export audit PDF", icon: ShieldCheck },
          ].map((item) => {
            const Icon = item.icon;
            return (
              <button
                key={item.step}
                onClick={() => onNavigate(item.tab)}
                className="group rounded-xl border border-slate-800 bg-slate-950/70 p-4 text-left transition hover:border-sky-500/50 hover:bg-slate-900"
              >
                <div className="flex items-center justify-between">
                  <span className="flex h-6 w-6 items-center justify-center rounded-full bg-sky-500/15 text-xs font-bold text-sky-300">
                    {item.step}
                  </span>
                  <Icon className="h-4 w-4 text-slate-500 group-hover:text-sky-400" />
                </div>
                <div className="mt-2.5 text-sm font-semibold text-slate-100">{item.title}</div>
                <div className="mt-0.5 text-xs text-slate-400">{item.desc}</div>
              </button>
            );
          })}
        </div>
      </div>

      {err && (
        <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 p-4 text-sm text-rose-200">
          {err}
        </div>
      )}

      {/* Live counters */}
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <StatCard label="SQLite Quality Events" value={data?.db_quality_events ?? "—"} sub="Member 2 Store" color="sky" />
        <StatCard label="Injected Line Incidents" value={data?.db_injected_incidents ?? "—"} sub="Ground-truth windows" color="amber" />
        <StatCard label="Saved CV Evidence" value={data?.cv_saved_evidence_count ?? "—"} sub="Member 1 Inspector" color="emerald" />
        <StatCard
          label="RAG Recall@5 / Agent"
          value={rag.recall_at_5 != null ? `${(rag.recall_at_5 * 100).toFixed(0)}% / ${(ag.agent_task_success_rate * 100).toFixed(0)}%` : "Ready"}
          sub="52 Qs · 50 Scenarios (Simulated)"
          color="violet"
        />
      </div>

      {/* Benchmark & Model comparison table */}
      {models.length > 0 && (
        <div className="rounded-2xl border border-slate-800 bg-[#0b1120] p-5">
          <h3 className="text-sm font-semibold text-slate-200">
            Classical &amp; Deep Learning NLP Classifier Benchmark (5 Models)
          </h3>
          <div className="mt-3 overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-800 text-slate-400">
                <tr>
                  <th className="py-2 pr-4">Model</th>
                  <th className="py-2 pr-4">Test Accuracy</th>
                  <th className="py-2 pr-4">Macro F1</th>
                  <th className="py-2 pr-4">Weighted F1</th>
                  <th className="py-2">Train Time (s)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60 text-slate-200">
                {models.map((r: any, idx: number) => (
                  <tr key={idx}>
                    <td className="py-2 pr-4 font-medium">{r.Model}</td>
                    <td className="py-2 pr-4">{r["Test Accuracy"]}</td>
                    <td className="py-2 pr-4">{r["Macro F1"]}</td>
                    <td className="py-2 pr-4">{r["Weighted F1"]}</td>
                    <td className="py-2">{r["Train Time (s)"]}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}

// ── Screen A: Data Intake (Member 2) ─────────────────────────────────────────
export function ScreenAIntake({ tenantId }: { tenantId: string }) {
  const [kind, setKind] = useState("quality_events");
  const [file, setFile] = useState<File | null>(null);
  const [seedRes, setSeedRes] = useState<any>(null);
  const [ingestRes, setIngestRes] = useState<any>(null);
  const [flags, setFlags] = useState<any[]>([]);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);

  const seedDemo = async () => {
    setBusy(true);
    setErr(null);
    try {
      const res = await apiRequest("/demo/seed?line_id=LINE-1", tenantId, { method: "POST" });
      setSeedRes(res);
    } catch (e: any) {
      setErr(e.message);
    } finally {
      setBusy(false);
    }
  };

  const uploadCsv = async () => {
    if (!file) return;
    setBusy(true);
    setErr(null);
    try {
      const fd = new FormData();
      fd.append("kind", kind);
      fd.append("file", file);
      const up = await apiRequest<any>("/uploads", tenantId, { method: "POST", body: fd });
      const ing = await apiRequest<any>("/ingestions", tenantId, {
        method: "POST",
        body: JSON.stringify({ upload_id: up.upload_id }),
      });
      setIngestRes(ing);
      if (ing.flags && Object.keys(ing.flags).length > 0) {
        const fl = await apiRequest<any[]>(`/ingestions/${ing.ingestion_id}/flags`, tenantId);
        setFlags(fl);
      } else {
        setFlags([]);
      }
    } catch (e: any) {
      setErr(e.message);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="space-y-6">
      <HeaderBlock
        badge="Member 2 · Screen A"
        title="Data Intake & Schema Validation"
        subtitle="Load CSV production logs or seed 21 days of synthetic LINE-1 data. Bad timestamps are flagged without silent repair."
      />

      {err && <ErrorBanner message={err} />}

      <div className="grid gap-6 lg:grid-cols-2">
        <div className="rounded-2xl border border-slate-800 bg-[#0b1120] p-6">
          <div className="flex items-center gap-2 text-sm font-semibold text-white">
            <Database className="h-4 w-4 text-sky-400" /> Quick Demo Database Setup
          </div>
          <p className="mt-1.5 text-xs text-slate-400">
            Seeds 1,008 half-hour intervals (21 days) and 5 injected root-cause incidents into{" "}
            <code className="text-sky-300">factorymind.db</code> for <code className="text-sky-300">LINE-1</code>.
          </p>
          <button
            onClick={seedDemo}
            disabled={busy}
            className="mt-4 inline-flex items-center gap-2 rounded-xl bg-sky-500 px-4 py-2 text-sm font-semibold text-slate-950 transition hover:bg-sky-400 disabled:opacity-50"
          >
            <Play className="h-4 w-4" /> Seed 21-Day Synthetic Line
          </button>
          {seedRes && (
            <div className="mt-4 rounded-xl border border-emerald-500/30 bg-emerald-500/10 p-3 text-xs text-emerald-200">
              {seedRes.seeded
                ? `Inserted ${seedRes.rows_inserted} quality rows and ${seedRes.incidents} incident windows.`
                : `Database already seeded (${seedRes.rows_existing} rows ready for ${seedRes.line_id}).`}
            </div>
          )}
        </div>

        <div className="rounded-2xl border border-slate-800 bg-[#0b1120] p-6">
          <div className="flex items-center gap-2 text-sm font-semibold text-white">
            <FileSpreadsheet className="h-4 w-4 text-emerald-400" /> Upload Custom Factory CSV
          </div>
          <div className="mt-3 grid gap-3 sm:grid-cols-2">
            <div>
              <label className="block text-xs text-slate-400">CSV Kind</label>
              <select
                value={kind}
                onChange={(e) => setKind(e.target.value)}
                className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-sm text-white"
              >
                <option value="quality_events">quality_events</option>
                <option value="signals">signals</option>
              </select>
            </div>
            <div>
              <label className="block text-xs text-slate-400">Choose CSV File</label>
              <input
                type="file"
                accept=".csv"
                onChange={(e) => setFile(e.target.files?.[0] || null)}
                className="mt-1 block w-full text-xs text-slate-300 file:mr-3 file:rounded-lg file:border-0 file:bg-slate-800 file:px-3 file:py-2 file:text-xs file:font-semibold file:text-sky-300 hover:file:bg-slate-700"
              />
            </div>
          </div>
          <button
            onClick={uploadCsv}
            disabled={!file || busy}
            className="mt-4 inline-flex items-center gap-2 rounded-xl bg-emerald-500 px-4 py-2 text-sm font-semibold text-slate-950 transition hover:bg-emerald-400 disabled:opacity-40"
          >
            <Upload className="h-4 w-4" /> Upload &amp; Ingest CSV
          </button>
        </div>
      </div>

      {ingestRes && (
        <div className="space-y-4 rounded-2xl border border-slate-800 bg-[#0b1120] p-6">
          <h3 className="text-sm font-semibold text-white">Ingestion Coverage Report ({ingestRes.ingestion_id})</h3>
          <div className="grid gap-3 sm:grid-cols-4">
            <StatCard label="Total Rows" value={ingestRes.rows_total} color="sky" />
            <StatCard label="Loaded" value={ingestRes.rows_loaded} color="emerald" />
            <StatCard label="Flagged" value={ingestRes.rows_flagged} color="amber" />
            <StatCard label="Rejected" value={ingestRes.rows_rejected} color="rose" />
          </div>
          {flags.length > 0 && (
            <div className="max-h-56 overflow-y-auto rounded-xl border border-slate-800">
              <table className="w-full text-left text-xs">
                <thead className="bg-slate-900 text-slate-400">
                  <tr>
                    <th className="px-3 py-2">Row</th>
                    <th className="px-3 py-2">Flag</th>
                    <th className="px-3 py-2">Detail</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800 text-slate-200">
                  {flags.map((f, i) => (
                    <tr key={i}>
                      <td className="px-3 py-2">{f.row_number}</td>
                      <td className="px-3 py-2 font-mono text-amber-300">{f.flag}</td>
                      <td className="px-3 py-2">{f.detail}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      )}
    </div>
  );
}

// ── Screen B: Quality Timeline (Member 2) ────────────────────────────────────
export function ScreenBTimeline({ tenantId }: { tenantId: string }) {
  const [lineId, setLineId] = useState("LINE-1");
  const [bucket, setBucket] = useState("1h");
  const [sku, setSku] = useState("");
  const [conf, setConf] = useState(0.95);
  const [timeline, setTimeline] = useState<any>(null);
  const [err, setErr] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  const load = async () => {
    setLoading(true);
    setErr(null);
    try {
      const params = new URLSearchParams({ bucket, conf: String(conf) });
      if (sku.trim()) params.set("sku", sku.trim());
      const res = await apiRequest(`/lines/${encodeURIComponent(lineId)}/quality?${params}`, tenantId);
      setTimeline(res);
    } catch (e: any) {
      setErr(e.message);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    load();
  }, [tenantId, bucket, conf]);

  const points: TimelinePoint[] = timeline?.points || [];
  const cps: ChangePoint[] = timeline?.pelt_changepoints || [];
  const incidents: any[] = timeline?.incident_windows || [];

  return (
    <div className="space-y-6">
      <HeaderBlock
        badge="Member 2 · Screen B"
        title="Quality Timeline, SPC & PELT Change Points"
        subtitle="Reject-rate series with Wilson confidence bands, p-chart/EWMA alarms, and PELT structural shift markers."
      />

      <div className="grid gap-3 rounded-2xl border border-slate-800 bg-[#0b1120] p-4 sm:grid-cols-5">
        <div>
          <label className="block text-xs text-slate-400">Line ID</label>
          <input
            value={lineId}
            onChange={(e) => setLineId(e.target.value)}
            className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-sm text-white"
          />
        </div>
        <div>
          <label className="block text-xs text-slate-400">Time Bucket</label>
          <select
            value={bucket}
            onChange={(e) => setBucket(e.target.value)}
            className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-sm text-white"
          >
            <option value="1h">1 Hour</option>
            <option value="shift">By Shift</option>
            <option value="day">Daily</option>
          </select>
        </div>
        <div>
          <label className="block text-xs text-slate-400">SKU Filter (Optional)</label>
          <input
            value={sku}
            onChange={(e) => setSku(e.target.value)}
            placeholder="SKU-A"
            className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-sm text-white"
          />
        </div>
        <div>
          <label className="block text-xs text-slate-400">Confidence</label>
          <select
            value={conf}
            onChange={(e) => setConf(Number(e.target.value))}
            className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-sm text-white"
          >
            <option value={0.9}>90%</option>
            <option value={0.95}>95%</option>
            <option value={0.99}>99%</option>
          </select>
        </div>
        <div className="flex items-end">
          <button
            onClick={load}
            disabled={loading}
            className="w-full rounded-lg bg-sky-500 px-3 py-1.5 text-sm font-semibold text-slate-950 hover:bg-sky-400"
          >
            {loading ? "Loading..." : "Refresh Chart"}
          </button>
        </div>
      </div>

      {err && <ErrorBanner message={err} />}

      <QualityChart points={points} changepoints={cps} conf={conf} />

      {timeline?.note && <p className="text-xs text-slate-400">{timeline.note}</p>}

      {incidents.length > 0 && (
        <div className="rounded-2xl border border-slate-800 bg-[#0b1120] p-5">
          <h3 className="text-sm font-semibold text-white">Linked Incident Windows ({incidents.length})</h3>
          <div className="mt-3 grid gap-2 sm:grid-cols-2 lg:grid-cols-3">
            {incidents.map((w: any) => (
              <div key={w.investigation_id} className="rounded-xl border border-slate-800 bg-slate-950/70 p-3 text-xs">
                <div className="flex items-center justify-between font-semibold text-amber-300">
                  <span>{w.investigation_id}</span>
                  <span className="rounded bg-amber-500/15 px-2 py-0.5">{w.cause_family}</span>
                </div>
                <div className="mt-1 text-slate-300">{w.title}</div>
                <div className="mt-1 font-mono text-[11px] text-slate-500">
                  {w.window_start?.slice(0, 16)} → {w.window_end?.slice(0, 16)}
                </div>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}

// ── Screen E: CV Inspector (Member 1) ────────────────────────────────────────
export function ScreenECVInspector({ tenantId }: { tenantId: string }) {
  const [assetId, setAssetId] = useState("CAP-01");
  const [batchId, setBatchId] = useState("BATCH-205");
  const [threshold, setThreshold] = useState(2.01);
  const [file, setFile] = useState<File | null>(null);
  const [operatorId, setOperatorId] = useState("Eng. Sama");
  const [correctedLabel, setCorrectedLabel] = useState("");
  const [notes, setNotes] = useState("");
  const [result, setResult] = useState<any>(null);
  const [saveBanner, setSaveBanner] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);

  const runInspect = async (saveEvidence: boolean, isCorrection = false) => {
    if (!file) return;
    setBusy(true);
    setErr(null);
    setSaveBanner(null);
    try {
      const fd = new FormData();
      fd.append("file", file);
      fd.append("asset_id", assetId);
      fd.append("batch_id", batchId);
      fd.append("threshold", String(threshold));
      fd.append("operator_id", operatorId);
      fd.append("corrected_label", correctedLabel);
      fd.append("correction_notes", notes);
      fd.append("save_evidence", String(saveEvidence));
      const res = await apiRequest<any>("/vision/inspect", tenantId, { method: "POST", body: fd });
      setResult(res);
      if (isCorrection) {
        setSaveBanner(
          `Saved ${res.evidence_id} with label '${res.final_defect_label}'${res.operator_corrected ? " (Operator Corrected)" : ""} -> ${res.saved_path}`
        );
      }
    } catch (e: any) {
      setErr(e.message);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="space-y-6">
      <HeaderBlock
        badge="Member 1 · Screen E"
        title="CV Inspector — Anomaly Heatmaps & Defect Classification"
        subtitle="Upload any packaging photo to compute PatchCore anomaly maps, EfficientNet-B0 defect class, Grad-CAM, and save an EvidenceItem."
      />

      {err && <ErrorBanner message={err} />}

      <div className="grid gap-4 rounded-2xl border border-slate-800 bg-[#0b1120] p-5 lg:grid-cols-4">
        <div>
          <label className="block text-xs text-slate-400">Asset ID</label>
          <select
            value={assetId}
            onChange={(e) => setAssetId(e.target.value)}
            className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-sm text-white"
          >
            {ASSETS.map((a) => (
              <option key={a} value={a}>{a}</option>
            ))}
          </select>
        </div>
        <div>
          <label className="block text-xs text-slate-400">Batch ID</label>
          <input
            value={batchId}
            onChange={(e) => setBatchId(e.target.value)}
            className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-sm text-white"
          />
        </div>
        <div>
          <label className="block text-xs text-slate-400">Decision Threshold: {threshold.toFixed(2)}</label>
          <input
            type="range"
            min={0.1}
            max={5.0}
            step={0.05}
            value={threshold}
            onChange={(e) => setThreshold(Number(e.target.value))}
            className="mt-3 w-full accent-sky-400"
          />
        </div>
        <div>
          <label className="block text-xs text-slate-400">Product Photo (JPG / PNG)</label>
          <input
            type="file"
            accept="image/*"
            onChange={(e) => {
              setFile(e.target.files?.[0] || null);
              setResult(null);
              setSaveBanner(null);
              setErr(null);
            }}
            className="mt-1 block w-full text-xs text-slate-300 file:mr-2 file:rounded-lg file:border-0 file:bg-slate-800 file:px-3 file:py-1.5 file:text-xs file:font-semibold file:text-sky-300"
          />
          {file && <div className="mt-1 truncate text-[11px] text-slate-400">Selected: {file.name}</div>}
        </div>
      </div>

      <div className="flex flex-wrap items-center gap-3">
        <button
          onClick={() => runInspect(true)}
          disabled={!file || busy}
          className="inline-flex items-center gap-2 rounded-xl bg-sky-500 px-4 py-2.5 text-sm font-semibold text-slate-950 hover:bg-sky-400 disabled:opacity-40"
        >
          <Camera className="h-4 w-4" /> {busy ? "Inspecting..." : "Inspect Image & Save Evidence"}
        </button>
      </div>

      {result && (
        <div className="space-y-6">
          {result.domain_mismatch && (
            <div className="flex items-start gap-2.5 rounded-xl border border-amber-500/40 bg-amber-500/10 p-3.5 text-xs text-amber-200">
              <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-400" />
              <span>{result.domain_note}</span>
            </div>
          )}
          <div className="grid gap-4 sm:grid-cols-4">
            <StatCard
              label="Anomaly Score"
              value={result.anomaly_score.toFixed(3)}
              sub={`UI Thr ${result.threshold} · Calibrated ${result.calibrated_threshold ?? result.threshold}`}
              color="sky"
            />
            <StatCard
              label="Decision"
              value={result.is_anomalous ? "ANOMALOUS" : "NORMAL"}
              sub={result.filename ? `File: ${result.filename}` : undefined}
              color={result.is_anomalous ? "rose" : "emerald"}
            />
            <StatCard
              label={result.operator_corrected ? "Final Label (Corrected)" : "Predicted Defect"}
              value={result.final_defect_label || result.predicted_defect}
              sub={result.operator_corrected ? `Model predicted: ${result.predicted_defect}` : undefined}
              color={result.operator_corrected ? "emerald" : "amber"}
            />
            <StatCard label="Evidence ID" value={result.evidence_id} sub={result.model_version} color="violet" />
          </div>

          <div className="grid gap-4 md:grid-cols-3">
            {[
              { title: "Preprocessed (CLAHE)", src: result.preprocessed_b64 },
              { title: "PatchCore Anomaly Heatmap", src: result.heatmap_b64 },
              { title: "Grad-CAM Attribution", src: result.gradcam_b64 },
            ].map((img) => (
              <div key={img.title} className="rounded-2xl border border-slate-800 bg-[#0b1120] p-3">
                <div className="mb-2 text-xs font-semibold text-slate-300">{img.title}</div>
                {img.src ? (
                  <img src={img.src} alt={img.title} className="w-full rounded-xl border border-slate-800 object-contain" />
                ) : (
                  <div className="flex h-48 items-center justify-center rounded-xl bg-slate-950 text-xs text-slate-500">
                    Not available for this model
                  </div>
                )}
              </div>
            ))}
          </div>

          <div className="grid gap-6 lg:grid-cols-2">
            <div className="rounded-2xl border border-slate-800 bg-[#0b1120] p-5">
              <h3 className="text-sm font-semibold text-white">Class Probabilities</h3>
              <div className="mt-3 space-y-2.5">
                {Object.entries(result.class_probabilities || {}).map(([cls, prob]: [string, any]) => (
                  <div key={cls}>
                    <div className="flex justify-between text-xs text-slate-300">
                      <span>{cls}</span>
                      <span>{(Number(prob) * 100).toFixed(1)}%</span>
                    </div>
                    <div className="mt-1 h-2 overflow-hidden rounded-full bg-slate-800">
                      <div
                        className="h-full rounded-full bg-sky-400"
                        style={{ width: `${Math.min(100, Number(prob) * 100)}%` }}
                      />
                    </div>
                  </div>
                ))}
              </div>
            </div>

            <div className="rounded-2xl border border-slate-800 bg-[#0b1120] p-5">
              <h3 className="text-sm font-semibold text-white">Operator Label Correction (Saved to Evidence Store)</h3>
              <div className="mt-3 grid gap-3 sm:grid-cols-2">
                <input
                  value={operatorId}
                  onChange={(e) => setOperatorId(e.target.value)}
                  placeholder="Operator ID"
                  className="rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-xs text-white"
                />
                <select
                  value={correctedLabel}
                  onChange={(e) => setCorrectedLabel(e.target.value)}
                  className="rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-xs text-white"
                >
                  <option value="">Keep predicted ({result.predicted_defect})</option>
                  {(Object.keys(result.class_probabilities || {}).length
                    ? Object.keys(result.class_probabilities)
                    : DEFECT_CLASSES
                  ).map((c) => (
                    <option key={c} value={c}>{c}</option>
                  ))}
                </select>
              </div>
              <input
                value={notes}
                onChange={(e) => setNotes(e.target.value)}
                placeholder="Correction notes..."
                className="mt-3 w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-xs text-white"
              />
              <button
                onClick={() => runInspect(true, true)}
                disabled={busy}
                className="mt-3 inline-flex items-center gap-2 rounded-xl bg-emerald-500 px-4 py-2 text-xs font-semibold text-slate-950 hover:bg-emerald-400"
              >
                <CheckCircle2 className="h-3.5 w-3.5" /> Re-save Corrected EvidenceItem
              </button>
              {saveBanner && (
                <div className="mt-3 rounded-xl border border-emerald-500/30 bg-emerald-500/10 p-2.5 text-xs text-emerald-200">
                  {saveBanner}
                </div>
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

// ── Shared UI Helpers ────────────────────────────────────────────────────────
export function HeaderBlock({ badge, title, subtitle }: { badge: string; title: string; subtitle: string }) {
  return (
    <div>
      <span className="inline-flex items-center gap-1.5 rounded-full border border-sky-500/30 bg-sky-500/10 px-2.5 py-0.5 text-[11px] font-semibold text-sky-300">
        <Layers className="h-3 w-3" /> {badge}
      </span>
      <h2 className="mt-2 text-xl font-bold text-white">{title}</h2>
      <p className="mt-0.5 text-sm text-slate-400">{subtitle}</p>
    </div>
  );
}

export function ErrorBanner({ message }: { message: string }) {
  return (
    <div className="flex items-start gap-2.5 rounded-xl border border-rose-500/40 bg-rose-500/10 p-3.5 text-sm text-rose-200">
      <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-rose-400" />
      <span>{message}</span>
    </div>
  );
}

export function StatCard({
  label,
  value,
  sub,
  color = "sky",
}: {
  label: string;
  value: string | number;
  sub?: string;
  color?: "sky" | "emerald" | "amber" | "rose" | "violet";
}) {
  const accent: Record<string, string> = {
    sky: "border-sky-500/30 text-sky-300",
    emerald: "border-emerald-500/30 text-emerald-300",
    amber: "border-amber-500/30 text-amber-300",
    rose: "border-rose-500/30 text-rose-300",
    violet: "border-violet-500/30 text-violet-300",
  };
  return (
    <div className={`rounded-2xl border bg-[#0b1120] p-4 ${accent[color] || accent.sky}`}>
      <div className="text-xs font-medium text-slate-400">{label}</div>
      <div className="mt-1.5 text-xl font-bold tracking-tight text-white">{value}</div>
      {sub && <div className="mt-1 text-[11px] text-slate-500">{sub}</div>}
    </div>
  );
}
