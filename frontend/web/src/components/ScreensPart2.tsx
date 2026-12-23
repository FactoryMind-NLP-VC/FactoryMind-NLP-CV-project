"use client";

import React, { useEffect, useState } from "react";
import {
  AlertOctagon,
  BookOpen,
  CheckCircle2,
  ClipboardCheck,
  Cpu,
  Download,
  Languages,
  Search,
  Send,
  ShieldAlert,
  Wrench,
  XCircle,
} from "lucide-react";
import { apiRequest, downloadPdfReport } from "@/lib/api";
import { ErrorBanner, HeaderBlock, StatCard } from "./ScreensPart1";

const ASSETS = ["CAP-01", "CAP-02", "LBL-01", "FIL-01", "CAM-01", "UNKNOWN-99"];

const TAG_STYLES: Record<string, string> = {
  ASSET: "bg-sky-500/20 text-sky-300 border-sky-500/40",
  COMPONENT: "bg-violet-500/20 text-violet-300 border-violet-500/40",
  SYMPTOM: "bg-rose-500/20 text-rose-300 border-rose-500/40",
  ACTION: "bg-emerald-500/20 text-emerald-300 border-emerald-500/40",
  PARAMETER: "bg-amber-500/20 text-amber-300 border-amber-500/40",
  "DATE/SHIFT": "bg-teal-500/20 text-teal-300 border-teal-500/40",
};

// ── Screen C: Incident Investigation Dossier ─────────────────────────────────
export function ScreenCDossier({ tenantId }: { tenantId: string }) {
  const [assetId, setAssetId] = useState("CAP-01");
  const [batchId, setBatchId] = useState("BATCH-205");
  const [dossier, setDossier] = useState<any>(null);
  const [loading, setLoading] = useState(false);
  const [err, setErr] = useState<string | null>(null);

  const load = async () => {
    setLoading(true);
    setErr(null);
    try {
      const qs = new URLSearchParams({ asset_id: assetId, batch_id: batchId });
      const res = await apiRequest(`/dossier?${qs}`, tenantId);
      setDossier(res);
    } catch (e: any) {
      setErr(e.message);
    } finally {
      setLoading(false);
    }
  };

  const joinQ = dossier?.join_status?.overall_quality || "unknown";

  return (
    <div className="space-y-6">
      <HeaderBlock
        badge="Member 3 · Screen C"
        title="Multimodal Incident Dossier"
        subtitle="Inspect aligned Member 2 SQL metrics + PELT change points alongside Member 1 CV visual evidence and join quality."
      />

      <div className="flex flex-wrap items-end gap-3 rounded-2xl border border-slate-800 bg-[#0b1120] p-4">
        <div>
          <label className="block text-xs text-slate-400">Asset ID</label>
          <select
            value={assetId}
            onChange={(e) => setAssetId(e.target.value)}
            className="mt-1 rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-sm text-white"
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
            className="mt-1 rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-sm text-white"
          />
        </div>
        <button
          onClick={load}
          disabled={loading}
          className="rounded-lg bg-sky-500 px-4 py-2 text-sm font-semibold text-slate-950 hover:bg-sky-400 disabled:opacity-40"
        >
          {loading ? "Loading..." : "Load Evidence Packet"}
        </button>
        {dossier && (
          <span
            className={`ml-auto rounded-full border px-3 py-1 text-xs font-semibold ${
              joinQ === "exact_timestamp"
                ? "border-emerald-500/40 bg-emerald-500/10 text-emerald-300"
                : joinQ === "same_batch_only"
                ? "border-amber-500/40 bg-amber-500/10 text-amber-300"
                : "border-rose-500/40 bg-rose-500/10 text-rose-300"
            }`}
          >
            Join Quality: {joinQ}
          </span>
        )}
      </div>

      {err && <ErrorBanner message={err} />}

      {dossier && (
        <div className="grid gap-6 lg:grid-cols-2">
          <div className="rounded-2xl border border-slate-800 bg-[#0b1120] p-5">
            <h3 className="text-sm font-semibold text-sky-300">Numeric &amp; PELT Evidence (Member 2)</h3>
            <div className="mt-3 grid gap-3 sm:grid-cols-2">
              <StatCard
                label="Reject Rate"
                value={dossier.metrics?.reject_rate != null ? `${dossier.metrics.reject_rate}%` : "N/A"}
                sub={`Source: ${dossier.metrics?.source || "mock"}`}
                color={dossier.metrics?.found === false ? "rose" : "sky"}
              />
              <StatCard
                label="PELT Change Points"
                value={dossier.changepoints?.changepoints?.length ?? 0}
                sub={`Source: ${dossier.changepoints?.source || "mock"}`}
                color="amber"
              />
            </div>
            <pre className="mt-4 max-h-64 overflow-auto rounded-xl bg-slate-950 p-3 text-xs text-slate-300">
              {JSON.stringify({ metrics: dossier.metrics, changepoints: dossier.changepoints }, null, 2)}
            </pre>
          </div>

          <div className="rounded-2xl border border-slate-800 bg-[#0b1120] p-5">
            <h3 className="text-sm font-semibold text-emerald-300">Visual Inspection Evidence (Member 1)</h3>
            <pre className="mt-4 max-h-96 overflow-auto rounded-xl bg-slate-950 p-3 text-xs text-slate-300">
              {JSON.stringify(dossier.images, null, 2)}
            </pre>
          </div>
        </div>
      )}
    </div>
  );
}

// ── Screen D: Ask FactoryMind (Cited Chat + PDF Export) ──────────────────────
export function ScreenDAskChat({
  tenantId,
  onCreated,
}: {
  tenantId: string;
  onCreated?: (invId: string) => void;
}) {
  const [question, setQuestion] = useState("Why did Capper 1 rejects rise during evening shift?");
  const [assetId, setAssetId] = useState("CAP-01");
  const [inv, setInv] = useState<any>(null);
  const [sopHits, setSopHits] = useState<any[]>([]);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);

  const presets = [
    { label: "Capper 1 (EN)", q: "Why did Capper 1 rejects rise during evening shift?", asset: "CAP-01" },
    { label: "ملصقات (AR)", q: "ليه حصل انحشار في ماكينة الملصقات؟", asset: "LBL-01" },
    { label: "Mismatched Test (Abstain)", q: "Why did rejects spike on UNKNOWN-99?", asset: "UNKNOWN-99" },
  ];

  const runAgent = async () => {
    setBusy(true);
    setErr(null);
    try {
      const res = await apiRequest<any>("/investigations", tenantId, {
        method: "POST",
        timeoutMs: 90000,
        body: JSON.stringify({ question, tenant_id: tenantId, asset_id: assetId, batch_id: "BATCH-205" }),
      });
      setInv(res);
      onCreated?.(res.id);
      const ragRes = await apiRequest<any>("/rag/search", tenantId, {
        method: "POST",
        timeoutMs: 30000,
        body: JSON.stringify({ query: question, top_k: 3 }),
      });
      setSopHits(ragRes.hits || []);
    } catch (e: any) {
      setErr(e?.message || "Investigation request failed.");
    } finally {
      setBusy(false);
    }
  };

  const claim = inv?.claim_records?.[0];

  return (
    <div className="space-y-6">
      <HeaderBlock
        badge="Member 3 · Screen D"
        title="Ask FactoryMind — Cited Investigation & PDF Export"
        subtitle="Ask in English, Egyptian Arabic, or Arabizi. The agent gathers multimodal evidence, checks citations, and abstains when evidence is insufficient."
      />

      <div className="rounded-2xl border border-slate-800 bg-[#0b1120] p-5">
        <div className="flex flex-wrap gap-2">
          {presets.map((p) => (
            <button
              key={p.label}
              onClick={() => {
                setQuestion(p.q);
                setAssetId(p.asset);
              }}
              className="rounded-full border border-slate-700 bg-slate-900 px-3 py-1 text-xs text-slate-300 hover:border-sky-500/50 hover:text-sky-300"
            >
              {p.label}
            </button>
          ))}
        </div>

        <div className="mt-4 grid gap-3 sm:grid-cols-4">
          <input
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            placeholder="Ask an investigation question..."
            className="sm:col-span-3 rounded-xl border border-slate-700 bg-slate-900 px-4 py-2.5 text-sm text-white focus:border-sky-400 focus:outline-none"
          />
          <select
            value={assetId}
            onChange={(e) => setAssetId(e.target.value)}
            className="rounded-xl border border-slate-700 bg-slate-900 px-3 py-2.5 text-sm text-white"
          >
            {ASSETS.map((a) => (
              <option key={a} value={a}>{a}</option>
            ))}
          </select>
        </div>

        <div className="mt-3 flex flex-wrap gap-3">
          <button
            onClick={runAgent}
            disabled={busy || !question.trim()}
            className="inline-flex items-center gap-2 rounded-xl bg-sky-500 px-5 py-2.5 text-sm font-semibold text-slate-950 hover:bg-sky-400 disabled:opacity-40"
          >
            <Send className="h-4 w-4" /> {busy ? "Investigating..." : "Run Grounded Investigation"}
          </button>

          {inv && (
            <button
              onClick={() => downloadPdfReport(inv.id, tenantId)}
              className="inline-flex items-center gap-2 rounded-xl border border-emerald-500/40 bg-emerald-500/15 px-4 py-2.5 text-sm font-semibold text-emerald-300 hover:bg-emerald-500/25"
            >
              <Download className="h-4 w-4" /> Download Audit-Stamped PDF
            </button>
          )}
        </div>
      </div>

      {err && <ErrorBanner message={err} />}

      {inv && claim && (
        <div
          className={`rounded-2xl border p-6 ${
            inv.status === "abstained"
              ? "border-rose-500/40 bg-rose-500/10"
              : "border-emerald-500/30 bg-[#0b1120]"
          }`}
        >
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              {inv.status === "abstained" ? (
                <AlertOctagon className="h-5 w-5 text-rose-400" />
              ) : (
                <CheckCircle2 className="h-5 w-5 text-emerald-400" />
              )}
              <span className="text-sm font-bold text-white">
                {inv.status === "abstained"
                  ? "Abstained: 'cannot determine'"
                  : `Investigation ${inv.id} — Grounded Finding`}
              </span>
            </div>
            <div className="flex gap-2 text-xs">
              {claim.confidence_band && (
                <span className="rounded-full bg-slate-800 px-2.5 py-1 text-slate-200">
                  Confidence: <b>{claim.confidence_band}</b>
                </span>
              )}
              <span className="rounded-full bg-amber-500/15 px-2.5 py-1 text-amber-300">
                Review: <b>{inv.human_review.toUpperCase()}</b>
              </span>
            </div>
          </div>

          <p className="mt-3 text-base font-medium text-slate-100">{claim.finding}</p>

          {claim.supporting_evidence_ids?.length > 0 && (
            <div className="mt-4 flex flex-wrap items-center gap-2">
              <span className="text-xs text-slate-400">Supporting Citations:</span>
              {claim.supporting_evidence_ids.map((eid: string) => (
                <span
                  key={eid}
                  className="rounded-md border border-sky-500/30 bg-sky-500/10 px-2 py-0.5 font-mono text-xs text-sky-300"
                >
                  {eid}
                </span>
              ))}
            </div>
          )}

          {claim.recommended_manual_checks?.length > 0 && (
            <div className="mt-4 rounded-xl border border-slate-800 bg-slate-950/70 p-3 text-xs text-slate-300">
              <b>Recommended Manual Checks:</b> {claim.recommended_manual_checks.join(" · ")}
            </div>
          )}
        </div>
      )}

      {sopHits.length > 0 && (
        <div className="rounded-2xl border border-slate-800 bg-[#0b1120] p-5">
          <div className="flex items-center gap-2 text-sm font-semibold text-white">
            <BookOpen className="h-4 w-4 text-sky-400" /> Top Retrieved SOP Chunks (Hybrid BM25 + RRF)
          </div>
          <div className="mt-3 space-y-2">
            {sopHits.map((h: any) => (
              <div key={h.chunk_id} className="rounded-xl border border-slate-800 bg-slate-950/70 p-3 text-xs">
                <div className="flex justify-between font-mono text-sky-300">
                  <span>{h.chunk_id} · {h.asset_id} ({h.sop_version})</span>
                  <span>RRF: {Number(h.rrf_score).toFixed(4)}</span>
                </div>
                <p className="mt-1 text-slate-300">{h.raw_text}</p>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}

// ── Screen F: Bilingual NLP Workbench ────────────────────────────────────────
export function ScreenFNLPWorkbench({ tenantId }: { tenantId: string }) {
  const [text, setText] = useState("مَكِينَة الغَطَا ١ فيها حرارة ٦٥ °C — makina Capper 1 feeha ghata mayel");
  const [res, setRes] = useState<any>(null);
  const [loading, setLoading] = useState(false);
  const [err, setErr] = useState<string | null>(null);

  const samples = [
    "مَكِينَة الغَطَا ١ فيها حرارة ٦٥ °C — makina Capper 1 feeha ghata mayel",
    "Capper 2 torque dropped to 1.4 Nm; motor temperature reached 68 °C during evening shift.",
    "انحشار في ماكينة الملصقات 1 والملصق معوج على السير عند 1.2 بار.",
  ];

  const analyze = async (input?: string) => {
    const target = input ?? text;
    setLoading(true);
    setErr(null);
    try {
      const out = await apiRequest("/nlp/analyze", tenantId, {
        method: "POST",
        body: JSON.stringify({ text: target }),
      });
      setRes(out);
    } catch (e: any) {
      setErr(e.message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-6">
      <HeaderBlock
        badge="Member 3 · Screen F"
        title="Bilingual NLP Workbench (EN / Egyptian Arabic / Arabizi)"
        subtitle="Real-time Arabic/Arabizi normalization, unit standardization, language ID, 6-tag BIO NER, RapidFuzz asset linking, and defect classification."
      />

      <div className="rounded-2xl border border-slate-800 bg-[#0b1120] p-5">
        <div className="flex flex-wrap gap-2">
          {samples.map((s, i) => (
            <button
              key={i}
              onClick={() => {
                setText(s);
              }}
              className="rounded-full border border-slate-700 bg-slate-900 px-3 py-1 text-xs text-slate-300 hover:border-sky-500/50 hover:text-sky-300"
            >
              Sample {i + 1}
            </button>
          ))}
        </div>
        <textarea
          rows={3}
          value={text}
          onChange={(e) => setText(e.target.value)}
          className="mt-3 w-full rounded-xl border border-slate-700 bg-slate-900 p-3 text-sm text-white focus:border-sky-400 focus:outline-none"
        />
        <button
          onClick={() => analyze()}
          disabled={loading || !text.trim()}
          className="mt-3 inline-flex items-center gap-2 rounded-xl bg-sky-500 px-4 py-2 text-sm font-semibold text-slate-950 hover:bg-sky-400 disabled:opacity-40"
        >
          <Search className="h-4 w-4" /> {loading ? "Analyzing..." : "Analyze Ticket Text"}
        </button>
      </div>

      {err && <ErrorBanner message={err} />}

      {res && (
        <div className="space-y-5">
          <div className="grid gap-4 sm:grid-cols-3">
            <StatCard label="Language Detected" value={res.language.toUpperCase()} color="sky" />
            <StatCard label="Linked Asset ID (RapidFuzz)" value={res.linked_asset_id} color="emerald" />
            <StatCard label="Predicted Cause Family" value={res.predicted_cause} color="amber" />
          </div>

          <div className="rounded-2xl border border-slate-800 bg-[#0b1120] p-5">
            <div className="flex items-center gap-2 text-xs font-semibold text-slate-400">
              <Languages className="h-4 w-4 text-sky-400" /> NORMALIZED TEXT &amp; UNIT STANDARDIZATION
            </div>
            <p className="mt-2 rounded-xl bg-slate-950 p-3 font-mono text-sm text-emerald-300">
              {res.normalized_text}
            </p>

            <div className="mt-4 text-xs font-semibold text-slate-400">NER BIO TOKENS</div>
            <div className="mt-2 flex flex-wrap gap-2">
              {res.bio_tokens?.map((bt: any, idx: number) => {
                const baseTag = bt.tag === "O" ? "O" : bt.tag.slice(2);
                const cls = TAG_STYLES[baseTag] || "bg-slate-900 text-slate-300 border-slate-800";
                return (
                  <span key={idx} className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1 text-xs ${cls}`}>
                    <span>{bt.token}</span>
                    {bt.tag !== "O" && <span className="font-mono text-[10px] opacity-80">{bt.tag}</span>}
                  </span>
                );
              })}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

// ── Screen G: Agent Audit Panel & Human Sign-Off ─────────────────────────────
export function ScreenGAudit({ tenantId }: { tenantId: string }) {
  const [invs, setInvs] = useState<any[]>([]);
  const [selectedId, setSelectedId] = useState<string>("");
  const [reviewer, setReviewer] = useState("Eng. Sama");
  const [err, setErr] = useState<string | null>(null);

  const load = async () => {
    setErr(null);
    try {
      const list = await apiRequest<any[]>("/investigations", tenantId);
      setInvs(list);
      if (list.length > 0 && !selectedId) {
        setSelectedId(list[list.length - 1].id);
      }
    } catch (e: any) {
      setErr(e.message);
    }
  };

  useEffect(() => {
    load();
  }, [tenantId]);

  const submitReview = async (decision: "approved" | "overridden") => {
    if (!selectedId) return;
    try {
      await apiRequest(`/investigations/${selectedId}/review`, tenantId, {
        method: "POST",
        body: JSON.stringify({ decision, reviewer }),
      });
      await load();
    } catch (e: any) {
      setErr(e.message);
    }
  };

  const active = invs.find((x) => x.id === selectedId) || invs[0];

  return (
    <div className="space-y-6">
      <HeaderBlock
        badge="Member 3 · Screen G"
        title="Agent Audit Trace & Human Sign-Off"
        subtitle="Every read-only tool call, argument, and guardrail check is logged for replay. An engineer must approve or override every report."
      />

      {err && <ErrorBanner message={err} />}

      {invs.length === 0 ? (
        <div className="rounded-2xl border border-slate-800 bg-[#0b1120] p-8 text-center text-sm text-slate-400">
          No investigations yet. Run one in <b>Screen D · Ask FactoryMind</b> first.
        </div>
      ) : (
        <div className="grid gap-6 lg:grid-cols-3">
          <div className="space-y-2 rounded-2xl border border-slate-800 bg-[#0b1120] p-4">
            <div className="text-xs font-semibold text-slate-400">RECENT INVESTIGATIONS</div>
            {invs.map((item) => (
              <button
                key={item.id}
                onClick={() => setSelectedId(item.id)}
                className={`w-full rounded-xl border p-3 text-left text-xs transition ${
                  item.id === active?.id
                    ? "border-sky-500/60 bg-sky-500/10"
                    : "border-slate-800 bg-slate-950/60 hover:border-slate-700"
                }`}
              >
                <div className="flex items-center justify-between font-semibold text-white">
                  <span>{item.id}</span>
                  <span className="uppercase text-[10px] text-amber-300">{item.human_review}</span>
                </div>
                <div className="mt-1 truncate text-slate-400">{item.question}</div>
              </button>
            ))}
          </div>

          {active && (
            <div className="lg:col-span-2 space-y-5 rounded-2xl border border-slate-800 bg-[#0b1120] p-5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h3 className="text-base font-bold text-white">{active.id} — Replayable Tool Trace</h3>
                  <p className="text-xs text-slate-400">{active.question}</p>
                </div>
                <div className="flex items-center gap-2 text-xs">
                  <span className="rounded-full bg-slate-800 px-3 py-1 text-slate-200">
                    Review: <b>{active.human_review.toUpperCase()}</b>
                  </span>
                  {active.reviewer && (
                    <span className="rounded-full bg-emerald-500/15 px-3 py-1 text-emerald-300">
                      By {active.reviewer}
                    </span>
                  )}
                </div>
              </div>

              <div className="space-y-2.5">
                {active.audit_log?.map((step: any) => (
                  <div key={step.step} className="overflow-hidden rounded-xl border border-slate-800 bg-slate-950/80 p-3 text-xs">
                    <div className="flex items-center gap-2 font-semibold text-sky-300">
                      <Wrench className="h-3.5 w-3.5" /> Step {step.step}: {step.tool}
                    </div>
                    <div className="mt-1 break-all whitespace-pre-wrap font-mono text-[11px] text-slate-400">
                      args: {JSON.stringify(step.args)}
                    </div>
                    <div className="mt-1 truncate text-[11px] text-slate-500">
                      output: {step.result_summary}
                    </div>
                  </div>
                ))}
              </div>

              <div className="rounded-xl border border-emerald-500/25 bg-emerald-500/5 p-3.5 text-xs text-slate-200">
                <div className="font-semibold text-emerald-300">Plain-English Audit Summary</div>
                <div className="mt-1.5 grid gap-1.5 text-[12px] text-slate-300">
                  <div>
                    <span className="text-slate-400">Scope:</span>{" "}
                    Asset <b>{active.resolved_filters?.asset_id || "N/A"}</b> · Batch{" "}
                    <b>{active.resolved_filters?.batch_id || "N/A"}</b> · Status{" "}
                    <b className="uppercase">{active.status || "completed"}</b>
                  </div>
                  <div>
                    <span className="text-slate-400">Trace Coverage:</span>{" "}
                    Executed <b>{active.audit_log?.length || 0}</b> read-only steps
                    {(() => {
                      const joinStep = active.audit_log?.find((s: any) => s.tool === "verify_join");
                      const count = joinStep?.args?.evidence_items?.length;
                      return count !== undefined ? ` (verified ${count} aligned evidence items)` : "";
                    })()}
                    .
                  </div>
                  <div>
                    <span className="text-slate-400">Finding:</span>{" "}
                    {active.claim_records?.[0]?.finding
                      ? `${active.claim_records[0].finding} (Confidence: ${active.claim_records[0].confidence_band || "n/a"})`
                      : "Abstained — not enough aligned evidence to produce a grounded finding."}
                  </div>
                </div>
              </div>

              <div className="flex flex-wrap items-center gap-3 border-t border-slate-800 pt-4">
                <input
                  value={reviewer}
                  onChange={(e) => setReviewer(e.target.value)}
                  placeholder="Engineer Name"
                  className="rounded-xl border border-slate-700 bg-slate-900 px-3 py-2 text-xs text-white"
                />
                <button
                  onClick={() => submitReview("approved")}
                  className="inline-flex items-center gap-1.5 rounded-xl bg-emerald-500 px-4 py-2 text-xs font-semibold text-slate-950 hover:bg-emerald-400"
                >
                  <ClipboardCheck className="h-4 w-4" /> Approve Finding
                </button>
                <button
                  onClick={() => submitReview("overridden")}
                  className="inline-flex items-center gap-1.5 rounded-xl border border-rose-500/40 bg-rose-500/15 px-4 py-2 text-xs font-semibold text-rose-300 hover:bg-rose-500/25"
                >
                  <XCircle className="h-4 w-4" /> Override / Flag Manual Check
                </button>
                <button
                  onClick={() => downloadPdfReport(active.id, tenantId)}
                  className="ml-auto inline-flex items-center gap-1.5 rounded-xl border border-sky-500/40 bg-sky-500/15 px-4 py-2 text-xs font-semibold text-sky-300 hover:bg-sky-500/25"
                >
                  <Download className="h-4 w-4" /> Export PDF
                </button>
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
