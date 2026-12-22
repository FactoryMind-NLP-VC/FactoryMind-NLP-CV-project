"use client";

import React, { useMemo, useState } from "react";

export interface TimelinePoint {
  t: string;
  rate: number;
  wilson_lo: number;
  wilson_hi: number;
  ucl?: number | null;
  p_alarm?: boolean | null;
  ewma_alarm?: boolean | null;
  n: number;
  k: number;
}

export interface ChangePoint {
  idx: number;
  t: string;
}

interface QualityChartProps {
  points: TimelinePoint[];
  changepoints: ChangePoint[];
  conf: number;
}

export function QualityChart({ points, changepoints, conf }: QualityChartProps) {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);

  const chart = useMemo(() => {
    if (!points || points.length === 0) return null;
    const W = 920;
    const H = 310;
    const padL = 52;
    const padR = 20;
    const padT = 22;
    const padB = 34;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;

    const maxVal = Math.max(
      0.08,
      ...points.map((p) => Math.max(p.wilson_hi || 0, p.ucl || 0, p.rate || 0))
    );
    const yMax = Math.ceil(maxVal * 100) / 100 + 0.01;

    const xOf = (i: number) =>
      padL + (points.length === 1 ? plotW / 2 : (i / (points.length - 1)) * plotW);
    const yOf = (v: number) => padT + plotH - (Math.min(Math.max(v, 0), yMax) / yMax) * plotH;

    const ratePath = points
      .map((p, i) => `${i === 0 ? "M" : "L"}${xOf(i).toFixed(1)},${yOf(p.rate).toFixed(1)}`)
      .join(" ");

    const uclPts = points.filter((p) => p.ucl != null);
    const uclPath =
      uclPts.length > 0
        ? points
            .map((p, i) =>
              p.ucl != null ? `${i === 0 ? "M" : "L"}${xOf(i).toFixed(1)},${yOf(p.ucl).toFixed(1)}` : ""
            )
            .filter(Boolean)
            .join(" ")
        : "";

    const bandTop = points
      .map((p, i) => `${i === 0 ? "M" : "L"}${xOf(i).toFixed(1)},${yOf(p.wilson_hi).toFixed(1)}`)
      .join(" ");
    const bandBot = [...points]
      .reverse()
      .map((p, ri) => {
        const i = points.length - 1 - ri;
        return `L${xOf(i).toFixed(1)},${yOf(p.wilson_lo).toFixed(1)}`;
      })
      .join(" ");
    const bandPath = `${bandTop} ${bandBot} Z`;

    const yTicks = [0, 0.25, 0.5, 0.75, 1].map((frac) => ({
      val: yMax * frac,
      y: yOf(yMax * frac),
    }));

    return { W, H, padL, padR, padT, padB, yMax, xOf, yOf, ratePath, uclPath, bandPath, yTicks };
  }, [points]);

  if (!chart) {
    return (
      <div className="flex h-64 items-center justify-center rounded-xl border border-slate-800 bg-slate-950/60 text-sm text-slate-400">
        No timeline points available yet.
      </div>
    );
  }

  const hovered = hoverIdx !== null ? points[hoverIdx] : null;

  return (
    <div className="relative rounded-xl border border-slate-800/80 bg-[#0b1120] p-4">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-3 text-xs">
        <div className="flex flex-wrap items-center gap-4 text-slate-300">
          <span className="flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-full bg-sky-400" /> Reject Rate
          </span>
          <span className="flex items-center gap-1.5">
            <span className="h-2.5 w-4 rounded bg-sky-500/25 border border-sky-400/40" /> Wilson{" "}
            {Math.round(conf * 100)}% Band
          </span>
          <span className="flex items-center gap-1.5">
            <span className="w-4 border-t-2 border-dashed border-amber-400" /> p-chart UCL
          </span>
          <span className="flex items-center gap-1.5">
            <span className="h-3.5 w-0.5 bg-rose-500" /> PELT Change Point ({changepoints.length})
          </span>
        </div>
        {hovered && (
          <div className="rounded-md border border-slate-700 bg-slate-900 px-2.5 py-1 text-slate-200">
            <span className="font-semibold text-sky-300">{hovered.t.slice(0, 16).replace("T", " ")}</span>
            {" · "}Reject: <b>{(hovered.rate * 100).toFixed(2)}%</b> ({hovered.k}/{hovered.n})
            {" · "}CI [{(hovered.wilson_lo * 100).toFixed(1)}%, {(hovered.wilson_hi * 100).toFixed(1)}%]
          </div>
        )}
      </div>

      <svg
        viewBox={`0 0 ${chart.W} ${chart.H}`}
        className="h-72 w-full select-none overflow-visible"
        onMouseLeave={() => setHoverIdx(null)}
      >
        {/* Grid lines */}
        {chart.yTicks.map((tk, idx) => (
          <g key={idx}>
            <line
              x1={chart.padL}
              y1={tk.y}
              x2={chart.W - chart.padR}
              y2={tk.y}
              stroke="#1e293b"
              strokeDasharray="3 3"
            />
            <text x={chart.padL - 8} y={tk.y + 4} textAnchor="end" fill="#64748b" fontSize="10">
              {(tk.val * 100).toFixed(1)}%
            </text>
          </g>
        ))}

        {/* Wilson CI band */}
        <path d={chart.bandPath} fill="rgba(56, 189, 248, 0.16)" />

        {/* PELT change-points */}
        {changepoints.map((cp, idx) => {
          const ci = Math.min(Math.max(cp.idx, 0), points.length - 1);
          const x = chart.xOf(ci);
          return (
            <g key={idx}>
              <line
                x1={x}
                y1={chart.padT}
                x2={x}
                y2={chart.H - chart.padB}
                stroke="#f43f5e"
                strokeWidth="1.7"
                strokeDasharray="5 3"
              />
              <text x={x + 4} y={chart.padT + 11 + (idx % 3) * 11} fill="#fb7185" fontSize="9.5" fontWeight="600">
                CP#{idx + 1}
              </text>
            </g>
          );
        })}

        {/* p-chart UCL */}
        {chart.uclPath && (
          <path
            d={chart.uclPath}
            fill="none"
            stroke="#fbbf24"
            strokeWidth="1.5"
            strokeDasharray="5 4"
          />
        )}

        {/* Main reject rate line */}
        <path d={chart.ratePath} fill="none" stroke="#38bdf8" strokeWidth="2.2" />

        {/* Alarm dots & hover targets */}
        {points.map((p, i) => {
          const cx = chart.xOf(i);
          const cy = chart.yOf(p.rate);
          const isAlarm = Boolean(p.p_alarm || p.ewma_alarm);
          return (
            <g key={i} onMouseEnter={() => setHoverIdx(i)}>
              <rect
                x={cx - 4}
                y={chart.padT}
                width={8}
                height={chart.H - chart.padT - chart.padB}
                fill="transparent"
              />
              {isAlarm && <circle cx={cx} cy={cy} r={3.8} fill="#fb7185" stroke="#0b1120" strokeWidth="1" />}
              {hoverIdx === i && (
                <circle cx={cx} cy={cy} r={5} fill="#38bdf8" stroke="#ffffff" strokeWidth="1.5" />
              )}
            </g>
          );
        })}

        {/* X-axis start/mid/end dates */}
        {[0, Math.floor(points.length / 2), points.length - 1].map((idx) => (
          <text
            key={idx}
            x={chart.xOf(idx)}
            y={chart.H - 10}
            textAnchor={idx === 0 ? "start" : idx === points.length - 1 ? "end" : "middle"}
            fill="#64748b"
            fontSize="10"
          >
            {points[idx]?.t?.slice(0, 10)}
          </text>
        ))}
      </svg>
    </div>
  );
}
