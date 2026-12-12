"use client";

import React, { useEffect, useState } from "react";
import {
  Activity,
  Camera,
  ClipboardCheck,
  Database,
  FileSearch,
  Factory,
  Home,
  Languages,
  MessageSquareText,
} from "lucide-react";
import { apiRequest } from "@/lib/api";
import {
  OverviewScreen,
  ScreenAIntake,
  ScreenBTimeline,
  ScreenECVInspector,
} from "@/components/ScreensPart1";
import {
  ScreenCDossier,
  ScreenDAskChat,
  ScreenFNLPWorkbench,
  ScreenGAudit,
} from "@/components/ScreensPart2";

const NAV_ITEMS = [
  { id: "HOME", label: "Overview", group: "Command", icon: Home },
  { id: "A", label: "A · Data Intake", group: "Member 2 · TS & DB", icon: Database },
  { id: "B", label: "B · Quality Timeline", group: "Member 2 · TS & DB", icon: Activity },
  { id: "E", label: "E · CV Inspector", group: "Member 1 · Vision", icon: Camera },
  { id: "F", label: "F · NLP Workbench", group: "Member 3 · NLP & RAG", icon: Languages },
  { id: "C", label: "C · Incident Dossier", group: "Member 3 · NLP & RAG", icon: FileSearch },
  { id: "D", label: "D · Ask FactoryMind", group: "Member 3 · Agent", icon: MessageSquareText },
  { id: "G", label: "G · Agent Audit", group: "Member 3 · Agent", icon: ClipboardCheck },
];

export default function FactoryMindPage() {
  const [activeTab, setActiveTab] = useState("HOME");
  const [tenantId, setTenantId] = useState("tenant_demo");
  const [apiOnline, setApiOnline] = useState<boolean | null>(null);

  useEffect(() => {
    let alive = true;
    const check = () => {
      apiRequest("/health", tenantId)
        .then(() => alive && setApiOnline(true))
        .catch(() => alive && setApiOnline(false));
    };
    check();
    const timer = setInterval(check, 8000);
    return () => {
      alive = false;
      clearInterval(timer);
    };
  }, [tenantId]);

  return (
    <div className="flex min-h-screen flex-col bg-[#070b14] text-slate-100 lg:flex-row">
      {/* Sidebar */}
      <aside className="w-full shrink-0 border-b border-slate-800/80 bg-[#0b1120] p-4 lg:w-72 lg:border-b-0 lg:border-r">
        <div className="flex items-center gap-3 px-1">
          <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-gradient-to-br from-sky-400 to-blue-600 text-slate-950 shadow-lg shadow-sky-500/20">
            <Factory className="h-5 w-5" />
          </div>
          <div>
            <div className="text-base font-bold tracking-tight text-white">FactoryMind v2</div>
            <div className="text-[11px] text-slate-400">Multimodal Quality AI</div>
          </div>
        </div>

        {/* Backend connection pill */}
        <div className="mt-4 flex items-center justify-between rounded-xl border border-slate-800 bg-slate-950/70 px-3 py-2 text-xs">
          <span className="text-slate-400">FastAPI Backend</span>
          {apiOnline === true ? (
            <span className="inline-flex items-center gap-1.5 font-medium text-emerald-400">
              <span className="h-2 w-2 rounded-full bg-emerald-400 animate-pulse" /> Connected
            </span>
          ) : apiOnline === false ? (
            <span className="inline-flex items-center gap-1.5 font-medium text-rose-400">
              <span className="h-2 w-2 rounded-full bg-rose-400" /> Offline
            </span>
          ) : (
            <span className="text-slate-400">Checking...</span>
          )}
        </div>

        {/* Tenant switcher */}
        <div className="mt-3">
          <label className="block px-1 text-[11px] font-medium uppercase tracking-wider text-slate-500">
            Tenant Scope
          </label>
          <input
            value={tenantId}
            onChange={(e) => setTenantId(e.target.value)}
            className="mt-1 w-full rounded-xl border border-slate-800 bg-slate-950 px-3 py-2 text-xs text-slate-200 focus:border-sky-400 focus:outline-none"
          />
        </div>

        {/* Navigation */}
        <nav className="mt-5 space-y-1">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = activeTab === item.id;
            return (
              <button
                key={item.id}
                onClick={() => setActiveTab(item.id)}
                className={`flex w-full items-center gap-3 rounded-xl px-3 py-2.5 text-left text-sm transition ${
                  active
                    ? "bg-sky-500/15 font-semibold text-sky-300 ring-1 ring-sky-500/30"
                    : "text-slate-400 hover:bg-slate-900 hover:text-slate-200"
                }`}
              >
                <Icon className={`h-4 w-4 shrink-0 ${active ? "text-sky-400" : "text-slate-500"}`} />
                <div className="min-w-0 flex-1">
                  <div className="truncate">{item.label}</div>
                  <div className="truncate text-[10px] text-slate-500">{item.group}</div>
                </div>
              </button>
            );
          })}
        </nav>

        <div className="mt-6 rounded-xl border border-slate-800/80 bg-slate-950/50 p-3 text-[11px] text-slate-500">
          All demo timelines, CV scores, and tickets are labeled as <b className="text-slate-300">simulated</b> until
          live plant integration.
        </div>
      </aside>

      {/* Main Content */}
      <main className="flex-1 overflow-y-auto p-5 sm:p-8">
        <div className="mx-auto max-w-6xl">
          {activeTab === "HOME" && <OverviewScreen tenantId={tenantId} onNavigate={setActiveTab} />}
          {activeTab === "A" && <ScreenAIntake tenantId={tenantId} />}
          {activeTab === "B" && <ScreenBTimeline tenantId={tenantId} />}
          {activeTab === "C" && <ScreenCDossier tenantId={tenantId} />}
          {activeTab === "D" && <ScreenDAskChat tenantId={tenantId} />}
          {activeTab === "E" && <ScreenECVInspector tenantId={tenantId} />}
          {activeTab === "F" && <ScreenFNLPWorkbench tenantId={tenantId} />}
          {activeTab === "G" && <ScreenGAudit tenantId={tenantId} />}
        </div>
      </main>
    </div>
  );
}
