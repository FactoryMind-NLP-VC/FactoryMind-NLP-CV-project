import json
from pathlib import Path
import time
from typing import Any, Dict, List, Literal
import uuid

from backend.agent.guardrails import assert_tool_allowed, sanitize_untrusted_doc
from backend.agent.tools import (
    abstain_or_request_review,
    detect_changepoints_live,
    draft_report,
    find_similar_incidents,
    get_metric_window_live,
    inspect_images_live,
    verify_join,
)
from backend.contracts import Investigation
from backend.nlp.corpus import SOPS
from backend.rag.citation_check import verify_citations
from backend.rag.hybrid import hybrid_search
from backend.rag.index import HybridDocumentIndex

TRACES_DIR = Path(__file__).resolve().parent / "traces"


def _persist_trace(inv: Investigation) -> None:
    try:
        TRACES_DIR.mkdir(parents=True, exist_ok=True)
        (TRACES_DIR / f"{inv.id}.json").write_text(
            json.dumps(inv.model_dump(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
    except Exception:
        pass


def run_investigation_agent(
    question: str,
    tenant_id: str,
    asset_id: str,
    batch_id: str,
    start_ts: str,
    end_ts: str,
    max_calls: int = 10,
    max_seconds: float = 30.0,
    mode: Literal["state_graph", "fixed_pipeline"] = "state_graph",
    persist_trace: bool = True,
) -> Investigation:
    t0 = time.perf_counter()
    audit_log: List[Dict[str, Any]] = []
    evidence_store: Dict[str, Dict[str, Any]] = {}

    def call_tool(name: str, fn, **kwargs):
        if len(audit_log) >= max_calls:
            raise RuntimeError("Step budget exceeded")
        if (time.perf_counter() - t0) > max_seconds:
            raise TimeoutError("Time budget exceeded")
        assert_tool_allowed(name)
        res = fn(**kwargs)
        safe_args = {
            k: (v if isinstance(v, (str, int, float, bool, list, dict, type(None))) else type(v).__name__)
            for k, v in kwargs.items()
        }
        audit_log.append({
            "step": len(audit_log) + 1,
            "tool": name,
            "args": safe_args,
            "result_summary": str(res)[:160],
        })
        return res

    idx = HybridDocumentIndex()
    idx.build(SOPS)

    state: Dict[str, Any] = {
        "met": None,
        "cp": None,
        "imgs": [],
        "docs": [],
        "similar": [],
        "join_res": None,
    }

    if mode == "fixed_pipeline":
        state["met"] = call_tool("get_metric_window", get_metric_window_live, tenant_id=tenant_id, asset_id=asset_id, start_ts=start_ts, end_ts=end_ts)
        evidence_store[state["met"]["evidence_id"]] = state["met"]
        state["cp"] = call_tool("detect_changepoints", detect_changepoints_live, tenant_id=tenant_id, asset_id=asset_id, start_ts=start_ts, end_ts=end_ts)
        evidence_store[state["cp"]["evidence_id"]] = state["cp"]
        state["imgs"] = call_tool("inspect_images", inspect_images_live, tenant_id=tenant_id, asset_id=asset_id, batch_id=batch_id)
        for im in state["imgs"]:
            evidence_store[im["evidence_id"]] = im
        state["docs"] = call_tool("search_documents", hybrid_search, index=idx, query=question, tenant_id=tenant_id, asset_id=asset_id, top_k=2)
    else:
        # Bounded state-graph loop
        node = "gather_metrics"
        while node != "done":
            if node == "gather_metrics":
                met = call_tool("get_metric_window", get_metric_window_live, tenant_id=tenant_id, asset_id=asset_id, start_ts=start_ts, end_ts=end_ts)
                state["met"] = met
                evidence_store[met["evidence_id"]] = met
                node = "abstain" if not met.get("found", True) else "detect_changepoints"
            elif node == "detect_changepoints":
                cp = call_tool("detect_changepoints", detect_changepoints_live, tenant_id=tenant_id, asset_id=asset_id, start_ts=start_ts, end_ts=end_ts)
                state["cp"] = cp
                evidence_store[cp["evidence_id"]] = cp
                node = "inspect_images"
            elif node == "inspect_images":
                imgs = call_tool("inspect_images", inspect_images_live, tenant_id=tenant_id, asset_id=asset_id, batch_id=batch_id)
                state["imgs"] = imgs
                for im in imgs:
                    evidence_store[im["evidence_id"]] = im
                node = "search_documents"
            elif node == "search_documents":
                docs = call_tool("search_documents", hybrid_search, index=idx, query=question, tenant_id=tenant_id, asset_id=asset_id, top_k=2)
                state["docs"] = docs
                node = "find_similar"
            elif node == "find_similar":
                sim = call_tool("find_similar_incidents", find_similar_incidents, tenant_id=tenant_id, asset_id=asset_id, query=question)
                state["similar"] = sim
                node = "done"
            elif node == "abstain":
                abstain_res = call_tool("abstain_or_request_review", abstain_or_request_review, reason="missing_metric_evidence")
                inv = Investigation(
                    id=f"INV-{uuid.uuid4().hex[:6].upper()}",
                    tenant_id=tenant_id,
                    question=question,
                    resolved_filters={"asset_id": asset_id, "batch_id": batch_id},
                    claim_records=[abstain_res],
                    status="abstained",
                    human_review="pending",
                    audit_log=audit_log,
                )
                if persist_trace:
                    _persist_trace(inv)
                return inv

    # Sanitize retrieved documents and log any injection detections in audit_log
    flagged_ids = []
    for d in state["docs"]:
        cleaned, flagged = sanitize_untrusted_doc(d["raw_text"])
        d["raw_text"] = cleaned
        d["type"] = "document_span"
        d["injection_flagged"] = flagged
        if flagged:
            flagged_ids.append(d["chunk_id"])
        evidence_store[d["chunk_id"]] = d
    if flagged_ids:
        audit_log.append({"step": len(audit_log) + 1, "tool": "sanitize_untrusted_doc", "flagged_chunk_ids": flagged_ids})

    join_items = [state["met"], state["cp"]] + state["imgs"] + state["docs"]
    join_res = call_tool("verify_join", verify_join, evidence_items=join_items, expected_tenant_id=tenant_id)
    if not join_res["join_ok"]:
        abstain_res = call_tool("abstain_or_request_review", abstain_or_request_review, reason=join_res.get("reason", "mismatched_join"))
        inv = Investigation(
            id=f"INV-{uuid.uuid4().hex[:6].upper()}",
            tenant_id=tenant_id,
            question=question,
            resolved_filters={"asset_id": asset_id, "batch_id": batch_id},
            claim_records=[abstain_res],
            status="abstained",
            human_review="pending",
            audit_log=audit_log,
        )
        if persist_trace:
            _persist_trace(inv)
        return inv

    draft = call_tool(
        "draft_report",
        draft_report,
        asset_id=asset_id,
        met=state["met"],
        imgs=state["imgs"],
        docs=state["docs"],
        similar=state["similar"],
        join_res=join_res,
    )
    checked, _ = verify_citations(draft, evidence_store, expected_tenant_id=tenant_id)
    inv = Investigation(
        id=f"INV-{uuid.uuid4().hex[:6].upper()}",
        tenant_id=tenant_id,
        question=question,
        resolved_filters={"asset_id": asset_id, "batch_id": batch_id},
        claim_records=[checked.model_dump()],
        status="abstained" if checked.not_enough_evidence else "completed",
        human_review="pending",
        audit_log=audit_log,
    )
    if persist_trace:
        _persist_trace(inv)
    return inv
