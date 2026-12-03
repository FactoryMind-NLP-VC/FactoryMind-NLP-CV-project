# -*- coding: utf-8 -*-
"""
backend/rag/rerank.py
=====================
Member 3 — Section 6.2: Optional Multilingual Cross-Encoder Reranker
(with fast token-overlap fallback when no cross-encoder checkpoint is loaded).
"""

from typing import Any, Dict, List


class CrossEncoderReranker:
    def __init__(self, model_name: str = "BAAI/bge-reranker-v2-m3", use_model: bool = False):
        self.use_model = use_model
        self.model = None
        if use_model:
            from sentence_transformers import CrossEncoder
            self.model = CrossEncoder(model_name)

    def rerank(self, query: str, hits: List[Dict[str, Any]], top_k: int = 5) -> List[Dict[str, Any]]:
        if not hits:
            return []
        if self.use_model and self.model is not None:
            pairs = [(query, h["normalized_text"]) for h in hits]
            scores = self.model.predict(pairs)
            ranked = sorted(zip(hits, scores), key=lambda x: float(x[1]), reverse=True)
            return [{**h, "rerank_score": float(s)} for h, s in ranked[:top_k]]

        # Lightweight lexical overlap fallback preserving RRF order on ties
        q_toks = set(query.lower().split())
        scored = []
        for h in hits:
            d_toks = set(h.get("normalized_text", "").lower().split())
            overlap = len(q_toks & d_toks) / max(1, len(q_toks))
            scored.append((h, overlap + h.get("rrf_score", 0.0)))
        scored.sort(key=lambda x: x[1], reverse=True)
        return [{**h, "rerank_score": round(s, 4)} for h, s in scored[:top_k]]
