from typing import Any, Dict, List, Optional, Tuple
from backend.nlp.normalize_ar import normalize_text
from backend.rag.index import HybridDocumentIndex


def reciprocal_rank_fusion(ranked_lists: List[List[str]], k: int = 60) -> List[Tuple[str, float]]:
    scores: Dict[str, float] = {}
    for rlist in ranked_lists:
        for rank, doc_id in enumerate(rlist, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


def hybrid_search(
    index: HybridDocumentIndex,
    query: str,
    tenant_id: str,
    asset_id: Optional[str] = None,
    top_k: int = 5,
) -> List[Dict[str, Any]]:
    norm_q = normalize_text(query)
    valid_idxs = [
        i for i, c in enumerate(index.chunks)
        if c["tenant_id"] == tenant_id and (asset_id is None or c["asset_id"] == asset_id)
    ]
    if not valid_idxs:
        return []

    bm25_scores = index.bm25.get_scores(norm_q.lower().split())
    bm25_ranked = [index.chunks[i]["chunk_id"] for i in sorted(valid_idxs, key=lambda i: bm25_scores[i], reverse=True)]
    ranked_lists = [bm25_ranked]

    if index.faiss_index is not None and index.embedder is not None:
        q_emb = index.embedder.encode([norm_q], normalize_embeddings=True).astype("float32")
        _, I = index.faiss_index.search(q_emb, len(index.chunks))
        valid_set = set(valid_idxs)
        dense_ranked = [index.chunks[i]["chunk_id"] for i in I[0] if i in valid_set]
        ranked_lists.append(dense_ranked)

    fused = reciprocal_rank_fusion(ranked_lists, k=60)[:top_k]
    by_id = {c["chunk_id"]: c for c in index.chunks}
    return [{**by_id[cid], "rrf_score": score} for cid, score in fused]