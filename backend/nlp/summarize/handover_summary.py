from typing import Any, Dict, List
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


def extractive_handover_summary(tickets: List[Dict[str, str]], top_k: int = 5) -> Dict[str, Any]:
    """Ranks tickets by TF-IDF salience and returns cited bullets with exact ticket_id spans."""
    if not tickets:
        return {"bullets": [], "note": "No tickets in window."}

    texts = [t["normalized_text"] for t in tickets]
    vec = TfidfVectorizer(max_features=1000)
    X = vec.fit_transform(texts)
    scores = np.asarray(X.sum(axis=1)).ravel()
    top_idxs = np.argsort(scores)[::-1][:top_k]

    bullets = []
    for idx in top_idxs:
        t = tickets[int(idx)]
        bullets.append({
            "ticket_id": t["ticket_id"],
            "asset_id": t["asset_id"],
            "cause_family": t["cause_family"],
            "text": t["raw_text"],
        })
    return {"bullets": bullets, "method": "extractive_tfidf_baseline"}