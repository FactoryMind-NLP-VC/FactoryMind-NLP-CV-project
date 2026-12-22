from typing import Any, Dict, List
import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score


def run_tfidf_kmeans_baseline(texts: List[str], true_labels: List[str], n_clusters: int = 6) -> Dict[str, Any]:
    vec = TfidfVectorizer(max_features=2000, ngram_range=(1, 2))
    X = vec.fit_transform(texts)
    km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    preds = km.fit_predict(X).tolist()

    terms = vec.get_feature_names_out()
    top_terms = {}
    for cid in range(n_clusters):
        top_idx = np.argsort(km.cluster_centers_[cid])[::-1][:5]
        top_terms[cid] = [terms[i] for i in top_idx]

    return {
        "cluster_ids": preds,
        "nmi": float(normalized_mutual_info_score(true_labels, preds)),
        "ari": float(adjusted_rand_score(true_labels, preds)),
        "top_terms": top_terms,
    }


def run_embedding_umap_hdbscan(texts: List[str], true_labels: List[str], min_cluster_size: int = 8) -> Dict[str, Any]:
    import hdbscan  # type: ignore

    method = "sentence_transformer_umap_hdbscan"
    fallback_reason = None
    try:
        from sentence_transformers import SentenceTransformer  # type: ignore
        import umap  # type: ignore

        model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
        embs = model.encode(texts, normalize_embeddings=True)
        reduced = umap.UMAP(n_components=min(5, max(2, len(texts) - 2)), random_state=42).fit_transform(embs)
    except Exception as exc:
        method = "tfidf_svd_hdbscan_fallback"
        fallback_reason = f"{type(exc).__name__}: {exc}"
        X = TfidfVectorizer(max_features=2000, ngram_range=(1, 2)).fit_transform(texts)
        n_comp = min(5, max(2, X.shape[1] - 1, len(texts) - 1))
        reduced = TruncatedSVD(n_components=n_comp, random_state=42).fit_transform(X)

    preds = hdbscan.HDBSCAN(min_cluster_size=min_cluster_size).fit_predict(reduced).tolist()

    out: Dict[str, Any] = {
        "cluster_ids": preds,
        "nmi": float(normalized_mutual_info_score(true_labels, preds)),
        "ari": float(adjusted_rand_score(true_labels, preds)),
        "n_clusters_found": len(set(preds) - {-1}),
        "method": method,
    }
    if fallback_reason:
        out["fallback_reason"] = fallback_reason
    return out
