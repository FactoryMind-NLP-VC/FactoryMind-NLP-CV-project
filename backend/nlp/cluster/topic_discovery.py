from typing import Any, Dict, List
import numpy as np
from sentence_transformers import SentenceTransformer
import umap
import hdbscan
from sklearn.cluster import KMeans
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

    model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
    embs = model.encode(texts, normalize_embeddings=True)
    reduced = umap.UMAP(n_components=5, random_state=42).fit_transform(embs)
    preds = hdbscan.HDBSCAN(min_cluster_size=min_cluster_size).fit_predict(reduced).tolist()

    return {
        "cluster_ids": preds,
        "nmi": float(normalized_mutual_info_score(true_labels, preds)),
        "ari": float(adjusted_rand_score(true_labels, preds)),
        "n_clusters_found": len(set(preds) - {-1}),
    }