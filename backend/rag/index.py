from typing import Any, Dict, List
from rank_bm25 import BM25Okapi
from backend.nlp.normalize_ar import normalize_text
from sentence_transformers import SentenceTransformer


def chunk_text(text: str, chunk_tokens: int = 400, overlap: int = 50) -> List[str]:
    words = text.split()
    if len(words) <= chunk_tokens:
        return [text]
    chunks, start = [], 0
    while start < len(words):
        end = min(start + chunk_tokens, len(words))
        chunks.append(" ".join(words[start:end]))
        if end == len(words):
            break
        start += chunk_tokens - overlap
    return chunks


class HybridDocumentIndex:
    """Stores chunked SOPs & tickets with BM25 lexical + FAISS dense retrieval."""

    def __init__(self, embed_model_name: str = "BAAI/bge-m3", use_dense: bool = True):
        self.chunks: List[Dict[str, Any]] = []
        self.bm25 = None
        self.faiss_index = None
        self.use_dense = use_dense
        self.embedder = None
        if use_dense:
            self.embedder = SentenceTransformer(embed_model_name)

    def build(self, docs: List[Dict[str, str]]) -> None:
        self.chunks = []
        for d in docs:
            raw = d.get("text") or d.get("raw_text", "")
            for idx, ch in enumerate(chunk_text(raw)):
                norm = normalize_text(ch)
                self.chunks.append({
                    "chunk_id": f"{d.get('doc_id') or d.get('ticket_id')}#c{idx}",
                    "tenant_id": d.get("tenant_id", "tenant_demo"),
                    "asset_id": d.get("asset_id", "unknown"),
                    "sop_version": d.get("sop_version", "n/a"),
                    "language": d.get("language", "en"),
                    "simulated": d.get("simulated", "true"),
                    "raw_text": ch,
                    "normalized_text": norm,
                })

        self.bm25 = BM25Okapi([c["normalized_text"].lower().split() for c in self.chunks])
        if self.use_dense and self.embedder is not None:
            import faiss
            embs = self.embedder.encode([c["normalized_text"] for c in self.chunks], normalize_embeddings=True)
            self.faiss_index = faiss.IndexFlatIP(embs.shape[1])
            self.faiss_index.add(embs.astype("float32"))