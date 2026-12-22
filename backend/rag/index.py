import os
from typing import Any, Dict, List, Optional

import numpy as np
from rank_bm25 import BM25Okapi  # type: ignore
from backend.nlp.normalize_ar import normalize_text


def chunk_text(text: str, chunk_tokens: int = 400, overlap: int = 50) -> List[str]:
    words = text.split()
    if len(words) <= chunk_tokens:
        return [text]
    step = max(1, chunk_tokens - overlap)
    chunks: List[str] = []
    start = 0
    while start < len(words):
        end = min(start + chunk_tokens, len(words))
        chunks.append(" ".join(words[start:end]))
        if end == len(words):
            break
        start += step
    return chunks


class _TransformersDenseEmbedder:
    """Lightweight HuggingFace dense embedder (avoids sentence_transformers/datasets/pyarrow crashes)."""

    def __init__(self, model_name: str) -> None:
        os.environ.setdefault("USE_TF", "0")
        os.environ.setdefault("USE_TORCH", "1")
        import torch  # type: ignore
        from transformers import AutoModel, AutoTokenizer  # type: ignore

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.model.eval()

    def encode(self, texts: List[str], normalize_embeddings: bool = True, batch_size: int = 16) -> np.ndarray:
        torch = self.torch
        all_embs: List[np.ndarray] = []
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                batch = texts[i : i + batch_size]
                enc = self.tokenizer(batch, padding=True, truncation=True, max_length=512, return_tensors="pt")
                enc = {k: v.to(self.device) for k, v in enc.items()}
                out = self.model(**enc).last_hidden_state
                mask = enc["attention_mask"].unsqueeze(-1).expand(out.size()).float()
                pooled = (out * mask).sum(dim=1) / torch.clamp(mask.sum(dim=1), min=1e-9)
                if normalize_embeddings:
                    pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
                all_embs.append(pooled.cpu().numpy().astype("float32"))
        return np.vstack(all_embs) if all_embs else np.zeros((0, 1), dtype="float32")


_EMBEDDER_CACHE: Dict[str, _TransformersDenseEmbedder] = {}


class HybridDocumentIndex:
    """Stores chunked SOPs & tickets with BM25 lexical + optional FAISS dense retrieval."""

    def __init__(self, embed_model_name: Optional[str] = None, use_dense: Optional[bool] = None):
        if embed_model_name is None:
            embed_model_name = os.getenv(
                "FM_RAG_EMBED_MODEL",
                "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
            )
        if use_dense is None:
            use_dense = os.getenv("FM_RAG_USE_DENSE", "false").strip().lower() in {"1", "true", "yes", "on"}
        self.chunks: List[Dict[str, Any]] = []
        self.bm25: Optional[Any] = None
        self.faiss_index: Optional[Any] = None
        self.use_dense: bool = bool(use_dense)
        self.embedder: Optional[_TransformersDenseEmbedder] = None
        if self.use_dense:
            try:
                if embed_model_name not in _EMBEDDER_CACHE:
                    _EMBEDDER_CACHE[embed_model_name] = _TransformersDenseEmbedder(embed_model_name)
                self.embedder = _EMBEDDER_CACHE[embed_model_name]
            except Exception:
                self.use_dense = False
                self.embedder = None

    def build(self, docs: List[Dict[str, str]]) -> None:
        self.chunks = []
        self.bm25 = None
        self.faiss_index = None
        for d in docs:
            raw = d.get("text") or d.get("raw_text", "")
            doc_key = d.get("doc_id") or d.get("ticket_id") or "doc"
            for idx, ch in enumerate(chunk_text(raw)):
                norm = normalize_text(ch)
                self.chunks.append({
                    "chunk_id": f"{doc_key}#c{idx}",
                    "tenant_id": d.get("tenant_id", "tenant_demo"),
                    "asset_id": d.get("asset_id", "unknown"),
                    "sop_version": d.get("sop_version", "n/a"),
                    "language": d.get("language", "en"),
                    "simulated": d.get("simulated", "true"),
                    "raw_text": ch,
                    "normalized_text": norm,
                })

        if not self.chunks:
            return

        self.bm25 = BM25Okapi([c["normalized_text"].lower().split() for c in self.chunks])
        if self.use_dense and self.embedder is not None:
            try:
                import faiss  # type: ignore

                embs = self.embedder.encode([c["normalized_text"] for c in self.chunks], normalize_embeddings=True)
                self.faiss_index = faiss.IndexFlatIP(embs.shape[1])
                self.faiss_index.add(embs.astype("float32"))
            except Exception:
                self.faiss_index = None
