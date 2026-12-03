"""UMAP / t-SNE embedding computation and visualization."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.manifold import TSNE


def compute_2d_embedding(
    features: np.ndarray,
    method: str = "umap",
    seed: int = 42,
    perplexity: float = 15.0,
    n_neighbors: int = 15,
) -> Tuple[np.ndarray, str]:
    """Project high-dimensional embeddings into 2D using UMAP (or t-SNE)."""
    x = np.asarray(features, dtype=np.float32)
    n_samples = x.shape[0]
    if n_samples < 3:
        raise ValueError("Need at least 3 samples to compute 2D embeddings.")

    chosen = method.strip().lower()
    if chosen == "umap":
        try:
            import umap  # type: ignore

            reducer = umap.UMAP(
                n_components=2,
                n_neighbors=min(n_neighbors, n_samples - 1),
                random_state=seed,
            )
            return reducer.fit_transform(x), "UMAP"
        except ImportError:
            chosen = "tsne"

    safe_perplexity = min(perplexity, max(2.0, (n_samples - 1) / 3.0))
    tsne = TSNE(
        n_components=2,
        perplexity=safe_perplexity,
        random_state=seed,
        init="pca" if n_samples > 2 else "random",
    )
    return tsne.fit_transform(x), "t-SNE"


def plot_embeddings_2d(
    features: np.ndarray,
    labels: Sequence[str],
    output_path: Optional[str | Path] = None,
    method: str = "umap",
    title: Optional[str] = None,
    seed: int = 42,
) -> plt.Figure:
    """Plot 2D UMAP or t-SNE scatter colored by class/domain label."""
    coords, used_method = compute_2d_embedding(features, method=method, seed=seed)
    labels_arr = np.asarray(list(labels))
    unique_labels = sorted(set(labels_arr.tolist()))

    fig, ax = plt.subplots(figsize=(7, 5.5), dpi=150)
    for lbl in unique_labels:
        mask = labels_arr == lbl
        ax.scatter(coords[mask, 0], coords[mask, 1], label=lbl, alpha=0.82, s=36, edgecolors="none")

    ax.set_title(title or f"{used_method} Feature Embedding")
    ax.set_xlabel(f"{used_method}-1")
    ax.set_ylabel(f"{used_method}-2")
    ax.legend(frameon=True, fontsize=8, loc="best")
    ax.grid(True, linestyle="--", alpha=0.3)
    fig.tight_layout()

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, bbox_inches="tight")
    return fig
