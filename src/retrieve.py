"""Retrieval facade: one function that returns ranked, cited chunks.

mode="hybrid" (default) fuses three rankings with RRF: dense embeddings,
TF-IDF keywords and section-title overlap. mode="dense" or "sparse" isolates
one retriever, which is what the evaluation harness uses to compare them.
"""

from . import config
from .indexer import search  # noqa: F401


def retrieve(query: str, k: int = None, mode: str = None, min_score: float = None):
    """Return the top-k chunks as [{file, heading, text, score, dense, sparse}]."""
    return search(query, k=k or config.TOP_K, mode=mode, min_score=min_score)


def confidence(hits) -> str:
    """A plain-language confidence label derived from the best dense score."""
    if not hits:
        return "none"
    best = max(h["dense"] for h in hits)
    if best >= 0.90:
        return "high"
    if best >= 0.85:
        return "medium"
    return "low"
