"""Omni-Docling-RAG: 3-Stage Visual Document Retrieval & Reranking."""
from .bm25 import SimpleBM25, rrf_fuse, z_norm_rows
from .compact_md import compact_markdown
from .metrics import compute_metrics, oracle_ndcg5_within_topk

__all__ = [
    "SimpleBM25",
    "rrf_fuse",
    "z_norm_rows",
    "compact_markdown",
    "compute_metrics",
    "oracle_ndcg5_within_topk",
]
