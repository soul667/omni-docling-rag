"""Zero-dependency Okapi BM25 and Hybrid Stage-1 score fusion utilities."""
from __future__ import annotations

from collections import Counter
import math
import re

import numpy as np


def tokenize_bm25(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-zA-Z0-9\u00c0-\u024f]{2,}", text.lower())]


class SimpleBM25:
    """Lightweight Okapi BM25 (k1=1.5, b=0.75) over compacted Markdown pages."""

    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.N = len(docs)
        self.doc_tfs: list[Counter[str]] = []
        self.doc_lens = np.zeros(self.N, dtype=np.float32)
        df: Counter[str] = Counter()
        for i, d in enumerate(docs):
            toks = tokenize_bm25(d)
            self.doc_lens[i] = len(toks)
            tf = Counter(toks)
            self.doc_tfs.append(tf)
            for term in tf:
                df[term] += 1
        self.avgdl = float(np.mean(self.doc_lens)) if self.N else 1.0
        self.idf = {
            t: math.log((self.N - n + 0.5) / (n + 0.5) + 1.0)
            for t, n in df.items()
        }

    def score_query(self, query: str) -> np.ndarray:
        q_toks = tokenize_bm25(query)
        scores = np.zeros(self.N, dtype=np.float32)
        for t in q_toks:
            idf = self.idf.get(t)
            if idf is None:
                continue
            for i in range(self.N):
                f = self.doc_tfs[i].get(t, 0)
                if f > 0:
                    denom = f + self.k1 * (1.0 - self.b + self.b * self.doc_lens[i] / self.avgdl)
                    scores[i] += idf * (f * (self.k1 + 1.0)) / denom
        return scores


def z_norm_rows(mat: np.ndarray) -> np.ndarray:
    mu = np.mean(mat, axis=1, keepdims=True)
    sd = np.maximum(np.std(mat, axis=1, keepdims=True), 1e-6)
    return (mat - mu) / sd


def rrf_fuse(mats: list[np.ndarray], weights: list[float], k: float = 25.0) -> np.ndarray:
    n_q, n_d = mats[0].shape
    out = np.zeros((n_q, n_d), dtype=np.float32)
    for mat, w in zip(mats, weights):
        if w <= 0:
            continue
        order = np.argsort(-mat, axis=1)
        ranks = np.empty_like(order)
        rows = np.arange(n_q)[:, None]
        ranks[rows, order] = np.arange(1, n_d + 1)[None, :]
        out += w / (k + ranks.astype(np.float32))
    return out


def adaptive_hybrid_z4(
    sim_vis: np.ndarray,
    sim_md: np.ndarray,
    sim_dl: np.ndarray,
    sim_bm25: np.ndarray,
) -> np.ndarray:
    """Adaptive_Z4 fusion: automatically gates BM25 to 0 when cross-lingual lexical overlap is absent."""
    bm_gate = np.clip((np.max(sim_bm25, axis=1, keepdims=True) - 4.0) / 10.0, 0.0, 1.0)
    return (
        0.40 * z_norm_rows(sim_vis)
        + 0.35 * z_norm_rows(sim_md)
        + 0.15 * z_norm_rows(sim_dl)
        + (0.20 * bm_gate) * z_norm_rows(sim_bm25)
    )
