#!/usr/bin/env python3
"""Reproducible RSI-2 (Visual Top-20) & RSI-3 (Adaptive_Z4 Hybrid Top-30 Interleaved Wave-1) runner.

Requires Stage 1 embeddings and Stage 2 Docling V2 2B cache built by `run_vidore_v2_bench.py`.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from omni_docling_rag.bm25 import SimpleBM25, adaptive_hybrid_z4
from omni_docling_rag.compact_md import compact_markdown
from omni_docling_rag.metrics import compute_metrics, oracle_ndcg5_within_topk
from omni_docling_rag.reranker_jev import load_systemone_api_key, rerank_interleaved_wave


def main():
    ap = argparse.ArgumentParser(description="Run RSI-2 / RSI-3 Interleaved Wave Reranking on ViDoRe v2")
    ap.add_argument("--data-dir", default=str(REPO_ROOT / "data" / "economics_v2"))
    ap.add_argument("--tier", default="rsi3", choices=["rsi2", "rsi3"])
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--tiebreak", type=float, default=0.10)
    args = ap.parse_args()

    api_key = load_systemone_api_key()
    if not api_key:
        raise RuntimeError("Set SYSTEMONE_API_KEY (or OPENCODE_AUTH_PATH) before running Stage 3.")

    data_dir = Path(args.data_dir)
    meta = json.loads((data_dir / "dataset_meta.json").read_text(encoding="utf-8"))
    corpus, queries = meta["corpus"], meta["queries"]
    qrels = {int(q): {int(c): float(s) for c, s in m.items()} for q, m in meta["qrels"].items()}
    cids = [c["corpus_id"] for c in corpus]
    cid_to_row = {c["corpus_id"]: c for c in corpus}
    cid_to_idx = {c["corpus_id"]: i for i, c in enumerate(corpus)}

    page_embs = np.load(data_dir / "stage1_page_embs.npy").astype(np.float32)
    query_embs = np.load(data_dir / "stage1_query_embs.npy").astype(np.float32)
    sim_vis = query_embs @ page_embs.T
    s2_dir = data_dir / "stage2_cache" / "2b"

    md_texts = [(s2_dir / f"c{c['corpus_id']:04d}.md").read_text(encoding="utf-8") for c in corpus]
    md_by_cid = {c["corpus_id"]: t for c, t in zip(corpus, md_texts)}

    if args.tier == "rsi2":
        s1_mat, top_k, n_groups = sim_vis, 20, 2
    else:
        n_q, n_d = sim_vis.shape
        sim_md = np.zeros((n_q, n_d), dtype=np.float32)
        sim_dl = np.zeros((n_q, n_d), dtype=np.float32)
        for j, c in enumerate(corpus):
            d = np.load(s2_dir / f"c{c['corpus_id']:04d}.npz")
            sim_md[:, j] = np.max(query_embs @ d["md_vecs"].astype(np.float32).T, axis=1)
            sim_dl[:, j] = np.max(query_embs @ d["dl_vecs"].astype(np.float32).T, axis=1)
        bm25 = SimpleBM25([compact_markdown(t, max_chars=25000) for t in md_texts])
        sim_bm25 = np.stack([bm25.score_query(q["query"]) for q in queries], axis=0)
        s1_mat = adaptive_hybrid_z4(sim_vis, sim_md, sim_dl, sim_bm25)
        top_k, n_groups = 30, 3

    ranked_s1 = {q["query_id"]: [cids[int(j)] for j in np.argsort(-s1_mat[q["idx"]])] for q in queries}
    all_qids = [q["query_id"] for q in queries]
    print(f"[{args.tier.upper()}] Stage-1 Oracle@{top_k} = {oracle_ndcg5_within_topk(ranked_s1, qrels, all_qids, top_k):.4f}")

    def _solve(q: dict):
        qid = q["query_id"]
        tk = ranked_s1[qid][:top_k]
        cands = [(c, cid_to_row[c]["doc_id"], md_by_cid[c], float(s1_mat[q["idx"], cid_to_idx[c]])) for c in tk]
        res = rerank_interleaved_wave(
            q["query"], cands, api_key=api_key, n_groups=n_groups, stage1_tiebreak_weight=args.tiebreak
        )
        return qid, [r["corpus_id"] for r in res["ranked"]] + ranked_s1[qid][top_k:], res

    ranked_out, walls, costs = {}, [], []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for qid, order, res in pool.map(_solve, queries):
            ranked_out[qid] = order
            walls.append(res["wall_ms"])
            costs.append(res["list_cost_usd"])

    m_all = compute_metrics(ranked_out, qrels, all_qids)
    en_qids = [q["query_id"] for q in queries if q["language"] == "english"]
    m_en = compute_metrics(ranked_out, qrels, en_qids)
    print(
        f"[{args.tier.upper()} DONE] 4-lang nDCG@5={m_all['nDCG@5']:.4f} | EN={m_en['nDCG@5']:.4f} "
        f"| MRR@10={m_all['MRR@10']:.4f} | P@1={m_all['P@1']*100:.1f}% "
        f"| avg_wall={np.mean(walls):.0f}ms | list_cost=${sum(costs):.4f} (${np.mean(costs):.6f}/q)"
    )


if __name__ == "__main__":
    main()
