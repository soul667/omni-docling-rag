"""Exact MTEB / ViDoRe v2 BEIR retrieval evaluation metrics."""
from __future__ import annotations

import math


def compute_metrics(
    ranked_doc_ids_per_query: dict[int, list[int]],
    qrels_map: dict[int, dict[int, float]],
    query_ids: list[int],
) -> dict[str, float]:
    """Compute exact MTEB / ViDoRe v2 metrics (primary leaderboard metric: nDCG@5)."""
    ndcg5s, ndcg10s, mrr10s = [], [], []
    r1s, r5s, r10s = [], [], []
    p1s, p5s, hit5s = [], [], []

    for qid in query_ids:
        rel = qrels_map.get(qid)
        if not rel:
            continue
        ranked = ranked_doc_ids_per_query[qid]
        pos_rels = sorted([v for v in rel.values() if v > 0], reverse=True)
        n_pos = len(pos_rels)
        if n_pos == 0:
            continue

        def _ndcg(k: int) -> float:
            dcg = 0.0
            for idx, cid in enumerate(ranked[:k]):
                r = rel.get(cid, 0.0)
                if r > 0:
                    dcg += (2.0**r - 1.0) / math.log2(idx + 2.0)
            idcg = 0.0
            for idx, r in enumerate(pos_rels[:k]):
                idcg += (2.0**r - 1.0) / math.log2(idx + 2.0)
            return dcg / idcg if idcg > 0 else 0.0

        ndcg5s.append(_ndcg(5))
        ndcg10s.append(_ndcg(10))

        rr = 0.0
        for idx, cid in enumerate(ranked[:10]):
            if rel.get(cid, 0.0) > 0:
                rr = 1.0 / (idx + 1.0)
                break
        mrr10s.append(rr)

        hits_1 = sum(1 for cid in ranked[:1] if rel.get(cid, 0.0) > 0)
        hits_5 = sum(1 for cid in ranked[:5] if rel.get(cid, 0.0) > 0)
        hits_10 = sum(1 for cid in ranked[:10] if rel.get(cid, 0.0) > 0)

        p1s.append(hits_1 / 1.0)
        p5s.append(hits_5 / 5.0)
        hit5s.append(1.0 if hits_5 > 0 else 0.0)
        r1s.append(hits_1 / n_pos)
        r5s.append(hits_5 / n_pos)
        r10s.append(hits_10 / n_pos)

    def _mean(xs: list[float]) -> float:
        return round(float(sum(xs) / max(len(xs), 1)), 4)

    return {
        "n_queries": len(ndcg5s),
        "nDCG@5": _mean(ndcg5s),
        "nDCG@10": _mean(ndcg10s),
        "MRR@10": _mean(mrr10s),
        "P@1": _mean(p1s),
        "P@5": _mean(p5s),
        "Hit@5": _mean(hit5s),
        "Recall@1": _mean(r1s),
        "Recall@5": _mean(r5s),
        "Recall@10": _mean(r10s),
    }


def oracle_ndcg5_within_topk(
    ranked_doc_ids_per_query: dict[int, list[int]],
    qrels_map: dict[int, dict[int, float]],
    query_ids: list[int],
    top_k: int,
) -> float:
    """Upper-bound nDCG@5 attainable by a perfect reranker operating strictly within Stage-1 Top-K."""
    reranked = {}
    for qid in query_ids:
        rel = qrels_map.get(qid, {})
        cand = ranked_doc_ids_per_query[qid][:top_k]
        cand_sorted = sorted(cand, key=lambda cid: (-rel.get(cid, 0.0), cand.index(cid)))
        reranked[qid] = cand_sorted + ranked_doc_ids_per_query[qid][top_k:]
    return compute_metrics(reranked, qrels_map, query_ids)["nDCG@5"]
