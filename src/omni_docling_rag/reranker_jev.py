"""Stage-3 Zero-VRAM 1-Shot Cross-Reranker via System-One `jev-1.14`.

Supports:
  - Single-pass strict1 / multi-rubric scoring with exact token & list_cost telemetry
  - Interleaved parallel-wave scoring (e.g. 3x10 for Top-30 in 1 parallel wave ~1.56s)
  - Optional 0.10 Stage-1 continuous tie-breaker to resolve 2-decimal probability ties

Authentication:
  Set `SYSTEMONE_API_KEY` in the environment (or `OPENCODE_AUTH_PATH` pointing to
  OpenCode's local auth.json). Never commit credentials to version control.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import os
import time
from pathlib import Path
from typing import Any

import httpx

from .compact_md import compact_markdown

DEFAULT_SYSTEMONE_URL = os.environ.get(
    "SYSTEMONE_URL", "https://opencode.ai/inference/go/systemone/v1/systemone"
)


def load_systemone_api_key() -> str:
    env_key = os.environ.get("SYSTEMONE_API_KEY", "").strip()
    if env_key:
        return env_key
    auth_path = Path(
        os.environ.get("OPENCODE_AUTH_PATH", str(Path.home() / ".local/share/opencode/auth.json"))
    )
    if auth_path.is_file():
        data = json.loads(auth_path.read_text(encoding="utf-8"))
        return str((data.get("opencode-go") or {}).get("key", "")).strip()
    return ""


def call_jev_strict(
    cli: httpx.Client,
    api_key: str,
    query: str,
    cand_docs: list[tuple[int, str, str]],  # (corpus_id, doc_id, compacted_md)
    *,
    model: str = "jev-1.14",
    endpoint: str = DEFAULT_SYSTEMONE_URL,
    session_tag: str = "omni-docling-rag",
) -> tuple[dict[str, Any] | None, float, str]:
    """One-shot strict1 Bernoulli reranking across K candidates with TOC rejection."""
    lines = [f"[{i}] (report={doc_id}, page={cid})\n{md}" for i, (cid, doc_id, md) in enumerate(cand_docs)]
    state = (
        f"Query: {query}\n\n"
        "You are an expert document retrieval judge evaluating candidate pages (in Markdown) from multi-page reports. "
        "The Query may be in English, French, Spanish, or German while pages are in English. Multiple pages can be valid answers. "
        "CRITICAL RULES:\n"
        "1. Table-of-Contents, List-of-Figures, Acknowledgments, or Cover pages do NOT answer queries (score near 0).\n"
        "2. Distinguish pages that DIRECTLY and SUBSTANTIVELY answer the Query (including all sub-parts/entities asked) "
        "from pages that merely mention one broad keyword or tangential background.\n"
        "3. Concrete tables, charts, forecasts, and dedicated analytical paragraphs directly addressing the Query deserve the highest scores.\n\n"
        "Candidates:\n" + "\n\n".join(lines)
    )
    qs = {
        f"f{i}": {
            "type": "noul",
            "instructions": (
                f"Can Candidate [{i}] DIRECTLY and SUBSTANTIVELY answer the Query (covering the specific topic, "
                f"entities, or comparison asked — NOT a Table of Contents or merely tangential mention)?"
            ),
        }
        for i in range(len(cand_docs))
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "x-opencode-session": session_tag,
    }
    t0 = time.perf_counter()
    try:
        r = cli.post(endpoint, headers=headers, json={"model": model, "state": state, "questions": qs})
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if r.status_code != 200:
            return None, dt_ms, f"HTTP {r.status_code}: {r.text[:160]}"
        body = r.json()
        ans = body.get("answers") or {}
        usage = body.get("usage") or {}
        oc = usage.get("opencode") or {}
        return (
            {
                "scores": [float((ans.get(f"f{i}") or {}).get("noul", 0.0)) for i in range(len(cand_docs))],
                "dt_ms": round(dt_ms, 1),
                "in_tok": int(usage.get("input_tokens", 0)),
                "out_tok": int(usage.get("output_tokens", 0)),
                "list_cost": float(oc.get("list_cost", 0.0)),
            },
            dt_ms,
            "ok",
        )
    except Exception as e:
        return None, (time.perf_counter() - t0) * 1000.0, f"{type(e).__name__}: {e}"


def rerank_interleaved_wave(
    query: str,
    candidates: list[tuple[int, str, str, float]],  # (corpus_id, doc_id, raw_md, stage1_score)
    *,
    api_key: str,
    n_groups: int = 3,
    max_chars: int = 6500,
    stage1_tiebreak_weight: float = 0.10,
    proxy: str | None = None,
) -> dict[str, Any]:
    """Single-wave interleaved parallel jev-1.14 reranking (RSI-3 winning strategy).

    Splits Top-K into `n_groups` interleaved balanced pools (e.g. 3x10 for Top-30) so
    every pool preserves strong positive-vs-negative contrast, runs all pools concurrently
    (~1.56s wall-clock), and merges scores with a 0.10 min-max Stage-1 tie-breaker.
    """
    groups = [candidates[g::n_groups] for g in range(n_groups)]
    proxy_url = proxy if proxy is not None else (os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy") or None)

    def _run_group(grp: list[tuple[int, str, str, float]]) -> dict[str, Any]:
        cands = [(cid, doc_id, compact_markdown(md, max_chars=max_chars, query=query)) for cid, doc_id, md, _ in grp]
        with httpx.Client(proxy=proxy_url, timeout=25.0, http2=False) as hc:
            res, _, err = call_jev_strict(hc, api_key, query, cands)
            if res is None:
                cands_sm = [(cid, doc_id, compact_markdown(md, max_chars=4200, query=query)) for cid, doc_id, md, _ in grp]
                res, _, err = call_jev_strict(hc, api_key, query, cands_sm)
            if res is None:
                raise RuntimeError(f"jev-1.14 failed: {err}")
            return res

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=n_groups) as pool:
        group_results = list(pool.map(_run_group, groups))
    wall_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    jev_scores: dict[int, float] = {}
    in_tok = out_tok = 0
    list_cost = 0.0
    for grp, res in zip(groups, group_results):
        in_tok += res["in_tok"]
        out_tok += res["out_tok"]
        list_cost += res["list_cost"]
        for (cid, _, _, _), sc in zip(grp, res["scores"]):
            jev_scores[cid] = float(sc)

    s1_vals = [s1 for _, _, _, s1 in candidates]
    s1_min = min(s1_vals) if s1_vals else 0.0
    s1_span = max((max(s1_vals) - s1_min) if s1_vals else 1.0, 1e-4)

    ranked = []
    for cid, doc_id, _, s1 in candidates:
        s1_norm = (s1 - s1_min) / s1_span
        jp = jev_scores[cid]
        final = (1.0 - stage1_tiebreak_weight) * jp + stage1_tiebreak_weight * s1_norm
        ranked.append({"corpus_id": cid, "doc_id": doc_id, "final_score": round(final, 5), "jev_score": jp, "s1_score": s1})
    ranked.sort(key=lambda x: -x["final_score"])

    return {
        "ranked": ranked,
        "wall_ms": wall_ms,
        "in_tokens": in_tok,
        "out_tokens": out_tok,
        "list_cost_usd": round(list_cost, 6),
    }
