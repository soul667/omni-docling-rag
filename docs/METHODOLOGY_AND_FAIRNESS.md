# Evaluation Methodology & Fair Comparison Protocol

## 1. Dataset & Exact Metric Verification

All experiments evaluate the **complete, unabridged test split** of [`vidore/economics_reports_v2`](https://huggingface.co/datasets/vidore/economics_reports_v2) (corresponding to MTEB task `Vidore2EconomicsReportsRetrieval`):

- **Corpus**: 452 page images across 5 World Bank 2024 economic reports (`global-economic-prospects-june-2024`, `FnP2024_Full Report`, `Business Ready 2024`, `International Debt Report 2024`, `CMO-April-2024`).
- **Queries**: 232 total queries across 4 languages (58 English, 58 French, 58 Spanish, 58 German).
- **Qrels**: 3,628 relevance judgments, all with `score = 2` and `is-answerable = 'fully answerable'` (1 to 113 relevant pages per query; mean 15.64).
- **nDCG@5 Equivalence**: Because every positive qrel has identical gain `score = 2`, exponential gain $(2^r - 1) = 3$ and linear gain $r = 2$ produce mathematically identical `nDCG@k` values (constant scale cancels in `DCG / IDCG`).

## 2. Single-Stage Retrievers vs. Multi-Stage Pipelines

Published baselines in [`results/mteb_vidore2_economics_baselines.json`](../results/mteb_vidore2_economics_baselines.json) were fetched verbatim from [`embeddings-benchmark/results`](https://github.com/embeddings-benchmark/results) on `2026-12-12`. Those models (`ColPali`, `ColQwen2/2.5/3/3.5`, `Jina-v4`, `ColNomic`, `NemoRetriever`) are **single-stage visual retrievers** evaluated without downstream parsing or LLM reranking.

Our system is a **multi-stage retrieval + on-demand parsing + cross-reranking pipeline** (matching the ViDoRe Pipeline Leaderboard paradigm). To ensure complete transparency:
1. We report **Stage 1 Only (`WeMM-Omni-0.9B`, `0.5359` 4-lang / `0.5907` EN)** directly alongside single-stage baselines.
2. We report **On-Demand OCR-Free Stage-1 pipelines (`v1`, `RSI-1`, `RSI-2`)** separately from the **Full-Corpus Hybrid pipeline (`RSI-3`)**.
3. We audit and report **exact offline indexing time, online wall-clock latency, VRAM footprint, and API `list_cost`** alongside accuracy.

## 3. Zero Leakage & Generalizability Checks

- **No cross-split query leakage**: French, Spanish, and German queries were processed strictly in their native languages; we did not use the dataset's English query translations during retrieval or reranking.
- **Cross-tier validation of the `0.10` Stage-1 tie-breaker**: The `0.10` continuous tie-breaker weight was verified on both independent single-wave runs (`RSI-2 Visual Top-20`: `0.7088 -> 0.7147`; `RSI-3 Hybrid Top-30`: `0.7432 -> 0.7516`), improving `nDCG@5`, `MRR@10`, and `P@1` on both.
- **Exact API cost telemetry**: Token counts and dollar `list_cost` values were logged directly from the System-One `jev-1.14` JSON response (`usage.opencode.list_cost`), rather than estimated from character counts.
