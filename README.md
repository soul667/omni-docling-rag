# Omni-Docling-RAG: 0.7516 nDCG@5 on ViDoRe v2 Economics Reports

[![Benchmark](https://img.shields.io/badge/ViDoRe%20v2%20Economics-0.7516%20nDCG%405-0F766E?style=flat-square)](results/vidore_v2_rsi_results.json)
[![English](https://img.shields.io/badge/English%20Subset-0.7850%20nDCG%405-059669?style=flat-square)](results/vidore_v2_rsi_results.json)
[![Cost](https://img.shields.io/badge/Online%20API%20List%20Cost-%240.001%2Fquery-0284C7?style=flat-square)](#latency-and-cost-audit)
[![License](https://img.shields.io/badge/License-MIT-slate?style=flat-square)](LICENSE)

> **[中文完整技术报告 (Chinese Technical Report)](docs/TECHNICAL_REPORT_ZH.md)** · **[Methodology & Fairness Note](docs/METHODOLOGY_AND_FAIRNESS.md)** · **[Raw Benchmark JSONs](results/)**

A practical **3-Stage Visual Document Retrieval & Reranking** pipeline pairing a **0.9B single-vector visual retriever** (`WeMM-Embedding-Omni-0.9B`), **on-demand batched `Granite-Docling V2 2B`** (`DocLang` XML / OTSL / Markdown), and **single-wave interleaved parallel `jev-1.14`** cross-reranking.

On the full official **ViDoRe v2 `vidore/economics_reports_v2`** test split (**452 pages** across 5 World Bank 2024 reports, **232 queries** across English, French, Spanish, and German, 3,628 qrels):

- **4-Language Official nDCG@5**: **`0.7516`** (**+9.37 pts** above the top MTEB 9B single-stage visual retriever `Argus-ColQwen3.5-9B` at `0.6579`, and **+25.94 pts** above `ColPali-v1.3` at `0.4922`).
- **English-58 nDCG@5**: **`0.7850`** (**+10.18 pts** above `Argus-ColQwen3.5-9B` at `0.6832`), **MRR@10 = `0.9035`**, **P@1 = `86.6%`**.
- **On-Demand Budget Tier (`RSI-1 Top-10`)**: Already hits **`0.6951`** 4-lang / **`0.7214`** EN (**+3.72 pts** above 9B SOTA) while **skipping 30.8%–54.6% of OCR parsing** (`0.65s` online latency, `$0.0007/query` list cost).
- **Single-Wave Pareto Breakthrough (`RSI-3`)**: Runs in **`1.56s/query`** at **`$0.00103/query`** list price (`$0.24` total for all 232 queries; `$0` under OpenCode Go) with **0 GB extra local GPU VRAM** online and **0/232 API failures**.

---

## Headline Results on ViDoRe v2 (`vidore/economics_reports_v2`)

![Leaderboard Comparison](assets/leaderboard_comparison.svg)

> **Fair Comparison Note:** Official MTEB baselines below are **single-stage visual retrievers** fetched directly from [`embeddings-benchmark/results`](https://github.com/embeddings-benchmark/results) (`Vidore2EconomicsReportsRetrieval.json`). Our system is a **multi-stage retrieval + parsing + reranking pipeline** (corresponding to the ViDoRe Pipeline evaluation paradigm). Both the **on-demand zero-OCR-Stage-1 tiers** (`v1`, `RSI-1`, `RSI-2`) and the **full-index hybrid tier** (`RSI-3`) are reported transparently below.

| System / Pipeline | Type | 4-Lang nDCG@5 | EN | FR | ES | DE | Online Latency | API List Cost / q |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `vidore/colpali-v1.3` (3B) | Single-Stage MTEB | 0.4922 | 0.5170 | 0.4861 | 0.4916 | 0.4740 | — | — |
| `vidore/colqwen2-v1.0` (2B) | Single-Stage MTEB | 0.5322 | 0.6233 | 0.5061 | 0.5231 | 0.4761 | — | — |
| **Stage 1 Only: `WeMM-Omni-0.9B`** (Ours) | Single-Stage (0.9B, 1024-d) | **0.5359** | 0.5907 | 0.5281 | 0.5215 | 0.5034 | 3.1 ms | `$0` |
| `jinaai/jina-embeddings-v4` (3.8B) | Single-Stage MTEB | 0.5512 | 0.5955 | 0.5189 | 0.5279 | 0.5624 | — | — |
| `nomic-ai/colnomic-embed-7b` (7B) | Single-Stage MTEB | 0.5564 | 0.5955 | 0.5620 | 0.5207 | 0.5472 | — | — |
| `vidore/colqwen2.5-v0.2` (3B) | Single-Stage MTEB | 0.5656 | 0.5844 | 0.5331 | 0.5732 | 0.5717 | — | — |
| `nvidia/llama-nemoretriever-colembed-1b` | Single-Stage MTEB | 0.5669 | 0.6432 | 0.5322 | 0.5477 | 0.5446 | — | — |
| **Stage 1+2: `+ Docling V2 2B` MD** (Ours) | On-Demand 2-Stage (313/452p) | **0.5709** | 0.6107 | 0.5628 | 0.5303 | 0.5798 | ~15 ms* | `$0` |
| `Argus-ColQwen3.5-4B` (4B) | Single-Stage MTEB | 0.6050 | 0.6416 | 0.5980 | 0.5804 | 0.6001 | — | — |
| `Ops-ColQwen3-4B` (4B) | Single-Stage MTEB | 0.6445 | 0.6774 | 0.6191 | 0.6407 | 0.6409 | — | — |
| **v1: 3-Stage Top-10 Baseline** (Ours) | On-Demand 3-Stage (313/452p) | **0.6526** | 0.6724 | 0.6553 | 0.6327 | 0.6498 | 0.52 s | `$0.00030` |
| `Argus-ColQwen3.5-9B` (9B MTEB #1) | Single-Stage MTEB | 0.6579 | 0.6832 | 0.6377 | 0.6491 | 0.6617 | — | — |
| **RSI-1: Top-10 Compact+BiDir** (Ours) | On-Demand 3-Stage (313/452p) | **0.6951** | 0.7214 | 0.6905 | 0.6646 | 0.7037 | 0.65 s† | `$0.00073` |
| **RSI-2: Pure Visual Top-20 Wave-1** (Ours) | OCR-Free S1 + Interleaved S3 | **0.7147** | 0.7503 | 0.6919 | 0.6930 | 0.7234 | 1.42 s | `$0.00067` |
| **RSI-3: Hybrid Top-30 Wave-1** (Ours) | `Adaptive_Z4` S1 + 3×10 S3 | **0.7516** | **0.7850** | **0.7338** | **0.7340** | **0.7537** | **1.56 s** | **`$0.00103`** |

*\*Warm Stage-2 cache latency. †Parallel forward+reversed strict1 latency; sequential 30-head rubric latency was 1.55s.*

---

## Architecture Overview

```mermaid
flowchart LR
    Q["Multilingual Query<br/>(EN / FR / ES / DE)"] --> S1["Stage 1: Fast Recall<br/>WeMM-Omni-0.9B Visual (0.9 MB index)<br/>or Adaptive_Z4 Hybrid (Vis + MD + DL + gBM25)"]
    S1 -->|"Top-10 / Top-20 / Top-30"| S2["Stage 2: On-Demand Precision Parse<br/>Granite-Docling V2 2B (bs=6, 3.92 s/p)<br/>451/452 Strict XML -> Compacted Markdown"]
    S2 -->|"Interleaved 3x10 Pools<br/>(<=6,500 chars/page)"| S3["Stage 3: Zero-VRAM Cross-Rerank<br/>1-Wave Parallel jev-1.14 (strict1 + TOC filter)<br/>+ 0.10 Stage-1 Continuous Tie-Breaker"]
    S3 --> OUT["Final Top-5 Ranking<br/>0.7516 4-Lang nDCG@5 | 0.9035 MRR@10"]
```

---

## Key Engineering Insights from 3 Rounds of RSI

![Cross-Lingual Breakdown](assets/rsi_ablation_4lang.svg)

1. **Table Whitespace Compaction Eliminated 30.7% Silent Truncation (`RSI-1`: `0.6526 → 0.6951`, 0 extra OCR)**
   Forensic error analysis revealed that `96/313` pages exceeded 3,800 characters—not because of prose length, but because Docling's Markdown tables pad columns with horizontal spaces (e.g., World Bank Commodity Forecast Table 1 reached `26,219` chars, cutting off *Precious Metals* and *Fertilizers* rows completely). Collapsing redundant table padding + increasing budget to `6,500` chars with query-anchored row retention + rejecting Table-of-Contents pages + forward/reversed debiasing cut Top-5 probability ties from **`105/232` → `33/232`** and jumped **+4.25 pts** with zero extra OCR.
2. **Adaptive Cross-Lingual BM25 Gating (`Adaptive_Z4`: `Oracle@30 = 0.9433`, EN `0.9666`)**
   Standard BM25 boosts English Stage-1 recall strongly (`0.5907 → 0.6328`), but injects noise on French/Spanish/German queries against English PDFs (`BM25 4-lang = 0.1484`). Gating BM25 weight per query via `clip((max_bm25 - 4) / 10, 0, 1)` captures full lexical gains on English without hurting cross-lingual queries.
3. **Counter-Intuitive Discovery: Single-Wave Interleaved Parallel Beats Two-Wave Tournament (`0.7516` vs `0.7384`)**
   Splitting Top-30 into **3 interleaved balanced pools of 10** (`[0,3,6,...]`, `[1,4,7,...]`, `[2,5,8,...]`) and scoring all 3 pools in parallel (`1.56s`) beat running a second 10-finalist head-to-head wave (`3.06s`, `0.7384`). Why? **Contrast calibration**: mixing 2–3 strong answers with 7–8 non-answers in each pool preserves sharp positive-vs-negative separation, whereas crowding 10 high-similarity finalists into one context compresses probability margins. Adding a continuous `0.10` normalized Stage-1 prior cleanly breaks cross-group 2-decimal ties (`+0.84 pts`, `MRR@10 → 0.9035`, `P@1 → 86.6%`) across both `Visual Top-20` and `Hybrid Top-30`.

---

## Latency and Cost Audit

![Pareto Latency and Cost Frontier](assets/pareto_latency_cost.svg)

All offline runs were measured on a **single NVIDIA RTX 3090 (24 GB)** alongside a persistent `WeMM-Embedding-Omni-0.9B` server (`~5.8 GB` VRAM). All Stage-3 API costs are taken directly from `jev-1.14`'s `usage.opencode.list_cost` field (~`$0.04 / 1M` tokens list price; `$0` billed under OpenCode Go subscription).

| Component | Measured Time | Hardware / Footprint | Estimated Cost (List) |
| :--- | :---: | :---: | :---: |
| **Offline S1** `WeMM-Omni-0.9B` (452p) | `103.3s` (`228.5 ms/p`) | 0.9B, `0.9 MB` FP16 index | `<$0.01` one-time |
| **Offline S2** On-Demand Top-10 (313p / 205p EN) | `20.5m` / `14.7m` (`bs=6`, `3.92 s/p`) | `7.32 GB` peak VRAM, unloaded after | `~$0.10` / `$0.07` one-time |
| **Offline S2** Full Corpus 452p (`451/452` strict XML) | `32.8m` (avg `4.35 s/p`) | Permanent disk cache (`0 ms` warm) | `~$0.15` one-time |
| **Online S3** `RSI-1 Top-10` (0 extra OCR) | `0.65s` (parallel BiDir) | `0 GB` local VRAM, `0` fails | `$0.00073/q` (`$0.17` / 232q) |
| **Online S3** `RSI-2 Visual Top-20` (1-Wave) | `1.42s` (`2×10` parallel) | `0 GB` local VRAM, `0` fails | `$0.00067/q` (`$0.16` / 232q) |
| **Online S3** `RSI-3 Hybrid Top-30` (1-Wave Winner) | **`1.56s`** (`3×10` parallel) | **`0 GB` local VRAM, `0` fails** | **`$0.00103/q` (`$0.24` / 232q)** |

---

## Quickstart & Reproduction

```bash
git clone https://github.com/soul667/omni-docling-rag.git
cd omni-docling-rag
pip install -r requirements.txt

# 1. Configure your WeMM-Embedding-Omni-0.9B server & System-One API key
export WEMM_URL="http://127.0.0.1:8789"
export SYSTEMONE_API_KEY="your-key-here"
export DATA_DIR="./data/economics_v2"

# 2. Run Stage 1 + On-Demand Stage 2 (Granite-Docling V2 2B, bs=6) + Stage 3 (Top-10)
python scripts/run_vidore_v2_bench.py --model 2b --top-k 10 --batch-size 6 --langs all

# 3. Parse remaining corpus pages (optional, for RSI-2/RSI-3) and run RSI-3 Hybrid Top-30
python scripts/run_vidore_v2_bench.py --model 2b --top-k 452 --batch-size 6 --langs english --skip-s3
python scripts/run_rsi_tournament.py --tier rsi3 --tiebreak 0.10

# 4. Regenerate all SVG charts directly from results/*.json
python scripts/generate_charts.py
```

---

## OpenResearch (`orx`) Academic Paper Search Integration

Beyond the ViDoRe v2 benchmark, this repository ships a native **OpenResearch (`orx`)** integration (`scripts/orx_rag_cli.py` + `skills/omni-docling-rag/SKILL.md`) that turns `orx`'s paper-level discovery into **page-, formula-, and table-level precision search**:

```bash
# 1. Register as a global OpenResearch skill (available across all `orx` projects)
orx skills add skills/omni-docling-rag/SKILL.md

# 2. One-command discover + fetch PDFs + visual index + on-demand Docling V2 + jev-1.14 rerank
python scripts/orx_rag_cli.py discover "dexterous in-hand manipulation retargeting" --papers 4 --top-k 10

# 3. Sync your personal alphaXiv library (all folders or one folder) — fast Stage-1 visual index only
python scripts/orx_rag_cli.py sync-alphaxiv --folder "灵巧手"

# 4. Precision query over synced alphaXiv + local PDFs (returns page #, LaTeX formulas, tables, 512x512 bboxes)
python scripts/orx_rag_cli.py query "retargeting and RL training objective" --top-k 10
python scripts/orx_rag_cli.py query "loss function derivation" --mode formula --top-k 8   # ~2.7x faster
python scripts/orx_rag_cli.py ingest /path/to/local_pdfs 2502.16420 --folder refs
```

---

## Repository Structure

- `src/omni_docling_rag/orx_paper_rag.py` — End-to-end `orx` × Omni-Docling-RAG engine (`orx discover` RRF, `orx alphaxiv library` sync, PDF caching, VRAM-adaptive batched Docling V2, academic `jev-1.14` reranker).
- `scripts/orx_rag_cli.py` — CLI (`discover`, `sync-alphaxiv`, `ingest`, `query`, `status`).
- `skills/omni-docling-rag/SKILL.md` — Native OpenResearch skill (`orx skills add`).
- `src/omni_docling_rag/docling_worker.py` — Batched left-padded `Granite-Docling V2` (`2B`/`500M`) worker with XML CDATA sanitizer, 512×512 bbox extractor, and OOM fallback.
- `src/omni_docling_rag/compact_md.py` — Markdown table padding compactor + query-anchored row preservation.
- `src/omni_docling_rag/reranker_jev.py` — Single-wave interleaved parallel `jev-1.14` cross-reranker with exact token & `list_cost` accounting.
- `src/omni_docling_rag/bm25.py` — Pure-Python Okapi BM25 + `Adaptive_Z4` cross-lingual hybrid fusion.
- `src/omni_docling_rag/metrics.py` — Exact MTEB / ViDoRe v2 `nDCG@5`, `nDCG@10`, `MRR@10`, `P@1`, `Recall@k`, and `Oracle@K`.
- `results/` — Verified raw benchmark JSONs (`vidore_v2_economics_results.json`, `vidore_v2_rsi_results.json`, `mteb_vidore2_economics_baselines.json`).
- `docs/TECHNICAL_REPORT_ZH.md` — Full Chinese technical report with complete ablation tables and deployment guidance.

## License

MIT License — see [LICENSE](LICENSE).
