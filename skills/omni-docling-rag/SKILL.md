---
name: omni-docling-rag
description: Page-level visual, formula, and ablation-table search over academic papers by combining OpenResearch (`orx discover` / `orx alphaxiv library`) with Omni-Docling-RAG (WeMM-Omni-0.9B visual recall -> on-demand Granite-Docling V2 2B DocLang/LaTeX/OTSL parsing -> zero-VRAM interleaved jev-1.14 reranking). Use whenever the user needs exact equations, experimental tables, figure details, or deep search across their alphaXiv library or local PDFs beyond `orx discover` / `orx paper` plain text.
---

# Omni-Docling-RAG for OpenResearch (`orx-rag`)

Pair `orx`'s global paper discovery with page-level visual + LaTeX + table grounding via the installed `orx-rag` CLI.

## When to use `orx` vs `orx-rag`

- Use `orx discover` + `orx paper <id>` for fast broad literature sweeps, citation metadata, and high-level summaries.
- Escalate to `orx-rag` whenever you need:
  1. Exact **mathematical derivations / loss equations** (`--mode formula` is ~2.7× faster).
  2. Multi-column **ablation / benchmark tables** or **visual figures/charts** where plain-text extraction breaks.
  3. Deep cross-paper search across the user's **alphaXiv library** (`orx-rag sync-alphaxiv`) or **local PDF folders**.

## Commands

```bash
# 1. One-shot: discover top papers via `orx discover`, fetch PDFs, index & rerank exact pages
orx-rag discover "<query>" --papers 4 --top-k 10 --json

# 2. Sync your alphaXiv library (all folders or one specific folder) — fast Stage-1 visual index only
orx-rag sync-alphaxiv --folder "灵巧手"

# 3. Ingest local PDFs, folders, or explicit arXiv IDs
orx-rag ingest /path/to/papers_dir 2405.12345 --folder project-refs

# 4. Precision query over indexed library (warm cache ~0.6s-1.5s, 0 extra GPU VRAM)
orx-rag query "<query>" --top-k 10 --json
orx-rag query "<equation question>" --mode formula --top-k 8 --json
orx-rag query "<broad technical question>" --top-k 20 --hybrid --json

# 5. Inspect indexed papers & Stage-2 OCR savings
orx-rag status --json
```

## Operational Notes

- Stage 1 uses the local `WeMM-Embedding-Omni-0.9B` service (`http://127.0.0.1:8789`, ~220ms/page, 0 extra VRAM).
- Stage 2 lazily spawns `Granite-Docling V2 2B` only on uncached Top-K candidate pages, auto-sizes batch size to free GPU VRAM, caches DocLang/Markdown/512×512 bboxes permanently on disk, and frees VRAM immediately on exit.
- Stage 3 runs single-wave interleaved parallel `jev-1.14` cross-reranking with compacted Markdown (<=6,500 chars/page) and a `0.10` Stage-1 tie-breaker (~`$0.0003–$0.0010`/query list cost; `$0` under OpenCode Go).
