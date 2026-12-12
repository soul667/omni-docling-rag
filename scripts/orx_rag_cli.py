#!/usr/bin/env python3
"""CLI bridge connecting OpenResearch (`orx`) paper discovery/library with Omni-Docling-RAG.

Usage:
  orx-rag discover "<query>" --papers 5 --top-k 10
  orx-rag sync-alphaxiv [--folder "灵巧手"]
  orx-rag ingest <pdf_or_dir_or_arxiv_id...> [--folder my-papers]
  orx-rag query "<query>" [--top-k 10] [--mode full|formula|table] [--hybrid] [--json]
  orx-rag status
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from omni_docling_rag.orx_paper_rag import (
    OrxPaperRAG,
    fetch_orx_alphaxiv_library,
    normalize_arxiv_id,
    run_orx_discover,
)

DEFAULT_DATA_DIR = Path(os.environ.get("OMNI_RAG_DIR", str(REPO_ROOT / "data" / "orx_paper_rag")))


def print_hits(res: dict):
    s2 = res["stage2"]
    s3 = res["stage3_jev"]
    print(
        f"\nQuery: {res['question']}\n"
        f"Scope: {res['scoped_pages']} pages | Top-{res['top_k']} | Mode: {res['mode']} | "
        f"S1: {res['stage1_ms']}ms | S2: {s2['cache_hits']} cached + {s2['parsed_now']} parsed ({s2['parse_wall_sec']}s) | "
        f"S3 jev: {s3['wall_ms']}ms (list_cost=${s3['list_cost_usd']:.5f})\n"
    )
    for rank, h in enumerate(res["hits"], 1):
        aid = f" [arXiv:{h['arxiv_id']}]" if h["arxiv_id"] else ""
        jev_s = f"jev={h['jev_score']:.2f}" if h["jev_score"] is not None else "jev=off"
        print(f"#{rank}  {h['title']}{aid}  —  p.{h['page_no']}  (score={h['final_score']:.4f} | {jev_s} | vis={h['s1_visual']:.3f})")
        if h["source_url"]:
            print(f"    URL : {h['source_url']}")
        if h["formulas"]:
            print(f"    Formulas ({len(h['formulas'])}): {h['formulas'][0]['text'][:140]}  bbox={h['formulas'][0]['bbox']}")
        if h["tables"]:
            first_ln = h["tables"][0]["text"].splitlines()[0][:140] if h["tables"][0]["text"] else ""
            print(f"    Tables   ({len(h['tables'])}): {first_ln}  bbox={h['tables'][0]['bbox']}")
        preview = " ".join(h["md_preview"].split())[:220]
        print(f"    Text: {preview}\n")


def main():
    ap = argparse.ArgumentParser(prog="orx-rag", description="OpenResearch (orx) x Omni-Docling-RAG Paper Search")
    ap.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_disc = sub.add_parser("discover", help="Discover papers via `orx discover`, ingest PDFs, and precision-search pages")
    p_disc.add_argument("query")
    p_disc.add_argument("--papers", type=int, default=4, help="Top-N discovered papers to fetch & index")
    p_disc.add_argument("--top-k", type=int, default=10, help="Candidate pages for Stage-2/3 reranking")
    p_disc.add_argument("--return-k", type=int, default=5)
    p_disc.add_argument("--mode", default="full", choices=["full", "formula", "table"])
    p_disc.add_argument("--model", default="2b", choices=["2b", "500m"])
    p_disc.add_argument("--published-after", default=None)
    p_disc.add_argument("--prioritize", default="default", choices=["default", "recency", "popular", "historical"])
    p_disc.add_argument("--no-jev", action="store_true")
    p_disc.add_argument("--json", action="store_true")

    p_sync = sub.add_parser("sync-alphaxiv", help="Sync & Stage-1 visual-index papers from `orx alphaxiv library`")
    p_sync.add_argument("--folder", default=None, help="Filter alphaXiv folder by substring")
    p_sync.add_argument("--max-papers", type=int, default=25)
    p_sync.add_argument("--json", action="store_true")

    p_ing = sub.add_parser("ingest", help="Ingest local PDFs, directories, or arXiv IDs/URLs")
    p_ing.add_argument("targets", nargs="+")
    p_ing.add_argument("--folder", default="local")
    p_ing.add_argument("--json", action="store_true")

    p_q = sub.add_parser("query", help="Search indexed papers at page/formula/table precision")
    p_q.add_argument("query")
    p_q.add_argument("--top-k", type=int, default=10)
    p_q.add_argument("--return-k", type=int, default=5)
    p_q.add_argument("--mode", default="full", choices=["full", "formula", "table"])
    p_q.add_argument("--model", default="2b", choices=["2b", "500m"])
    p_q.add_argument("--folder", default=None)
    p_q.add_argument("--paper", action="append", default=None, help="Filter by paper_id or arXiv id")
    p_q.add_argument("--hybrid", action="store_true", help="Enable Adaptive_Z4 hybrid over cached Stage-2 pages")
    p_q.add_argument("--no-jev", action="store_true")
    p_q.add_argument("--json", action="store_true")

    p_st = sub.add_parser("status", help="Show index status and OCR savings")
    p_st.add_argument("--json", action="store_true")

    args = ap.parse_args()
    rag = OrxPaperRAG(Path(args.data_dir))
    try:
        if args.cmd == "status":
            st = rag.status()
            if args.json:
                print(json.dumps(st, indent=2, ensure_ascii=False))
            else:
                print(f"Data root: {st['data_root']} | Papers: {st['num_papers']} | Pages: {st['total_pages']} | Stage-2 Cached: {st['stage2_cached_pages']} (OCR saved {st['ocr_savings_pct']}%)")
                for p in st["papers"]:
                    aid = f" arXiv:{p['arxiv_id']}" if p["arxiv_id"] else ""
                    print(f"  - [{p['folder']}] {p['paper_id']}{aid} ({p['num_pages']}p): {p['title']}")

        elif args.cmd == "sync-alphaxiv":
            items = fetch_orx_alphaxiv_library(folder_filter=args.folder)[: args.max_papers]
            synced = []
            for it in items:
                try:
                    r = rag.ingest_arxiv(it["arxiv_id"], title=it["title"], folder=it["folder"], source_url=it["url"])
                    synced.append(r)
                    if not args.json:
                        print(f"  [{r['status']:7s}] [{it['folder']}] {it['arxiv_id']} ({r['num_pages']}p) — {it['title']}", flush=True)
                except Exception as e:
                    synced.append({"arxiv_id": it["arxiv_id"], "status": "error", "error": str(e)})
                    if not args.json:
                        print(f"  [error  ] {it['arxiv_id']}: {e}", flush=True)
            if args.json:
                print(json.dumps({"synced": synced}, indent=2, ensure_ascii=False))

        elif args.cmd == "ingest":
            ingested = []
            for tgt in args.targets:
                p = Path(tgt)
                if p.is_dir():
                    for pdf in sorted(p.rglob("*.pdf")):
                        r = rag.ingest_pdf(pdf, folder=args.folder)
                        ingested.append(r)
                        if not args.json:
                            print(f"  [{r['status']:7s}] {r['paper_id']} ({r['num_pages']}p) — {pdf.name}", flush=True)
                elif p.is_file():
                    r = rag.ingest_pdf(p, folder=args.folder)
                    ingested.append(r)
                    if not args.json:
                        print(f"  [{r['status']:7s}] {r['paper_id']} ({r['num_pages']}p) — {p.name}", flush=True)
                else:
                    aid = normalize_arxiv_id(tgt)
                    if not aid:
                        raise RuntimeError(f"Not a local file or valid arXiv ID: {tgt}")
                    r = rag.ingest_arxiv(aid, folder=args.folder)
                    ingested.append(r)
                    if not args.json:
                        print(f"  [{r['status']:7s}] {r['paper_id']} ({r['num_pages']}p)", flush=True)
            if args.json:
                print(json.dumps({"ingested": ingested}, indent=2, ensure_ascii=False))

        elif args.cmd == "discover":
            disc = run_orx_discover(args.query, limit=max(args.papers * 2, 8), published_after=args.published_after, prioritize=args.prioritize)
            picked = disc[: args.papers]
            ingested_ids = []
            for it in picked:
                try:
                    r = rag.ingest_arxiv(it["arxiv_id"], title=it["title"], folder="orx-discover")
                    ingested_ids.append(r["paper_id"])
                    if not args.json:
                        print(f"  [discover->{r['status']}] {it['arxiv_id']} ({r['num_pages']}p) via={it['matched_via']} — {it['title']}", flush=True)
                except Exception as e:
                    if not args.json:
                        print(f"  [discover->skip] {it['arxiv_id']}: {e}", flush=True)
            if not ingested_ids:
                raise RuntimeError("No papers could be fetched from `orx discover`.")
            res = rag.query(
                args.query,
                top_k=args.top_k,
                return_k=args.return_k,
                model_tag=args.model,
                mode=args.mode,
                use_jev=not args.no_jev,
                paper_ids=ingested_ids,
            )
            res["discovered_papers"] = picked
            if args.json:
                print(json.dumps(res, indent=2, ensure_ascii=False))
            else:
                print_hits(res)

        elif args.cmd == "query":
            pids = None
            if args.paper:
                pids = []
                for x in args.paper:
                    aid = normalize_arxiv_id(x)
                    pids.append(f"arxiv_{aid.replace('.', '_')}" if aid else x)
            res = rag.query(
                args.query,
                top_k=args.top_k,
                return_k=args.return_k,
                model_tag=args.model,
                mode=args.mode,
                use_jev=not args.no_jev,
                hybrid=args.hybrid,
                paper_ids=pids,
                folder=args.folder,
            )
            if args.json:
                print(json.dumps(res, indent=2, ensure_ascii=False))
            else:
                print_hits(res)
    finally:
        rag.close()


if __name__ == "__main__":
    main()
