#!/usr/bin/env python3
"""Reproducible ViDoRe v2 (`vidore/economics_reports_v2`) 3-Stage Benchmark Runner.

Environment variables:
  WEMM_URL          : OpenAI-compatible WeMM-Embedding-Omni-0.9B endpoint (default: http://127.0.0.1:8789)
  SYSTEMONE_API_KEY : System-One API key for Stage-3 `jev-1.14` (or set OPENCODE_AUTH_PATH)
  DATA_DIR          : Cache directory for extracted PNGs, embeddings, and Docling V2 parses (default: ./data/economics_v2)
  HF_HOME           : Hugging Face cache directory
"""
from __future__ import annotations

import argparse
import io
import json
import os
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import snapshot_download
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from omni_docling_rag.compact_md import compact_markdown
from omni_docling_rag.metrics import compute_metrics, oracle_ndcg5_within_topk
from omni_docling_rag.reranker_jev import call_jev_strict, load_systemone_api_key

WEMM_URL = os.environ.get("WEMM_URL", "http://127.0.0.1:8789")
DATA_DIR = Path(os.environ.get("DATA_DIR", str(REPO_ROOT / "data" / "economics_v2")))
WORKER_SCRIPT = str(REPO_ROOT / "src" / "omni_docling_rag" / "docling_worker.py")


def l2_norm(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)
    return arr / np.maximum(np.linalg.norm(arr, axis=-1, keepdims=True), 1e-8)


def slide_chunks(text: str, win: int = 1000, overlap: int = 200, max_chunks: int = 18) -> list[str]:
    text = (text or "").strip()
    if not text:
        return [" "]
    if len(text) <= win:
        return [text]
    out, pos, step = [], 0, max(200, win - overlap)
    while pos < len(text) and len(out) < max_chunks:
        out.append(text[pos : pos + win])
        if pos + win >= len(text):
            break
        pos += step
    return out


def embed_texts(cli: httpx.Client, texts: list[str], batch_size: int = 32) -> np.ndarray:
    vecs = []
    for i in range(0, len(texts), batch_size):
        sub = [t if (t and t.strip()) else " " for t in texts[i : i + batch_size]]
        r = cli.post(f"{WEMM_URL}/v1/embeddings", json={"input": sub})
        r.raise_for_status()
        vecs.extend([d["embedding"] for d in r.json()["data"]])
    return l2_norm(np.asarray(vecs, dtype=np.float32))


def embed_omni(cli: httpx.Client, items: list[dict], batch_size: int = 4) -> np.ndarray:
    vecs = []
    for i in range(0, len(items), batch_size):
        r = cli.post(f"{WEMM_URL}/v1/embeddings/omni", json={"items": items[i : i + batch_size]})
        r.raise_for_status()
        vecs.extend([d["embedding"] for d in r.json()["data"]])
    return l2_norm(np.asarray(vecs, dtype=np.float32))


class LazyDoclingWorker:
    def __init__(self, model_tag: str = "2b"):
        self.model_tag = model_tag
        self.proc: subprocess.Popen | None = None

    def _start(self):
        if self.proc is not None and self.proc.poll() is None:
            return
        self.proc = subprocess.Popen(
            [sys.executable, "-u", WORKER_SCRIPT, "--model", self.model_tag, "--stdio"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=sys.stderr, text=True, bufsize=1,
        )
        hello = json.loads(self.proc.stdout.readline())
        if hello.get("event") != "ready":
            raise RuntimeError(f"Worker failed to start: {hello}")

    def parse_batch(self, image_paths: list[str], max_new_tokens: int = 4096) -> list[dict]:
        self._start()
        assert self.proc and self.proc.stdin and self.proc.stdout
        self.proc.stdin.write(json.dumps({"op": "parse_batch", "image_paths": image_paths, "max_new_tokens": max_new_tokens}) + "\n")
        self.proc.stdin.flush()
        res = json.loads(self.proc.stdout.readline())
        if not res.get("ok"):
            raise RuntimeError(res.get("error"))
        return res["items"]

    def close(self):
        if self.proc is not None and self.proc.poll() is None:
            try:
                assert self.proc.stdin
                self.proc.stdin.write(json.dumps({"op": "quit"}) + "\n")
                self.proc.stdin.flush()
                self.proc.wait(timeout=15)
            except Exception:
                self.proc.kill()
        self.proc = None


def materialize_dataset(data_dir: Path) -> dict[str, Any]:
    meta_path = data_dir / "dataset_meta.json"
    pages_dir = data_dir / "pages"
    pages_dir.mkdir(parents=True, exist_ok=True)
    if meta_path.is_file():
        return json.loads(meta_path.read_text(encoding="utf-8"))

    snap = Path(snapshot_download("vidore/economics_reports_v2", repo_type="dataset"))
    corpus_tbl = pq.read_table(snap / "corpus/test-00000-of-00001.parquet")
    queries_tbl = pq.read_table(snap / "queries/test-00000-of-00001.parquet")
    qrels_tbl = pq.read_table(snap / "qrels/test-00000-of-00001.parquet")

    corpus_list = []
    for i in range(corpus_tbl.num_rows):
        cid = int(corpus_tbl["corpus-id"][i].as_py())
        doc_id = str(corpus_tbl["doc-id"][i].as_py())
        img_obj = corpus_tbl["image"][i].as_py()
        raw = img_obj["bytes"] if isinstance(img_obj, dict) else img_obj
        im = Image.open(io.BytesIO(raw)).convert("RGB")
        w, h = im.size
        png = pages_dir / f"c{cid:04d}.png"
        if not png.is_file():
            im.save(png, format="PNG")
        corpus_list.append({
            "idx": i, "corpus_id": cid, "doc_id": doc_id, "png_path": str(png),
            "embed_w": 1008 if w > h else 784, "embed_h": 784 if w > h else 1008,
        })

    qd = queries_tbl.to_pydict()
    queries_list = [
        {"idx": i, "query_id": int(qd["query-id"][i]), "query": str(qd["query"][i]), "language": str(qd["language"][i])}
        for i in range(queries_tbl.num_rows)
    ]
    rd = qrels_tbl.to_pydict()
    qrels: dict[str, dict[str, float]] = defaultdict(dict)
    for qid, cid, sc in zip(rd["query-id"], rd["corpus-id"], rd["score"]):
        qrels[str(int(qid))][str(int(cid))] = max(float(sc), qrels[str(int(qid))].get(str(int(cid)), 0.0))

    meta = {"dataset": "vidore/economics_reports_v2", "corpus": corpus_list, "queries": queries_list, "qrels": dict(qrels)}
    meta_path.write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
    return meta


def main():
    ap = argparse.ArgumentParser(description="Run ViDoRe v2 Economics 3-Stage Benchmark")
    ap.add_argument("--data-dir", default=str(DATA_DIR))
    ap.add_argument("--model", default="2b", choices=["2b", "500m"])
    ap.add_argument("--top-k", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=6)
    ap.add_argument("--langs", default="all", help="Comma-separated languages or 'all'")
    ap.add_argument("--skip-s3", action="store_true")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    meta = materialize_dataset(data_dir)
    corpus, queries = meta["corpus"], meta["queries"]
    qrels = {int(q): {int(c): float(s) for c, s in m.items()} for q, m in meta["qrels"].items()}
    langs = ["english", "french", "spanish", "german"] if args.langs == "all" else [x.strip() for x in args.langs.split(",")]

    # Stage 1: OCR-free visual embeddings
    p_emb_file, q_emb_file = data_dir / "stage1_page_embs.npy", data_dir / "stage1_query_embs.npy"
    with httpx.Client(timeout=180.0) as cli:
        if p_emb_file.is_file():
            page_embs = np.load(p_emb_file).astype(np.float32)
        else:
            items = [{"image_path": c["png_path"], "text": "", "width": c["embed_w"], "height": c["embed_h"]} for c in corpus]
            page_embs = embed_omni(cli, items, batch_size=4)
            np.save(p_emb_file, page_embs)
        if q_emb_file.is_file():
            query_embs = np.load(q_emb_file).astype(np.float32)
        else:
            query_embs = embed_texts(cli, [q["query"] for q in queries], batch_size=32)
            np.save(q_emb_file, query_embs)

    cids = [c["corpus_id"] for c in corpus]
    cid_to_row = {c["corpus_id"]: c for c in corpus}
    sims = query_embs @ page_embs.T
    target_q = [q for q in queries if q["language"] in langs]
    ranked_s1 = {q["query_id"]: [cids[int(j)] for j in np.argsort(-sims[q["idx"]])] for q in target_q}
    qids_sel = [q["query_id"] for q in target_q]
    m_s1 = compute_metrics(ranked_s1, qrels, qids_sel)
    print(f"[Stage 1 Visual] nDCG@5={m_s1['nDCG@5']:.4f} | P@1={m_s1['P@1']*100:.1f}% | Oracle@{args.top_k}={oracle_ndcg5_within_topk(ranked_s1, qrels, qids_sel, args.top_k):.4f}")

    # Stage 2: On-demand Granite-Docling V2 batched parsing (sorted by PNG byte size for balanced decoding)
    s2_dir = data_dir / "stage2_cache" / args.model
    s2_dir.mkdir(parents=True, exist_ok=True)
    needed = sorted({cid for qid in qids_sel for cid in ranked_s1[qid][: args.top_k]})
    uncached = [cid for cid in needed if not (s2_dir / f"c{cid:04d}.npz").is_file()]
    uncached.sort(key=lambda cid: Path(cid_to_row[cid]["png_path"]).stat().st_size)
    print(f"[Stage 2 On-Demand] unique={len(needed)}/{len(corpus)} (saves {(1-len(needed)/len(corpus))*100:.1f}% OCR) | to_parse={len(uncached)}")

    if uncached:
        worker = LazyDoclingWorker(args.model)
        try:
            with httpx.Client(timeout=180.0) as cli:
                for i in range(0, len(uncached), args.batch_size):
                    b_cids = uncached[i : i + args.batch_size]
                    b_res = worker.parse_batch([cid_to_row[c]["png_path"] for c in b_cids])
                    omni_items, dl_lists, md_lists = [], [], []
                    for cid, res in zip(b_cids, b_res):
                        crow = cid_to_row[cid]
                        dl, md = res["doclang"], res["markdown"] or res["doclang"]
                        omni_items.append({"image_path": crow["png_path"], "text": md[:1200], "width": crow["embed_w"], "height": crow["embed_h"]})
                        dl_lists.append(slide_chunks(dl))
                        md_lists.append(slide_chunks(md))
                    joints = embed_omni(cli, omni_items, batch_size=min(4, len(omni_items)))
                    flat_vecs = embed_texts(cli, [t for ch in dl_lists for t in ch] + [t for ch in md_lists for t in ch])
                    off_dl = 0
                    dl_vs = []
                    for ch in dl_lists:
                        dl_vs.append(flat_vecs[off_dl : off_dl + len(ch)]); off_dl += len(ch)
                    md_vs = []
                    for ch in md_lists:
                        md_vs.append(flat_vecs[off_dl : off_dl + len(ch)]); off_dl += len(ch)
                    for bi, (cid, res) in enumerate(zip(b_cids, b_res)):
                        dl, md = res["doclang"], res["markdown"] or res["doclang"]
                        (s2_dir / f"c{cid:04d}.doclang").write_text(dl, encoding="utf-8")
                        (s2_dir / f"c{cid:04d}.md").write_text(md, encoding="utf-8")
                        np.savez_compressed(s2_dir / f"c{cid:04d}.npz", joint_emb=joints[bi].astype(np.float16), dl_vecs=dl_vs[bi].astype(np.float16), md_vecs=md_vs[bi].astype(np.float16))
        finally:
            worker.close()

    if args.skip_s3:
        return

    api_key = load_systemone_api_key()
    if not api_key:
        print("SYSTEMONE_API_KEY not set; skipping Stage 3.")
        return

    proxy = os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy") or None
    ranked_s3 = {}
    with httpx.Client(proxy=proxy, timeout=25.0, http2=False) as hc:
        for q in target_q:
            qid = q["query_id"]
            tk = ranked_s1[qid][: args.top_k]
            cands = [(c, cid_to_row[c]["doc_id"], compact_markdown((s2_dir / f"c{c:04d}.md").read_text(encoding="utf-8"), 6500, q["query"])) for c in tk]
            res, _, _ = call_jev_strict(hc, api_key, q["query"], cands)
            scores = res["scores"] if res else [0.5] * len(tk)
            ordered = [tk[i] for i in sorted(range(len(tk)), key=lambda i: -scores[i])]
            ranked_s3[qid] = ordered + ranked_s1[qid][args.top_k :]
    m_s3 = compute_metrics(ranked_s3, qrels, qids_sel)
    print(f"[Stage 3 jev-1.14] nDCG@5={m_s3['nDCG@5']:.4f} | MRR@10={m_s3['MRR@10']:.4f} | P@1={m_s3['P@1']*100:.1f}%")


if __name__ == "__main__":
    main()
