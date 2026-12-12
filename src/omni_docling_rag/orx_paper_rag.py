"""OpenResearch (`orx`) x Omni-Docling-RAG: End-to-End Academic Paper Search Engine.

Combines:
  Stage 0 : `orx discover` (alphaXiv semantic + BM25) & `orx alphaxiv library` + local PDFs
  Stage 1 : WeMM-Embedding-Omni-0.9B OCR-free visual page indexing (~220ms/p, 0.9 MB / 450p)
  Stage 2 : Lazy on-demand Granite-Docling V2 (2B/500M) batched parsing with VRAM auto-sizing,
            strict DocLang XML -> LaTeX formulas + OTSL tables + 512x512 bboxes (cached on disk)
  Stage 3 : Interleaved single-wave parallel `jev-1.14` cross-reranking with compacted Markdown
            (<=6,500 chars/page) + 0.10 Stage-1 continuous tie-breaker (0 local VRAM online)
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
import re
import sqlite3
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from .bm25 import SimpleBM25, z_norm_rows
from .compact_md import compact_markdown
from .reranker_jev import (
    DEFAULT_SYSTEMONE_URL,
    load_systemone_api_key,
)

WEMM_URL = os.environ.get("WEMM_URL", "http://127.0.0.1:8789")
WORKER_SCRIPT = str(Path(__file__).with_name("docling_worker.py"))
IMG_W, IMG_H = 784, 1008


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


def extract_json_payload(stdout: str) -> Any:
    """Parse JSON array/object from `orx` output even if CLI prints an update warning first."""
    s = stdout.strip()
    if not s:
        return []
    first_arr = s.find("[")
    first_obj = s.find("{")
    starts = [x for x in (first_arr, first_obj) if x >= 0]
    if not starts:
        return []
    start = min(starts)
    end = s.rfind("]") if s[start] == "[" else s.rfind("}")
    if end < start:
        return []
    return json.loads(s[start : end + 1])


def detect_safe_batch_size(model_tag: str = "2b", requested: int | None = None) -> int:
    """Pick a CUDA batch size safely matching currently free RTX GPU VRAM."""
    if requested is not None and requested > 0:
        return requested
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True, timeout=5,
        ).stdout.strip().splitlines()
        free_gb = float(out[0].strip()) / 1024.0
    except Exception:
        return 2
    if model_tag == "500m":
        return 6 if free_gb >= 4.0 else (3 if free_gb >= 2.5 else 1)
    # 2B: ~4.1GB static, +0.55GB per batch item
    if free_gb >= 9.5:
        return 6
    if free_gb >= 7.5:
        return 4
    if free_gb >= 6.2:
        return 2
    return 1


def normalize_arxiv_id(raw: str) -> str | None:
    """Extract canonical arXiv id like `2611.39288` or `2405.12345v2` from id or URL."""
    s = raw.strip()
    m = re.search(r"(\d{4}\.\d{4,5}(?:v\d+)?)", s)
    return m.group(1) if m else None


def run_orx_discover(
    query: str,
    *,
    limit: int = 8,
    published_after: str | None = None,
    prioritize: str = "default",
) -> list[dict[str, Any]]:
    """Run `orx discover embedding` + `orx discover keyword` in parallel and RRF-merge top papers."""
    def _call(subcmd: str) -> list[dict[str, Any]]:
        cmd = ["orx", "discover", subcmd, query, "--limit", str(limit), "--prioritize", prioritize, "--no-telemetry"]
        if published_after:
            cmd.extend(["--published-after", published_after])
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=45)
        if res.returncode != 0:
            return []
        data = extract_json_payload(res.stdout)
        return data if isinstance(data, list) else []

    with ThreadPoolExecutor(max_workers=2) as pool:
        f_emb = pool.submit(_call, "embedding")
        f_kw = pool.submit(_call, "keyword")
        emb_hits = f_emb.result()
        kw_hits = f_kw.result()

    # Reciprocal Rank Fusion over paper IDs
    rrf: dict[str, float] = {}
    meta_by_id: dict[str, dict[str, Any]] = {}
    for weight, hits, src_tag in [(1.15, emb_hits, "embedding"), (1.0, kw_hits, "keyword")]:
        for rank, item in enumerate(hits, 1):
            aid = normalize_arxiv_id(str(item.get("id", "")))
            if not aid:
                continue
            rrf[aid] = rrf.get(aid, 0.0) + weight / (20.0 + rank)
            if aid not in meta_by_id:
                meta_by_id[aid] = {
                    "arxiv_id": aid,
                    "title": str(item.get("title") or aid).strip(),
                    "abstract": str(item.get("abstract") or "").strip(),
                    "published_at": str(item.get("publicationDate") or ""),
                    "votes": int(item.get("votes") or 0),
                    "matched_via": [src_tag],
                }
            elif src_tag not in meta_by_id[aid]["matched_via"]:
                meta_by_id[aid]["matched_via"].append(src_tag)

    ranked_ids = sorted(rrf.keys(), key=lambda x: -rrf[x])
    out = []
    for aid in ranked_ids:
        rec = dict(meta_by_id[aid])
        rec["rrf_score"] = round(rrf[aid], 5)
        out.append(rec)
    return out


def fetch_orx_alphaxiv_library(folder_filter: str | None = None) -> list[dict[str, Any]]:
    """Read folders and papers from the user's logged-in `orx alphaxiv library --json`."""
    res = subprocess.run(["orx", "alphaxiv", "library", "--json", "--no-telemetry"], capture_output=True, text=True, timeout=45)
    if res.returncode != 0:
        raise RuntimeError(f"orx alphaxiv library failed: {res.stderr.strip() or res.stdout.strip()}")
    folders = extract_json_payload(res.stdout)
    if not isinstance(folders, list):
        return []
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for fld in folders:
        fname = str(fld.get("name") or "default").strip()
        if folder_filter and folder_filter.lower() not in fname.lower():
            continue
        for p in fld.get("papers") or []:
            aid = normalize_arxiv_id(str(p.get("universalId") or p.get("url") or ""))
            if not aid or aid in seen:
                continue
            seen.add(aid)
            out.append({
                "arxiv_id": aid,
                "title": str(p.get("title") or aid).strip(),
                "folder": fname,
                "authors": p.get("authors") or [],
                "published_at": str(p.get("publishedAt") or ""),
                "url": str(p.get("url") or f"https://www.alphaxiv.org/abs/{aid}"),
            })
    return out


def download_arxiv_pdf(arxiv_id: str, pdfs_dir: Path, proxy: str | None = None) -> Path:
    """Download arXiv PDF once and cache permanently on disk."""
    pdfs_dir.mkdir(parents=True, exist_ok=True)
    safe = arxiv_id.replace("/", "_")
    dest = pdfs_dir / f"{safe}.pdf"
    if dest.is_file() and dest.stat().st_size > 10_000:
        return dest
    proxy_url = proxy if proxy is not None else (os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy") or None)
    urls = [
        f"https://arxiv.org/pdf/{arxiv_id}.pdf",
        f"https://export.arxiv.org/pdf/{arxiv_id}.pdf",
    ]
    last_err = ""
    with httpx.Client(proxy=proxy_url, timeout=60.0, follow_redirects=True, headers={"User-Agent": "omni-docling-rag/1.0"}) as cli:
        for url in urls:
            try:
                r = cli.get(url)
                if r.status_code == 200 and r.content[:4] == b"%PDF":
                    tmp = dest.with_suffix(".pdf.tmp")
                    tmp.write_bytes(r.content)
                    tmp.replace(dest)
                    return dest
                last_err = f"HTTP {r.status_code} ({url})"
            except Exception as e:
                last_err = f"{type(e).__name__}: {e}"
    raise RuntimeError(f"Failed to download arXiv PDF {arxiv_id}: {last_err}")


def call_jev_academic_strict(
    cli: httpx.Client,
    api_key: str,
    query: str,
    cand_docs: list[tuple[str, str, str]],  # (page_key, paper_title, compacted_md)
    *,
    model: str = "jev-1.14",
    endpoint: str = DEFAULT_SYSTEMONE_URL,
) -> tuple[dict[str, Any] | None, float, str]:
    """Academic-paper tuned 1-shot strict1 System-One jev-1.14 reranker."""
    lines = [f"[{i}] (page={pkey} | paper={title[:90]})\n{md}" for i, (pkey, title, md) in enumerate(cand_docs)]
    state = (
        f"Query: {query}\n\n"
        "You are an expert research paper retrieval judge evaluating candidate pages (parsed into Markdown/LaTeX) "
        "from academic papers. The Query may be in English or Chinese while papers are typically in English. "
        "CRITICAL RULES:\n"
        "1. References/Bibliography lists, Table of Contents, Acknowledgments, or Cover-only pages do NOT answer technical queries (score near 0).\n"
        "2. Prioritize the exact page(s) containing the specific mathematical formula, algorithm, architecture diagram description, "
        "ablation table, or concrete experimental metric requested by the Query (not just a vague intro mention).\n"
        "3. Multiple pages across one or more papers can be relevant if they provide distinct substantive evidence.\n\n"
        "Candidates:\n" + "\n\n".join(lines)
    )
    qs = {
        f"f{i}": {
            "type": "noul",
            "instructions": (
                f"Does Candidate [{i}] directly and substantively contain the specific method, formula, table, figure, "
                f"or experimental evidence answering the Query (excluding References/TOC or vague passing mentions)?"
            ),
        }
        for i in range(len(cand_docs))
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "x-opencode-session": "orx-omni-docling-rag",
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


class LazyDoclingWorkerClient:
    def __init__(self, model_tag: str = "2b", local_only: bool = True):
        self.model_tag = model_tag
        self.local_only = local_only
        self.proc: subprocess.Popen | None = None
        self.load_sec = 0.0
        self.static_vram_gb = 0.0

    def _ensure_started(self):
        if self.proc is not None and self.proc.poll() is None:
            return
        env = os.environ.copy()
        env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        cmd = [sys.executable, "-u", WORKER_SCRIPT, "--model", self.model_tag, "--stdio"]
        if self.local_only:
            cmd.append("--local-only")
        self.proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=sys.stderr, text=True, bufsize=1, env=env
        )
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("Stage-2 Docling worker exited before ready")
        info = json.loads(line)
        if info.get("event") != "ready":
            raise RuntimeError(f"Unexpected worker hello: {info}")
        self.load_sec = float(info.get("load_sec", 0.0))
        self.static_vram_gb = float(info.get("static_vram_gb", 0.0))

    def parse_batch(self, image_paths: list[str], mode: str = "full", max_new_tokens: int = 4096) -> list[dict]:
        self._ensure_started()
        assert self.proc and self.proc.stdin and self.proc.stdout
        self.proc.stdin.write(json.dumps({
            "op": "parse_batch",
            "image_paths": image_paths,
            "mode": mode,
            "max_new_tokens": max_new_tokens,
        }) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("Stage-2 worker closed unexpectedly")
        res = json.loads(line)
        if not res.get("ok"):
            raise RuntimeError(f"Stage-2 error: {res.get('error')}")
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


class OrxPaperRAG:
    """Persistent SQLite + NumPy + On-Demand Docling V2 paper search index integrated with `orx`."""

    def __init__(self, data_root: Path):
        self.root = Path(data_root)
        self.pdfs_dir = self.root / "pdfs"
        self.pages_dir = self.root / "pages"
        self.s2_dir = self.root / "stage2_cache"
        self.s2_emb_dir = self.root / "stage2_embs"
        self.db_path = self.root / "index.sqlite"
        self.s1_emb_path = self.root / "stage1_embs.npy"
        for d in (self.root, self.pdfs_dir, self.pages_dir, self.s2_dir, self.s2_emb_dir):
            d.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path))
        self.conn.row_factory = sqlite3.Row
        self._init_db()
        self.http = httpx.Client(timeout=180.0)

    def _init_db(self):
        self.conn.executescript("""
            CREATE TABLE IF NOT EXISTS papers (
                paper_id TEXT PRIMARY KEY,
                arxiv_id TEXT,
                title TEXT,
                folder TEXT,
                source_url TEXT,
                pdf_path TEXT UNIQUE,
                num_pages INTEGER,
                mtime REAL,
                indexed_at REAL
            );
            CREATE TABLE IF NOT EXISTS pages (
                page_key TEXT PRIMARY KEY,
                paper_id TEXT,
                page_no INTEGER,
                png_path TEXT,
                emb_idx INTEGER
            );
            CREATE TABLE IF NOT EXISTS stage2_cache (
                cache_key TEXT PRIMARY KEY,
                page_key TEXT,
                model_tag TEXT,
                prompt_mode TEXT,
                doclang_path TEXT,
                md_path TEXT,
                elements_path TEXT,
                emb_path TEXT,
                parse_sec REAL,
                out_tokens INTEGER,
                deser_strict INTEGER,
                parsed_at REAL
            );
        """)
        self.conn.commit()

    def close(self):
        self.http.close()
        self.conn.close()

    def _embed_texts(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        vecs = []
        for i in range(0, len(texts), batch_size):
            sub = [t if (t and t.strip()) else " " for t in texts[i : i + batch_size]]
            r = self.http.post(f"{WEMM_URL}/v1/embeddings", json={"input": sub})
            r.raise_for_status()
            vecs.extend([d["embedding"] for d in r.json()["data"]])
        return l2_norm(np.asarray(vecs, dtype=np.float32))

    def _embed_omni(self, items: list[dict], batch_size: int = 4) -> np.ndarray:
        vecs = []
        for i in range(0, len(items), batch_size):
            r = self.http.post(f"{WEMM_URL}/v1/embeddings/omni", json={"items": items[i : i + batch_size]})
            r.raise_for_status()
            vecs.extend([d["embedding"] for d in r.json()["data"]])
        return l2_norm(np.asarray(vecs, dtype=np.float32))

    def _load_s1_embs(self) -> np.ndarray:
        if not self.s1_emb_path.is_file():
            return np.zeros((0, 1024), dtype=np.float32)
        return np.load(self.s1_emb_path).astype(np.float32)

    @staticmethod
    def _pdf_num_pages(pdf_path: Path) -> int:
        out = subprocess.run(["pdfinfo", str(pdf_path)], capture_output=True, text=True, check=True).stdout
        m = re.search(r"Pages:\s+(\d+)", out)
        if not m:
            raise RuntimeError(f"Cannot determine page count for {pdf_path}")
        return int(m.group(1))

    @staticmethod
    def _make_paper_id(pdf_path: Path, arxiv_id: str | None = None) -> str:
        if arxiv_id:
            return f"arxiv_{arxiv_id.replace('.', '_')}"
        stem = re.sub(r"[^A-Za-z0-9\u4e00-\u9fff_-]+", "_", pdf_path.stem).strip("_")[:36]
        h = hashlib.sha1(str(pdf_path.resolve()).encode()).hexdigest()[:6]
        return f"{stem}_{h}"

    def ingest_pdf(
        self,
        pdf_path: Path,
        *,
        arxiv_id: str | None = None,
        title: str | None = None,
        folder: str = "local",
        source_url: str = "",
        dpi: int = 144,
    ) -> dict[str, Any]:
        pdf = pdf_path.resolve()
        if not pdf.is_file():
            raise FileNotFoundError(pdf)
        mtime = pdf.stat().st_mtime
        row = self.conn.execute("SELECT * FROM papers WHERE pdf_path=?", (str(pdf),)).fetchone()
        if row and abs(row["mtime"] - mtime) < 1e-3:
            # Update metadata if better title/folder arrived
            if (title and row["title"] != title) or (folder != "local" and row["folder"] != folder):
                self.conn.execute(
                    "UPDATE papers SET title=?, folder=?, source_url=? WHERE paper_id=?",
                    (title or row["title"], folder if folder != "local" else row["folder"], source_url or row["source_url"], row["paper_id"]),
                )
                self.conn.commit()
            return {"paper_id": row["paper_id"], "title": title or row["title"], "status": "cached", "num_pages": row["num_pages"]}

        pid = self._make_paper_id(pdf, arxiv_id=arxiv_id)
        num_pages = self._pdf_num_pages(pdf)
        pdir = self.pages_dir / pid
        pdir.mkdir(parents=True, exist_ok=True)

        t_r0 = time.perf_counter()
        def _render(pno: int) -> tuple[int, Path]:
            prefix = pdir / f"p{pno:03d}"
            png = prefix.with_suffix(".png")
            if not png.is_file():
                subprocess.run(
                    ["pdftoppm", "-png", "-r", str(dpi), "-f", str(pno), "-l", str(pno), "-singlefile", str(pdf), str(prefix)],
                    check=True, stderr=subprocess.DEVNULL,
                )
            return pno, png

        with ThreadPoolExecutor(max_workers=6) as pool:
            rendered = sorted(pool.map(_render, range(1, num_pages + 1)), key=lambda x: x[0])
        render_sec = round(time.perf_counter() - t_r0, 2)

        t_e0 = time.perf_counter()
        items = [{"image_path": str(png), "text": "", "width": IMG_W, "height": IMG_H} for _, png in rendered]
        new_embs = self._embed_omni(items, batch_size=4)
        embed_sec = round(time.perf_counter() - t_e0, 2)

        cur = self._load_s1_embs()
        start_idx = int(cur.shape[0])
        merged = np.vstack([cur, new_embs]).astype(np.float16) if start_idx > 0 else new_embs.astype(np.float16)
        np.save(self.s1_emb_path, merged)

        self.conn.execute(
            """INSERT OR REPLACE INTO papers(paper_id, arxiv_id, title, folder, source_url, pdf_path, num_pages, mtime, indexed_at)
               VALUES (?,?,?,?,?,?,?,?,?)""",
            (pid, arxiv_id or "", title or pdf.stem, folder, source_url, str(pdf), num_pages, mtime, time.time()),
        )
        for off, (pno, png) in enumerate(rendered):
            self.conn.execute(
                "INSERT OR REPLACE INTO pages(page_key, paper_id, page_no, png_path, emb_idx) VALUES (?,?,?,?,?)",
                (f"{pid}:p{pno:03d}", pid, pno, str(png), start_idx + off),
            )
        self.conn.commit()
        return {
            "paper_id": pid,
            "arxiv_id": arxiv_id or "",
            "title": title or pdf.stem,
            "status": "indexed",
            "num_pages": num_pages,
            "render_sec": render_sec,
            "embed_sec": embed_sec,
        }

    def ingest_arxiv(self, arxiv_id: str, *, title: str | None = None, folder: str = "alphaxiv", source_url: str = "") -> dict[str, Any]:
        aid = normalize_arxiv_id(arxiv_id)
        if not aid:
            raise ValueError(f"Invalid arXiv id: {arxiv_id}")
        pdf = download_arxiv_pdf(aid, self.pdfs_dir)
        url = source_url or f"https://www.alphaxiv.org/abs/{aid}"
        return self.ingest_pdf(pdf, arxiv_id=aid, title=title or aid, folder=folder, source_url=url)

    def ensure_stage2_pages(
        self,
        page_rows: list[sqlite3.Row],
        *,
        model_tag: str = "2b",
        mode: str = "full",
        batch_size: int | None = None,
    ) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
        results: dict[str, dict[str, Any]] = {}
        uncached_rows: list[sqlite3.Row] = []

        for r in page_rows:
            pkey = r["page_key"]
            ckey = f"{pkey}__{model_tag}__{mode}".replace(":", "_")
            cached = self.conn.execute("SELECT * FROM stage2_cache WHERE cache_key=?", (ckey,)).fetchone()
            if cached and Path(cached["emb_path"]).is_file() and Path(cached["md_path"]).is_file():
                results[pkey] = {
                    "cache_hit": True,
                    "doclang": Path(cached["doclang_path"]).read_text(encoding="utf-8"),
                    "md": Path(cached["md_path"]).read_text(encoding="utf-8"),
                    "elements": json.loads(Path(cached["elements_path"]).read_text(encoding="utf-8")),
                    "embs": dict(np.load(cached["emb_path"])),
                }
            else:
                uncached_rows.append(r)

        stats = {
            "total_candidates": len(page_rows),
            "cache_hits": len(page_rows) - len(uncached_rows),
            "parsed_now": len(uncached_rows),
            "parse_wall_sec": 0.0,
            "batch_size": 0,
        }
        if not uncached_rows:
            return results, stats

        # Sort by PNG byte size for length-balanced batched decoding
        uncached_rows.sort(key=lambda r: Path(r["png_path"]).stat().st_size)
        bs = detect_safe_batch_size(model_tag, requested=batch_size)
        stats["batch_size"] = bs
        worker = LazyDoclingWorkerClient(model_tag=model_tag, local_only=True)
        t0 = time.perf_counter()
        try:
            for start in range(0, len(uncached_rows), bs):
                batch_rows = uncached_rows[start : start + bs]
                batch_res = worker.parse_batch([r["png_path"] for r in batch_rows], mode=mode, max_new_tokens=4096)

                omni_items, dl_lists, md_lists = [], [], []
                for r, parsed in zip(batch_rows, batch_res):
                    dl = parsed["doclang"]
                    md = parsed["markdown"] or dl
                    omni_items.append({"image_path": r["png_path"], "text": md[:1200], "width": IMG_W, "height": IMG_H})
                    dl_lists.append(slide_chunks(dl))
                    md_lists.append(slide_chunks(md))
                joints = self._embed_omni(omni_items, batch_size=min(4, len(omni_items)))
                flat_vecs = self._embed_texts([t for ch in dl_lists for t in ch] + [t for ch in md_lists for t in ch])
                off = 0
                dl_vs, md_vs = [], []
                for ch in dl_lists:
                    dl_vs.append(flat_vecs[off : off + len(ch)]); off += len(ch)
                for ch in md_lists:
                    md_vs.append(flat_vecs[off : off + len(ch)]); off += len(ch)

                for bi, (r, parsed) in enumerate(zip(batch_rows, batch_res)):
                    pkey = r["page_key"]
                    ckey = f"{pkey}__{model_tag}__{mode}".replace(":", "_")
                    dl = parsed["doclang"]
                    md = parsed["markdown"] or dl
                    els = parsed["elements"]

                    dl_p = self.s2_dir / f"{ckey}.doclang"
                    md_p = self.s2_dir / f"{ckey}.md"
                    el_p = self.s2_dir / f"{ckey}.elements.json"
                    emb_p = self.s2_emb_dir / f"{ckey}.npz"

                    dl_p.write_text(dl, encoding="utf-8")
                    md_p.write_text(md, encoding="utf-8")
                    el_p.write_text(json.dumps(els, ensure_ascii=False, indent=1), encoding="utf-8")
                    np.savez_compressed(
                        emb_p,
                        joint_emb=joints[bi].astype(np.float16),
                        dl_vecs=dl_vs[bi].astype(np.float16),
                        md_vecs=md_vs[bi].astype(np.float16),
                    )
                    self.conn.execute(
                        """INSERT OR REPLACE INTO stage2_cache
                           (cache_key, page_key, model_tag, prompt_mode, doclang_path, md_path, elements_path, emb_path,
                            parse_sec, out_tokens, deser_strict, parsed_at)
                           VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
                        (ckey, pkey, model_tag, mode, str(dl_p), str(md_p), str(el_p), str(emb_p),
                         parsed["parse_sec"], parsed["out_tokens"], int(parsed["deser_strict"]), time.time()),
                    )
                    self.conn.commit()
                    results[pkey] = {
                        "cache_hit": False,
                        "doclang": dl,
                        "md": md,
                        "elements": els,
                        "embs": {"joint_emb": joints[bi], "dl_vecs": dl_vs[bi], "md_vecs": md_vs[bi]},
                    }
        finally:
            worker.close()
        stats["parse_wall_sec"] = round(time.perf_counter() - t0, 2)
        return results, stats

    def query(
        self,
        question: str,
        *,
        top_k: int = 10,
        return_k: int = 5,
        model_tag: str = "2b",
        mode: str = "full",
        use_jev: bool = True,
        hybrid: bool = False,
        paper_ids: list[str] | None = None,
        folder: str | None = None,
        batch_size: int | None = None,
        tiebreak: float = 0.10,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        s1_embs = self._load_s1_embs()
        sql = """
            SELECT pg.*, pa.title, pa.arxiv_id, pa.folder, pa.source_url
            FROM pages pg JOIN papers pa ON pg.paper_id = pa.paper_id
        """
        clauses, params = [], []
        if paper_ids:
            clauses.append(f"pg.paper_id IN ({','.join('?' for _ in paper_ids)})")
            params.extend(paper_ids)
        if folder:
            clauses.append("LOWER(pa.folder) LIKE ?")
            params.append(f"%{folder.lower()}%")
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY pg.emb_idx ASC"
        rows = self.conn.execute(sql, params).fetchall()
        if not rows:
            raise RuntimeError("No indexed pages match scope. Run `orx-rag ingest`, `sync-alphaxiv`, or `discover` first.")

        q_emb = self._embed_texts([question])[0]
        idxs = [int(r["emb_idx"]) for r in rows]
        vis_sims = s1_embs[idxs] @ q_emb  # (N_scoped,)
        s1_scores = vis_sims.copy()

        # Optional hybrid Stage-1 over pages that already have cached Stage-2 Markdown + BM25
        hybrid_active_pages = 0
        if hybrid:
            cached_md = {}
            sim_md = np.full_like(vis_sims, np.nan)
            for i, r in enumerate(rows):
                ckey = f"{r['page_key']}__{model_tag}__full".replace(":", "_")
                c = self.conn.execute("SELECT md_path, emb_path FROM stage2_cache WHERE cache_key=?", (ckey,)).fetchone()
                if c and Path(c["emb_path"]).is_file():
                    d = np.load(c["emb_path"])
                    sim_md[i] = float(np.max(q_emb @ d["md_vecs"].astype(np.float32).T))
                    cached_md[i] = compact_markdown(Path(c["md_path"]).read_text(encoding="utf-8"), max_chars=20000)
                    hybrid_active_pages += 1
            if hybrid_active_pages >= min(10, len(rows)):
                zv = z_norm_rows(vis_sims[None, :])[0]
                valid = ~np.isnan(sim_md)
                zm = np.zeros_like(zv)
                if valid.sum() > 1:
                    zm[valid] = (sim_md[valid] - np.mean(sim_md[valid])) / max(float(np.std(sim_md[valid])), 1e-6)
                bm_docs = [cached_md.get(i, "") for i in range(len(rows))]
                bm_sc = SimpleBM25(bm_docs).score_query(question)
                bm_gate = float(np.clip((float(np.max(bm_sc)) - 4.0) / 10.0, 0.0, 1.0))
                zb = z_norm_rows(bm_sc[None, :])[0] if float(np.std(bm_sc)) > 1e-6 else np.zeros_like(zv)
                s1_scores = 0.50 * zv + 0.35 * zm + (0.15 * bm_gate) * zb

        eff_k = min(top_k, len(rows))
        top_local = np.argsort(-s1_scores)[:eff_k]
        cand_rows = [rows[int(i)] for i in top_local]
        cand_s1 = [float(s1_scores[int(i)]) for i in top_local]
        cand_vis = [float(vis_sims[int(i)]) for i in top_local]
        s1_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        # Stage 2: Lazy on-demand Granite-Docling V2 parse on Top-K candidates
        s2_map, s2_stats = self.ensure_stage2_pages(cand_rows, model_tag=model_tag, mode=mode, batch_size=batch_size)

        # Stage-2 embedding scores
        s2_fusion = []
        for r, sv in zip(cand_rows, cand_vis):
            em = s2_map[r["page_key"]]["embs"]
            sj = float(q_emb @ em["joint_emb"].astype(np.float32))
            sd = float(np.max(q_emb @ em["dl_vecs"].astype(np.float32).T))
            sm = float(np.max(q_emb @ em["md_vecs"].astype(np.float32).T))
            # Academic papers: keep balanced fusion of visual + joint + DocLang + Markdown
            s2_fusion.append(0.25 * sv + 0.25 * sj + 0.30 * sd + 0.20 * sm)

        # Stage 3: Single-Wave Interleaved Parallel `jev-1.14` (RSI-3 winning strategy!)
        jev_meta = {"used": False, "wall_ms": 0.0, "in_tokens": 0, "out_tokens": 0, "list_cost_usd": 0.0}
        jev_scores: list[float | None] = [None] * eff_k
        api_key = load_systemone_api_key() if use_jev else ""
        if use_jev and api_key:
            n_groups = 1 if eff_k <= 12 else (2 if eff_k <= 22 else 3)
            proxy_url = os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy") or None
            indexed_cands = list(range(eff_k))
            groups = [indexed_cands[g::n_groups] for g in range(n_groups)]

            def _run_grp(grp_idxs: list[int]) -> tuple[list[int], dict[str, Any] | None]:
                docs = [
                    (
                        cand_rows[i]["page_key"],
                        cand_rows[i]["title"],
                        compact_markdown(s2_map[cand_rows[i]["page_key"]]["md"], max_chars=6500, query=question),
                    )
                    for i in grp_idxs
                ]
                with httpx.Client(proxy=proxy_url, timeout=25.0, http2=False) as hc:
                    res, _, _ = call_jev_academic_strict(hc, api_key, question, docs)
                    if res is None:
                        docs_sm = [
                            (cand_rows[i]["page_key"], cand_rows[i]["title"], compact_markdown(s2_map[cand_rows[i]["page_key"]]["md"], max_chars=4200, query=question))
                            for i in grp_idxs
                        ]
                        res, _, _ = call_jev_academic_strict(hc, api_key, question, docs_sm)
                    return grp_idxs, res

            tj0 = time.perf_counter()
            with ThreadPoolExecutor(max_workers=n_groups) as pool:
                grp_out = list(pool.map(_run_grp, groups))
            jev_meta["wall_ms"] = round((time.perf_counter() - tj0) * 1000.0, 1)
            ok_all = all(res is not None for _, res in grp_out)
            if ok_all:
                jev_meta["used"] = True
                for g_idxs, res in grp_out:
                    assert res is not None
                    jev_meta["in_tokens"] += res["in_tok"]
                    jev_meta["out_tokens"] += res["out_tok"]
                    jev_meta["list_cost_usd"] = round(jev_meta["list_cost_usd"] + res["list_cost"], 6)
                    for idx_i, sc in zip(g_idxs, res["scores"]):
                        jev_scores[idx_i] = float(sc)

        # Combine final score: 0.90 * jev + 0.10 * norm(s2_fusion) (or pure s2_fusion if jev disabled)
        base_arr = np.asarray(s2_fusion, dtype=np.float32)
        b_span = max(float(base_arr.max() - base_arr.min()), 1e-4) if eff_k > 1 else 1.0
        base_norm = (base_arr - float(base_arr.min())) / b_span

        ranked_items = []
        for i, r in enumerate(cand_rows):
            pkey = r["page_key"]
            jp = jev_scores[i]
            final_sc = ((1.0 - tiebreak) * jp + tiebreak * float(base_norm[i])) if jp is not None else float(s2_fusion[i])
            els = s2_map[pkey]["elements"]
            formulas = [e for e in els if e.get("has_formula")][:3]
            tables = [e for e in els if e.get("has_table")][:2]
            ranked_items.append({
                "page_key": pkey,
                "paper_id": r["paper_id"],
                "arxiv_id": r["arxiv_id"],
                "title": r["title"],
                "folder": r["folder"],
                "source_url": r["source_url"],
                "page_no": int(r["page_no"]),
                "png_path": r["png_path"],
                "final_score": round(final_sc, 4),
                "jev_score": round(jp, 4) if jp is not None else None,
                "s2_fusion": round(float(s2_fusion[i]), 4),
                "s1_visual": round(float(cand_vis[i]), 4),
                "formulas": [{"bbox": f.get("bbox"), "text": f.get("text", "")[:260]} for f in formulas],
                "tables": [{"bbox": t.get("bbox"), "text": t.get("text", "")[:320]} for t in tables],
                "md_preview": compact_markdown(s2_map[pkey]["md"], max_chars=700, query=question),
            })

        ranked_items.sort(key=lambda x: -x["final_score"])
        return {
            "question": question,
            "scoped_pages": len(rows),
            "top_k": eff_k,
            "mode": mode,
            "stage1_ms": s1_ms,
            "hybrid_cached_pages": hybrid_active_pages,
            "stage2": s2_stats,
            "stage3_jev": jev_meta,
            "hits": ranked_items[:return_k],
        }

    def status(self) -> dict[str, Any]:
        papers = self.conn.execute("SELECT * FROM papers ORDER BY indexed_at DESC").fetchall()
        total_pages = int(self.conn.execute("SELECT COUNT(*) FROM pages").fetchone()[0])
        cached_s2 = int(self.conn.execute("SELECT COUNT(DISTINCT page_key) FROM stage2_cache").fetchone()[0])
        savings = round((1.0 - cached_s2 / max(total_pages, 1)) * 100.0, 1) if total_pages else 0.0
        return {
            "data_root": str(self.root),
            "num_papers": len(papers),
            "total_pages": total_pages,
            "stage2_cached_pages": cached_s2,
            "ocr_savings_pct": savings,
            "papers": [
                {
                    "paper_id": p["paper_id"],
                    "arxiv_id": p["arxiv_id"],
                    "title": p["title"],
                    "folder": p["folder"],
                    "num_pages": p["num_pages"],
                    "source_url": p["source_url"],
                }
                for p in papers
            ],
        }
