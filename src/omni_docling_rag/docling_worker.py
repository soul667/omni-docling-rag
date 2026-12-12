#!/usr/bin/env python3
"""Lazy Stage-2 Granite-Docling V2 worker (single-page & left-padded batched decoding).

Supports:
  - ibm-granite/granite-docling-v2-2b   (4.11 GB static VRAM; ~3.9s/page @ batch_size=6 on RTX 3090)
  - ibm-granite/granite-docling-v2-500m (1.01 GB static VRAM)

Includes automatic <formula> CDATA XML sanitization, 512x512 bounding-box element
extraction, OOM batch-to-single fallback, and clean CUDA teardown on exit.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import re
import sys
import time
from xml.etree import ElementTree as ET

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor
from docling_core.transforms.deserializer.doclang import DocLangDocDeserializer

MODEL_MAP = {
    "2b": "ibm-granite/granite-docling-v2-2b",
    "500m": "ibm-granite/granite-docling-v2-500m",
}

PROMPT_MAP = {
    "full": "<doclang>",
    "formula": "<doclang> [<formula>]",
    "table": "<doclang> [<table>]",
    "table_formula": "<doclang> [<table>, <formula>]",
    "detailed": "<doclang> [<detailed>]",
}


def sanitize_doclang_xml(xml_str: str) -> str:
    """Wrap raw <formula>...</formula> containing bare < or & in CDATA for XML safety."""
    def _repl(m: re.Match) -> str:
        inner = m.group(1)
        if "<![CDATA[" in inner:
            return m.group(0)
        if "<" in inner or "&" in inner:
            return f"<formula><![CDATA[{inner}]]></formula>"
        return m.group(0)
    return re.sub(r"<formula>(.*?)</formula>", _repl, xml_str, flags=re.DOTALL)


def extract_elements(doclang_xml: str) -> list[dict]:
    """Parse structural DocLang elements (formula, table, heading, text, picture) + 512x512 bboxes."""
    elements: list[dict] = []
    safe_xml = sanitize_doclang_xml(doclang_xml)
    try:
        root = ET.fromstring(safe_xml)
    except Exception:
        for idx, m in enumerate(re.finditer(r"<formula>(.*?)</formula>", doclang_xml, re.DOTALL)):
            txt = re.sub(r"<[^>]+>", "", m.group(1)).strip()
            if txt:
                elements.append({"idx": idx, "type": "formula", "bbox": None, "text": txt[:800]})
        return elements

    for idx, child in enumerate(root):
        tag = child.tag
        if tag in ("page_header", "page_footer"):
            continue
        locs = [
            int(loc.attrib["value"])
            for loc in child.findall("location")
            if "value" in loc.attrib and loc.attrib["value"].isdigit()
        ]
        bbox = locs[:4] if len(locs) >= 4 else None
        raw_sub = ET.tostring(child, encoding="unicode")
        text = " ".join(s.strip() for s in child.itertext() if s.strip()).strip()
        if not text and tag not in ("picture", "table"):
            continue
        if tag in ("table", "floating_group"):
            try:
                frag_md = DocLangDocDeserializer().deserialize_str(f"<doclang>{raw_sub}</doclang>").export_to_markdown().strip()
                if frag_md:
                    text = frag_md
            except Exception:
                pass
        elements.append({
            "idx": idx,
            "type": tag,
            "bbox": bbox,
            "text": text[:1600],
            "has_formula": (tag == "formula") or ("<formula" in raw_sub),
            "has_table": (tag == "table") or ("<otsl" in raw_sub) or ("<fcel" in raw_sub),
        })
    return elements


class DoclingV2Runner:
    def __init__(self, model_tag: str = "2b", device: str = "cuda:0", local_files_only: bool = False):
        self.model_tag = model_tag
        self.model_id = MODEL_MAP[model_tag]
        self.device = device
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        self.processor = AutoProcessor.from_pretrained(self.model_id, local_files_only=local_files_only)
        if hasattr(self.processor, "tokenizer"):
            self.processor.tokenizer.padding_side = "left"
        self.model = AutoModelForImageTextToText.from_pretrained(
            self.model_id,
            dtype=torch.bfloat16,
            device_map=device,
            use_kernels=False,
            local_files_only=local_files_only,
        ).eval()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            self.static_vram_gb = round(torch.cuda.memory_allocated() / (1024**3), 2)
        else:
            self.static_vram_gb = 0.0
        self.load_sec = round(time.perf_counter() - t0, 2)

    def _deserialize(self, doclang: str) -> tuple[bool, bool, str, str]:
        try:
            md = DocLangDocDeserializer().deserialize_str(doclang).export_to_markdown()
            return True, True, md, ""
        except Exception as e:
            err = f"{type(e).__name__}: {e}"[:200]
            try:
                md = DocLangDocDeserializer().deserialize_str(sanitize_doclang_xml(doclang)).export_to_markdown()
                return True, False, md, err
            except Exception:
                return False, False, "", err

    def parse_page(self, image_path: str, mode: str = "full", max_new_tokens: int = 4096) -> dict:
        prompt = PROMPT_MAP.get(mode, "<doclang>")
        image = Image.open(image_path).convert("RGB")
        messages = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}]}]
        inputs = self.processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
        )
        inputs = {
            k: (v.to(self.model.device, dtype=torch.bfloat16) if v.is_floating_point() else v.to(self.model.device))
            for k, v in inputs.items()
        }
        in_len = int(inputs["input_ids"].shape[1])

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0

        gen_ids = out[0, in_len:]
        n_tok = int(gen_ids.shape[0])
        doclang = self.processor.decode(gen_ids, skip_special_tokens=False)
        eos = self.processor.tokenizer.eos_token
        if eos and doclang.endswith(eos):
            doclang = doclang[: -len(eos)]

        deser_ok, deser_strict, md, deser_err = self._deserialize(doclang)
        peak_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 2) if torch.cuda.is_available() else 0.0
        return {
            "ok": True,
            "model_tag": self.model_tag,
            "mode": mode,
            "parse_sec": round(elapsed, 3),
            "out_tokens": n_tok,
            "tok_per_sec": round(n_tok / max(elapsed, 1e-6), 1),
            "deser_strict": deser_strict,
            "deser_ok": deser_ok,
            "deser_err": deser_err,
            "peak_vram_gb": peak_gb,
            "doclang": doclang,
            "markdown": md,
            "elements": extract_elements(doclang),
        }

    def parse_batch(self, image_paths: list[str], mode: str = "full", max_new_tokens: int = 4096) -> list[dict]:
        if len(image_paths) <= 1:
            return [self.parse_page(p, mode=mode, max_new_tokens=max_new_tokens) for p in image_paths]
        prompt = PROMPT_MAP.get(mode, "<doclang>")
        msgs = [
            [{"role": "user", "content": [{"type": "image", "image": Image.open(p).convert("RGB")}, {"type": "text", "text": prompt}]}]
            for p in image_paths
        ]
        inputs = None
        out = None
        try:
            inputs = self.processor.apply_chat_template(
                msgs, add_generation_prompt=True, tokenize=True, padding=True, return_dict=True, return_tensors="pt"
            )
            inputs = {
                k: (v.to(self.model.device, dtype=torch.bfloat16) if v.is_floating_point() else v.to(self.model.device))
                for k, v in inputs.items()
            }
            in_len = int(inputs["input_ids"].shape[1])
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.inference_mode():
                out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - t0
        except torch.cuda.OutOfMemoryError:
            del inputs, out
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return [self.parse_page(p, mode=mode, max_new_tokens=max_new_tokens) for p in image_paths]

        eos_id = self.processor.tokenizer.eos_token_id
        pad_id = self.processor.tokenizer.pad_token_id
        eos = self.processor.tokenizer.eos_token
        peak_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 2) if torch.cuda.is_available() else 0.0
        per_item_sec = elapsed / len(image_paths)
        results: list[dict] = []
        for bi in range(len(image_paths)):
            gen = out[bi, in_len:]
            gen_list = gen.tolist()
            cut = len(gen_list)
            for idx_t, tid in enumerate(gen_list):
                if tid == eos_id or (pad_id is not None and tid == pad_id):
                    cut = idx_t
                    break
            doclang = self.processor.decode(gen[:cut], skip_special_tokens=False)
            if eos and doclang.endswith(eos):
                doclang = doclang[: -len(eos)]
            deser_ok, deser_strict, md, deser_err = self._deserialize(doclang)
            results.append({
                "ok": True,
                "model_tag": self.model_tag,
                "mode": mode,
                "parse_sec": round(per_item_sec, 3),
                "out_tokens": cut,
                "tok_per_sec": round(cut / max(per_item_sec, 1e-6), 1),
                "deser_strict": deser_strict,
                "deser_ok": deser_ok,
                "deser_err": deser_err,
                "peak_vram_gb": peak_gb,
                "doclang": doclang,
                "markdown": md,
                "elements": extract_elements(doclang),
            })
        return results


def main():
    ap = argparse.ArgumentParser(description="Lazy Granite-Docling V2 stdio JSONL worker")
    ap.add_argument("--model", default="2b", choices=["2b", "500m"])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--local-only", action="store_true")
    ap.add_argument("--stdio", action="store_true")
    args = ap.parse_args()

    runner = DoclingV2Runner(args.model, device=args.device, local_files_only=args.local_only)
    print(json.dumps({"event": "ready", "model": args.model, "load_sec": runner.load_sec, "static_vram_gb": runner.static_vram_gb}), flush=True)

    if args.stdio:
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            req = json.loads(line)
            if req.get("op") == "quit":
                break
            try:
                if req.get("op") == "parse_batch":
                    items = runner.parse_batch(
                        req["image_paths"],
                        mode=req.get("mode", "full"),
                        max_new_tokens=int(req.get("max_new_tokens", 4096)),
                    )
                    res = {"ok": True, "items": items}
                else:
                    res = runner.parse_page(
                        req["image_path"],
                        mode=req.get("mode", "full"),
                        max_new_tokens=int(req.get("max_new_tokens", 4096)),
                    )
            except Exception as e:
                res = {"ok": False, "error": f"{type(e).__name__}: {e}"}
            print(json.dumps(res, ensure_ascii=False), flush=True)

    del runner.model, runner.processor
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
