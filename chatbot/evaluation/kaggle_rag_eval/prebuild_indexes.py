"""Build both retrieval indexes on GPU before the LLM server takes the GPUs.

Baseline: replicates NaiveMedicalRAG.create_index (MarkdownNodeParser over the
same four Markdown files, BAAI/bge-m3, LlamaIndex VectorStoreIndex) and
persists to baseline_rag/baseline_storage, which evaluate.py then loads.
The file list is parsed from evaluate.py so it cannot drift.

Proposed: runs the documented `main.py ingest` commands (docs/PIPELINE.md,
section 3) for the four disk-backend buckets, with --device set by the caller.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

PROPOSED_BUCKETS = [
    ("MedicinalPlant", "herbs", "herbs_all.jsonl"),
    ("EndocrineSyndrome", "diseases", "diseases_all.jsonl"),
    ("RemedyRecipe", "remedies", "remedies_all.jsonl"),
    ("EmergencyProtocol", "emergency", "emergency_all.jsonl"),
]


def baseline_input_files(repo: Path) -> list[Path]:
    src = (repo / "chatbot/evaluation/baseline_rag/evaluate.py").read_text(encoding="utf-8")
    block = re.search(r"INPUT_FILES\s*=\s*\[(.*?)\]", src, flags=re.S)
    if not block:
        raise RuntimeError("INPUT_FILES not found in evaluate.py")
    files = []
    for parts in re.findall(r'str\(DATA_DIR((?:\s*/\s*"[^"]+")+)\)', block.group(1)):
        segs = re.findall(r'"([^"]+)"', parts)
        files.append(repo / "data" / "raw" / Path(*segs))
    if len(files) != 4:
        raise RuntimeError(f"Expected 4 baseline input files, parsed {len(files)}")
    missing = [str(p) for p in files if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing baseline input files: {missing}")
    return files


def build_baseline(repo: Path, device: str) -> dict:
    from llama_index.core import Settings, SimpleDirectoryReader, VectorStoreIndex
    from llama_index.core.node_parser import MarkdownNodeParser
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding

    files = baseline_input_files(repo)
    persist = repo / "chatbot/evaluation/baseline_rag/baseline_storage"
    if persist.exists():
        shutil.rmtree(persist)

    t0 = time.time()
    Settings.llm = None
    Settings.embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-m3", device=device, embed_batch_size=10)
    docs = SimpleDirectoryReader(input_files=[str(p) for p in files]).load_data()
    nodes = MarkdownNodeParser().get_nodes_from_documents(docs)
    index = VectorStoreIndex(nodes, show_progress=False)
    index.storage_context.persist(persist_dir=str(persist))
    return {
        "input_files": [str(p.relative_to(repo)) for p in files],
        "documents": len(docs),
        "nodes": len(nodes),
        "seconds": round(time.time() - t0, 1),
    }


def build_proposed(repo: Path, device: str) -> dict:
    chatbot = repo / "chatbot"
    persist = chatbot / "vector_data"
    if persist.exists():
        shutil.rmtree(persist)
    out = {}
    for schema, index_type, jsonl in PROPOSED_BUCKETS:
        t0 = time.time()
        cmd = [
            sys.executable, "main.py", "ingest",
            "--schema", schema,
            "--index-type", index_type,
            "--jsonl-out", str(repo / "data/processed" / jsonl),
            "--persist-dir", str(persist),
            "--embed-model", "BAAI/bge-m3",
            "--device", device,
            "--embed-batch", "16",
            "--ingest-batch", "16",
            "--backend", "disk",
        ]
        proc = subprocess.run(cmd, cwd=chatbot, capture_output=True, text=True)
        sys.stdout.write(proc.stdout[-4000:])
        sys.stderr.write(proc.stderr[-4000:])
        if proc.returncode != 0:
            raise RuntimeError(f"ingest failed for {index_type} (exit {proc.returncode})")
        m = re.search(r"Ingested (\d+) items", proc.stdout)
        out[index_type] = {
            "schema": schema,
            "jsonl": f"data/processed/{jsonl}",
            "ingested": int(m.group(1)) if m else None,
            "seconds": round(time.time() - t0, 1),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, type=Path)
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    result = {
        "device": args.device,
        "baseline": build_baseline(args.repo, args.device),
        "proposed": build_proposed(args.repo, args.device),
    }
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
