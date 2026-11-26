"""Stage a Kaggle Control Plane bundle for the RAG re-evaluation.

The notebook is self-contained: it embeds runner.py, llm_shim.py,
prebuild_indexes.py, summarize.py and the expected source hashes, then clones
the public repo at the pinned commit inside Kaggle.

Example (from the repo root):
    python chatbot/evaluation/kaggle_rag_eval/build_bundle.py --mode smoke \
        --owner <kaggle-user> --root <experiments-root>
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
REPO_URL = "https://github.com/Quang-Luu-2005/OCR_PDF.git"
EMBEDDED = ["runner.py", "llm_shim.py", "prebuild_indexes.py", "summarize.py"]

# Files whose bytes decide the result; verified inside Kaggle after checkout.
PINNED_FILES = [
    "chatbot/evaluation/datasets/test.csv",
    "chatbot/evaluation/baseline_rag/evaluate.py",
    "chatbot/evaluation/baseline_rag/naive_rag.py",
    "chatbot/evaluation/baseline_rag/remote_llm_adapters.py",
    "chatbot/evaluation/proposed/evaluate_proposed.py",
    "chatbot/main.py",
    "chatbot/modules/remote_llm.py",
    "chatbot/modules/router_engine.py",
    "chatbot/modules/vector_store.py",
    "chatbot/modules/ingest_pipeline.py",
    "data/processed/herbs_all.jsonl",
    "data/processed/diseases_all.jsonl",
    "data/processed/remedies_all.jsonl",
    "data/processed/emergency_all.jsonl",
    "data/raw/cay-rau-lam-thuoc/cay-rau-lam-thuoc.md",
    "data/raw/cay-canh--cay-thuoc-trong-nha-truong/cay-canh-cay-thuoc-trong-nha-truong.md",
    "data/raw/cay-thuoc-vi-thuoc-phong-chua-benh-noi-tiet/cay-thuoc-vi-thuoc-phong-chua-benh-noi-tiet.md",
    "data/raw/cc_va_chong_doc_258/cc_va_chong_doc_258.md",
]


def git(*args: str) -> bytes:
    return subprocess.run(["git", *args], cwd=REPO, check=True, capture_output=True).stdout


def pinned_hashes(commit: str) -> dict[str, str]:
    # Hash committed blobs (what a Linux clone checks out), not the Windows working tree.
    return {p: hashlib.sha256(git("cat-file", "blob", f"{commit}:{p}")).hexdigest() for p in PINNED_FILES}


def code_cell(src: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": src.splitlines(keepends=True)}


def build_notebook(mode: str, smoke_limit: int, shard_index: int, shard_count: int,
                   files: dict[str, str]) -> dict:
    config = (
        "import os\n"
        f"os.environ['RUN_MODE'] = {mode!r}\n"
        f"os.environ['SMOKE_LIMIT'] = {str(smoke_limit)!r}\n"
        f"os.environ['SHARD_INDEX'] = {str(shard_index)!r}\n"
        f"os.environ['SHARD_COUNT'] = {str(shard_count)!r}\n"
        "print({k: os.environ[k] for k in ('RUN_MODE', 'SMOKE_LIMIT', 'SHARD_INDEX', 'SHARD_COUNT')})\n"
    )
    write = (
        "import json, pathlib\n"
        "SRC = pathlib.Path('/tmp/rag_eval_src')\n"
        "SRC.mkdir(parents=True, exist_ok=True)\n"
        f"FILES = json.loads({json.dumps(files, ensure_ascii=False)!r})\n"
        "for name, text in FILES.items():\n"
        "    (SRC / name).write_text(text, encoding='utf-8')\n"
        "print(sorted(FILES))\n"
    )
    launch = (
        "import subprocess, sys\n"
        "p = subprocess.Popen([sys.executable, '-u', '/tmp/rag_eval_src/runner.py'],\n"
        "                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)\n"
        "for line in p.stdout:\n"
        "    print(line, end='')\n"
        "rc = p.wait()\n"
        "if rc != 0:\n"
        "    raise SystemExit(f'runner exited with {rc}')\n"
    )
    md = {"cell_type": "markdown", "metadata": {},
          "source": [f"# RAG re-evaluation ({mode})\n",
                     "Baseline vs proposed RAG, same self-hosted judge, full protocol in runner.py.\n"]}
    cells = [md, code_cell(config), code_cell(write), code_cell(launch)]
    for i, cell in enumerate(cells):
        cell["id"] = f"cell-{i}"
    return {
        "cells": cells,
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                     "language_info": {"name": "python"}},
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["smoke", "full"], required=True)
    ap.add_argument("--owner", required=True, help="Kaggle username of the submitting account")
    ap.add_argument("--root", required=True, type=Path, help="Control Plane experiments root")
    ap.add_argument("--version", default="v1")
    ap.add_argument("--date", default=dt.date.today().strftime("%Y%m%d"))
    ap.add_argument("--smoke-limit", type=int, default=3)
    ap.add_argument("--shard-index", type=int, default=0, help="0-based shard of the valid test rows")
    ap.add_argument("--shard-count", type=int, default=1)
    args = ap.parse_args()
    if args.shard_count < 1 or not 0 <= args.shard_index < args.shard_count:
        raise SystemExit(f"bad shard {args.shard_index}/{args.shard_count}")

    commit = git("rev-parse", "HEAD").decode().strip()
    remote = git("rev-parse", "@{upstream}").decode().strip()
    if commit != remote:
        raise SystemExit(f"HEAD {commit} is not the pushed upstream {remote}; push first")

    shard = f"-s{args.shard_index + 1}of{args.shard_count}" if args.shard_count > 1 else ""
    slug = f"rag-eval-{args.mode}-{args.date}{shard}-{args.version}"
    bundle = args.root / slug
    if bundle.exists():
        raise SystemExit(f"{bundle} already exists; use a new --version")

    expected = {"repo_url": REPO_URL, "commit": commit, "files": pinned_hashes(commit)}
    files = {name: (HERE / name).read_text(encoding="utf-8") for name in EMBEDDED}
    files["expected_sources.json"] = json.dumps(expected, indent=2)

    nb = build_notebook(args.mode, args.smoke_limit, args.shard_index, args.shard_count, files)
    metadata = {
        "id": f"{args.owner}/{slug}",
        "title": slug,
        "code_file": "main.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
    }

    bundle.mkdir(parents=True)
    nb_text = json.dumps(nb, ensure_ascii=False, indent=1)
    (bundle / "main.ipynb").write_text(nb_text, encoding="utf-8")
    (bundle / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    manifest = {
        "created_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "mode": args.mode,
        "smoke_limit": args.smoke_limit if args.mode == "smoke" else None,
        "shard": {"index": args.shard_index, "count": args.shard_count},
        "repo_commit": commit,
        "notebook_sha256": hashlib.sha256(nb_text.encode("utf-8")).hexdigest(),
        "embedded_sha256": {k: hashlib.sha256(v.encode("utf-8")).hexdigest() for k, v in files.items()},
    }
    (bundle / "source-manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(bundle)


if __name__ == "__main__":
    main()
