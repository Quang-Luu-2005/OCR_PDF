"""Merge the per-shard Kaggle outputs of a full run into one paired summary.

Each argument is a downloaded `rag_eval_out` directory (one per shard). The
script refuses to merge unless every shard ran the full mode on the same
commit, model revision, vLLM version and serving layout, the shards cover
0..K-1 exactly once, and the slices tile all valid rows with no gaps.

Example:
    python chatbot/evaluation/kaggle_rag_eval/merge_shards.py --out merged \
        <job1>/rag_eval_out <job2>/rag_eval_out <job3>/rag_eval_out <job4>/rag_eval_out
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ARMS = ("baseline", "proposed")
SAME = ("model_id", "model_revision", "vllm_version", "max_model_len", "max_new_tokens")


def load(shard_dir: Path) -> dict:
    rt = json.loads((shard_dir / "runtime.json").read_text(encoding="utf-8"))
    sm = json.loads((shard_dir / "summary.json").read_text(encoding="utf-8"))
    if rt.get("run_mode") != "full":
        raise SystemExit(f"{shard_dir}: run_mode is {rt.get('run_mode')!r}, not 'full'")
    if not rt.get("shard"):
        raise SystemExit(f"{shard_dir}: not a sharded run")
    if sm.get("status") != "complete":
        raise SystemExit(f"{shard_dir}: shard summary is {sm.get('status')!r}")
    return {"dir": shard_dir, "runtime": rt}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("shards", nargs="+", type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    shards = sorted((load(d) for d in args.shards), key=lambda s: s["runtime"]["shard"]["index"])
    first = shards[0]["runtime"]
    count = first["shard"]["count"]
    total = first["shard"]["valid_total"]
    if [s["runtime"]["shard"]["index"] for s in shards] != list(range(count)):
        raise SystemExit(f"need shards 0..{count - 1} exactly once")

    expect_lo = 0
    for s in shards:
        rt = s["runtime"]
        if rt["source"]["commit"] != first["source"]["commit"]:
            raise SystemExit(f"{s['dir']}: different commit")
        for key in SAME:
            if rt.get(key) != first.get(key):
                raise SystemExit(f"{s['dir']}: {key} {rt.get(key)!r} != {first.get(key)!r}")
        layout = {k: rt["serving"][k] for k in ("layout", "attention_backend")}
        if layout != {k: first["serving"][k] for k in ("layout", "attention_backend")}:
            raise SystemExit(f"{s['dir']}: serving layout {layout} differs from shard 1")
        if rt["shard"]["count"] != count or rt["shard"]["valid_total"] != total:
            raise SystemExit(f"{s['dir']}: shard count/total mismatch")
        lo, hi = rt["shard"]["valid_slice"]
        if lo != expect_lo:
            raise SystemExit(f"{s['dir']}: slice starts at {lo}, expected {expect_lo}")
        expect_lo = hi
    if expect_lo != total:
        raise SystemExit(f"slices end at {expect_lo}, expected {total}")

    args.out.mkdir(parents=True, exist_ok=True)
    for arm in ARMS:
        parts = [pd.read_csv(s["dir"] / "results" / f"{arm}_ragas.csv") for s in shards]
        merged = pd.concat(parts, ignore_index=True)
        if len(merged) != total:
            raise SystemExit(f"{arm}: {len(merged)} rows, expected {total}")
        qcol = next(c for c in ("user_input", "question") if c in merged.columns)
        if merged[qcol].nunique() != total:
            raise SystemExit(f"{arm}: {merged[qcol].nunique()} unique questions, expected {total}")
        merged.to_csv(args.out / f"{arm}_ragas.csv", index=False, encoding="utf-8-sig")

    meta = {
        "merged_from": [str(s["dir"]) for s in shards],
        "commit": first["source"]["commit"],
        **{k: first.get(k) for k in SAME},
        "serving": {k: first["serving"][k] for k in ("layout", "attention_backend")},
        "shards": [s["runtime"]["shard"] for s in shards],
        "eval_seconds": [s["runtime"].get("timings", {}).get("evaluate") for s in shards],
    }
    meta_path = args.out / "merged_meta.json"
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    subprocess.run(
        [sys.executable, str(HERE / "summarize.py"),
         "--baseline", str(args.out / "baseline_ragas.csv"),
         "--proposed", str(args.out / "proposed_ragas.csv"),
         "--expected", str(total), "--meta", str(meta_path), "--out", str(args.out)],
        check=True,
    )


if __name__ == "__main__":
    main()
