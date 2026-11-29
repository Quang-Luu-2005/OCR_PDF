"""Summarize baseline vs proposed RAGAS CSVs with a paired comparison.

Each metric is reported with its own valid-row count, because RAGAS writes NaN
when a judge call fails. The paired difference (proposed - baseline) uses only
questions where both arms have a value, with a bootstrap 95% CI.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

METRICS = ["context_recall", "answer_correctness", "faithfulness", "answer_relevancy"]
QUESTION_COLS = ["user_input", "question"]


def _load(path: Path) -> pd.DataFrame | None:
    if not path.is_file():
        return None
    df = pd.read_csv(path)
    qcol = next((c for c in QUESTION_COLS if c in df.columns), None)
    if qcol is None:
        raise ValueError(f"{path} has no question column")
    df = df.rename(columns={qcol: "question"})
    for m in METRICS:
        df[m] = pd.to_numeric(df[m], errors="coerce") if m in df.columns else np.nan
    return df


def _arm_stats(df: pd.DataFrame | None, expected: int) -> dict:
    if df is None:
        return {"rows": 0, "expected": expected, "metrics": {}}
    out = {"rows": int(len(df)), "expected": expected, "metrics": {}}
    for m in METRICS:
        s = df[m].dropna()
        out["metrics"][m] = {
            "n_valid": int(s.size),
            "mean": float(s.mean()) if s.size else None,
            "std": float(s.std(ddof=1)) if s.size > 1 else None,
        }
    return out


def _paired(base: pd.DataFrame, prop: pd.DataFrame, n_boot: int, seed: int) -> dict:
    b = base.drop_duplicates("question").set_index("question")
    p = prop.drop_duplicates("question").set_index("question")
    common = b.index.intersection(p.index)
    rng = np.random.default_rng(seed)
    out = {}
    for m in METRICS:
        pair = pd.DataFrame({"b": b.loc[common, m], "p": p.loc[common, m]}).dropna()
        n = len(pair)
        if n == 0:
            out[m] = {"n_paired": 0}
            continue
        d = (pair["p"] - pair["b"]).to_numpy()
        boots = rng.choice(d, size=(n_boot, n), replace=True).mean(axis=1)
        lo, hi = np.percentile(boots, [2.5, 97.5])
        out[m] = {
            "n_paired": int(n),
            "baseline_mean": float(pair["b"].mean()),
            "proposed_mean": float(pair["p"].mean()),
            "diff_mean": float(d.mean()),
            "ci95": [float(lo), float(hi)],
            "proposed_better": int((d > 0).sum()),
            "baseline_better": int((d < 0).sum()),
            "ties": int((d == 0).sum()),
        }
    return out


def _fmt(x) -> str:
    return "—" if x is None else f"{x:.3f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", required=True, type=Path)
    ap.add_argument("--proposed", required=True, type=Path)
    ap.add_argument("--expected", required=True, type=int)
    ap.add_argument("--meta", type=Path, help="JSON merged into the summary (run config)")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--n-boot", type=int, default=10000)
    args = ap.parse_args()

    base = _load(args.baseline)
    prop = _load(args.proposed)
    summary = {
        "meta": json.loads(args.meta.read_text(encoding="utf-8")) if args.meta else {},
        "baseline": _arm_stats(base, args.expected),
        "proposed": _arm_stats(prop, args.expected),
        "paired": _paired(base, prop, args.n_boot, seed=0) if base is not None and prop is not None else {},
    }
    # "complete" means every question was answered and scored by both arms. A
    # metric cell can still be NaN when the judge's output was unparseable;
    # those are counted separately and each metric keeps its own n.
    complete = all(summary[arm]["rows"] == args.expected for arm in ("baseline", "proposed"))
    summary["status"] = "complete" if complete else "incomplete"
    summary["judge_nan_cells"] = {
        arm: sum(args.expected - summary[arm]["metrics"].get(m, {}).get("n_valid", 0) for m in METRICS)
        for arm in ("baseline", "proposed")
    } if complete else None

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        f"# RAG evaluation: baseline vs proposed ({summary['status']})",
        "",
        f"Expected questions per arm: {args.expected}. "
        f"Rows: baseline {summary['baseline']['rows']}, proposed {summary['proposed']['rows']}.",
        "",
    ]
    nan = summary["judge_nan_cells"]
    if nan and any(nan.values()):
        lines += [
            f"Unparseable judge outputs (NaN cells): baseline {nan['baseline']}, proposed {nan['proposed']}. "
            "Each metric is reported with its own n; paired differences use questions where both arms have a value.",
            "",
        ]
    lines += [
        "| Metric | Baseline mean (n) | Proposed mean (n) | Paired n | Diff (P−B) | 95% CI |",
        "|---|---|---|---|---|---|",
    ]
    for m in METRICS:
        bm = summary["baseline"]["metrics"].get(m, {})
        pm = summary["proposed"]["metrics"].get(m, {})
        pr = summary["paired"].get(m, {})
        ci = pr.get("ci95")
        lines.append(
            f"| {m} | {_fmt(bm.get('mean'))} ({bm.get('n_valid', 0)}) | {_fmt(pm.get('mean'))} ({pm.get('n_valid', 0)}) "
            f"| {pr.get('n_paired', 0)} | {_fmt(pr.get('diff_mean'))} | "
            f"{'—' if not ci else f'[{ci[0]:+.3f}; {ci[1]:+.3f}]'} |"
        )
    (args.out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
