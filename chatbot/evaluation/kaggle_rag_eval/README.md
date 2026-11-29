# Kaggle RAG re-evaluation

Re-runs `baseline_rag/evaluate.py` and `proposed/evaluate_proposed.py` on Kaggle T4 x2, on one protocol for both arms:

- Same `test.csv` (all valid rows; the smoke run uses the first 3).
- Same self-hosted LLM for answering and for RAGAS judging: `Qwen/Qwen2.5-14B-Instruct-AWQ` served by vLLM. Kaggle runs Python 3.13 and torch 2.11 (CUDA 13), so the runner tries `vllm==0.10.1.1` first and uses the V0 engine, which works on T4. If that version cannot be installed, it tries 0.11.0 and then the latest release. The vLLM version and model revision that were actually used are recorded in `runtime.json`.
- Serving: one TP=2 server is shared by both arms, using vLLM 0.11's default FlexAttention on Turing. If it cannot start, each arm gets its own single-GPU replica with Triton instead. The layout that was actually used is recorded in `runtime.json` → `serving`.
  - On the same 3 smoke questions, TP=2 (v4) finished eval in 960 s and the per-arm replicas (v5) in 1200 s. Both runs gave identical scores.
  - A single request decodes at only ~2–4 tok/s on T4. Total throughput grows with concurrency.
- Sharding: 120 questions in one job would take about 11 h, so a full run is split into `SHARD_COUNT` Kaggle jobs. Each job gets a contiguous slice of the valid rows and scores both arms on it. `runtime.json` → `shard` records the slice, the row ids and the hash of the sliced CSV. `merge_shards.py` checks that every shard used the same commit, model revision, vLLM version and layout, that the slices tile all rows, and that both arms scored every question. It then writes the merged CSVs and runs `summarize.py` over all questions. A metric cell that RAGAS left NaN, because the judge's JSON could not be parsed, is allowed. It is counted in `merged_meta.json` → `judge_nan_cells`. Temperature is 0, so rerunning that question would repeat the failure.
- Same caps: `LLM_MAX_NEW_TOKENS = RAGAS_MAX_NEW_TOKENS = 2048`, context 8192, temperature 0. (Earlier runs capped the baseline judge at 512 tokens and the proposed judge at 2048.)
- Indexes are rebuilt with BAAI/bge-m3 on the GPU. Baseline uses the same `MarkdownNodeParser` index as `NaiveMedicalRAG`; proposed uses the `main.py ingest` commands in `docs/PIPELINE.md` §3.

These scores can be compared with each other. They cannot be compared with the older CSVs in `results/`.

## Files

| File | Role |
|---|---|
| `runner.py` | Runs every stage inside Kaggle: GPU check, pinned clone with hash check, venvs, indexes, vLLM, both evals, summary, cleanup |
| `llm_shim.py` | Serves the repo's `/v1/complete` API on top of vLLM, so `RemoteLLM` works unchanged |
| `prebuild_indexes.py` | Builds both retrieval indexes on the GPU before vLLM starts |
| `summarize.py` | Per-metric means with valid-row counts, plus the paired difference with a bootstrap 95% CI |
| `build_bundle.py` | Stages a self-contained notebook bundle in the Control Plane `experiments` root (`--shard-index`/`--shard-count` for a full run) |
| `merge_shards.py` | Checks and merges the downloaded shard outputs, then summarizes all questions |

## Build a bundle

HEAD must already be pushed, because Kaggle clones the public repo at that commit.

```powershell
python chatbot/evaluation/kaggle_rag_eval/build_bundle.py --mode smoke --owner <kaggle-user> --root <experiments-root>
```

A full run uses 4 shards, one bundle each (`--shard-index 0..3`). The shards are independent jobs and can run in parallel:

```powershell
python chatbot/evaluation/kaggle_rag_eval/build_bundle.py --mode full --shard-index 0 --shard-count 4 --owner <kaggle-user> --root <experiments-root>
```

After download, merge them:

```powershell
python chatbot/evaluation/kaggle_rag_eval/merge_shards.py --out <merged-dir> <job1>\rag_eval_out <job2>\rag_eval_out <job3>\rag_eval_out <job4>\rag_eval_out
```

Outputs land in `/kaggle/working/rag_eval_out/`:

- `summary.md` / `summary.json`
- `results/*_ragas.csv`
- `runtime.json`
- `indexes.json`
- `shim_stats.json`
- the pip freezes
- `logs/`
