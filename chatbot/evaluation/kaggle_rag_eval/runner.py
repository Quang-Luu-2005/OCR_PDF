"""Kaggle job: re-run the baseline vs proposed RAG evaluation on one protocol.

Both arms use the same self-hosted LLM (generator and RAGAS judge), the same
test.csv, the same embedding model and the same token caps, so their scores
can be compared with each other. They are NOT comparable with the older CSVs
in chatbot/evaluation/results, which used a different judge setup.

Stages: GPU preflight -> clone repo at a pinned commit and verify file hashes
-> eval venv -> build both indexes on GPU -> vLLM venv + server + shim ->
run evaluate.py and evaluate_proposed.py concurrently -> summary -> cleanup.

Environment: RUN_MODE=smoke|full, SMOKE_LIMIT (default 3).
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

RUN_MODE = os.environ.get("RUN_MODE", "smoke").strip().lower()
SMOKE_LIMIT = int(os.environ.get("SMOKE_LIMIT", "3"))
# A full run is split across Kaggle jobs: shard k of K gets the k-th contiguous slice of the
# valid test rows. Each job still scores both arms on the same questions, so pairs stay intact.
SHARD_INDEX = int(os.environ.get("SHARD_INDEX", "0"))
SHARD_COUNT = int(os.environ.get("SHARD_COUNT", "1"))
MODEL_ID = os.environ.get("JUDGE_MODEL", "Qwen/Qwen2.5-14B-Instruct-AWQ")
# Kaggle moved to Python 3.13 / torch 2.11 (CUDA 13) in Nov 2026; 0.6.x has no wheels for that.
# 0.10.x still ships the V0 engine (xformers path that runs on T4); later versions are V1-only.
# Pinned vLLM releases call tokenizer.all_special_tokens_extended, which transformers 5 removed,
# so they get transformers<5. The unpinned fallback resolves its own transformers.
VLLM_CANDIDATES = ["vllm==0.10.1.1 transformers<5", "vllm==0.11.0 transformers<5", "vllm"]
BINARY_ONLY = "torch,xformers,vllm,flashinfer-python,xgrammar,numba,llvmlite,ray"
MAX_MODEL_LEN = 8192
MAX_NEW_TOKENS = 2048  # same cap for generator and judge in both arms
EVAL_DEADLINE_HOURS = float(os.environ.get("EVAL_DEADLINE_HOURS", "10.0"))

EVAL_REQS = [
    "ragas==0.2.15",
    "langchain>=0.3,<0.4",
    "langchain-core>=0.3,<0.4",
    "langchain-community>=0.3,<0.4",
    "langchain-openai>=0.3,<0.4",
    "llama-index-core>=0.12,<0.13",
    "llama-index-embeddings-huggingface>=0.5,<0.6",
    "llama-index-readers-file>=0.4,<0.5",
    "llama-index-llms-groq>=0.3,<0.4",
    "python-dotenv",
    "datasets",
    "groq",
]

SRC = Path(__file__).resolve().parent
EXPECTED = json.loads((SRC / "expected_sources.json").read_text(encoding="utf-8"))
WORK = Path("/kaggle/working")
OUT = WORK / "rag_eval_out"
LOGS = OUT / "logs"
TMP = Path("/tmp/rag_eval")
REPO = TMP / "OCR_PDF"
EVAL_VENV = WORK / "rag-eval-venv"
VLLM_VENV = WORK / "rag-vllm-venv"
HF_HOME = Path("/tmp/hf")
EVAL_PY = EVAL_VENV / "bin" / "python"
VLLM_PY = VLLM_VENV / "bin" / "python"
VLLM_PORT, SHIM_PORT = 8001, 8000

T0 = time.time()
TIMINGS: dict[str, float] = {}
PROCS: list[subprocess.Popen] = []


def log(msg: str) -> None:
    print(f"[rag-eval +{time.time() - T0:7.0f}s] {msg}", flush=True)


def stage(name: str):
    class _Stage:
        def __enter__(self):
            self.t = time.time()
            log(f"=== {name}")

        def __exit__(self, *exc):
            TIMINGS[name] = round(time.time() - self.t, 1)
            log(f"=== {name} done in {TIMINGS[name]}s")

    return _Stage()


def run(cmd, *, cwd=None, env=None, logfile: Path | None = None, quiet=False) -> str:
    """Run a command, stream output, fail loudly with the tail."""
    cmd = [str(c) for c in cmd]
    proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    lines = []
    fh = open(logfile, "a", encoding="utf-8") if logfile else None
    for line in proc.stdout:
        lines.append(line)
        if fh:
            fh.write(line)
        if not quiet:
            print(line, end="", flush=True)
    rc = proc.wait()
    if fh:
        fh.close()
    if rc != 0:
        tail = "".join(lines[-60:])
        raise RuntimeError(f"Command failed ({rc}): {' '.join(cmd)}\n{tail}")
    return "".join(lines)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def tail(path: Path, n: int = 80) -> str:
    try:
        return "".join(path.read_text(encoding="utf-8", errors="replace").splitlines(True)[-n:])
    except Exception:
        return "(no log)"


def http_json(url: str, payload: dict | None = None, timeout: float = 30.0) -> dict:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def wait_http(url: str, proc: subprocess.Popen, logfile: Path, timeout_s: float) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"Process for {url} exited with {proc.returncode}\n{tail(logfile)}")
        try:
            http_json(url, timeout=10)
            return
        except Exception:
            time.sleep(10)
    raise TimeoutError(f"{url} not ready after {timeout_s}s\n{tail(logfile)}")


def start(cmd, *, env, logfile: Path, cwd: Path | None = None) -> subprocess.Popen:
    fh = open(logfile, "a", encoding="utf-8")
    proc = subprocess.Popen(
        [str(c) for c in cmd], cwd=cwd, env=env, stdout=fh, stderr=subprocess.STDOUT, start_new_session=True
    )
    PROCS.append(proc)
    return proc


def stop(proc: subprocess.Popen, sig=signal.SIGTERM, grace: float = 30.0) -> None:
    if proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, sig)
        proc.wait(timeout=grace)
    except Exception:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except Exception:
            pass


def base_env() -> dict:
    env = dict(os.environ)
    env.update(
        HF_HOME=str(HF_HOME),
        TOKENIZERS_PARALLELISM="false",
        PYTHONUNBUFFERED="1",
        PIP_DISABLE_PIP_VERSION_CHECK="1",
    )
    return env


# --------------------------------------------------------------------------- stages


PREFLIGHT_CODE = r"""
import json, sys, torch
assert torch.cuda.is_available(), "CUDA not available; this job needs the T4 GPU shape"
devices = []
for i in range(torch.cuda.device_count()):
    cap = torch.cuda.get_device_capability(i)
    devices.append({"id": i, "name": torch.cuda.get_device_name(i), "capability": list(cap)})
    assert tuple(cap) == (7, 5), f"Expected T4 (7, 5), got {cap} on device {i}"
    x = torch.randn(256, 256, device=f"cuda:{i}")
    assert torch.isfinite((x @ x).sum()).item()
print(json.dumps({"python": sys.version, "system_torch": torch.__version__,
                  "system_cuda": torch.version.cuda, "device_count": len(devices), "devices": devices}))
"""


def preflight() -> dict:
    # Separate process so the runner never holds a CUDA context while vLLM runs.
    out = run([sys.executable, "-c", PREFLIGHT_CODE], quiet=True)
    info = json.loads(out.strip().splitlines()[-1])
    log(json.dumps(info))
    return info


def clone_and_verify() -> dict:
    if REPO.exists():
        shutil.rmtree(REPO)
    TMP.mkdir(parents=True, exist_ok=True)
    run(["git", "clone", "--quiet", EXPECTED["repo_url"], REPO])
    run(["git", "-c", "advice.detachedHead=false", "checkout", "--quiet", EXPECTED["commit"]], cwd=REPO)
    head = run(["git", "rev-parse", "HEAD"], cwd=REPO, quiet=True).strip()
    if head != EXPECTED["commit"]:
        raise RuntimeError(f"HEAD {head} != pinned {EXPECTED['commit']}")
    mismatches = {}
    for rel, want in EXPECTED["files"].items():
        got = sha256(REPO / rel)
        if got != want:
            mismatches[rel] = {"expected": want, "got": got}
    if mismatches:
        raise RuntimeError(f"Source hash mismatch: {json.dumps(mismatches, indent=2)}")
    log(f"Repo at {head}; {len(EXPECTED['files'])} file hashes match")
    return {"repo_url": EXPECTED["repo_url"], "commit": head, "files": EXPECTED["files"]}


TEST_CSV_REL = "chatbot/evaluation/datasets/test.csv"


def valid_positions(df) -> list[int]:
    out = []
    for i, (_, r) in enumerate(df.iterrows()):  # same filter as load_test_data_from_csv
        q = str(r.get("Câu hỏi") or "").strip()
        gt = str(r.get("Đáp án") or "").strip()
        if q and gt:
            out.append(i)
    return out


def apply_shard() -> dict | None:
    """Overwrite the clone's test.csv with this job's slice (after the hash check)."""
    if SHARD_COUNT == 1:
        return None
    import pandas as pd

    path = REPO / TEST_CSV_REL
    df = pd.read_csv(path)
    valid = valid_positions(df)
    n = len(valid)
    lo, hi = n * SHARD_INDEX // SHARD_COUNT, n * (SHARD_INDEX + 1) // SHARD_COUNT
    part = df.iloc[valid[lo:hi]]
    part.to_csv(path, index=False, encoding="utf-8")
    info = {
        "index": SHARD_INDEX,
        "count": SHARD_COUNT,
        "valid_total": n,
        "valid_slice": [lo, hi],
        "ids": [str(x) for x in part["id"].tolist()] if "id" in part.columns else None,
        "shard_csv_sha256": sha256(path),
    }
    log(f"Shard {SHARD_INDEX + 1}/{SHARD_COUNT}: valid rows [{lo}, {hi}) of {n}")
    return info


def expected_questions() -> int:
    import pandas as pd

    n = len(valid_positions(pd.read_csv(REPO / TEST_CSV_REL)))
    return min(n, SMOKE_LIMIT) if RUN_MODE == "smoke" else n


def start_vllm_install() -> subprocess.Popen:
    # Kaggle's Python has no ensurepip, so bootstrap pip with get-pip.py in a clean venv.
    # Try candidates in order; pip resolves before installing, so a failed candidate leaves nothing behind.
    specs = " ".join(f"'{s}'" for s in VLLM_CANDIDATES)
    script = f"""
set -e
{sys.executable} -m venv --without-pip {VLLM_VENV}
curl -sSfL https://bootstrap.pypa.io/get-pip.py -o /tmp/get-pip.py
{VLLM_PY} /tmp/get-pip.py -q
for spec in {specs}; do
  # $spec is unquoted on purpose: each candidate may hold several requirement words.
  if {VLLM_PY} -m pip install -q --only-binary={BINARY_ONLY} $spec; then
    echo "INSTALLED $spec"; exit 0
  fi
  echo "FAILED $spec"
done
exit 1
"""
    return start(["bash", "-c", script], env=base_env(), logfile=LOGS / "vllm-install.log")


def setup_eval_venv() -> None:
    # --system-site-packages exposes Kaggle's pip, which then installs into the venv prefix.
    run([sys.executable, "-m", "venv", "--without-pip", "--system-site-packages", EVAL_VENV])
    try:
        run([EVAL_PY, "-m", "pip", "--version"])
    except RuntimeError:
        run(["curl", "-sSfL", "https://bootstrap.pypa.io/get-pip.py", "-o", "/tmp/get-pip-eval.py"])
        run([EVAL_PY, "/tmp/get-pip-eval.py", "-q"])
    run([EVAL_PY, "-m", "pip", "install", "-q", *EVAL_REQS], env=base_env(), logfile=LOGS / "eval-install.log")


def freeze(py: Path, name: str) -> str:
    text = run([py, "-m", "pip", "freeze"], quiet=True)
    path = OUT / f"{name}-freeze.txt"
    path.write_text(text, encoding="utf-8")
    return sha256(path)


def model_revision() -> str:
    info = http_json(f"https://huggingface.co/api/models/{MODEL_ID}", timeout=60)
    return str(info["sha"])


def vllm_version() -> str:
    return run([VLLM_PY, "-c", "import vllm; print(vllm.__version__)"], quiet=True).strip().splitlines()[-1]


# Serving layouts, tried in order until one starts. "tp" is one TP=2 server shared by both arms
# (FlexAttention is the vLLM 0.11 default on Turing). "dp" gives each arm its own single-GPU
# replica of the same model, revision and greedy settings.
#
# Measured on the same 3 smoke questions, with identical scores both times: tp (v4) finished
# the eval stage in 960 s, while dp + Triton (v5) took 1200 s. Single requests decode slowly either way (~2-4 tok/s); total throughput grows with the
# number of concurrent requests, which TP=2 shares across both arms. So the measured faster
# layout goes first.
LAYOUTS = [
    {"layout": "tp", "attention_backend": None},
    {"layout": "dp", "attention_backend": "TRITON_ATTN"},
]
ARMS = ("baseline", "proposed")


def launch_vllm(tag: str, gpus: str, tp: int, port: int, revision: str, version: str,
                backend: str | None, mem_util: str) -> tuple[subprocess.Popen, Path]:
    env = base_env()
    env["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    env["CUDA_VISIBLE_DEVICES"] = gpus
    major_minor = tuple(int(x) for x in version.split(".")[:2] if x.isdigit())
    if major_minor and major_minor < (0, 11):
        env["VLLM_USE_V1"] = "0"  # V0 + xformers is the known-good path on Turing
    if backend:
        env["VLLM_ATTENTION_BACKEND"] = backend
    logfile = LOGS / f"vllm-server-{tag}.log"
    proc = start(
        [
            VLLM_PY, "-m", "vllm.entrypoints.openai.api_server",
            "--model", MODEL_ID, "--revision", revision, "--tokenizer-revision", revision,
            "--served-model-name", "judge",
            "--quantization", "awq", "--dtype", "half",
            "--tensor-parallel-size", tp,
            "--max-model-len", MAX_MODEL_LEN,
            "--gpu-memory-utilization", mem_util,
            "--max-num-seqs", "16",
            "--seed", "0",
            "--host", "127.0.0.1", "--port", port,
        ],
        env=env,
        logfile=logfile,
    )
    return proc, logfile


def launch_shim(tag: str, upstream_port: int, port: int, revision: str) -> tuple[subprocess.Popen, Path]:
    env = base_env()
    env.update(
        UPSTREAM=f"http://127.0.0.1:{upstream_port}",
        MODEL_ID=MODEL_ID,
        MODEL_REVISION=revision,
        SERVED_NAME="judge",
        MAX_MODEL_LEN=str(MAX_MODEL_LEN),
        PORT=str(port),
        CUDA_VISIBLE_DEVICES="",
    )
    logfile = LOGS / f"shim-{tag}.log"
    return start([VLLM_PY, SRC / "llm_shim.py"], env=env, logfile=logfile), logfile


def try_layout(cfg: dict, n_gpus: int, revision: str, version: str) -> dict[str, int]:
    """Start one layout; return the shim port for each arm. Raises if any server fails."""
    backend = cfg["attention_backend"]
    started: list[tuple[str, subprocess.Popen, Path, str]] = []
    if cfg["layout"] == "dp":
        for i, arm in enumerate(ARMS):
            p, lf = launch_vllm(f"{arm}-gpu{i}", str(i), 1, VLLM_PORT + i, revision, version, backend, "0.92")
            started.append((arm, p, lf, f"http://127.0.0.1:{VLLM_PORT + i}/v1/models"))
    else:
        gpus = ",".join(str(i) for i in range(n_gpus))
        p, lf = launch_vllm("tp", gpus, n_gpus, VLLM_PORT, revision, version, backend, "0.90")
        started.append(("shared", p, lf, f"http://127.0.0.1:{VLLM_PORT}/v1/models"))
    for _, p, lf, url in started:
        wait_http(url, p, lf, timeout_s=3600)
    log(f"vLLM serving: {cfg}")

    ports: dict[str, int] = {}
    for j, (tag, _, _, _) in enumerate(started):
        shim_port = SHIM_PORT + 10 * j
        shim, slf = launch_shim(tag, VLLM_PORT + j, shim_port, revision)
        wait_http(f"http://127.0.0.1:{shim_port}/health", shim, slf, timeout_s=600)
        t = time.time()
        out = http_json(
            f"http://127.0.0.1:{shim_port}/v1/complete",
            {"prompt": "Trả lời một từ: thủ đô của Việt Nam là gì?", "max_new_tokens": 16, "temperature": 0},
            timeout=300,
        )
        log(f"Shim {tag} smoke call ({time.time() - t:.1f}s): {out.get('text', '')!r}")
        if tag == "shared":
            ports = {arm: shim_port for arm in ARMS}
        else:
            ports[tag] = shim_port
    return ports


def start_llm(n_gpus: int, revision: str, version: str) -> dict:
    attempts = []
    for cfg in LAYOUTS:
        if cfg["layout"] == "dp" and n_gpus < 2:
            continue
        before = len(PROCS)
        t = time.time()
        try:
            ports = try_layout(cfg, n_gpus, revision, version)
            attempts.append({**cfg, "ok": True, "seconds": round(time.time() - t, 1)})
            return {**cfg, "shim_ports": ports, "attempts": attempts}
        except Exception as e:
            err = str(e)
            attempts.append({**cfg, "ok": False, "seconds": round(time.time() - t, 1), "error": err[-3000:]})
            log(f"Layout {cfg} failed; trying the next one\n{err[-3000:]}")
            for p in reversed(PROCS[before:]):
                stop(p)
            del PROCS[before:]
            time.sleep(15)  # let the driver release GPU memory
    raise RuntimeError(f"No serving layout started: {json.dumps(attempts, ensure_ascii=False)[-6000:]}")


def all_shim_stats(ports: dict[str, int]) -> dict:
    stats = {}
    for port in sorted(set(ports.values())):
        arms = [a for a, p in ports.items() if p == port]
        try:
            stats["+".join(arms)] = http_json(f"http://127.0.0.1:{port}/stats", timeout=10)
        except Exception as e:
            stats["+".join(arms)] = {"error": str(e)}
    return stats


def csv_rows(path: Path) -> int:
    try:
        with open(path, encoding="utf-8-sig") as f:
            import csv

            return max(0, sum(1 for _ in csv.reader(f)) - 1)
    except Exception:
        return 0


def run_evals(expected: int, ports: dict[str, int]) -> dict:
    ev = REPO / "chatbot/evaluation"
    arms = {
        "baseline": {"cwd": ev / "baseline_rag", "script": "evaluate.py", "csv": ev / "results/baseline/ragas_evaluation.csv"},
        "proposed": {"cwd": ev / "proposed", "script": "evaluate_proposed.py", "csv": ev / "results/proposed/evaluation_proposed_final.csv"},
    }
    env = base_env()
    env.update(
        LLM_API_TIMEOUT="900",
        LLM_MAX_RETRIES="2",
        LLM_MAX_NEW_TOKENS=str(MAX_NEW_TOKENS),
        RAGAS_MAX_NEW_TOKENS=str(MAX_NEW_TOKENS),
        LLM_TEMPERATURE="0",
        CUDA_VISIBLE_DEVICES="",  # eval processes embed on CPU as the scripts specify
    )
    if RUN_MODE == "smoke":
        env["EVAL_LIMIT"] = str(SMOKE_LIMIT)

    procs = {}
    for name, a in arms.items():
        a["csv"].parent.mkdir(parents=True, exist_ok=True)
        if a["csv"].exists():
            a["csv"].unlink()  # never summarize the stale committed CSVs
        a["log"] = LOGS / f"{name}.log"
        a["t0"] = time.time()
        arm_env = dict(env, LLM_API_BASE=f"http://127.0.0.1:{ports[name]}")
        procs[name] = start([EVAL_PY, "-u", a["script"]], env=arm_env, logfile=a["log"], cwd=a["cwd"])

    deadline = T0 + EVAL_DEADLINE_HOURS * 3600
    interrupted = False
    while any(p.poll() is None for p in procs.values()):
        time.sleep(60)
        progress = {n: f"{csv_rows(a['csv'])}/{expected}" for n, a in arms.items()}
        log(f"progress {progress} shim={all_shim_stats(ports)}")
        if not interrupted and time.time() > deadline:
            log("Deadline reached; sending SIGINT so the scripts save partial results")
            for p in procs.values():
                if p.poll() is None:
                    os.killpg(p.pid, signal.SIGINT)
            interrupted = True

    result = {"interrupted_by_deadline": interrupted}
    for name, a in arms.items():
        rc = procs[name].returncode
        result[name] = {"exit_code": rc, "seconds": round(time.time() - a["t0"], 1), "rows": csv_rows(a["csv"])}
        log(f"{name}: exit {rc}, rows {result[name]['rows']}/{expected}")
        if rc != 0:
            log(f"{name} log tail:\n{tail(a['log'])}")
        dst = OUT / "results" / f"{name}_ragas.csv"
        dst.parent.mkdir(parents=True, exist_ok=True)
        if a["csv"].exists():
            shutil.copy2(a["csv"], dst)
    return result


def main() -> None:
    if RUN_MODE not in {"smoke", "full"}:
        raise ValueError("RUN_MODE must be smoke or full")
    if SHARD_COUNT < 1 or not 0 <= SHARD_INDEX < SHARD_COUNT:
        raise ValueError(f"Bad shard {SHARD_INDEX}/{SHARD_COUNT}")
    if OUT.exists():
        shutil.rmtree(OUT)
    LOGS.mkdir(parents=True)
    shutil.copytree(SRC, OUT / "source")
    runtime: dict = {"run_mode": RUN_MODE, "model_id": MODEL_ID, "vllm_candidates": VLLM_CANDIDATES,
                     "max_model_len": MAX_MODEL_LEN, "max_new_tokens": MAX_NEW_TOKENS}
    try:
        with stage("preflight"):
            runtime["preflight"] = preflight()
        with stage("clone"):
            runtime["source"] = clone_and_verify()
            runtime["shard"] = apply_shard()
            expected = expected_questions()
            runtime["expected_questions"] = expected
            log(f"Expected questions per arm: {expected}")
        vllm_install = start_vllm_install()
        with stage("eval venv"):
            setup_eval_venv()
            runtime["eval_freeze_sha256"] = freeze(EVAL_PY, "eval-venv")
        with stage("build indexes"):
            run([EVAL_PY, "-u", SRC / "prebuild_indexes.py", "--repo", REPO, "--device", "cuda",
                 "--out", OUT / "indexes.json"], env=base_env(), logfile=LOGS / "indexes.log")
            runtime["indexes"] = json.loads((OUT / "indexes.json").read_text(encoding="utf-8"))
        with stage("vllm install"):
            if vllm_install.wait() != 0:
                raise RuntimeError(f"vLLM install failed\n{tail(LOGS / 'vllm-install.log')}")
            PROCS.remove(vllm_install)
            runtime["vllm_freeze_sha256"] = freeze(VLLM_PY, "vllm-venv")
            runtime["vllm_version"] = vllm_version()
            runtime["vllm_venv_transformers"] = run(
                [VLLM_PY, "-c", "import transformers; print(transformers.__version__)"], quiet=True
            ).strip().splitlines()[-1]
            attempts = [ln for ln in (LOGS / "vllm-install.log").read_text(encoding="utf-8", errors="replace").splitlines()
                        if ln.startswith(("INSTALLED ", "FAILED "))]
            log(f"vLLM install attempts: {attempts}")
            log(f"vLLM {runtime['vllm_version']} installed (transformers {runtime['vllm_venv_transformers']})")
        with stage("llm server"):
            revision = model_revision()
            runtime["model_revision"] = revision
            serving = start_llm(runtime["preflight"]["device_count"], revision, runtime["vllm_version"])
            runtime["serving"] = serving
        with stage("evaluate"):
            runtime["evaluation"] = run_evals(expected, serving["shim_ports"])
        (OUT / "shim_stats.json").write_text(
            json.dumps(all_shim_stats(serving["shim_ports"]), indent=2), encoding="utf-8")
        runtime["timings"] = TIMINGS
        meta = OUT / "runtime.json"
        meta.write_text(json.dumps(runtime, ensure_ascii=False, indent=2), encoding="utf-8")
        with stage("summary"):
            run([EVAL_PY, SRC / "summarize.py",
                 "--baseline", OUT / "results/baseline_ragas.csv",
                 "--proposed", OUT / "results/proposed_ragas.csv",
                 "--expected", expected, "--meta", meta, "--out", OUT])
        status = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))["status"]
        log(f"Finished: status={status}")
    finally:
        runtime["timings"] = TIMINGS
        (OUT / "runtime.json").write_text(json.dumps(runtime, ensure_ascii=False, indent=2), encoding="utf-8")
        for p in reversed(PROCS):
            stop(p)
        for venv in (EVAL_VENV, VLLM_VENV):
            shutil.rmtree(venv, ignore_errors=True)
        log("Cleanup done (venvs removed; HF cache and repo clone were outside /kaggle/working)")


if __name__ == "__main__":
    main()
