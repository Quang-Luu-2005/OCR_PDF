"""Expose the repo's `/v1/complete` contract on top of a local vLLM server.

The evaluation scripts talk to `RemoteLLM` (chatbot/modules/remote_llm.py),
which POSTs {"prompt", "max_new_tokens", "temperature"} to `/v1/complete`
and expects {"text"}. This shim keeps that contract, applies the model's chat
template exactly like scripts/colab_llm_server.py (one user turn), clamps
`max_new_tokens` to the model context, and forwards to vLLM's OpenAI-compatible
`/v1/completions`. Unlike the Colab server it does not serialize requests, so
vLLM can batch concurrent RAGAS calls.
"""

from __future__ import annotations

import os
import threading

import httpx
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from transformers import AutoTokenizer

UPSTREAM = os.environ["UPSTREAM"].rstrip("/")
MODEL_ID = os.environ["MODEL_ID"]
SERVED_NAME = os.environ.get("SERVED_NAME", "judge")
MAX_MODEL_LEN = int(os.environ.get("MAX_MODEL_LEN", "8192"))
MIN_OUTPUT_TOKENS = int(os.environ.get("MIN_OUTPUT_TOKENS", "64"))
PORT = int(os.environ.get("PORT", "8000"))

_tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=os.environ.get("MODEL_REVISION") or None)
_client = httpx.AsyncClient(timeout=httpx.Timeout(1800.0))
_lock = threading.Lock()
_stats = {
    "requests": 0,
    "clamped": 0,
    "rejected_too_long": 0,
    "upstream_errors": 0,
    "prompt_tokens": 0,
    "completion_tokens": 0,
}

app = FastAPI()


def _bump(**deltas: int) -> None:
    with _lock:
        for key, value in deltas.items():
            _stats[key] += int(value)


def _build_prompt(user_prompt: str) -> str:
    messages = [{"role": "user", "content": user_prompt}]
    return _tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


@app.get("/health")
async def health() -> JSONResponse:
    return JSONResponse({"status": "ok", "model": MODEL_ID})


@app.get("/stats")
async def stats() -> JSONResponse:
    with _lock:
        return JSONResponse(dict(_stats))


@app.post("/v1/complete")
async def complete(req: Request) -> JSONResponse:
    try:
        payload = await req.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid JSON")

    prompt = payload.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise HTTPException(status_code=400, detail="Field 'prompt' must be a non-empty string")
    try:
        requested = int(payload.get("max_new_tokens", 256))
        temperature = float(payload.get("temperature", 0.0))
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid max_new_tokens or temperature")
    if requested <= 0 or temperature < 0:
        raise HTTPException(status_code=400, detail="max_new_tokens must be > 0 and temperature >= 0")

    text = _build_prompt(prompt)
    n_prompt = len(_tokenizer(text, add_special_tokens=False).input_ids)
    budget = MAX_MODEL_LEN - n_prompt
    if budget < MIN_OUTPUT_TOKENS:
        _bump(requests=1, rejected_too_long=1)
        raise HTTPException(
            status_code=413,
            detail=f"Prompt has {n_prompt} tokens; context is {MAX_MODEL_LEN}",
        )
    max_tokens = min(requested, budget)
    _bump(requests=1, clamped=int(max_tokens < requested))

    body = {
        "model": SERVED_NAME,
        "prompt": text,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    try:
        r = await _client.post(f"{UPSTREAM}/v1/completions", json=body)
    except Exception as e:
        _bump(upstream_errors=1)
        raise HTTPException(status_code=502, detail=f"vLLM unreachable: {e}")
    if r.status_code >= 400:
        _bump(upstream_errors=1)
        raise HTTPException(status_code=502, detail=f"vLLM {r.status_code}: {r.text[:2000]}")

    data = r.json()
    usage = data.get("usage") or {}
    _bump(
        prompt_tokens=int(usage.get("prompt_tokens") or 0),
        completion_tokens=int(usage.get("completion_tokens") or 0),
    )
    return JSONResponse({"text": str(data["choices"][0]["text"])})


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=PORT, log_level="warning")
