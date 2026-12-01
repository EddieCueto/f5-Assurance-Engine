"""One local GGUF instruct model behind a lock. Output is constrained by a JSON-schema grammar, so it always
parses; every call returns provenance (model, revision, prompt/schema hashes, timing)."""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from typing import Any, Optional

from ..model_registry import LLM

# Pinned in model_registry.py; LLM_MODEL="repo|revision|file" overrides (the file must already be in the HF cache).
REPO, REVISION, FILENAME = os.environ["LLM_MODEL"].split("|") if os.environ.get("LLM_MODEL") else LLM
ENABLED = os.environ.get("LLM_ENABLED", "on").lower() not in ("off", "0", "false")
N_CTX = int(os.environ.get("LLM_CTX") or 2048)
SEED = 13


def _sha(x: Any) -> str:
    return hashlib.sha256(json.dumps(x, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]


class Disabled(RuntimeError):
    pass


class Runtime:
    name = f"{REPO}/{FILENAME}@{REVISION[:10]}"

    def __init__(self):
        self._llm = None
        self._lock = threading.Lock()

    def model_path(self) -> str:
        from huggingface_hub import hf_hub_download

        return hf_hub_download(REPO, FILENAME, revision=REVISION, local_files_only=True)

    def _load(self):
        if self._llm is None:
            from llama_cpp import Llama

            # llama.cpp is memory-bandwidth bound: more threads than physical cores (or than ~8) makes it slower,
            # and it shares the CPU with torch. LLM_THREADS overrides.
            threads = int(os.environ.get("LLM_THREADS") or os.environ.get("TORCH_THREADS") or max(2, min(8, (os.cpu_count() or 4) // 2)))
            self._llm = Llama(model_path=self.model_path(), n_ctx=N_CTX, n_threads=threads, seed=SEED, verbose=False)
        return self._llm

    def generate_json(self, messages: list[dict], schema: dict, max_tokens: int = 256) -> tuple[dict, dict]:
        if not ENABLED:
            raise Disabled("LLM_ENABLED=off")
        with self._lock:
            llm = self._load()
            t0 = time.time()
            out = llm.create_chat_completion(
                messages=messages,
                temperature=0.0,
                top_p=1.0,
                seed=SEED,
                max_tokens=max_tokens,
                response_format={"type": "json_object", "schema": schema},
            )
        raw = out["choices"][0]["message"]["content"]
        try:
            data = json.loads(raw, strict=False)  # strict=False: raw newlines copied from PDF text inside strings
        except json.JSONDecodeError:  # truncated at max_tokens: report, never guess
            data = {"_invalid_json": raw}
        prov = {
            "model": self.name,
            "prompt_sha": _sha(messages),
            "schema_sha": _sha(schema),
            "seconds": round(time.time() - t0, 2),
            "tokens": out.get("usage", {}),
        }
        return data, prov


_runtime: Optional[Runtime] = None
_rlock = threading.Lock()


def get_runtime():
    global _runtime
    with _rlock:
        if _runtime is None:
            _runtime = Runtime()
        return _runtime


def set_runtime(rt) -> None:
    """Tests inject a deterministic stub."""
    global _runtime
    with _rlock:
        _runtime = rt
