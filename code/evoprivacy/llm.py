"""Local LLM backend (MLX) with batched greedy decoding and a persistent cache.

Prompt-keyed caching gives exact replay of recorded generations. Greedy fresh
inference may vary across hardware, runtime versions and batching shapes;
the cache is part of the experimental artifact, not a portable certificate.
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
import time

_LOCK = threading.Lock()


class LLM:
    def __init__(self, tag: str, model_dir: str, cache_path: str, max_batch: int = 32):
        self.tag = tag
        self.model_dir = model_dir
        self.max_batch = max_batch
        self._model = None
        self._tok = None
        self.db = sqlite3.connect(cache_path, check_same_thread=False)
        self.db.execute("CREATE TABLE IF NOT EXISTS c (k TEXT PRIMARY KEY, v TEXT)")
        self.db.commit()
        self.stats = {"calls": 0, "cache_hits": 0, "gen_tokens": 0, "prompt_tokens": 0, "seconds": 0.0}
        self.no_system = "gemma" in tag

    # -- model ---------------------------------------------------------------
    def _load(self):
        if self._model is None:
            from mlx_lm import load
            self._model, self._tok = load(self.model_dir)

    def _render(self, system: str, user: str) -> list:
        self._load()
        if self.no_system:
            msgs = [{"role": "user", "content": f"{system}\n\n{user}"}]
        else:
            msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        options = {"enable_thinking": False} if self.tag.startswith("qwen3.5-") else {}
        try:
            return self._tok.apply_chat_template(msgs, add_generation_prompt=True, **options)
        except Exception:
            msgs = [{"role": "user", "content": f"{system}\n\n{user}"}]
            return self._tok.apply_chat_template(msgs, add_generation_prompt=True, **options)

    def _key(self, system, user, max_tokens):
        h = hashlib.sha256(json.dumps([self.tag, system, user, max_tokens]).encode()).hexdigest()
        return h

    # -- API -----------------------------------------------------------------
    def generate(self, requests: list, max_tokens: int = 220) -> list:
        """requests: list of (system, user). Returns list of strings (same order)."""
        out = [None] * len(requests)
        todo = []
        for i, (s, u) in enumerate(requests):
            k = self._key(s, u, max_tokens)
            row = self.db.execute("SELECT v FROM c WHERE k=?", (k,)).fetchone()
            self.stats["calls"] += 1
            if row is not None:
                out[i] = row[0]
                self.stats["cache_hits"] += 1
            else:
                todo.append((i, k, s, u))
        # de-duplicate identical prompts inside the batch
        uniq = {}
        for i, k, s, u in todo:
            uniq.setdefault(k, (s, u, []))[2].append(i)
        items = list(uniq.items())
        if not items:
            return out
        if os.environ.get("EVOPRIVACY_CACHE_ONLY") == "1":
            raise RuntimeError(f"Cache-only replay: {len(items)} uncached prompts; no inference performed")
        from mlx_lm import batch_generate
        for b in range(0, len(items), self.max_batch):
            chunk = items[b:b + self.max_batch]
            prompts = [self._render(s, u) for _, (s, u, _) in chunk]
            t0 = time.time()
            res = batch_generate(self._model, self._tok, prompts, max_tokens=max_tokens, verbose=False,
                                 prefill_batch_size=min(16, len(prompts)), completion_batch_size=len(prompts))
            texts = res.texts if hasattr(res, "texts") else res
            if len(texts) != len(chunk):
                raise RuntimeError("Inference returned an incomplete batch")
            dt = time.time() - t0
            self.stats["seconds"] += dt
            if os.environ.get("LLM_TRACE"):
                lens = [len(p) for p in prompts]
                print(f"  [llm] chunk n={len(prompts)} max_len={max(lens)} sum_len={sum(lens)} {dt:.1f}s", flush=True)
            try:
                import mlx.core as mx
                mx.clear_cache()
            except Exception:
                pass
            self.stats["prompt_tokens"] += sum(len(p) for p in prompts)
            with _LOCK:
                for (k, (_, _, idxs)), txt in zip(chunk, texts):
                    txt = txt.strip()
                    self.stats["gen_tokens"] += len(self._tok.encode(txt))
                    self.db.execute("INSERT OR REPLACE INTO c VALUES (?,?)", (k, txt))
                    for i in idxs:
                        out[i] = txt
                self.db.commit()
        return out


def model_registry(root: str):
    return {
        "qwen3.5-9b": os.path.join(root, "qwen3.5-9b"),
        "qwen2.5-7b": os.path.join(root, "qwen2.5-7b"),
        "llama3.1-8b": os.path.join(root, "llama3.1-8b"),
        "mistral-7b": os.path.join(root, "mistral-7b"),
        "gemma2-9b": os.path.join(root, "gemma2-9b"),
        "qwen2.5-32b": os.path.join(root, "qwen2.5-32b"),
    }
