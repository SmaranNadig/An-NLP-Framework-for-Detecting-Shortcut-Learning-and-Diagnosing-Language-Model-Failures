"""Model adapter interface and a persistent inference cache.

The cache key covers everything that can change an output: model id, resolved
revision, tokenizer, max length and the exact input strings. Identical requests
are never re-run, which also makes multi-seed policy comparisons cheap and
exactly reproducible."""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from abc import ABC, abstractmethod
from pathlib import Path

from ..schemas import Prediction
from ..utils import DATA, stable_hash


class PredictionCache:
    def __init__(self, path: Path = DATA / "cache" / "predictions.sqlite"):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.execute("CREATE TABLE IF NOT EXISTS pred (k TEXT PRIMARY KEY, v TEXT)")
        self._lock = threading.Lock()

    def get(self, key: str) -> Prediction | None:
        with self._lock:
            row = self._db.execute("SELECT v FROM pred WHERE k=?", (key,)).fetchone()
        if row is None:
            return None
        d = json.loads(row[0])
        return Prediction(label=d["label"], probs=d["probs"], latency_ms=d["latency_ms"], cached=True)

    def put_many(self, items: list[tuple[str, Prediction]]) -> None:
        with self._lock:
            self._db.executemany("INSERT OR REPLACE INTO pred VALUES (?, ?)",
                                 [(k, json.dumps(p.to_dict())) for k, p in items])
            self._db.commit()


class ModelAdapter(ABC):
    """A task model mapping inputs to a label distribution in its *native* label space."""

    name: str
    task: str
    labels: tuple[str, ...]
    kind: str = "hf"

    def __init__(self, cache: PredictionCache | None = None):
        self.cache = cache
        self.queries = 0          # real (non-cached) forward passes
        self.requests = 0         # all prediction requests incl. cache hits

    @abstractmethod
    def _predict_batch(self, inputs: list[tuple[str, ...]]) -> list[dict[str, float]]: ...

    @abstractmethod
    def describe(self) -> dict: ...

    def cache_key(self, inp: tuple[str, ...]) -> str:
        if not hasattr(self, "_key_prefix"):
            d = self.describe()
            self._key_prefix = (d["id"], d.get("revision"), d.get("tokenizer"), d.get("max_length"),
                                json.dumps(d.get("label_map"), sort_keys=True), d.get("fp16"))
        return stable_hash(*self._key_prefix, *inp, n=32)

    def predict(self, inputs: list[tuple[str, ...]], batch_size: int = 32) -> list[Prediction]:
        self.requests += len(inputs)
        out: list[Prediction | None] = [None] * len(inputs)
        todo = []
        for i, inp in enumerate(inputs):
            hit = self.cache.get(self.cache_key(inp)) if self.cache else None
            if hit is not None:
                out[i] = hit
            else:
                todo.append(i)
        new = []
        for s in range(0, len(todo), batch_size):
            idx = todo[s:s + batch_size]
            t0 = time.perf_counter()
            probs = self._predict_batch([inputs[i] for i in idx])
            ms = (time.perf_counter() - t0) * 1000 / len(idx)
            self.queries += len(idx)
            for i, p in zip(idx, probs):
                pred = Prediction(label=max(p, key=p.get), probs=p, latency_ms=round(ms, 3))
                out[i] = pred
                new.append((self.cache_key(inputs[i]), pred))
        if self.cache and new:
            self.cache.put_many(new)
        return out  # type: ignore[return-value]

    def predict_one(self, inp: tuple[str, ...]) -> Prediction:
        return self.predict([inp])[0]
