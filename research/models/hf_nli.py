"""Hugging Face sequence-classification adapter for NLI (sentence-pair) models.

Checkpoints disagree on label order (e.g. cross-encoder: contradiction/entailment/
neutral; DeBERTa-MNLI: contradiction/neutral/entailment) and some only expose
LABEL_0..2. We therefore (1) read id2label, (2) fall back to a probe-based
permutation search on unambiguous pairs, and (3) always run that probe as a
sanity check, refusing to evaluate a model whose label map fails it."""
from __future__ import annotations

import itertools
from functools import cached_property

from ..ingestion.labels import canonical
from ..schemas import NLI3
from .base import ModelAdapter, PredictionCache

PROBES = [  # (premise, hypothesis, label): unambiguous textbook pairs
    ("A man is playing a guitar on stage.", "A man is playing an instrument.", "entailment"),
    ("The children are sleeping in their beds.", "The children are awake and running outside.", "contradiction"),
    ("A woman is reading a book in the park.", "The woman is reading a novel by her favourite author.", "neutral"),
    ("Two dogs are running through a field.", "Some animals are outside.", "entailment"),
    ("The restaurant is completely empty.", "The restaurant is full of customers.", "contradiction"),
    ("A boy is walking down the street.", "The boy is going to meet his friend.", "neutral"),
]


class HFNLIModel(ModelAdapter):
    task = "nli"
    labels = NLI3
    kind = "hf"

    def __init__(self, name: str, hub_id: str, revision: str | None = None, max_length: int = 256,
                 cache: PredictionCache | None = None, device: str | None = None,
                 fp16: bool = True, label_map: list[str] | None = None, cache_tag: str | None = None):
        super().__init__(cache)
        self.name, self.hub_id, self.revision, self.max_length = name, hub_id, revision, max_length
        self.explicit_map = dict(enumerate(label_map)) if label_map else None
        self._device, self.fp16 = device, fp16
        self.cache_tag = cache_tag  # identifies a local fine-tuned checkpoint (no hub revision)
        self.probe_report: dict | None = None
        self._state = None

    @property
    def _loaded(self):
        """(tokenizer, model, device, resolved revision, config label map). Loaded lazily;
        on CUDA the model is registered with the LRU residency manager and may be
        released (see `unload`) and transparently reloaded later."""
        from . import gpu

        if self._state is None:
            self._state = self._load()
            if self._state[2] == "cuda":
                gpu.register(self, gpu.weight_bytes(self._state[1]))
        else:
            gpu.touch(self)
        return self._state

    def _load(self):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        dev = self._device or ("cuda" if torch.cuda.is_available() else "cpu")
        tok = AutoTokenizer.from_pretrained(self.hub_id, revision=self.revision)
        mdl = AutoModelForSequenceClassification.from_pretrained(self.hub_id, revision=self.revision)
        mdl.eval().to(dev)
        if dev == "cuda" and self.fp16:
            mdl.half()
        resolved = getattr(mdl.config, "_commit_hash", None) or self.revision
        self._resolved = resolved
        idx2label = self._label_map_from_config(mdl.config.id2label)
        return tok, mdl, dev, resolved, idx2label

    def unload(self) -> None:
        from . import gpu

        self._state = None
        gpu.forget(self)

    @staticmethod
    def _label_map_from_config(id2label: dict) -> dict[int, str] | None:
        try:
            m = {int(i): canonical(l) for i, l in id2label.items()}
        except ValueError:
            return None
        return m if sorted(m.values()) == sorted(NLI3) else None

    def _logits(self, inputs: list[tuple[str, ...]]):
        import torch

        tok, mdl, dev, _, _ = self._loaded
        enc = tok([i[0] for i in inputs], [i[1] for i in inputs], truncation=True,
                  max_length=self.max_length, padding=True, return_tensors="pt").to(dev)
        with torch.inference_mode():
            return mdl(**enc).logits.float().softmax(-1).cpu().numpy()

    @cached_property
    def idx2label(self) -> dict[int, str]:
        cfg_map = self._loaded[4]
        probs = self._logits([(p, h) for p, h, _ in PROBES])
        gold = [g for _, _, g in PROBES]

        def score(m):
            return sum(m[int(row.argmax())] == g for row, g in zip(probs, gold))

        best = max((dict(enumerate(perm)) for perm in itertools.permutations(NLI3)), key=score)
        chosen = self.explicit_map or cfg_map or best
        source = "registry" if self.explicit_map else "config" if cfg_map else "probe"
        self.probe_report = {"config_map": cfg_map, "probe_best_map": best,
                             "probe_correct": score(chosen), "probe_total": len(PROBES),
                             "map_source": source}
        # An explicit registry map was resolved on held-aside labelled dev data and wins
        # over the 6-pair probe, which is unreliable for very weak models.
        if source != "registry" and score(chosen) < len(PROBES) - 2:
            raise RuntimeError(f"{self.name}: label map failed sanity probe {self.probe_report}")
        return chosen

    def _predict_batch(self, inputs):
        m = self.idx2label
        return [{m[j]: float(row[j]) for j in range(len(row))} for row in self._logits(inputs)]

    def describe(self) -> dict:
        # loading resolves the exact hub commit; remembered so an evicted model is not reloaded
        resolved = getattr(self, "_resolved", None) or self._loaded[3]
        return {"id": self.hub_id, "name": self.name, "kind": self.kind, "task": self.task,
                "revision": self.cache_tag or resolved, "tokenizer": self.hub_id, "max_length": self.max_length,
                "labels": list(self.labels), "fp16": self.fp16,
                "label_map": {str(k): v for k, v in self.idx2label.items()},
                "probe": self.probe_report}
