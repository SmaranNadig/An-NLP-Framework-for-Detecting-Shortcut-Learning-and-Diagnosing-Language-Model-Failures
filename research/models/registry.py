"""Model registry.

Exact hub revisions come from configs/models.lock.json (written by
scripts/download_models.py) so every run uses the same weights.

Target models form a *size ladder within one architecture* (BERT tiny -> medium,
Turc et al., 2019, fine-tuned on MNLI by Bhargava et al., 2021) plus DistilBERT,
which lets us ask whether diagnostic scores track held-out weaknesses across
model capacity. The validator is a different family (DistilRoBERTa cross-encoder)
and may never be a target."""
from __future__ import annotations

import json

from ..utils import ROOT
from .base import ModelAdapter, PredictionCache
from .hf_nli import HFNLIModel
from .synthetic import SyntheticNLIModel

# prajjwal1 checkpoints expose only LABEL_0..2. Their order was resolved by accuracy on
# 500 labelled MNLI dev-matched pairs *outside* the evaluation subset (best permutation
# 0.61-0.74 accuracy vs <= 0.41 for the runner-up; see docs/CHECKLIST.md).
PRAJJWAL_MAP = ["contradiction", "entailment", "neutral"]

MODELS: dict[str, dict] = {
    "bert-tiny-mnli": {"kind": "hf", "task": "nli", "hub_id": "prajjwal1/bert-tiny-mnli",
                       "family": "BERT", "params": "4.4M", "role": "target", "label_map": PRAJJWAL_MAP},
    "bert-mini-mnli": {"kind": "hf", "task": "nli", "hub_id": "prajjwal1/bert-mini-mnli",
                       "family": "BERT", "params": "11M", "role": "target", "label_map": PRAJJWAL_MAP},
    "bert-small-mnli": {"kind": "hf", "task": "nli", "hub_id": "prajjwal1/bert-small-mnli",
                        "family": "BERT", "params": "29M", "role": "target", "label_map": PRAJJWAL_MAP},
    "bert-medium-mnli": {"kind": "hf", "task": "nli", "hub_id": "prajjwal1/bert-medium-mnli",
                         "family": "BERT", "params": "41M", "role": "target", "label_map": PRAJJWAL_MAP},
    "distilbert-mnli": {"kind": "hf", "task": "nli", "hub_id": "typeform/distilbert-base-uncased-mnli",
                        "family": "DistilBERT", "params": "66M", "role": "target"},
    # Independent validator / NLI judge (different family; never a target).
    "validator-distilroberta": {"kind": "hf", "task": "nli", "hub_id": "cross-encoder/nli-distilroberta-base",
                                "family": "DistilRoBERTa", "params": "82M", "role": "validator"},
    # Synthetic shortcut models (ground truth for attribution).
    "synthetic-lexical_overlap": {"kind": "synthetic", "task": "nli", "shortcut": "lexical_overlap",
                                  "family": "rule", "role": "synthetic"},
    "synthetic-negation_cue": {"kind": "synthetic", "task": "nli", "shortcut": "negation_cue",
                               "family": "rule", "role": "synthetic"},
    "synthetic-length_context": {"kind": "synthetic", "task": "nli", "shortcut": "length_context",
                                 "family": "rule", "role": "synthetic"},
    "synthetic-bag_of_bigrams": {"kind": "synthetic", "task": "nli", "shortcut": "bag_of_bigrams",
                                 "family": "rule", "role": "synthetic"},
}
VALIDATOR = "validator-distilroberta"

_INSTANCES: dict[str, ModelAdapter] = {}
_CACHE: PredictionCache | None = None


def locked_revision(hub_id: str) -> str | None:
    p = ROOT / "configs" / "models.lock.json"
    if p.exists():
        return json.loads(p.read_text()).get(hub_id, {}).get("revision")
    return None


def shared_cache() -> PredictionCache:
    global _CACHE
    if _CACHE is None:
        _CACHE = PredictionCache()
    return _CACHE


def get_model(name: str, cache: bool = True) -> ModelAdapter:
    if name in _INSTANCES:
        return _INSTANCES[name]
    spec = MODELS[name]
    c = shared_cache() if cache else None
    if spec["kind"] == "hf":
        rev = spec.get("revision") or locked_revision(spec["hub_id"])
        m: ModelAdapter = HFNLIModel(name, spec["hub_id"], rev, cache=c, label_map=spec.get("label_map"))
    else:
        m = SyntheticNLIModel(spec["shortcut"], cache=c)
    _INSTANCES[name] = m
    return m
