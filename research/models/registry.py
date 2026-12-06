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
from .llm_judge import LLMNLIJudge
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
    # v2 ladder: modern encoders (DeBERTa-v3, He et al., 2021) and large models, so the
    # RQ3 correlation runs over models that actually differ on HANS instead of all sitting
    # at chance. `trained_on` lists held-out sets a checkpoint saw in training; RQ3 drops
    # a model from any test whose held-out target it was trained on.
    "deberta-v3-xsmall-nli": {"kind": "hf", "task": "nli", "hub_id": "cross-encoder/nli-deberta-v3-xsmall",
                              "family": "DeBERTa-v3", "params": "22M", "role": "target", "trained_on": ["snli", "mnli"]},
    "deberta-v3-small-nli": {"kind": "hf", "task": "nli", "hub_id": "cross-encoder/nli-deberta-v3-small",
                             "family": "DeBERTa-v3", "params": "44M", "role": "target", "trained_on": ["snli", "mnli"]},
    "deberta-v3-base-nli": {"kind": "hf", "task": "nli", "hub_id": "cross-encoder/nli-deberta-v3-base",
                            "family": "DeBERTa-v3", "params": "86M", "role": "target", "trained_on": ["snli", "mnli"]},
    "deberta-v3-base-mnli": {"kind": "hf", "task": "nli", "hub_id": "MoritzLaurer/DeBERTa-v3-base-mnli",
                             "family": "DeBERTa-v3", "params": "86M", "role": "target", "trained_on": ["mnli"]},
    "roberta-large-mnli": {"kind": "hf", "task": "nli", "hub_id": "FacebookAI/roberta-large-mnli",
                           "family": "RoBERTa", "params": "355M", "role": "target", "trained_on": ["mnli"]},
    "bart-large-mnli": {"kind": "hf", "task": "nli", "hub_id": "facebook/bart-large-mnli",
                        "family": "BART", "params": "407M", "role": "target", "trained_on": ["mnli"]},
    "deberta-v3-base-anli": {"kind": "hf", "task": "nli", "hub_id": "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli",
                             "family": "DeBERTa-v3", "params": "86M", "role": "target",
                             "trained_on": ["mnli", "fever", "anli"]},
    # Independent validator / NLI judge (never a target). v1 single judge, kept for the
    # `judges: legacy` ablation and backwards-compatible runs.
    "validator-distilroberta": {"kind": "hf", "task": "nli", "hub_id": "cross-encoder/nli-distilroberta-base",
                                "family": "DistilRoBERTa", "params": "82M", "role": "validator"},
    # v2 judge ensemble: two strong NLI models trained on adversarial / de-biased data
    # (ANLI, WANLI, LingNLI) plus an instruction-tuned LLM that was never fine-tuned on
    # MNLI, so the three do not share one training set's shortcuts.
    "judge-deberta-v3-large": {"kind": "hf", "task": "nli",
                               "hub_id": "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli",
                               "family": "DeBERTa-v3", "params": "435M", "role": "validator"},
    "judge-roberta-large-anli": {"kind": "hf", "task": "nli",
                                 "hub_id": "ynie/roberta-large-snli_mnli_fever_anli_R1_R2_R3-nli",
                                 "family": "RoBERTa", "params": "355M", "role": "validator"},
    "judge-qwen2.5-1.5b": {"kind": "llm", "task": "nli", "hub_id": "Qwen/Qwen2.5-1.5B-Instruct",
                           "family": "Qwen2.5 (instruction-tuned LLM)", "params": "1.5B", "role": "validator"},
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
JUDGE_SETS = {"ensemble": ["judge-deberta-v3-large", "judge-roberta-large-anli", "judge-qwen2.5-1.5b"],
              "legacy": [VALIDATOR]}

_INSTANCES: dict[str, ModelAdapter] = {}
# Fine-tuned checkpoints (Tier 3) register themselves at import; see refresh_finetuned().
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


def refresh_finetuned() -> list[str]:
    """Register (or re-register) every fine-tuned checkpoint under data/finetuned/."""
    from ..debias.train import finetuned_specs

    specs = finetuned_specs()
    for name, spec in specs.items():
        if MODELS.get(name, {}).get("cache_tag") != spec["cache_tag"]:
            _INSTANCES.pop(name, None)       # retrained: drop the stale adapter
        MODELS[name] = spec
    return list(specs)


def get_model(name: str, cache: bool = True) -> ModelAdapter:
    if name in _INSTANCES:
        return _INSTANCES[name]
    if name not in MODELS:
        refresh_finetuned()
    spec = MODELS[name]
    c = shared_cache() if cache else None
    if spec["kind"] == "hf":
        rev = spec.get("revision") or locked_revision(spec["hub_id"])
        m: ModelAdapter = HFNLIModel(name, spec["hub_id"], rev, cache=c, label_map=spec.get("label_map"),
                                     cache_tag=spec.get("cache_tag"))
    elif spec["kind"] == "llm":
        m = LLMNLIJudge(name, spec["hub_id"], spec.get("revision") or locked_revision(spec["hub_id"]), cache=c)
    else:
        m = SyntheticNLIModel(spec["shortcut"], cache=c)
    _INSTANCES[name] = m
    return m


try:  # pragma: no cover - only fails on a corrupt checkpoint folder
    refresh_finetuned()
except Exception:
    pass
