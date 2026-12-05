"""Linguistic + behavioural features.

`selection_context` is what the contextual bandit sees *before* testing a sample
(no peeking at transformed outputs). `failure_features` describes an evaluated
attempt for attribution.
"""
from __future__ import annotations

import numpy as np

from .. import nlp
from ..ingestion.labels import to_space
from ..schemas import Prediction, Sample

CONTEXT_NAMES = ["bias", "gold_entailment", "gold_contradiction", "orig_correct", "orig_confidence",
                 "lexical_overlap", "content_overlap", "subsequence", "hyp_has_svo", "prem_has_svo",
                 "prem_negation", "hyp_negation", "prem_len", "hyp_len", "sample_fail_rate"]


def _sample_feats(s: Sample) -> dict:
    p, h = s.premise or "", s.hypothesis or ""
    return {"lexical_overlap": nlp.lexical_overlap(p, h), "content_overlap": nlp.content_overlap(p, h),
            "subsequence": float(nlp.is_subsequence(p, h)),
            "hyp_has_svo": float(nlp.main_svo(nlp.parse(h)) is not None),
            "prem_has_svo": float(nlp.main_svo(nlp.parse(p)) is not None),
            "prem_negation": float(nlp.negation_count(p) > 0), "hyp_negation": float(nlp.negation_count(h) > 0),
            "prem_len": min(len(nlp.words(p)), 40) / 40, "hyp_len": min(len(nlp.words(h)), 20) / 20}


_FEAT_CACHE: dict[str, dict] = {}


def sample_features(s: Sample) -> dict:
    if s.sample_id not in _FEAT_CACHE:
        _FEAT_CACHE[s.sample_id] = _sample_feats(s)
    return _FEAT_CACHE[s.sample_id]


def selection_context(s: Sample, orig: Prediction, fails: int, tries: int) -> np.ndarray:
    f = sample_features(s)
    pred = to_space(orig.label, s.label_space)
    return np.array([1.0, float(s.gold_label == "entailment"), float(s.gold_label == "contradiction"),
                     float(pred == s.gold_label), max(orig.probs.values()),
                     f["lexical_overlap"], f["content_overlap"], f["subsequence"], f["hyp_has_svo"],
                     f["prem_has_svo"], f["prem_negation"], f["hyp_negation"], f["prem_len"], f["hyp_len"],
                     fails / tries if tries else 0.0])


IV_NAMES = ["role_reversal", "negation", "distractor", "entity_substitution", "passivization",
            "subsequence", "constituent", "hypernym"]

FAILURE_FEATURE_NAMES = [
    *(f"iv_{n}" for n in IV_NAMES),
    "invariance_test", "orig_correct", "pred_flip", "pred_entailment", "conf_drop",
    "overlap_after", "overlap_delta", "displacement_after", "negation_delta", "length_delta",
    "bigram_overlap_after", "validation_conf", "other_models_fail_rate",
]


def bigram_overlap(p: str, h: str) -> float:
    pw, hw = nlp.words(p), nlp.words(h)
    pb, hb = set(zip(pw, pw[1:])), list(zip(hw, hw[1:]))
    return sum(b in pb for b in hb) / len(hb) if hb else 0.0


def failure_features(att: dict, other_fail_rate: float | None = None) -> dict:
    p0, h0 = att["orig_premise"] or "", att["orig_hypothesis"] or ""
    p1, h1 = att["premise"] or "", att["hypothesis"] or ""
    iv = att["intervention"]
    ov0, ov1 = nlp.lexical_overlap(p0, h0), nlp.lexical_overlap(p1, h1)
    orig_conf = att["orig_probs"].get(att["orig_pred_native"], 0.0)
    new_conf = att["pred_probs"].get(att["orig_pred_native"], 0.0)
    f = {f"iv_{n}": float(iv == n) for n in IV_NAMES}
    f.update({
        "invariance_test": float(att["test_type"] == "invariance"),
        "orig_correct": float(att["orig_correct"]),
        "pred_flip": float(att["pred_label"] != att["orig_pred_label"]),
        "pred_entailment": float(att["pred_label"] == "entailment"),
        "conf_drop": orig_conf - new_conf,
        "overlap_after": ov1, "overlap_delta": ov1 - ov0,
        "displacement_after": nlp.syntactic_displacement(p1, h1),
        "negation_delta": float(nlp.negation_count(h1) - nlp.negation_count(h0)),
        "length_delta": (len(nlp.words(p1)) - len(nlp.words(p0))) / 10,
        "bigram_overlap_after": bigram_overlap(p1, h1),
        "validation_conf": att.get("validation_conf") or 0.0,
        "other_models_fail_rate": other_fail_rate if other_fail_rate is not None else 0.0,
    })
    return f
