"""Controlled synthetic models with *known* shortcuts.

They give the diagnosis module ground truth: when one of these models fails a
test, we know exactly which heuristic produced the decision, which a real
neural model never tells us. Each exposes a soft probability so confidence
features exist, and each is deterministic.

* lexical_overlap  - HANS heuristic: entail iff every hypothesis word is in the premise.
* negation_cue     - contradiction iff the hypothesis contains a negation word,
                     otherwise falls back to content-word overlap.
* length_context   - non-entailment once the premise exceeds a length threshold,
                     a crude proxy for irrelevant-context sensitivity.
* bag_of_bigrams   - word-order shortcut: needs hypothesis bigrams in the premise,
                     so it fails meaning-preserving reorderings such as passivisation.
"""
from __future__ import annotations

import math

from .. import nlp
from ..schemas import NLI3
from .base import ModelAdapter, PredictionCache


def _soft(score: float, k: float = 8.0) -> float:
    return 1 / (1 + math.exp(-k * score))


class SyntheticNLIModel(ModelAdapter):
    task = "nli"
    labels = NLI3
    kind = "synthetic"

    def __init__(self, shortcut: str, cache: PredictionCache | None = None, **params):
        super().__init__(cache)
        self.shortcut = shortcut
        self.name = f"synthetic-{shortcut}"
        self.params = params

    def _one(self, premise: str, hypothesis: str) -> dict[str, float]:
        s = self.shortcut
        if s == "lexical_overlap":
            p_ent = _soft(nlp.lexical_overlap(premise, hypothesis) - 0.99)
            return {"entailment": p_ent, "neutral": (1 - p_ent) * 0.6, "contradiction": (1 - p_ent) * 0.4}
        if s == "negation_cue":
            if nlp.negation_count(hypothesis) > nlp.negation_count(premise):
                return {"entailment": 0.05, "neutral": 0.1, "contradiction": 0.85}
            p_ent = _soft(nlp.content_overlap(premise, hypothesis) - 0.7)
            return {"entailment": p_ent, "neutral": 1 - p_ent, "contradiction": 0.0}
        if s == "length_context":
            limit = self.params.get("max_premise_words", 14)
            n = len(nlp.words(premise))
            if n > limit:
                return {"entailment": 0.1, "neutral": 0.8, "contradiction": 0.1}
            p_ent = _soft(nlp.lexical_overlap(premise, hypothesis) - 0.99)
            return {"entailment": p_ent, "neutral": 1 - p_ent, "contradiction": 0.0}
        if s == "bag_of_bigrams":
            pw, hw = nlp.words(premise), nlp.words(hypothesis)
            pb = set(zip(pw, pw[1:]))
            hb = list(zip(hw, hw[1:]))
            share = sum(b in pb for b in hb) / len(hb) if hb else 0.0
            p_ent = _soft(share - 0.99)
            return {"entailment": p_ent, "neutral": (1 - p_ent) * 0.5, "contradiction": (1 - p_ent) * 0.5}
        raise ValueError(f"unknown shortcut {s}")

    def mechanism(self, premise: str, hypothesis: str) -> str:
        """Diagnostic category of the branch that decided this input. Used as
        per-failure ground truth: a fallback branch (e.g. overlap inside the
        length model) is attributed to what it really is, not to the model name."""
        s = self.shortcut
        if s == "negation_cue":
            return "negation_failure" if nlp.negation_count(hypothesis) > nlp.negation_count(premise) \
                else "lexical_overlap_shortcut"
        if s == "length_context":
            return "irrelevant_context_sensitivity" if len(nlp.words(premise)) > self.params.get("max_premise_words", 14) \
                else "lexical_overlap_shortcut"
        return SHORTCUT_CATEGORY[s]

    def _predict_batch(self, inputs):
        out = []
        for p, h in inputs:
            d = self._one(p, h)
            z = sum(d.values()) or 1.0
            out.append({k: d[k] / z for k in NLI3})
        return out

    def describe(self) -> dict:
        return {"id": self.name, "name": self.name, "kind": self.kind, "task": self.task,
                "revision": "rule-v1", "tokenizer": "spacy", "max_length": None,
                "labels": list(self.labels), "shortcut": self.shortcut, "params": self.params}


# Ground-truth mechanism -> diagnostic category it should be attributed to.
SHORTCUT_CATEGORY = {
    "lexical_overlap": "lexical_overlap_shortcut",
    "negation_cue": "negation_failure",
    "length_context": "irrelevant_context_sensitivity",
    "bag_of_bigrams": "paraphrase_inconsistency",
}
