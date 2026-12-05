"""Failure attribution.

Categories (multi-label; "unclassified" when no rule fires):
  lexical_overlap_shortcut, negation_failure, syntactic_role_failure,
  irrelevant_context_sensitivity, paraphrase_inconsistency, entity_failure,
  unclassified

Three attributors are compared:
* flip_only      - baseline: intervention family -> one category, no evidence
* rules          - interpretable rules over linguistic evidence (overlap,
                   displacement, negation, bigram overlap, confidence)
* logreg         - one-vs-rest logistic regression on `failure_features`
                   trained on labelled failures (synthetic ground truth and/or
                   human labels), evaluated with group splits by parent sample

All outputs carry `verification="behavioral_evidence_only"`: a failure on a
"role reversal" test does not prove the model internally used that heuristic.
"""
from __future__ import annotations

import numpy as np

from .features import FAILURE_FEATURE_NAMES

CATEGORIES = ["lexical_overlap_shortcut", "negation_failure", "syntactic_role_failure",
              "irrelevant_context_sensitivity", "paraphrase_inconsistency", "entity_failure",
              # v2: the other two HANS heuristics and lexical-semantic (taxonomic) reasoning
              "subsequence_shortcut", "constituent_shortcut", "lexical_semantics_failure"]

FLIP_ONLY = {"role_reversal": "syntactic_role_failure", "negation": "negation_failure",
             "distractor": "irrelevant_context_sensitivity", "entity_substitution": "entity_failure",
             "passivization": "paraphrase_inconsistency", "subsequence": "subsequence_shortcut",
             "constituent": "constituent_shortcut", "hypernym": "lexical_semantics_failure"}


def flip_only(att: dict, f: dict) -> list[str]:
    return [FLIP_ONLY.get(att["intervention"], "unclassified")]


def rules(att: dict, f: dict) -> tuple[list[str], list[str]]:
    """Returns (categories, evidence strings)."""
    cats, ev = [], []
    iv = att["intervention"]
    ent = f["pred_entailment"] > 0.5
    if iv == "role_reversal":
        if ent and f["overlap_after"] >= 0.9:
            cats.append("lexical_overlap_shortcut")
            ev.append(f"predicted entailment with {f['overlap_after']:.0%} lexical overlap")
        if f["displacement_after"] > 0 or ent:
            cats.append("syntactic_role_failure")
            ev.append(f"agent/patient swapped (displacement={f['displacement_after']:.2f}) but label kept")
    elif iv == "negation":
        if ent:
            cats.append("negation_failure")
            ev.append("added negation ignored: still predicts entailment")
            if f["overlap_after"] >= 0.8:
                cats.append("lexical_overlap_shortcut")
                ev.append(f"overlap {f['overlap_after']:.0%} after negation")
        else:
            cats.append("negation_failure")
            ev.append("negated hypothesis judged neutral instead of contradiction")
    elif iv == "distractor":
        if f["negation_delta"] > 0 and att.get("pred_label") != "entailment":
            # Naik-style tautology ("and false is not true") adds a bare negation cue
            cats.append("negation_failure")
            ev.append("tautology introduced a negation word and the prediction moved away from entailment "
                      "(negation treated as a contradiction cue, not as a scoped operator)")
        else:
            cats.append("irrelevant_context_sensitivity")
        ev.append(f"irrelevant material changed prediction ({att['orig_pred_label']} -> {att['pred_label']})")
        if f["length_delta"] > 0.5 and att.get("variant") == "premise_sentence":
            ev.append(f"premise grew by {f['length_delta'] * 10:.0f} words")
    elif iv == "passivization":
        cats.append("paraphrase_inconsistency")
        ev.append(f"voice change altered prediction; bigram overlap fell to {f['bigram_overlap_after']:.0%}")
        if f["bigram_overlap_after"] < 0.5 and not ent:
            cats.append("lexical_overlap_shortcut")
            ev.append("prediction tracks surface word order rather than meaning")
    elif iv == "entity_substitution":
        cats.append("entity_failure")
        ev.append("renaming an entity changed the prediction")
    elif iv == "subsequence":
        if ent:
            cats.append("subsequence_shortcut")
            ev.append("hypothesis is a contiguous substring of the premise and was judged entailed")
            if f["overlap_after"] >= 0.9:
                cats.append("lexical_overlap_shortcut")
                ev.append(f"{f['overlap_after']:.0%} of hypothesis words occur in the premise")
    elif iv == "constituent":
        if ent:
            cats.append("constituent_shortcut")
            ev.append("the premise only *embeds* the claim under a non-veridical operator, "
                      "yet the model treats it as asserted")
            if f["overlap_after"] >= 0.9:  # the constituent heuristic is a special case of overlap
                cats.append("lexical_overlap_shortcut")
                ev.append(f"{f['overlap_after']:.0%} of hypothesis words occur in the premise")
    elif iv == "hypernym":
        cats.append("lexical_semantics_failure")
        if ent and f["overlap_after"] >= 0.8:
            cats.append("lexical_overlap_shortcut")
            ev.append("general -> specific judged entailed: the model ignores the direction of the is-a link")
        else:
            ev.append("specific -> general not judged entailed: the hypernym relation was not used")
    if not cats:
        cats = ["unclassified"]
    return cats, ev


def diagnose(att: dict, f: dict) -> dict:
    cats, ev = rules(att, f)
    corroborated = f.get("other_models_fail_rate", 0) >= 0.5
    return {"attempt_id": att["attempt_id"], "categories": cats, "flip_only": flip_only(att, f),
            "evidence": ev, "confidence_drop": round(f["conf_drop"], 4),
            "verification": "behavioral_evidence_only",
            "cross_model": "shared_with_other_models" if corroborated else "model_specific"}


class LogRegAttributor:
    def __init__(self, feature_names: list[str] | None = None, C: float = 1.0):
        self.names = feature_names or FAILURE_FEATURE_NAMES
        self.C = C
        self.models: dict[str, object] = {}

    def _X(self, feats: list[dict]) -> np.ndarray:
        return np.array([[f[n] for n in self.names] for f in feats])

    def fit(self, feats: list[dict], labels: list[list[str]]):
        from sklearn.linear_model import LogisticRegression

        X = self._X(feats)
        for c in CATEGORIES:
            y = np.array([c in ls for ls in labels])
            if y.all() or not y.any():
                self.models[c] = bool(y.any())
                continue
            self.models[c] = LogisticRegression(C=self.C, max_iter=2000, class_weight="balanced").fit(X, y)
        return self

    def predict(self, feats: list[dict], threshold: float = 0.5) -> list[list[str]]:
        X = self._X(feats)
        probs = {}
        for c, m in self.models.items():
            probs[c] = np.full(len(X), float(m)) if isinstance(m, bool) else m.predict_proba(X)[:, 1]
        out = []
        for i in range(len(X)):
            ls = [c for c in CATEGORIES if probs.get(c) is not None and probs[c][i] >= threshold]
            out.append(ls or [max(CATEGORIES, key=lambda c: probs[c][i] if c in probs else -1)])
        return out

    def coefficients(self) -> dict:
        return {c: dict(zip(self.names, np.round(m.coef_[0], 3).tolist()))
                for c, m in self.models.items() if not isinstance(m, bool)}
