"""Bias-only model for product-of-experts debiasing (Clark et al., 2019; He et al., 2019).

The bias model sees *only* the shortcut cues the diagnosis named: how much of the
hypothesis appears in the premise, whether it is a contiguous piece of the premise,
negation words, and length. It is trained on MNLI slice C (disjoint from the main model's
data), so it learns how far those cues alone predict the label.

During product-of-experts training the main model's log-probabilities are added to the bias
model's before the softmax. Examples the bias already gets right then give the main model
little gradient, so it is pushed to learn what the shortcut cannot explain. At test time the
main model is used alone.
"""
from __future__ import annotations

import math
import re

import numpy as np

from ..schemas import NLI3

_TOK = re.compile(r"[a-z0-9']+")
NEG = {"no", "not", "never", "nothing", "nobody", "none", "nowhere", "neither", "nor", "n't", "cannot"}
FEATURES = ["overlap_rate", "all_words_in_premise", "is_subsequence", "bigram_overlap", "neg_in_hypothesis",
            "neg_in_premise", "neg_only_in_hypothesis", "log_len_hypothesis", "log_len_premise",
            "hypothesis_shorter", "new_words_in_hypothesis"]


def _toks(s: str) -> list[str]:
    s = (s or "").lower().replace("n't", " n't")
    return _TOK.findall(s)


def _contiguous(h: list[str], p: list[str]) -> bool:
    n = len(h)
    return n > 0 and any(p[i:i + n] == h for i in range(len(p) - n + 1))


def shortcut_features(premise: str, hypothesis: str) -> list[float]:
    p, h = _toks(premise), _toks(hypothesis)
    ps = set(p)
    hit = [w in ps for w in h]
    rate = sum(hit) / len(h) if h else 0.0
    pb = set(zip(p, p[1:]))
    hb = list(zip(h, h[1:]))
    big = sum(b in pb for b in hb) / len(hb) if hb else 0.0
    nh, np_ = any(w in NEG for w in h), any(w in NEG for w in p)
    return [rate, float(rate == 1.0), float(_contiguous(h, p)), big, float(nh), float(np_), float(nh and not np_),
            math.log1p(len(h)), math.log1p(len(p)), float(len(h) < len(p)), float(len(h) - sum(hit))]


class BiasModel:
    """Multinomial logistic regression on shortcut features; outputs NLI3 probabilities."""

    def __init__(self, C: float = 1.0):
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        self.clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000))

    def fit(self, premises, hypotheses, labels) -> "BiasModel":
        X = np.array([shortcut_features(p, h) for p, h in zip(premises, hypotheses)])
        self.clf.fit(X, list(labels))
        return self

    def proba(self, premises, hypotheses) -> np.ndarray:
        """(n, 3) probabilities in NLI3 order."""
        X = np.array([shortcut_features(p, h) for p, h in zip(premises, hypotheses)])
        P = self.clf.predict_proba(X)
        order = [list(self.clf.classes_).index(lab) for lab in NLI3]
        return P[:, order]

    def coefficients(self) -> dict:
        lr = self.clf[-1]
        return {lab: dict(zip(FEATURES, np.round(lr.coef_[list(lr.classes_).index(lab)], 3).tolist())) for lab in NLI3}

    def accuracy(self, samples) -> dict:
        """Accuracy of the bias alone on labelled samples (NLI2 samples scored in NLI2)."""
        from ..ingestion.labels import to_space

        P = self.proba([s.premise for s in samples], [s.hypothesis for s in samples])
        pred = [NLI3[int(i)] for i in P.argmax(1)]
        ok = [to_space(p, s.label_space) == s.gold_label for p, s in zip(pred, samples)]
        return {"accuracy": float(np.mean(ok)) if ok else None, "n": len(ok)}
