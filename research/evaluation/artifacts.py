"""Annotation-artifact measurements.

1. Dataset level, hypothesis-only baseline (Poliak et al., 2018; Gururangan et al., 2018):
   a classifier that never sees the premise. Accuracy above the majority class means the
   hypotheses alone leak the label.
2. Dataset level, competency-problem test (Gardner et al., 2021): for a task that needs
   compositional reasoning, no single word should predict the label, i.e.
   p(y | word) = p(y). For every frequent hypothesis word a one-sided z-test against the
   label prior, Bonferroni corrected over words x labels, lists the words that do.
3. Model level, hypothesis-only probe: run each *trained target* with the premise blanked.
   High agreement between its blank-premise and full-input predictions means the model's
   answers are largely decided by the hypothesis alone.
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict

import numpy as np

from ..ingestion.labels import to_space
from ..schemas import Sample
from .stats import wilson

GLUE = ("nyu-mll/glue", "bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c", "mnli/train-00000-of-00001.parquet")
GLUE_LABELS = {0: "entailment", 1: "neutral", 2: "contradiction"}


def mnli_train(n: int | None = 100_000, seed: int = 0):
    """MNLI training pairs from the same pinned GLUE commit as the dev set."""
    import pandas as pd
    from huggingface_hub import hf_hub_download

    repo, rev, fname = GLUE
    df = pd.read_parquet(hf_hub_download(repo, fname, revision=rev, repo_type="dataset"))
    df = df[df["label"].isin(GLUE_LABELS)]
    if n and n < len(df):
        df = df.sample(n=n, random_state=seed)
    df = df.assign(gold=df["label"].map(GLUE_LABELS))
    return df[["premise", "hypothesis", "gold"]].reset_index(drop=True), \
        {"source": f"hf://datasets/{repo}@{rev}/{fname}", "n": int(len(df))}


def _acc(pred, gold) -> dict:
    k = int(sum(p == g for p, g in zip(pred, gold)))
    lo, hi = wilson(k, len(gold))
    return {"accuracy": k / len(gold) if gold else None, "ci95": [lo, hi], "n": len(gold)}


def hypothesis_only_baseline(train, evals: dict[str, list[Sample]]) -> dict:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True, lowercase=True)
    X = vec.fit_transform(train["hypothesis"])
    clf = LogisticRegression(C=2.0, max_iter=3000).fit(X, train["gold"])
    out = {"model": "TF-IDF unigrams+bigrams, logistic regression, hypothesis only",
           "train_size": int(len(train))}
    for name, samples in evals.items():
        if not samples:
            continue
        pred = clf.predict(vec.transform([s.hypothesis or "" for s in samples]))
        pred = [to_space(p, s.label_space) for p, s in zip(pred, samples)]
        gold = [s.gold_label for s in samples]
        maj = Counter(gold).most_common(1)[0][1] / len(gold)
        out[name] = {**_acc(pred, gold), "majority_class": maj}
    feats = np.array(vec.get_feature_names_out())
    out["top_features"] = {lab: feats[np.argsort(-clf.coef_[i])[:12]].tolist() for i, lab in enumerate(clf.classes_)}
    return out


_TOK = re.compile(r"[a-z']+")


def competency_test(train, min_count: int = 20, alpha: float = 0.01, top: int = 12) -> dict:
    """Gardner et al. (2021) single-feature test on hypothesis words."""
    labels = sorted(train["gold"].unique())
    prior = {lab: float((train["gold"] == lab).mean()) for lab in labels}
    df_count: Counter = Counter()
    joint: dict[str, Counter] = defaultdict(Counter)
    for h, g in zip(train["hypothesis"], train["gold"]):
        for w in set(_TOK.findall(h.lower())):
            df_count[w] += 1
            joint[w][g] += 1
    words = [w for w, c in df_count.items() if c >= min_count]
    m = len(words) * len(labels)
    z_crit = _z_one_sided(alpha / m)
    rows = []
    for w in words:
        n = df_count[w]
        for lab in labels:
            p0 = prior[lab]
            ph = joint[w][lab] / n
            z = (ph - p0) / math.sqrt(p0 * (1 - p0) / n)
            rows.append((w, lab, n, ph, z))
    sig = [r for r in rows if r[4] > z_crit]
    out = {"words_tested": len(words), "tests": m, "alpha_familywise": alpha, "z_critical": z_crit,
           "significant_word_label_pairs": len(sig),
           "share_of_words_with_any_artifact": len({r[0] for r in sig}) / len(words) if words else 0.0,
           "label_prior": prior, "top": {}}
    for lab in labels:
        best = sorted((r for r in sig if r[1] == lab), key=lambda r: -r[4])[:top]
        out["top"][lab] = [{"word": w, "count": n, "p_label_given_word": round(ph, 3), "z": round(z, 1)}
                           for w, _, n, ph, z in best]
    return out


def _z_one_sided(p: float) -> float:
    from scipy.stats import norm

    return float(norm.isf(p))


def hypothesis_only_probe(model, samples: list[Sample]) -> dict:
    """Blank the premise and re-query a trained target model."""
    full = model.predict([s.inputs for s in samples])
    blank = model.predict([("", s.hypothesis or "") for s in samples])
    f = [to_space(p.label, s.label_space) for p, s in zip(full, samples)]
    b = [to_space(p.label, s.label_space) for p, s in zip(blank, samples)]
    gold = [s.gold_label for s in samples]
    right = [i for i in range(len(samples)) if f[i] == gold[i]]
    agree = sum(f[i] == b[i] for i in range(len(samples)))
    agree_right = sum(f[i] == b[i] for i in right)
    return {"hyp_only_accuracy": _acc(b, gold)["accuracy"], "full_accuracy": _acc(f, gold)["accuracy"],
            "agreement_with_full": agree / len(samples) if samples else None,
            "agreement_when_full_correct": agree_right / len(right) if right else None, "n": len(samples)}
