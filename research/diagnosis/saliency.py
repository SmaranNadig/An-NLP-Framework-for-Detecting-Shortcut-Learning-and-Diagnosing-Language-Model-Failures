"""Token-level evidence for *why* a model failed a test.

Behavioural failures say *that* a model broke; attribution says *which words carried
the decision*. Two methods:

* Occlusion / leave-one-word-out (Li, Monroe & Jurafsky, 2016, "representation
  erasure"): delete one word, re-query, measure the drop in probability of the predicted
  label. Model-agnostic, so it also runs on the rule-based synthetic models, where it
  supplies RQ2 with features that separate "the decision hinged on *not*" from "the
  decision hinged on premise length / extra material".
* Integrated Gradients (Sundararajan et al., 2017) for neural targets: path integral of
  gradients from a [PAD]-embedding baseline to the input embedding (special tokens kept),
  Riemann sum with `steps` points. Used for the white-box saliency study.

Both are reduced to the same *group shares*: the fraction of positive attribution mass
(toward the predicted label) that falls on
  overlap   hypothesis words that also occur in the premise
  hyp_new   hypothesis words absent from the premise
  prem_new  premise words absent from the hypothesis (context / distractors)
  negation  negation cues anywhere
A model that answers by lexical overlap puts most of its mass on `overlap`.
Attribution is still evidence about the model's behaviour, not proof of mechanism.
"""
from __future__ import annotations

import re

import numpy as np

from .. import nlp

GROUPS = ("overlap", "hyp_new", "prem_new", "negation")
OCCLUSION_FEATURES = [f"occl_{g}_share" for g in GROUPS] + ["occl_max_drop"]


def _norm(w: str) -> str:
    return re.sub(r"[^\w']", "", w.lower())


def _group(side: str, word: str, prem_words: set[str], hyp_words: set[str]) -> str:
    w = _norm(word)
    if w in nlp.NEGATION_CUES:
        return "negation"
    if side == "h":
        return "overlap" if w in prem_words else "hyp_new"
    return "prem_new" if w not in hyp_words else "overlap"


def group_shares(items: list[tuple[str, str, float]]) -> dict[str, float]:
    """items: (side 'p'|'h', word, attribution toward the predicted label)."""
    prem = {_norm(w) for s, w, _ in items if s == "p"}
    hyp = {_norm(w) for s, w, _ in items if s == "h"}
    pos = {g: 0.0 for g in GROUPS}
    for side, w, a in items:
        if a > 0:
            pos[_group(side, w, prem, hyp)] += a
    tot = sum(pos.values())
    return {g: (pos[g] / tot if tot > 1e-12 else 0.0) for g in GROUPS}


# ------------------------------------------------------------------ occlusion

def _drop_token(doc, i: int) -> str:
    return nlp.normalise_space("".join(t.text_with_ws for t in doc if t.i != i))


def occlusion(model, premise: str, hypothesis: str, label: str | None = None) -> list[tuple[str, str, float]]:
    """Leave-one-word-out attributions toward `label` (default: the model's prediction)."""
    full = model.predict_one((premise, hypothesis))
    label = label or full.label
    base = full.probs.get(label, 0.0)
    pd, hd = nlp.parse(premise), nlp.parse(hypothesis)
    slots, inputs = [], []
    for side, doc in (("p", pd), ("h", hd)):
        for t in doc:
            if t.is_punct or t.is_space:
                continue
            slots.append((side, t.text))
            new = _drop_token(doc, t.i)
            inputs.append((new, hypothesis) if side == "p" else (premise, new))
    if not inputs:
        return []
    preds = model.predict(inputs)
    return [(s, w, base - p.probs.get(label, 0.0)) for (s, w), p in zip(slots, preds)]


def occlusion_features(model, att: dict) -> dict[str, float]:
    items = occlusion(model, att["premise"] or "", att["hypothesis"] or "", att.get("pred_native"))
    sh = group_shares(items)
    out = {f"occl_{g}_share": sh[g] for g in GROUPS}
    out["occl_max_drop"] = max((a for _, _, a in items), default=0.0)
    return out


# ------------------------------------------------------------------ integrated gradients

def integrated_gradients(adapter, premise: str, hypothesis: str, label: str | None = None,
                         steps: int = 32) -> list[tuple[str, str, float]] | None:
    """IG attributions per word (subword attributions summed). Returns None for models
    whose forward pass cannot take `inputs_embeds` (e.g. BART classification heads)."""
    import torch

    tok, mdl, dev, _, _ = adapter._loaded
    inv = {v: k for k, v in adapter.idx2label.items()}
    if label is None:
        label = adapter.predict_one((premise, hypothesis)).label
    target = inv[label]
    enc = tok(premise, hypothesis, return_tensors="pt", truncation=True, max_length=adapter.max_length)
    if not hasattr(enc, "word_ids"):
        return None
    word_ids, seq_ids = enc.word_ids(0), enc.sequence_ids(0)
    enc = enc.to(dev)
    emb = mdl.get_input_embeddings()
    with torch.no_grad():
        x = emb(enc["input_ids"])
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
        base_ids = enc["input_ids"].clone()
        special = torch.tensor([s is None for s in seq_ids], device=dev)
        base_ids[0, ~special] = pad_id
        xb = emb(base_ids)
    alphas = torch.linspace(1.0 / steps, 1.0, steps, device=dev, dtype=x.dtype).view(-1, 1, 1)
    path = (xb + alphas * (x - xb)).detach().requires_grad_(True)
    kw = {"attention_mask": enc["attention_mask"].expand(steps, -1)}
    if "token_type_ids" in enc:
        kw["token_type_ids"] = enc["token_type_ids"].expand(steps, -1)
    try:
        out = mdl(inputs_embeds=path, **kw).logits.float().softmax(-1)[:, target].sum()
    except (TypeError, ValueError, RuntimeError):
        return None
    (grad,) = torch.autograd.grad(out, path)
    attr = ((grad.float().mean(0, keepdim=True)) * (x - xb).float()).sum(-1)[0].detach().cpu().numpy()
    words: dict[tuple[int, int], list] = {}
    for i, (w, s) in enumerate(zip(word_ids, seq_ids)):
        if w is None or s is None:
            continue
        key = (s, w)
        span = enc.token_to_chars(0, i) if hasattr(enc, "token_to_chars") else None
        words.setdefault(key, [0.0, []])
        words[key][0] += float(attr[i])
        if span is not None:
            words[key][1].append(span)
    texts = (premise, hypothesis)
    items = []
    for (s, _), (a, spans) in sorted(words.items()):
        if spans:
            lo, hi = min(sp.start for sp in spans), max(sp.end for sp in spans)
            w = texts[s][lo:hi]
        else:
            w = ""
        if _norm(w):
            items.append(("p" if s == 0 else "h", w, a))
    return items


def summarise(shares: list[dict[str, float]]) -> dict:
    if not shares:
        return {"n": 0}
    return {"n": len(shares), **{g: float(np.mean([s[g] for s in shares])) for g in GROUPS}}
