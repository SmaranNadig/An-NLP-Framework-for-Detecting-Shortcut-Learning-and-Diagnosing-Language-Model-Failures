"""Core metrics (implementation guide, Section 8)."""
from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np

from ..ingestion.labels import probs_to_space, to_space
from ..schemas import Sample
from .stats import cohens_h, expected_calibration_error, paired_bootstrap, wilson


# Variants that build a *new* item (new hypothesis and/or premise) instead of perturbing the
# parent; they have no matched "before" and are excluded from matched-drop metrics.
NEW_CASE_VARIANTS = {"premise_mft", "upward", "reverse"}


def _rate(k: int, n: int) -> dict:
    lo, hi = wilson(k, n)
    return {"k": k, "n": n, "rate": round(k / n, 4) if n else None, "ci95": [lo, hi]}


def model_metrics(samples: list[Sample], baseline: dict, attempts: list[dict]) -> dict:
    orig_ok = {s.sample_id: to_space(baseline[s.sample_id]["label"], s.label_space) == s.gold_label
               for s in samples}
    ev = [a for a in attempts if a.get("failure") is not None]
    queried = [a for a in ev if a["target_queried"]]
    trans_ok = [not a["incorrect"] for a in ev]

    # matched drop: parents with >=1 evaluated accepted candidate; per-parent
    # transformed accuracy vs that parent's original correctness.
    per_parent = defaultdict(list)
    for a in ev:
        if a.get("variant") in NEW_CASE_VARIANTS:   # new case, not a matched perturbation
            continue
        per_parent[a["sample_id"]].append(not a["incorrect"])
    parents = sorted(per_parent)
    o = [float(orig_ok[p]) for p in parents]
    t = [float(np.mean(per_parent[p])) for p in parents]
    drop = paired_bootstrap(o, t)

    inv = [a for a in ev if a["test_type"] == "invariance"]
    dirx = [a for a in ev if a["test_type"] != "invariance"]
    by_iv = {}
    for iv in sorted({a["intervention"] for a in attempts}):
        tried = [a for a in attempts if a["intervention"] == iv]
        e = [a for a in ev if a["intervention"] == iv]
        by_iv[iv] = {
            "attempts": len(tried),
            "generated": sum(a["generated"] for a in tried),
            "accepted_evaluated": len(e),
            "failure": _rate(sum(a["failure"] for a in e), len(e)),
            "induced_failure": _rate(sum(a["induced_failure"] for a in e), len(e)),
            "unique_failures": sum(a["unique_failure"] for a in e),
        }
    # v2: effect size and confidence shift per family
    for iv, row in by_iv.items():
        e = [a for a in ev if a["intervention"] == iv and a.get("variant") not in NEW_CASE_VARIANTS]
        ps = sorted({a["sample_id"] for a in e})
        if ps:
            o_acc = float(np.mean([orig_ok[p] for p in ps]))
            t_acc = float(np.mean([not a["incorrect"] for a in e]))
            row["matched_original_accuracy"] = round(o_acc, 4)
            row["transformed_accuracy"] = round(t_acc, 4)
            row["accuracy_drop_cohens_h"] = _r(cohens_h(o_acc, t_acc))
        allv = [a for a in ev if a["intervention"] == iv]
        row["mean_confidence_shift"] = _r(float(np.mean([conf_shift(a) for a in allv]))) if allv else None
        row["mean_p_expected"] = _r(float(np.mean([p_expected(a) for a in allv]))) if allv else None

    n_q = len(queried)
    uniq = sum(a["unique_failure"] for a in ev)
    return {
        "original_accuracy": _rate(sum(orig_ok.values()), len(orig_ok)),
        "transformed_accuracy": _rate(sum(trans_ok), len(trans_ok)),
        "matched_accuracy_drop": {"original": round(float(np.mean(o)), 4) if o else None,
                                  "transformed": round(float(np.mean(t)), 4) if t else None, **drop},
        "invariance_violation_rate": _rate(sum(a["pred_label"] != a["orig_pred_label"] for a in inv), len(inv)),
        "invariance_incorrect_rate": _rate(sum(a["incorrect"] for a in inv), len(inv)),
        "directional_failure_rate": _rate(sum(a["incorrect"] for a in dirx), len(dirx)),
        "unique_validated_failures": uniq,
        "induced_unique_failures": sum(a["unique_failure"] and a["induced_failure"] for a in ev),
        "target_queries": n_q,
        "failure_discovery_efficiency": round(uniq / n_q, 4) if n_q else None,
        "by_intervention": by_iv,
        "discovery_curve": [[a["target_queries"], a["unique_failures"]] for a in attempts
                            if a.get("target_queried")],
        "contrast_consistency": contrast_consistency(orig_ok, ev),
        "calibration": {
            "original": _ece_original(samples, baseline),
            "transformed": _ece_transformed(ev),
        },
    }


def _r(x, d=4):
    return None if x is None else round(float(x), d)


def p_expected(a: dict) -> float:
    """Model probability of the validated expected label on the transformed input."""
    return probs_to_space(a["pred_probs"], tuple(a["label_space"])).get(a["expected_label"], 0.0)


def conf_shift(a: dict) -> float:
    """Drop in probability of the label the model originally predicted (in the test's label
    space). Positive = the edit pulled the model away from its original answer. For an
    invariance test this should be ~0; for a directional test it should be large."""
    space = tuple(a["label_space"])
    before = probs_to_space(a["orig_probs"], space).get(a["orig_pred_label"], 0.0)
    after = probs_to_space(a["pred_probs"], space).get(a["orig_pred_label"], 0.0)
    return before - after


def contrast_consistency(orig_ok: dict[str, bool], ev: list[dict]) -> dict:
    """Contrast-set consistency (Gardner et al., 2020): a parent counts as consistent only
    if the model is right on the original item AND on every accepted perturbation of it.
    Stricter than accuracy: it rewards a correct local decision boundary, not isolated hits."""
    per = defaultdict(list)
    for a in ev:
        per[a["sample_id"]].append(not a["incorrect"])
    parents = sorted(per)
    cons = [orig_ok[p] and all(per[p]) for p in parents]
    right = [p for p in parents if orig_ok[p]]
    cons_given = [all(per[p]) for p in right]
    lo, hi = wilson(sum(cons), len(cons))
    lo2, hi2 = wilson(sum(cons_given), len(cons_given))
    return {"parents": len(parents), "consistency": _r(np.mean(cons)) if cons else None, "ci95": [lo, hi],
            "original_accuracy_on_parents": _r(np.mean([orig_ok[p] for p in parents])) if parents else None,
            "consistency_given_original_correct": _r(np.mean(cons_given)) if cons_given else None,
            "ci95_given_correct": [lo2, hi2]}


def _ece_original(samples: list[Sample], baseline: dict) -> dict:
    conf, ok = [], []
    for s in samples:
        b = baseline[s.sample_id]
        pr = probs_to_space(b["probs"], s.label_space)
        lab = max(pr, key=pr.get)
        conf.append(pr[lab])
        ok.append(lab == s.gold_label)
    r = expected_calibration_error(conf, ok)
    return {k: (_r(v) if isinstance(v, float) else v) for k, v in r.items()}


def _ece_transformed(ev: list[dict]) -> dict:
    conf, ok = [], []
    for a in ev:
        pr = probs_to_space(a["pred_probs"], tuple(a["label_space"]))
        lab = max(pr, key=pr.get)
        conf.append(pr[lab])
        ok.append(lab == a["expected_label"])
    r = expected_calibration_error(conf, ok)
    return {k: (_r(v) if isinstance(v, float) else v) for k, v in r.items()}


def compute_metrics(samples, baselines: dict, attempts: list[dict], candidates: list[dict],
                    diagnoses: list[dict]) -> dict:
    out = {"models": {}}
    for m, bl in baselines.items():
        out["models"][m] = model_metrics(samples, bl, [a for a in attempts if a["model"] == m])
    gen = [c for c in candidates if c.get("candidate_id")]
    states = Counter(c["validation"]["state"] for c in gen if c.get("validation"))
    na = Counter((c["intervention"], (c["not_applicable"] or "")[:60]) for c in candidates if not c.get("candidate_id"))
    per_iv = defaultdict(Counter)
    for c in candidates:
        st = c["validation"]["state"] if c.get("validation") else "not_applicable"
        per_iv[c["intervention"]][st] += 1
    out["validation"] = {"states": dict(states), "by_intervention": {k: dict(v) for k, v in per_iv.items()},
                         "top_not_applicable_reasons": [[f"{a}: {b}", n] for (a, b), n in na.most_common(12)],
                         "rejection_reasons": dict(Counter(r for c in gen if c.get("validation")
                                                           for r in c["validation"]["reasons"]))}
    cat = defaultdict(Counter)
    for d in diagnoses:
        for c in d["categories"]:
            cat[d["model"]][c] += 1
    out["diagnoses"] = {m: dict(v) for m, v in cat.items()}
    out["cost"] = {"target_queries_total": sum(1 for a in attempts if a.get("target_queried"))}
    return out
