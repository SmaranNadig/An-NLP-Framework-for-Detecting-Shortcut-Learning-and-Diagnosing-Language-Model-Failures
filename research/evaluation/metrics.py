"""Core metrics (implementation guide, Section 8)."""
from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np

from ..ingestion.labels import to_space
from ..schemas import Sample
from .stats import paired_bootstrap, wilson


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
        if a.get("variant") == "premise_mft":   # new case, not a matched perturbation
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
    }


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
