"""Single-pair analysis for the dashboard's Playground tab.

Runs one user-written (premise, hypothesis, gold label) pair through exactly the experiment
pipeline: every intervention is attempted, validated with the chosen validator, the target
model(s) answer the original and every accepted edit, and each failure is diagnosed. Nothing
is special-cased, so what the playground shows is what an experiment would record.
"""
from __future__ import annotations

import threading
from dataclasses import replace

from .diagnosis.attribution import diagnose
from .explain import explain_prediction, shortcut_check, why_sentence
from .diagnosis.features import failure_features
from .ingestion.labels import to_space
from .models.registry import get_model
from .interventions import INTERVENTIONS
from .pipeline import CandidateStore, ExperimentConfig, run_baseline, run_policy
from .schemas import NLI2, NLI3, Sample
from .utils import stable_hash
from .validation import Validator

_VALIDATORS: dict[str, Validator] = {}
_LOCK = threading.Lock()          # one analysis at a time: models are shared and GPU-resident


def _validator(mode: str) -> Validator:
    if mode not in _VALIDATORS:
        _VALIDATORS[mode] = Validator(mode, "ensemble")
    return _VALIDATORS[mode]


def analyze(premise: str, hypothesis: str, gold: str, models: list[str], validation: str = "full") -> dict:
    premise, hypothesis = premise.strip(), hypothesis.strip()
    if not premise or not hypothesis:
        raise ValueError("premise and hypothesis are required")
    if gold not in (*NLI3, "non_entailment"):
        raise ValueError("gold must be entailment, neutral, contradiction or non_entailment")
    if validation not in {"full", "rules_only"}:
        raise ValueError("validation must be full or rules_only")
    space = NLI2 if gold == "non_entailment" else NLI3
    sid = "playground_" + stable_hash(premise, hypothesis, gold, n=10)
    sample = Sample(sid, "nli", "playground", "user", "user", gold, space, premise=premise, hypothesis=hypothesis)
    cfg = ExperimentConfig(name="playground", dataset="hans", models=models, validation=validation,
                           budget=None, per_sample_budget=len(INTERVENTIONS))
    cfg.validate()
    with _LOCK:
        store = CandidateStore(cfg.interventions, _validator(validation), seed=0)
        store.warm([sample])
        edits = []
        for iv in cfg.interventions:
            cand, why, val = store.get(sample, iv)
            edits.append({"intervention": iv, "test_type": INTERVENTIONS[iv].test_type,
                          "description": INTERVENTIONS[iv].description, "not_applicable": why,
                          "candidate": cand.to_dict() if cand else None,
                          "validation": val.to_dict() if val else None})
        check = shortcut_check(premise, hypothesis)
        results = {}
        for m in models:
            model = get_model(m)
            bl = run_baseline([sample], m)
            orig = bl[sid]
            att = run_policy([sample], m, bl, store, replace(cfg, failure_def="checklist"), "exhaustive", 0)
            per = {}
            for a in att:
                if not a.get("target_queried") and a.get("pred_label") is None:
                    continue
                row = {k: a.get(k) for k in ("pred_label", "pred_probs", "expected_label", "failure", "incorrect",
                                              "induced_failure")}
                if a.get("failure"):
                    d = diagnose(a, failure_features(a, None))
                    row["diagnosis"] = {"categories": d["categories"], "evidence": d["evidence"]}
                    # which words the wrong answer on the edited pair leaned on
                    row["explanation"] = explain_prediction(model, a.get("premise") or "", a.get("hypothesis") or "",
                                                            a.get("pred_native"))
                per[a["intervention"]] = row
            label, correct = to_space(orig.label, space), to_space(orig.label, space) == gold
            exp = explain_prediction(model, premise, hypothesis, orig.label)
            results[m] = {"original": {"label": label, "native": orig.label, "probs": orig.probs, "correct": correct,
                                       "explanation": exp, "why": why_sentence(m, label, correct, exp, check)},
                          "edits": per,
                          "summary": {"tested": len(per), "failures": sum(bool(r["failure"]) for r in per.values())}}
    return {"sample": sample.to_dict(), "validation": validation, "edits": edits, "models": results,
            "shortcut_check": check}


def random_example(dataset: str, seed: int | None = None) -> dict:
    import random

    from .ingestion import load_samples

    s = random.Random(seed).choice(load_samples(dataset))
    return {"premise": s.premise, "hypothesis": s.hypothesis, "gold": s.gold_label, "dataset": dataset,
            "meta": s.meta}
