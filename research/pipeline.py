"""End-to-end experiment workflow (implementation guide, Section 6).

create config -> load dataset -> baseline -> [select -> generate -> validate ->
re-evaluate]* under budget -> diagnose -> aggregate -> export

Budget accounting
-----------------
* target_queries: evaluations of *distinct* transformed inputs by the target
  model within one run (an identical repeated request is served from the
  per-run cache and is free, as the guide requires). The persistent disk cache
  is an implementation detail and never makes a query free for accounting.
* Baseline queries are reported separately; they are identical for all policies.
* Generation attempts, not-applicable / rejected / uncertain candidates and
  validator (judge) queries are logged as overhead; they earn reward 0.

Failure definitions
-------------------
* failure (guide pseudocode): transformed prediction != validated expected label.
* induced failure: failure AND the original sample was predicted correctly.
* unique: first failure on a given normalised (premise', hypothesis') input.
"""
from __future__ import annotations

import json
import threading
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from .diagnosis.attribution import diagnose
from .diagnosis.features import failure_features, selection_context
from .evaluation.metrics import compute_metrics
from .ingestion import load_samples
from .ingestion.loaders import manifest
from .ingestion.labels import to_space
from .interventions import INTERVENTIONS
from .models import get_model
from .schemas import Candidate, Prediction, Sample, ValidationResult
from .selection import make_policy
from .utils import RUNS, code_version, seed_everything, software_versions, stable_hash, write_jsonl
from .validation import Validator


@dataclass
class ExperimentConfig:
    name: str = "experiment"
    dataset: str = "hans"
    models: list[str] = field(default_factory=lambda: ["bert-small-mnli"])
    interventions: list[str] = field(default_factory=lambda: list(INTERVENTIONS))
    policy: str = "ucb"                    # fixed | random | ucb | linucb | exhaustive
    n_samples: int | None = 300
    budget: int | None = 300               # total target-model queries on transformed inputs
    per_sample_budget: int = 2             # target queries per original sample
    seed: int = 0
    validation: str = "full"               # full | strict | rules_only | none
    lambda_cost: float = 0.0               # reward penalty per target query
    mu_redundancy: float = 0.5             # penalty for re-finding a known failure input
    ucb_c: float = 0.5
    linucb_alpha: float = 0.5
    failure_def: str = "checklist"         # checklist | incorrect | induced (see _is_failure)
    judges: str = "ensemble"               # ensemble (v2, three judges) | legacy (v1 DistilRoBERTa)
    sw_window: int = 200                   # sliding-window UCB: most recent pulls kept

    def validate(self) -> None:
        from .ingestion import DATASETS
        from .models import MODELS

        if self.dataset not in DATASETS and not (RUNS.parent.parent / "data" / "processed" /
                                                 f"{self.dataset}.jsonl").exists():
            raise ValueError(f"unknown dataset {self.dataset}")
        task = DATASETS.get(self.dataset, {}).get("task", "nli")
        for m in self.models:
            if m not in MODELS:
                raise ValueError(f"unknown model {m}")
            if MODELS[m]["task"] != task:
                raise ValueError(f"model {m} ({MODELS[m]['task']}) incompatible with task {task}")
            if MODELS[m].get("role") == "validator":
                raise ValueError(f"{m} is the validator and cannot be a target")
        for i in self.interventions:
            if i not in INTERVENTIONS:
                raise ValueError(f"unknown intervention {i}")
        from .models.registry import JUDGE_SETS
        from .selection import POLICIES

        if self.judges not in JUDGE_SETS:
            raise ValueError(f"judges must be one of {sorted(JUDGE_SETS)}")
        if set(self.models) & set(JUDGE_SETS[self.judges]):
            raise ValueError("a judge model cannot also be a target")
        if self.policy not in set(POLICIES) | {"exhaustive"}:
            raise ValueError(f"unknown policy {self.policy}")
        if self.validation not in {"full", "strict", "rules_only", "none"}:
            raise ValueError("validation must be full|strict|rules_only|none")
        if self.failure_def not in {"checklist", "incorrect", "induced"}:
            raise ValueError("failure_def must be checklist|incorrect|induced")
        if self.per_sample_budget < 1:
            raise ValueError("per_sample_budget must be >= 1")


class Cancelled(Exception):
    pass


class CandidateStore:
    """Generates and validates each (sample, intervention) once; model independent."""

    def __init__(self, interventions: list[str], validator: Validator, seed: int = 0):
        self.interventions = interventions
        self.validator = validator
        self.seed = seed
        self.generation_attempts = 0
        self._memo: dict[tuple[str, str], tuple[Candidate | None, str | None, ValidationResult | None]] = {}

    def get(self, sample: Sample, iv: str):
        key = (sample.sample_id, iv)
        if key not in self._memo:
            self.generation_attempts += 1
            cand, why = INTERVENTIONS[iv].generate(sample, self.seed)
            val = self.validator.validate(sample, cand) if cand else None
            self._memo[key] = (cand, why, val)
        return self._memo[key]

    def warm(self, samples: list[Sample], progress: Callable | None = None) -> None:
        """Batch the judge's forward passes before per-candidate validation."""
        cands = []
        for s in samples:
            for iv in self.interventions:
                c, _ = INTERVENTIONS[iv].generate(s, self.seed)
                if c:
                    cands.append((s, c))
        pairs = [p for s, c in cands for p in self.validator.judge_pairs(s, c)]
        if pairs:
            self.validator._judge_probs(pairs)
        for i, s in enumerate(samples):
            for iv in self.interventions:
                self.get(s, iv)
            if progress and i % 25 == 0:
                progress({"phase": "validating", "done": i, "total": len(samples)})

    def all(self):
        return self._memo


def _is_failure(definition: str, cand: Candidate, pred: str, orig_pred: str, orig_correct: bool) -> bool:
    """checklist (default): invariance -> prediction changed; directional/MFT -> pred != expected.
    incorrect (guide pseudocode): pred != expected for every test type.
    induced: pred != expected and the original item was predicted correctly."""
    wrong = pred != cand.expected_label
    if definition == "incorrect":
        return wrong
    if definition == "induced":
        return wrong and orig_correct
    if cand.test_type == "invariance":
        return pred != orig_pred
    return wrong


def _norm_key(c: Candidate) -> str:
    return " || ".join(x.strip().lower() for x in c.inputs)


def run_policy(samples: list[Sample], model_name: str, baseline: dict[str, Prediction],
               store: CandidateStore, cfg: ExperimentConfig, policy_name: str, seed: int,
               progress: Callable | None = None, cancel: threading.Event | None = None,
               oracle_lookup: dict | None = None) -> list[dict]:
    model = get_model(model_name)
    arms = list(cfg.interventions)
    policy = None if policy_name == "exhaustive" else make_policy(
        policy_name, arms, seed, ucb_c=cfg.ucb_c, linucb_alpha=cfg.linucb_alpha,
        sw_window=cfg.sw_window, oracle_lookup=oracle_lookup)
    budget = None if policy_name == "exhaustive" else cfg.budget
    k = len(arms) if policy_name == "exhaustive" else cfg.per_sample_budget
    queried: set[str] = set()
    failures_seen: set[str] = set()
    attempts: list[dict] = []
    n_queries = n_unique = step = 0
    import random as _r

    order = samples[:]
    _r.Random(seed).shuffle(order)
    for s in order:
        if budget is not None and n_queries >= budget:
            break
        if cancel is not None and cancel.is_set():
            raise Cancelled()
        orig = baseline[s.sample_id]
        if hasattr(policy, "observe_sample"):
            policy.observe_sample(s)
        tried: list[str] = []
        q_here = fails_here = 0
        while q_here < k and len(tried) < len(arms) and (budget is None or n_queries < budget):
            avail = [a for a in arms if a not in tried]
            ctx = selection_context(s, orig, fails_here, q_here)
            if policy is None:
                arm, prob = avail[0], 1.0
            else:
                arm, prob = policy.choose(ctx, avail)
            tried.append(arm)
            cand, why, val = store.get(s, arm)
            step += 1
            rec = {"attempt_id": stable_hash(cfg.name, model_name, policy_name, seed, step, n=16),
                   "model": model_name, "policy": policy_name, "seed": seed, "step": step,
                   "sample_id": s.sample_id, "intervention": arm, "selection_prob": round(prob, 4),
                   "context": [round(float(x), 4) for x in ctx], "generated": cand is not None,
                   "not_applicable": why, "target_queried": False, "reward": 0.0}
            if cand is None or val is None or not val.accepted:
                if cand is not None:
                    rec.update({"candidate_id": cand.candidate_id, "variant": cand.variant,
                                "validation_state": val.state if val else None,
                                "validation_reasons": val.reasons if val else None})
                if policy:
                    policy.update(ctx, arm, 0.0)
                rec.update({"target_queries": n_queries, "unique_failures": n_unique})
                attempts.append(rec)
                continue
            key = _norm_key(cand)
            free = key in queried
            pred = model.predict_one(cand.inputs)
            if not free:
                queried.add(key)
                n_queries += 1
                q_here += 1
            pl = to_space(pred.label, cand.label_space)
            opl = to_space(orig.label, cand.label_space)
            orig_correct = to_space(orig.label, s.label_space) == s.gold_label
            failure = _is_failure(cfg.failure_def, cand, pl, opl, orig_correct)
            counted = failure
            unique = counted and key not in failures_seen
            if unique:
                failures_seen.add(key)
                n_unique += 1
            fails_here += int(counted)
            reward = float(unique) - cfg.lambda_cost * (0 if free else 1) - \
                cfg.mu_redundancy * float(counted and not unique)
            if policy:
                policy.update(ctx, arm, reward)
            rec.update({
                "candidate_id": cand.candidate_id, "variant": cand.variant, "test_type": cand.test_type,
                "validation_state": val.state, "validation_conf": val.confidence,
                "orig_premise": s.premise, "orig_hypothesis": s.hypothesis,
                "premise": cand.premise, "hypothesis": cand.hypothesis,
                "gold_label": s.gold_label, "expected_label": cand.expected_label,
                "label_space": list(cand.label_space), "label_rule": cand.label_rule,
                "orig_pred_native": orig.label, "orig_pred_label": opl, "orig_probs": orig.probs,
                "orig_correct": orig_correct, "pred_native": pred.label, "pred_label": pl,
                "pred_probs": pred.probs, "latency_ms": pred.latency_ms,
                "target_queried": not free, "failure": failure,
                "incorrect": pl != cand.expected_label,
                "induced_failure": pl != cand.expected_label and orig_correct,
                "unique_failure": unique, "reward": round(reward, 4),
                "target_queries": n_queries, "unique_failures": n_unique,
            })
            attempts.append(rec)
        if progress:
            progress({"phase": f"testing:{model_name}", "target_queries": n_queries,
                      "unique_failures": n_unique, "budget": budget})
    return attempts


def run_baseline(samples: list[Sample], model_name: str) -> dict[str, Prediction]:
    m = get_model(model_name)
    preds = m.predict([s.inputs for s in samples])
    return {s.sample_id: p for s, p in zip(samples, preds)}


def run_experiment(cfg: ExperimentConfig, run_id: str | None = None,
                   progress: Callable[[dict], None] | None = None,
                   cancel: threading.Event | None = None) -> Path:
    cfg.validate()
    seed_everything(cfg.seed)
    run_id = run_id or f"{datetime.now():%Y%m%d-%H%M%S}-{stable_hash(json.dumps(asdict(cfg)), n=6)}"
    out = RUNS / run_id
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    status = {"run_id": run_id, "status": "running", "started": datetime.now(timezone.utc).isoformat()}

    def emit(d: dict):
        status.update(d)
        (out / "status.json").write_text(json.dumps(status, indent=2, default=str))
        if progress:
            progress(dict(status))

    (out / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
    emit({"phase": "loading"})
    all_samples = load_samples(cfg.dataset)
    import random as _r

    samples = all_samples[:]
    _r.Random(cfg.seed).shuffle(samples)
    samples = samples[:cfg.n_samples] if cfg.n_samples else samples
    write_jsonl(out / "samples.jsonl", (s.to_dict() for s in samples))

    validator = Validator(cfg.validation, cfg.judges)
    store = CandidateStore(cfg.interventions, validator, cfg.seed)
    attempts: list[dict] = []
    baselines: dict[str, dict] = {}
    try:
        for m in cfg.models:
            emit({"phase": f"baseline:{m}"})
            bl = run_baseline(samples, m)
            baselines[m] = {k: v.to_dict() for k, v in bl.items()}
        emit({"phase": "generating+validating"})
        store.warm(samples, emit)
        for m in cfg.models:
            bl = {k: Prediction(**v) for k, v in baselines[m].items()}
            attempts += run_policy(samples, m, bl, store, cfg, cfg.policy, cfg.seed, emit, cancel)
        final = "completed"
    except Cancelled:
        final = "cancelled"
    except Exception as e:  # keep partial results, mark accurately
        final = "failed"
        status["error"] = repr(e)

    # Diagnoses with cross-model agreement on identical candidates.
    by_cand: dict[str, list[dict]] = {}
    for a in attempts:
        if a.get("target_queried") or a.get("failure") is not None:
            by_cand.setdefault(a.get("candidate_id"), []).append(a)
    diagnoses = []
    for a in attempts:
        if not a.get("failure"):
            continue
        others = [b for b in by_cand.get(a["candidate_id"], []) if b["model"] != a["model"]]
        ofr = sum(b["failure"] for b in others) / len(others) if others else None
        f = failure_features(a, ofr)
        diagnoses.append({**diagnose(a, f), "model": a["model"], "intervention": a["intervention"],
                          "sample_id": a["sample_id"], "features": {k: round(v, 4) for k, v in f.items()}})

    candidates = []
    sample_by_id = {s.sample_id: s for s in samples}
    for (sid, iv), (c, why, v) in store.all().items():
        row = {"sample_id": sid, "intervention": iv, "not_applicable": why}
        if c:
            row.update(c.to_dict())
            row["orig_premise"] = sample_by_id[sid].premise
            row["orig_hypothesis"] = sample_by_id[sid].hypothesis
            row["validation"] = v.to_dict() if v else None
        candidates.append(row)

    write_jsonl(out / "candidates.jsonl", candidates)
    write_jsonl(out / "attempts.jsonl", attempts)
    write_jsonl(out / "diagnoses.jsonl", diagnoses)
    (out / "baseline.json").write_text(json.dumps(baselines))
    metrics = compute_metrics(samples, baselines, attempts, candidates, diagnoses)
    metrics["cost"] = {**metrics.get("cost", {}), "generation_attempts": store.generation_attempts,
                       "validator_queries": validator.judge_queries,
                       "validator_seconds": round(validator.seconds, 2),
                       "baseline_queries": len(samples) * len(cfg.models),
                       "wall_clock_seconds": round(time.time() - t0, 2)}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str))
    model_desc = {}
    for m in cfg.models:
        try:
            model_desc[m] = get_model(m).describe()
        except Exception as e:
            model_desc[m] = {"error": repr(e)}
    manifest_ = {"run_id": run_id, "config": asdict(cfg), "code_version": code_version(),
                 "software": software_versions(), "dataset_manifest": manifest(cfg.dataset),
                 "models": model_desc, "validator": validator.describe() if final != "failed" else None,
                 "status": final}
    (out / "manifest.json").write_text(json.dumps(manifest_, indent=2, default=str))
    emit({"status": final, "phase": "done", "finished": datetime.now(timezone.utc).isoformat()})
    return out
