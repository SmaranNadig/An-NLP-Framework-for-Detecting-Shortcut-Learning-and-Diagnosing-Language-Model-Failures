"""Combines rule, fluency, semantic and NLI-judge checks into one decision.

Design note — why the judge does not veto by default
----------------------------------------------------
An NLI judge is itself an NLI model and can share the very shortcut we are
testing. Our DistilRoBERTa judge predicts *entailment* for most HANS
role-reversed pairs ("The tourists stopped the bankers" from "The bankers who
danced stopped the tourists"), so vetoing on (P, H') disagreement would remove
exactly the lexical-overlap failures the study is looking for (selection bias).
The judge is therefore used only for *edit-level* questions that do not depend
on the premise — does H' contradict H (negation)? do H and H' entail each other
(passivization)? — and its (P, H') verdict is recorded, not enforced. The
`strict` mode restores the veto so its effect can be measured as an ablation.

Decision procedure
------------------
1. Generic or intended-edit rule fails                         -> rejected
2. Fluency: DistilGPT-2 NLL increase > FLUENCY_MAX_DELTA        -> uncertain
3. Family-specific semantic check fails                         -> uncertain
     negation         judge(H, H') must be contradiction
     passivization    cos(H, H') >= 0.70 and mutual entailment H <-> H'
     distractor       cos(distractor, P) and cos(distractor, H) < 0.35
4. strict mode only: judge right on parent but disagrees on (P', H') -> uncertain
5. otherwise                                                    -> accepted

Modes: full | strict | rules_only (steps 1, 5) | none (accept anything with an
expected label; ablation only).

Judges (v2)
-----------
`judges="ensemble"` (default) uses three judges from different families and training
regimes (DeBERTa-v3-large trained on MNLI/FEVER/ANLI/LingNLI/WANLI, RoBERTa-large trained
on SNLI/MNLI/FEVER/ANLI, and the zero-shot instruction-tuned LLM Qwen2.5-1.5B). Their
verdict is the majority label (ties -> highest mean probability) and probabilities are
averaged. Every judge's own label is recorded. `judges="legacy"` is the v1 single
DistilRoBERTa judge, kept as an ablation.
"""
from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass, field

from ..ingestion.labels import probs_to_space, to_space
from ..models.registry import JUDGE_SETS
from ..schemas import Candidate, Sample, ValidationResult
from . import rules
from .semantic import Embedder, Fluency

FLUENCY_MAX_DELTA = 1.5
PARAPHRASE_COS_MIN = 0.70
DISTRACTOR_COS_MAX = 0.35
MODES = ("full", "strict", "rules_only", "none")


@dataclass
class Verdict:
    """Aggregated judge output for one input pair."""
    label: str
    probs: dict[str, float]
    votes: dict[str, str] = field(default_factory=dict)
    weights: dict[str, float] = field(default_factory=dict)

    @property
    def agreement(self) -> float:
        return Counter(self.votes.values())[self.label] / len(self.votes) if self.votes else 1.0


def _weights(names, space_key: str, weights: dict | None) -> dict[str, float]:
    if weights is None:
        from .calibration import load_weights

        weights = load_weights()
    w = {n: weights.get(n, {}).get(space_key) for n in names}
    if any(x is None for x in w.values()) or not any(w.values()):
        return {n: 1.0 for n in names}  # uncalibrated -> plain majority
    return w


def _weighted_vote(votes: dict[str, str], probs: dict[str, float], labels, w: dict[str, float]) -> str:
    score = {k: 0.0 for k in labels}
    for n, lab in votes.items():
        score[lab] += w[n]
    top = max(score.values())
    return max((k for k in labels if abs(score[k] - top) < 1e-9), key=lambda k: probs[k])


def aggregate(preds: dict[str, object], weights: dict | None = None) -> Verdict:
    """Reliability-weighted vote over judges (log-odds weights from configs/judge_weights.json,
    see validation/calibration.py); ties broken by the highest mean probability. Falls back to
    a plain majority when no weights are calibrated."""
    labels = list(next(iter(preds.values())).probs)
    mean = {k: sum(p.probs.get(k, 0.0) for p in preds.values()) / len(preds) for k in labels}
    votes = {n: p.label for n, p in preds.items()}
    w = _weights(votes, "nli3", weights)
    return Verdict(_weighted_vote(votes, mean, labels, w), mean, votes, w)


def _vote_in_space(v: Verdict, space: tuple[str, ...], weights: dict | None = None) -> str:
    """Weighted vote after projecting each judge's label into `space` (binary HANS items use
    the judges' binary-task weights)."""
    probs = probs_to_space(v.probs, space)
    if not v.votes:
        return max(probs, key=probs.get)
    w = _weights(v.votes, "nli2" if len(space) == 2 else "nli3", weights)
    return _weighted_vote({n: to_space(lab, space) for n, lab in v.votes.items()}, probs, space, w)


class Validator:
    def __init__(self, mode: str = "full", judges: str | list[str] = "ensemble"):
        assert mode in MODES, mode
        self.mode = mode
        self.judge_set = judges if isinstance(judges, str) else "custom"
        self.judge_names = list(JUDGE_SETS[judges]) if isinstance(judges, str) else list(judges)
        self._judges = None
        self.fluency = Fluency()
        self.embedder = Embedder()
        self.judge_queries = 0
        self.seconds = 0.0
        self._memo: dict[str, ValidationResult] = {}

    @property
    def judges(self):
        if self._judges is None:
            from ..models import get_model

            self._judges = {n: get_model(n) for n in self.judge_names}
        return self._judges

    @property
    def uses_models(self) -> bool:
        return self.mode in {"full", "strict"}

    def describe(self) -> dict:
        d = {"mode": self.mode, "fluency_model": Fluency.model_id, "embedder": Embedder.model_id,
             "fluency_max_delta": FLUENCY_MAX_DELTA, "paraphrase_cos_min": PARAPHRASE_COS_MIN,
             "distractor_cos_max": DISTRACTOR_COS_MAX,
             "judge_veto": self.mode == "strict", "judge_set": self.judge_set,
             "judge_aggregation": "log-odds reliability-weighted vote (configs/judge_weights.json), "
                                  "ties by mean probability; plain majority if uncalibrated"}
        if self.uses_models:
            from .calibration import load_weights

            d["judges"] = {n: j.describe() for n, j in self.judges.items()}
            d["judge_weights"] = {n: load_weights().get(n) for n in self.judge_names}
        return d

    def _judge_probs(self, pairs) -> list[Verdict]:
        """Judge cost = distinct inputs judged by each judge in this validator's lifetime,
        whether or not the disk cache served them (the cache must not hide overhead)."""
        if not hasattr(self, "_seen"):
            self._seen = set()
        for p in pairs:
            if p not in self._seen:
                self._seen.add(p)
                self.judge_queries += len(self.judge_names)
        per = {n: j.predict(pairs) for n, j in self.judges.items()}
        return [aggregate({n: per[n][i] for n in per}) for i in range(len(pairs))]

    def judge_pairs(self, sample: Sample, cand: Candidate) -> list[tuple[str, str]]:
        """Every judge input `validate` will need (lets the store batch them)."""
        if not self.uses_models:
            return []
        before, after = rules._changed_side(sample, cand)
        pairs = [sample.inputs, cand.inputs]
        if cand.intervention == "negation":
            pairs.append((before, after))
        if cand.intervention == "passivization":
            pairs += [(before, after), (after, before)]
        return pairs

    def validate(self, sample: Sample, cand: Candidate, target_name: str | None = None) -> ValidationResult:
        if target_name and target_name in self.judge_names:
            raise ValueError("validator model must differ from the target model")
        key = cand.candidate_id + self.mode
        if key in self._memo:
            return self._memo[key]
        t0 = time.perf_counter()
        res = self._validate(sample, cand)
        self.seconds += time.perf_counter() - t0
        self._memo[key] = res
        return res

    def _validate(self, sample: Sample, cand: Candidate) -> ValidationResult:
        if self.mode == "none":
            ok = cand.expected_label is not None
            return ValidationResult("accepted" if ok else "rejected", cand.expected_label,
                                    method="none", reasons=[] if ok else ["no expected label"])
        checks: dict = {**rules.generic(sample, cand), **rules.intended_edit(sample, cand)}
        failed = [k for k, v in checks.items() if v is False]
        if failed:
            return ValidationResult("rejected", cand.expected_label, checks, failed, "rules")
        if self.mode == "rules_only":
            return ValidationResult("accepted", cand.expected_label, checks, [], "rules")

        reasons: list[str] = []
        before, after = rules._changed_side(sample, cand)
        iv = cand.intervention

        delta = self.fluency.nll(after) - self.fluency.nll(before)
        checks["fluency_delta_nll"] = round(delta, 3)
        if delta > FLUENCY_MAX_DELTA:
            reasons.append("fluency_drop")

        # Recorded for every family: embeddings are largely blind to negation and
        # argument order, which we report as an analysis, not used as a gate.
        checks["embedding_cosine"] = round(self.embedder.cosine(before, after), 4)

        if iv == "distractor":
            d = cand.edit["distractor"]
            rel = max(self.embedder.cosine(d, sample.premise or ""), self.embedder.cosine(d, sample.hypothesis or ""))
            checks["distractor_max_cos"] = round(rel, 4)
            if rel >= DISTRACTOR_COS_MAX:
                reasons.append("distractor_related")
        if iv == "negation":
            (neg,) = self._judge_probs([(before, after)])
            checks["judge_h_contradicts_h2"] = round(neg.probs.get("contradiction", 0.0), 4)
            checks["judge_h_contradicts_h2_votes"] = neg.votes
            if neg.label != "contradiction":
                reasons.append("negation_not_contradictory")
        if iv == "passivization":
            if checks["embedding_cosine"] < PARAPHRASE_COS_MIN:
                reasons.append("embedding_drift")
            fwd, bwd = self._judge_probs([(before, after), (after, before)])
            mutual = min(fwd.probs.get("entailment", 0), bwd.probs.get("entailment", 0))
            checks["mutual_entailment"] = round(mutual, 4)
            if mutual < 0.5:
                reasons.append("not_mutual_paraphrase")

        parent_pred, cand_pred = self._judge_probs([sample.inputs, cand.inputs])
        parent_label = _vote_in_space(parent_pred, sample.label_space)
        cand_probs = probs_to_space(cand_pred.probs, cand.label_space)
        # majority in the *candidate's* label space (two judges saying neutral and
        # contradiction both vote non_entailment on a binary HANS item)
        judge_label = _vote_in_space(cand_pred, cand.label_space)
        informative = parent_label == sample.gold_label
        checks.update({"judge_parent_correct": informative, "judge_label": judge_label,
                       "judge_agrees": judge_label == cand.expected_label,
                       "judge_votes": {n: to_space(lab, cand.label_space) for n, lab in cand_pred.votes.items()},
                       "judge_vote_agreement": round(cand_pred.agreement, 3),
                       "judge_p_expected": round(cand_probs.get(cand.expected_label, 0.0), 4)})
        if self.mode == "strict" and informative and judge_label != cand.expected_label:
            reasons.append("judge_disagrees")

        state = "uncertain" if reasons else "accepted"
        return ValidationResult(state, cand.expected_label, checks, reasons,
                                "rules+fluency+semantic" + ("+judge_veto" if self.mode == "strict" else ""),
                                checks["judge_p_expected"])
