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
"""
from __future__ import annotations

import time

from ..ingestion.labels import probs_to_space, to_space
from ..models.registry import VALIDATOR
from ..schemas import Candidate, Sample, ValidationResult
from . import rules
from .semantic import Embedder, Fluency

FLUENCY_MAX_DELTA = 1.5
PARAPHRASE_COS_MIN = 0.70
DISTRACTOR_COS_MAX = 0.35
MODES = ("full", "strict", "rules_only", "none")


class Validator:
    def __init__(self, mode: str = "full", judge_name: str = VALIDATOR):
        assert mode in MODES, mode
        self.mode = mode
        self.judge_name = judge_name
        self._judge = None
        self.fluency = Fluency()
        self.embedder = Embedder()
        self.judge_queries = 0
        self.seconds = 0.0
        self._memo: dict[str, ValidationResult] = {}

    @property
    def judge(self):
        if self._judge is None:
            from ..models import get_model

            self._judge = get_model(self.judge_name)
        return self._judge

    @property
    def uses_models(self) -> bool:
        return self.mode in {"full", "strict"}

    def describe(self) -> dict:
        d = {"mode": self.mode, "fluency_model": Fluency.model_id, "embedder": Embedder.model_id,
             "fluency_max_delta": FLUENCY_MAX_DELTA, "paraphrase_cos_min": PARAPHRASE_COS_MIN,
             "distractor_cos_max": DISTRACTOR_COS_MAX,
             "judge_veto": self.mode == "strict"}
        if self.uses_models:
            d["judge"] = self.judge.describe()
        return d

    def _judge_probs(self, pairs):
        """Judge cost = distinct inputs judged in this validator's lifetime, whether
        or not the disk cache served them (the cache must not hide overhead)."""
        if not hasattr(self, "_seen"):
            self._seen = set()
        for p in pairs:
            if p not in self._seen:
                self._seen.add(p)
                self.judge_queries += 1
        return self.judge.predict(pairs)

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
        if target_name and target_name == self.judge_name:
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
        parent_label = to_space(parent_pred.label, sample.label_space)
        cand_probs = probs_to_space(cand_pred.probs, cand.label_space)
        judge_label = max(cand_probs, key=cand_probs.get)
        informative = parent_label == sample.gold_label
        checks.update({"judge_parent_correct": informative, "judge_label": judge_label,
                       "judge_agrees": judge_label == cand.expected_label,
                       "judge_p_expected": round(cand_probs.get(cand.expected_label, 0.0), 4)})
        if self.mode == "strict" and informative and judge_label != cand.expected_label:
            reasons.append("judge_disagrees")

        state = "uncertain" if reasons else "accepted"
        return ValidationResult(state, cand.expected_label, checks, reasons,
                                "rules+fluency+semantic" + ("+judge_veto" if self.mode == "strict" else ""),
                                checks["judge_p_expected"])
