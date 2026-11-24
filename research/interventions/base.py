"""Intervention interface.

An intervention is a deterministic, documented edit with an explicit *label
rule*: the conditions under which we know the transformed gold label. When the
rule cannot decide, the generator declines (`NotApplicable`) instead of guessing.
"""
from __future__ import annotations

import random
from abc import ABC, abstractmethod

from ..schemas import NLI2, NLI3, Candidate, Sample
from ..utils import stable_hash


class NotApplicable(Exception):
    """The intervention's preconditions (or its label rule) do not hold for this sample."""


class Intervention(ABC):
    name: str
    test_type: str
    description: str
    tasks: tuple[str, ...] = ("nli",)

    @abstractmethod
    def apply(self, sample: Sample, rng: random.Random) -> Candidate: ...

    def generate(self, sample: Sample, seed: int = 0) -> tuple[Candidate | None, str | None]:
        if sample.task not in self.tasks:
            return None, f"task {sample.task} unsupported"
        rng = random.Random(f"{seed}:{self.name}:{sample.sample_id}")
        try:
            return self.apply(sample, rng), None
        except NotApplicable as e:
            return None, str(e)

    def candidate(self, sample: Sample, variant: str, *, premise=None, hypothesis=None, text=None,
                  expected_label: str | None, label_space: tuple[str, ...], label_rule: str,
                  edit: dict) -> Candidate:
        cid = stable_hash(sample.sample_id, self.name, variant, premise, hypothesis, text, n=16)
        return Candidate(candidate_id=cid, parent_sample_id=sample.sample_id, intervention=self.name,
                         variant=variant, test_type=self.test_type, premise=premise,
                         hypothesis=hypothesis, text=text, expected_label=expected_label,
                         label_space=label_space, label_rule=label_rule, edit=edit)


def negative_label(space: tuple[str, ...]) -> str:
    """Label for 'the premise contradicts / no longer supports the hypothesis'."""
    return "non_entailment" if space == NLI2 else "contradiction"


def binary_space(space: tuple[str, ...]) -> tuple[str, ...]:
    return NLI2 if space in (NLI2, NLI3) else space
