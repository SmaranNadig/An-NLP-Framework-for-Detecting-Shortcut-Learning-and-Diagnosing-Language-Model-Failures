"""Canonical records shared by every stage of the pipeline.

Plain dataclasses keep the research engine independent of the web layer; the
backend converts them to/from SQLAlchemy rows and Pydantic responses.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


class Task(str, Enum):
    NLI = "nli"
    SENTIMENT = "sentiment"


# Label vocabularies. Three-class NLI is the model output space; binary NLI is
# the HANS evaluation space. They are never mixed silently: every sample keeps
# its own `label_space` and conversions go through `research.ingestion.labels`.
NLI3 = ("entailment", "neutral", "contradiction")
NLI2 = ("entailment", "non_entailment")
SENT2 = ("negative", "positive")


class TestType(str, Enum):
    """CheckList (Ribeiro et al., 2020) behavioural test categories."""

    INVARIANCE = "invariance"            # label must not change
    DIRECTIONAL = "directional"          # label changes in a known direction
    MFT = "minimum_functionality"        # a newly built case with a known label


class ValidationState(str, Enum):
    ACCEPTED = "accepted"
    REJECTED = "rejected"
    UNCERTAIN = "uncertain"


@dataclass
class Sample:
    sample_id: str
    task: str
    dataset: str
    dataset_version: str
    split: str
    gold_label: str
    label_space: tuple[str, ...]
    premise: str | None = None
    hypothesis: str | None = None
    text: str | None = None
    source_label: str | None = None          # label exactly as the source wrote it
    parent_sample_id: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)  # e.g. HANS heuristic/subcase

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["label_space"] = list(self.label_space)
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Sample":
        d = dict(d)
        d["label_space"] = tuple(d["label_space"])
        return cls(**d)

    @property
    def inputs(self) -> tuple[str, ...]:
        if self.task == Task.NLI.value:
            return (self.premise or "", self.hypothesis or "")
        return (self.text or "",)


@dataclass
class Candidate:
    """A transformed version of a parent sample produced by one intervention."""

    candidate_id: str
    parent_sample_id: str
    intervention: str
    variant: str
    test_type: str
    premise: str | None
    hypothesis: str | None
    text: str | None
    expected_label: str | None          # None when the label rule cannot decide
    label_space: tuple[str, ...]
    label_rule: str                     # human-readable reason for expected_label
    edit: dict[str, Any] = field(default_factory=dict)   # what exactly was changed

    @property
    def inputs(self) -> tuple[str, ...]:
        if self.text is not None:
            return (self.text,)
        return (self.premise or "", self.hypothesis or "")

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["label_space"] = list(self.label_space)
        return d


@dataclass
class Prediction:
    label: str                      # in the model's native (3-class) space
    probs: dict[str, float]
    latency_ms: float
    cached: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ValidationResult:
    state: str
    expected_label: str | None
    checks: dict[str, Any] = field(default_factory=dict)
    reasons: list[str] = field(default_factory=list)
    method: str = "rules"
    confidence: float | None = None

    @property
    def accepted(self) -> bool:
        return self.state == ValidationState.ACCEPTED.value

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
