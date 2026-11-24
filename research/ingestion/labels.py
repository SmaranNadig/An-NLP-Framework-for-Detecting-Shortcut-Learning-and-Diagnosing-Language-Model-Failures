"""Explicit label mappings. Nothing is collapsed silently."""
from __future__ import annotations

from ..schemas import NLI2, NLI3

# Canonical spellings for labels as different sources / checkpoints write them.
_ALIASES = {
    "entailment": "entailment", "entails": "entailment", "entail": "entailment",
    "neutral": "neutral",
    "contradiction": "contradiction", "contradict": "contradiction",
    "non-entailment": "non_entailment", "non_entailment": "non_entailment",
    "not_entailment": "non_entailment", "not-entailment": "non_entailment",
    "negative": "negative", "positive": "positive",
}


def canonical(label: str) -> str:
    key = str(label).strip().lower()
    if key not in _ALIASES:
        raise ValueError(f"Unknown label spelling: {label!r}")
    return _ALIASES[key]


def nli3_to_binary(label: str) -> str:
    """HANS evaluation of a three-class model: neutral and contradiction both
    become non-entailment (McCoy et al., 2019, Section 4)."""
    label = canonical(label)
    if label not in NLI3:
        raise ValueError(f"{label!r} is not a three-class NLI label")
    return "entailment" if label == "entailment" else "non_entailment"


def to_space(label: str, space: tuple[str, ...]) -> str:
    """Project a model's three-class prediction into the gold label space."""
    label = canonical(label)
    if label in space:
        return label
    if space == NLI2:
        return nli3_to_binary(label)
    raise ValueError(f"Cannot map {label!r} into label space {space}")


def probs_to_space(probs: dict[str, float], space: tuple[str, ...]) -> dict[str, float]:
    if set(space) <= set(probs):
        return {k: probs[k] for k in space}
    if space == NLI2:
        return {"entailment": probs.get("entailment", 0.0),
                "non_entailment": probs.get("neutral", 0.0) + probs.get("contradiction", 0.0)}
    raise ValueError(f"Cannot map probabilities {list(probs)} into {space}")
