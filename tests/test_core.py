import numpy as np
import pytest

from research.ingestion.labels import nli3_to_binary, probs_to_space, to_space
from research.models.synthetic import SyntheticNLIModel
from research.schemas import NLI2
from research.selection.policies import LinUCBPolicy, RandomPolicy, UCBPolicy
from research.evaluation.stats import paired_bootstrap, wilson


def test_hans_mapping_is_explicit():
    assert nli3_to_binary("contradiction") == "non_entailment"
    assert nli3_to_binary("neutral") == "non_entailment"
    assert to_space("entailment", NLI2) == "entailment"
    p = probs_to_space({"entailment": .2, "neutral": .5, "contradiction": .3}, NLI2)
    assert p == pytest.approx({"entailment": .2, "non_entailment": .8})
    with pytest.raises(ValueError):
        nli3_to_binary("non_entailment")


def test_synthetic_overlap_model_has_the_hans_shortcut():
    m = SyntheticNLIModel("lexical_overlap")
    rev = m.predict_one(("The doctor examined the patient.", "The patient examined the doctor."))
    assert rev.label == "entailment"           # the shortcut: full overlap -> entailment
    other = m.predict_one(("The doctor examined the patient.", "The lawyer slept."))
    assert other.label != "entailment"


def test_ucb_prefers_rewarding_arm():
    p = UCBPolicy(["a", "b"], seed=0, c=0.1)
    for _ in range(50):
        arm, _ = p.choose(None, ["a", "b"])
        p.update(None, arm, 1.0 if arm == "b" else 0.0)
    picks = [p.choose(None, ["a", "b"])[0] for _ in range(10)]
    assert picks.count("b") == 10


def test_linucb_learns_context():
    p = LinUCBPolicy(["a", "b"], seed=0, alpha=0.1)
    rng = np.random.default_rng(0)
    for _ in range(300):
        x = np.array([1.0, float(rng.integers(0, 2))])
        arm, _ = p.choose(x, ["a", "b"])
        good = "a" if x[1] == 1 else "b"
        p.update(x, arm, float(arm == good))
    assert p.choose(np.array([1.0, 1.0]), ["a", "b"])[0] == "a"
    assert p.choose(np.array([1.0, 0.0]), ["a", "b"])[0] == "b"


def test_random_policy_reports_probability():
    arm, prob = RandomPolicy(["a", "b", "c"], seed=1).choose(None, ["a", "c"])
    assert arm in {"a", "c"} and prob == 0.5


def test_stats():
    lo, hi = wilson(5, 10)
    assert lo < 0.5 < hi
    r = paired_bootstrap([1, 1, 1, 0], [0, 0, 1, 0])
    assert r["mean_diff"] == 0.5 and r["ci95"][0] <= 0.5 <= r["ci95"][1]
