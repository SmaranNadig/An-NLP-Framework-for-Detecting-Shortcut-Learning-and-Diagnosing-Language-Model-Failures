"""Tests for the v2 additions: statistics, policies, new intervention families, judge
aggregation, consistency/calibration metrics, saliency group shares, artifacts, RQ3 exclusions
and GPU residency. All offline: no Hugging Face model is loaded."""
import math

import numpy as np
import pandas as pd
import pytest

from research.diagnosis.saliency import group_shares, occlusion_features
from research.evaluation.metrics import contrast_consistency
from research.evaluation.stats import (cohens_h, expected_calibration_error, holm, leave_one_out_spearman,
                                       permutation_spearman)
from research.interventions import INTERVENTIONS
from research.schemas import NLI2, NLI3, Prediction, Sample
from research.selection.policies import OraclePolicy, SlidingWindowUCBPolicy, ThompsonPolicy
from research.validation.rules import generic, intended_edit
from research.validation.validator import _vote_in_space, aggregate


def S(p, h, gold="entailment", space=NLI2, sid="s1"):
    return Sample(sid, "nli", "test", "v", "eval", gold, space, premise=p, hypothesis=h)


# ------------------------------------------------------------------ statistics

def test_permutation_spearman_exact_for_small_n():
    r = permutation_spearman([1, 2, 3, 4, 5], [1, 2, 3, 4, 5])
    assert r["exact"] and math.isclose(r["rho"], 1.0)
    assert math.isclose(r["p_perm"], 2 / 120)  # only the identity and its reverse are as extreme


def test_holm_is_monotone_and_ignores_missing():
    adj = holm({"a": 0.01, "b": 0.04, "c": 0.03, "d": None})
    assert adj == {"a": 0.03, "b": 0.06, "c": 0.06, "d": None}


def test_cohens_h_and_ece():
    assert cohens_h(0.5, 0.5) == 0.0
    assert cohens_h(0.9, 0.1) > 0.8
    perfect = expected_calibration_error([1.0, 1.0, 0.5, 0.5], [True, True, True, False])
    assert perfect["ece"] == pytest.approx(0.0)
    over = expected_calibration_error([0.9] * 10, [True] * 5 + [False] * 5)
    assert over["ece"] == pytest.approx(0.4)


def test_leave_one_out_flags_the_driving_model():
    x = [1, 2, 3, 4, 5, 100]
    y = [5, 4, 3, 2, 1, 100]
    r = leave_one_out_spearman(x, y, ["a", "b", "c", "d", "e", "outlier"])
    assert r["most_influential"] == "outlier" and r["per_left_out"]["outlier"] == pytest.approx(-1.0)


# ------------------------------------------------------------------ policies

def test_thompson_learns_the_rewarding_arm():
    pol = ThompsonPolicy(["a", "b"], seed=0)
    for _ in range(200):
        arm, p = pol.choose(None, ["a", "b"])
        assert 0 < p <= 1
        pol.update(None, arm, 1.0 if arm == "b" else -0.5)
    picks = [pol.choose(None, ["a", "b"])[0] for _ in range(50)]
    assert picks.count("b") > 40


def test_sliding_window_forgets_old_rewards():
    pol = SlidingWindowUCBPolicy(["a", "b"], window=10)
    for _ in range(20):
        pol.update(None, "a", 1.0)
    for _ in range(10):
        pol.update(None, "b", 0.0)
    assert pol.n["a"] == 0 and pol.n["b"] == 10  # every 'a' pull has left the window


def test_oracle_prefers_known_failures():
    pol = OraclePolicy(["x", "y", "z"], lookup={("s1", "y"): 1.0, ("s1", "x"): 0.0})
    pol.observe_sample(S("p", "h"))
    assert pol.choose(None, ["x", "y", "z"])[0] == "y"


# ------------------------------------------------------------------ interventions

def _gen(iv, sample, seed=0):
    return INTERVENTIONS[iv].generate(sample, seed)


def test_subsequence_builds_nonentailed_substring():
    c, why = _gen("subsequence", S("The lawyers in front of the managers waited.", "The lawyers waited."))
    assert c is not None, why
    assert c.hypothesis == "The managers waited." and c.expected_label == "non_entailment"
    checks = {**generic(S("The lawyers in front of the managers waited.", "The lawyers waited."), c),
              **intended_edit(S("The lawyers in front of the managers waited.", "The lawyers waited."), c)}
    assert all(v is not False for v in checks.values()), checks


@pytest.mark.parametrize("premise", ["The doctor with the lawyer danced.",       # accompaniment: unsafe
                                     "The doctor near the lawyer did not dance.",  # negation
                                     "The third row of the table shows the doctors."])  # part-whole "of" is entailed
def test_subsequence_declines_unsafe(premise):
    c, why = _gen("subsequence", S(premise, "x"))
    assert c is None and why


def test_constituent_embeds_under_nonveridical_operator():
    s = S("A man is playing a guitar.", "A man is playing an instrument.", "entailment", NLI3)
    c, _ = _gen("constituent", s)
    assert c.variant == "premise_embed" and c.expected_label == "neutral"
    assert "a man is playing a guitar" in c.premise and c.hypothesis == s.hypothesis
    assert all(v is not False for v in {**generic(s, c), **intended_edit(s, c)}.values())
    m, _ = _gen("constituent", S("The doctor saw the lawyer.", "The lawyer left.", "non_entailment"))
    assert m.variant == "premise_mft" and m.hypothesis == "The doctor saw the lawyer."


def test_hypernym_both_directions():
    s = S("A man is playing a guitar.", "x")
    seen = {}
    for seed in range(12):
        c, _ = _gen("hypernym", s, seed)
        seen[c.variant] = c
    up, rev = seen["upward"], seen["reverse"]
    assert up.premise == s.premise and up.hypothesis == "A person is playing a guitar." and up.expected_label == "entailment"
    assert rev.hypothesis == s.premise and rev.expected_label == "non_entailment"
    for c in (up, rev):
        assert all(v is not False for v in {**generic(s, c), **intended_edit(s, c)}.values())


def test_hypernym_declines_downward_context():
    c, why = _gen("hypernym", S("No man is playing a guitar.", "x"))
    assert c is None and "monotone" in why


# ------------------------------------------------------------------ judges

def P(lab, probs):
    return Prediction(lab, probs, 0.0)


def test_majority_vote_and_binary_projection():
    v = aggregate({"a": P("neutral", {"entailment": .2, "neutral": .5, "contradiction": .3}),
                   "b": P("contradiction", {"entailment": .1, "neutral": .3, "contradiction": .6}),
                   "c": P("entailment", {"entailment": .7, "neutral": .2, "contradiction": .1})})
    assert v.label in {"neutral", "contradiction", "entailment"} and len(v.votes) == 3
    # in binary space two of three judges say non-entailment
    assert _vote_in_space(v, NLI2) == "non_entailment"
    w = aggregate({"a": P("entailment", {"entailment": .9, "neutral": .05, "contradiction": .05}),
                   "b": P("entailment", {"entailment": .8, "neutral": .1, "contradiction": .1}),
                   "c": P("neutral", {"entailment": .3, "neutral": .6, "contradiction": .1})})
    assert w.label == "entailment" and w.agreement == pytest.approx(2 / 3)


# ------------------------------------------------------------------ metrics

def test_contrast_consistency_requires_every_perturbation():
    orig = {"p1": True, "p2": True, "p3": False}
    ev = [{"sample_id": "p1", "incorrect": False}, {"sample_id": "p1", "incorrect": False},
          {"sample_id": "p2", "incorrect": False}, {"sample_id": "p2", "incorrect": True},
          {"sample_id": "p3", "incorrect": False}]
    r = contrast_consistency(orig, ev)
    assert r["consistency"] == pytest.approx(1 / 3, abs=1e-4)
    assert r["consistency_given_original_correct"] == pytest.approx(0.5)


# ------------------------------------------------------------------ saliency

def test_group_shares():
    items = [("p", "The", 0.0), ("p", "doctor", 0.1), ("p", "slept", 0.1), ("h", "doctor", 0.6),
             ("h", "not", 0.2), ("p", "rain", -0.3)]
    sh = group_shares(items)
    assert sh["overlap"] == pytest.approx(0.7) and sh["negation"] == pytest.approx(0.2)
    assert sum(sh.values()) == pytest.approx(1.0)


def test_occlusion_finds_negation_cue_on_synthetic_model():
    from research.models.synthetic import SyntheticNLIModel

    m = SyntheticNLIModel("negation_cue")
    att = {"premise": "The doctor saw the lawyer.", "hypothesis": "The doctor did not see the lawyer.",
           "pred_native": "contradiction"}
    f = occlusion_features(m, att)
    assert f["occl_negation_share"] > 0.9 and f["occl_max_drop"] > 0.5


# ------------------------------------------------------------------ artifacts and RQ3

def test_competency_test_flags_a_label_leaking_word():
    rows = [("p", f"the cat is not here {i}", "contradiction") for i in range(60)] + \
           [("p", f"the cat is here {i}", lab) for i in range(60) for lab in ("entailment", "neutral")]
    from research.evaluation.artifacts import competency_test

    r = competency_test(pd.DataFrame(rows, columns=["premise", "hypothesis", "gold"]), min_count=20)
    assert any(t["word"] == "not" for t in r["top"]["contradiction"])
    assert not any(t["word"] == "cat" for lab in r["top"] for t in r["top"][lab])


def test_rq3_excludes_models_trained_on_heldout(monkeypatch):
    from research.evaluation import studies
    from research.models import registry

    monkeypatch.setitem(registry.MODELS, "leaky", {"task": "nli", "trained_on": ["anli"]})
    rng = np.random.default_rng(0)
    rows = {m: {"scores": {"negation": float(rng.random()), "accuracy": float(rng.random())},
                "heldout": {"anli_error": float(rng.random())}} for m in ["a", "b", "c", "d", "e", "leaky"]}
    t = studies.validity_tests(rows, list(rows))["negation->anli_error"]
    assert "leaky" not in t["models"] and t["excluded_trained_on_heldout"] == ["leaky"]
    assert "p_perm_holm" in t["diagnostic"]


# ------------------------------------------------------------------ GPU residency

def test_lru_evicts_oldest(monkeypatch):
    from research.models import gpu

    monkeypatch.setattr(gpu, "_RESIDENT", type(gpu._RESIDENT)())
    monkeypatch.setenv("BF_GPU_BUDGET_GB", "1.0")

    class Fake:
        def __init__(self, n):
            self.name, self.unloaded = n, False

        def unload(self):
            self.unloaded = True

    a, b, c = Fake("a"), Fake("b"), Fake("c")
    gpu.register(a, int(0.4e9))
    gpu.register(b, int(0.4e9))
    gpu.touch(a)                       # b is now least recently used
    gpu.register(c, int(0.4e9))        # 1.2 GB > 1.0 GB budget
    assert b.unloaded and not a.unloaded and gpu.resident() == ["a", "c"]


def test_weighted_vote_lets_a_reliable_judge_win():
    from research.validation.validator import aggregate

    preds = {"strong": P("entailment", {"entailment": .9, "neutral": .05, "contradiction": .05}),
             "weak1": P("neutral", {"entailment": .3, "neutral": .6, "contradiction": .1}),
             "weak2": P("neutral", {"entailment": .3, "neutral": .6, "contradiction": .1})}
    plain = aggregate(preds, {n: {"nli3": 1.0, "nli2": 1.0} for n in preds})
    weighted = aggregate(preds, {"strong": {"nli3": 3.0, "nli2": 2.0}, "weak1": {"nli3": 1.0, "nli2": 1.0},
                                 "weak2": {"nli3": 1.0, "nli2": 1.0}})
    assert plain.label == "neutral" and weighted.label == "entailment"


def test_log_odds_weight():
    from research.validation.calibration import log_odds_weight

    assert log_odds_weight(0.5, 2) == pytest.approx(0.0)
    assert log_odds_weight(1 / 3, 3) == pytest.approx(0.0)       # chance level -> no say
    assert log_odds_weight(0.99, 2) == pytest.approx(math.log(19))  # clipped at 0.95
