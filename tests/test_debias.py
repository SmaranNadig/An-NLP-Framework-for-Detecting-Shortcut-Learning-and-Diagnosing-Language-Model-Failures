"""Tier 3 (debiasing loop) tests. Offline: no Hugging Face model is downloaded or trained."""
import json
import math

import numpy as np
import pytest
import torch

from research.debias.bias import FEATURES, BiasModel, shortcut_features
from research.debias.data import NON_ENT, Example, label_set
from research.debias.train import poe_log_probs, set_loss


def test_label_sets_never_guess_between_neutral_and_contradiction():
    assert label_set("non_entailment") == NON_ENT
    assert label_set("entailment") == ("entailment",)
    with pytest.raises(ValueError):
        label_set("maybe")


def test_shortcut_features_capture_overlap_and_subsequence():
    f = dict(zip(FEATURES, shortcut_features("The doctor near the lawyer danced.", "The lawyer danced.")))
    assert f["overlap_rate"] == 1.0 and f["all_words_in_premise"] == 1.0 and f["is_subsequence"] == 1.0
    g0 = dict(zip(FEATURES, shortcut_features("The doctor near the lawyer danced.", "The doctor danced.")))
    assert g0["all_words_in_premise"] == 1.0 and g0["is_subsequence"] == 0.0  # overlap without contiguity
    g = dict(zip(FEATURES, shortcut_features("The doctor saw the lawyer.", "The doctor did not see the lawyer.")))
    assert g["neg_only_in_hypothesis"] == 1.0 and g["overlap_rate"] < 1.0


def test_set_loss_is_minus_log_of_allowed_mass():
    lp = torch.log(torch.tensor([[0.5, 0.3, 0.2], [0.1, 0.6, 0.3]]))
    mask = torch.tensor([[True, False, False], [False, True, True]])
    expected = -(math.log(0.5) + math.log(0.9)) / 2
    assert float(set_loss(lp, mask)) == pytest.approx(expected, rel=1e-5)


def test_product_of_experts_downweights_what_the_bias_already_explains():
    logits = torch.tensor([[2.0, 0.0, 0.0]], requires_grad=True)
    mask = torch.tensor([[True, False, False]])
    plain = set_loss(logits.log_softmax(-1), mask)
    g_plain = torch.autograd.grad(plain, logits)[0].abs().sum()
    confident_bias = torch.log(torch.tensor([[0.98, 0.01, 0.01]]))
    poe = set_loss(poe_log_probs(logits, confident_bias), mask)
    g_poe = torch.autograd.grad(poe, logits)[0].abs().sum()
    assert float(g_poe) < float(g_plain)       # the main model is pushed less on bias-solved examples


def test_bias_model_learns_the_overlap_cue():
    prem = ["the cat sat on the mat"] * 60 + ["the dog ran in the park"] * 60
    hyp = ["the cat sat"] * 60 + ["birds fly south"] * 60
    lab = ["entailment"] * 60 + ["neutral"] * 30 + ["contradiction"] * 30
    b = BiasModel().fit(prem, hyp, lab)
    p = b.proba(["a man is walking home"], ["a man is walking"])
    assert p.shape == (1, 3) and np.isclose(p.sum(), 1.0) and p[0].argmax() == 0
    assert set(b.coefficients()) == {"entailment", "neutral", "contradiction"}


def test_example_roundtrip():
    e = Example("p", "h", NON_ENT, "constituent", "premise_mft")
    assert Example.from_dict(json.loads(json.dumps(e.to_dict()))) == e


def test_finetuned_checkpoints_register_as_targets(tmp_path, monkeypatch):
    from research.debias import train

    d = tmp_path / "bert-small-mnli+cad-s0"
    d.mkdir()
    (d / "meta.json").write_text(json.dumps({
        "name": "bert-small-mnli+cad-s0", "base": "bert-small-mnli", "arm": "cad",
        "arm_label": "counterfactual augmentation", "config": {"seed": 0}, "n_examples": 10, "sources": {},
        "final_loss": 0.5, "train_seconds": 1.0, "label_map": ["contradiction", "entailment", "neutral"],
        "fingerprint": "abc123", "params": "29M", "family": "BERT"}))
    monkeypatch.setattr(train, "FT_DIR", tmp_path)
    spec = train.finetuned_specs()["bert-small-mnli+cad-s0"]
    assert spec["role"] == "target" and spec["hub_id"] == str(d) and spec["cache_tag"] == "abc123"
    assert spec["finetuned"]["arm"] == "cad" and spec["finetuned"]["seed"] == 0
