"""Integration tests on real HANS items with synthetic models (no network, fast)."""
import json
import threading

import pytest

from research.ingestion.loaders import PROCESSED
from research.pipeline import CandidateStore, Cancelled, ExperimentConfig, run_baseline, run_experiment, run_policy
from research.validation import Validator

pytestmark = pytest.mark.skipif(not (PROCESSED / "hans.jsonl").exists(), reason="run `research.cli prepare` first")

SYN = "synthetic-lexical_overlap"


@pytest.fixture(scope="module")
def ws():
    from research.ingestion import load_samples

    samples = load_samples("hans")[:80]
    cfg = ExperimentConfig(name="t", dataset="hans", models=[SYN], validation="rules_only",
                           n_samples=80, budget=40, per_sample_budget=2)
    store = CandidateStore(cfg.interventions, Validator("rules_only"))
    store.warm(samples)
    return samples, cfg, store, run_baseline(samples, SYN)


@pytest.mark.parametrize("policy", ["fixed", "random", "ucb", "linucb"])
def test_budget_is_enforced_equally(ws, policy):
    samples, cfg, store, bl = ws
    at = run_policy(samples, SYN, bl, store, cfg, policy, seed=1)
    q = sum(a["target_queried"] for a in at)
    assert q == cfg.budget
    per_sample = {}
    for a in at:
        per_sample[a["sample_id"]] = per_sample.get(a["sample_id"], 0) + a["target_queried"]
    assert max(per_sample.values()) <= cfg.per_sample_budget
    assert all(0 < a["selection_prob"] <= 1 for a in at)


def test_only_accepted_candidates_are_evaluated(ws):
    samples, cfg, store, bl = ws
    at = run_policy(samples, SYN, bl, store, cfg, "exhaustive", seed=0)
    for a in at:
        if a["target_queried"]:
            assert a["validation_state"] == "accepted"
        else:
            assert a["reward"] == 0.0 or a.get("failure") is not None


def test_overlap_model_fails_role_reversal(ws):
    """The planted lexical-overlap shortcut must show up as role-reversal failures."""
    samples, cfg, store, bl = ws
    at = run_policy(samples, SYN, bl, store, cfg, "exhaustive", seed=0)
    rr = [a for a in at if a["intervention"] == "role_reversal" and a["target_queried"]]
    assert rr and sum(a["failure"] for a in rr) / len(rr) > 0.9


def test_runs_are_reproducible(ws):
    samples, cfg, store, bl = ws
    a = run_policy(samples, SYN, bl, store, cfg, "ucb", seed=3)
    b = run_policy(samples, SYN, bl, store, cfg, "ucb", seed=3)
    key = lambda r: [(x["intervention"], x.get("candidate_id"), x["reward"]) for x in r]  # noqa: E731
    assert key(a) == key(b)


def test_cancellation_raises(ws):
    samples, cfg, store, bl = ws
    ev = threading.Event()
    ev.set()
    with pytest.raises(Cancelled):
        run_policy(samples, SYN, bl, store, cfg, "ucb", seed=0, cancel=ev)


def test_full_experiment_writes_artifacts(tmp_path, monkeypatch):
    import research.pipeline as p

    monkeypatch.setattr(p, "RUNS", tmp_path)
    cfg = ExperimentConfig(name="it", dataset="hans", models=[SYN, "synthetic-negation_cue"],
                           validation="rules_only", n_samples=40, budget=20, policy="ucb")
    out = run_experiment(cfg, run_id="itest")
    for f in ("config.json", "manifest.json", "metrics.json", "attempts.jsonl", "candidates.jsonl",
              "diagnoses.jsonl", "samples.jsonl", "status.json"):
        assert (out / f).exists(), f
    m = json.loads((out / "metrics.json").read_text())
    assert set(m["models"]) == {SYN, "synthetic-negation_cue"}
    assert json.loads((out / "status.json").read_text())["status"] == "completed"


def test_config_rejects_validator_as_target():
    with pytest.raises(ValueError):
        ExperimentConfig(models=["validator-distilroberta"]).validate()
