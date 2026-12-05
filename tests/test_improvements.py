"""Tests for the RQ3 partial correlation, the cross-run robustness matrix and resumable batches."""
import json
from dataclasses import asdict

import numpy as np
import yaml

from research.evaluation.stats import partial_spearman
from research.evaluation.studies import validity_tests


def test_partial_spearman_removes_shared_confounder():
    rng = np.random.default_rng(0)
    z = rng.normal(size=200)
    x = z + 0.1 * rng.normal(size=200)  # x only reflects z
    y = z + 0.1 * rng.normal(size=200)  # y only reflects z
    r = partial_spearman(x, y, z, n_boot=200)
    assert abs(r["rho"]) < 0.2


def test_partial_spearman_keeps_independent_signal():
    rng = np.random.default_rng(1)
    z = rng.normal(size=200)
    s = rng.normal(size=200)
    x = s + 0.1 * rng.normal(size=200)
    y = s + z + 0.1 * rng.normal(size=200)  # y has a part x explains beyond z
    r = partial_spearman(x, y, z, n_boot=200)
    assert r["rho"] > 0.6 and r["p"] < 0.001
    assert r["ci95"][0] is not None and r["ci95"][0] < r["rho"] < r["ci95"][1] + 1e-9


def test_partial_spearman_too_few_units():
    assert partial_spearman([1, 2, 3], [1, 2, 3], [3, 2, 1])["rho"] is None


def test_validity_tests_adds_partial_field():
    rng = np.random.default_rng(2)
    rows = {f"m{i}": {"scores": {"role_reversal": float(rng.random()), "negation": float(rng.random()),
                                 "distractor": float(rng.random()), "passivization": float(rng.random()),
                                 "accuracy": float(rng.random())},
                      "heldout": {"hans_lexical_overlap_nonent_error": float(rng.random()),
                                  "hans_constituent_nonent_error": float(rng.random()),
                                  "anli_error": float(rng.random())}} for i in range(8)}
    rows["m0"]["scores"]["negation"] = None  # a missing score drops that model from the test only
    t = validity_tests(rows, list(rows))
    assert {"diagnostic", "accuracy_only_baseline", "diagnostic_controlling_accuracy"} <= set(t["negation->anli_error"])
    assert t["negation->anli_error"]["diagnostic"]["n"] == 7
    assert t["distractor->anli_error"]["diagnostic_controlling_accuracy"]["n"] == 8


def _fake_run(root, name, dataset, status="completed", validation="full", failure_def="checklist",
              k=3, n=10, with_metrics=True):
    d = root / name
    d.mkdir(parents=True)
    (d / "status.json").write_text(json.dumps({"status": status}))
    (d / "config.json").write_text(json.dumps({"name": name, "dataset": dataset, "policy": "ucb",
                                               "validation": validation, "failure_def": failure_def}))
    if with_metrics:
        (d / "metrics.json").write_text(json.dumps({"models": {"m": {
            "original_accuracy": {"k": 5, "n": 10}, "transformed_accuracy": {"k": 4, "n": 10},
            "by_intervention": {"negation": {"failure": {"k": k, "n": n}}}}}}))


def test_robustness_matrix_pools_only_matching_finished_runs(tmp_path):
    from backend.app.main import robustness_matrix

    _fake_run(tmp_path, "a", "hans", k=3, n=10)
    _fake_run(tmp_path, "b", "hans", k=1, n=10)
    _fake_run(tmp_path, "c", "hans", status="running", k=9, n=10)       # unfinished: ignored
    _fake_run(tmp_path, "d", "hans", validation="none", k=9, n=10)      # other setting: ignored
    _fake_run(tmp_path, "e", "hans", with_metrics=False)                # no metrics: ignored
    _fake_run(tmp_path, "f", "mnli", k=2, n=4)
    r = robustness_matrix(tmp_path)
    cell = r["datasets"]["hans"]["models"]["m"]["interventions"]["negation"]
    assert (cell["k"], cell["n"], cell["runs"]) == (4, 20, 2)
    assert abs(cell["rate"] - 0.2) < 1e-9 and cell["ci95"][0] < 0.2 < cell["ci95"][1]
    assert [x["id"] for x in r["datasets"]["hans"]["runs"]] == ["a", "b"]
    assert r["datasets"]["hans"]["models"]["m"]["original_accuracy"] == 0.5
    assert r["datasets"]["mnli"]["models"]["m"]["interventions"]["negation"]["rate"] == 0.5
    assert robustness_matrix(tmp_path, validation="none")["datasets"]["hans"]["runs"][0]["id"] == "d"


def test_plan_batch_skips_finished_configs(tmp_path):
    from research.cli import plan_batch
    from research.pipeline import ExperimentConfig

    cfgs = tmp_path / "cfgs"
    cfgs.mkdir()
    (cfgs / "01-a.yaml").write_text(yaml.safe_dump({"name": "a", "dataset": "hans", "seed": 0}))
    (cfgs / "02-b.yaml").write_text(yaml.safe_dump({"name": "b", "dataset": "hans", "seed": 1}))
    runs = tmp_path / "runs"
    done = runs / "r1"
    done.mkdir(parents=True)
    (done / "status.json").write_text(json.dumps({"status": "completed"}))
    (done / "metrics.json").write_text("{}")
    (done / "config.json").write_text(json.dumps(asdict(ExperimentConfig(name="a", dataset="hans", seed=0))))
    half = runs / "r2"  # interrupted run of b: must be re-run
    half.mkdir()
    (half / "status.json").write_text(json.dumps({"status": "running"}))
    (half / "config.json").write_text(json.dumps(asdict(ExperimentConfig(name="b", dataset="hans", seed=1))))
    assert [(f.name, d) for f, d in plan_batch(cfgs, runs)] == [("01-a.yaml", True), ("02-b.yaml", False)]
