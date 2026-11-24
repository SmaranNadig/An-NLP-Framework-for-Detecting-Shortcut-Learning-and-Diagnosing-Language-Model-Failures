"""Command line entry point.

    python -m research.cli prepare                 # download + normalise datasets
    python -m research.cli run configs/experiments/hans_ucb.yaml
    python -m research.cli study --quick           # RQ1-RQ3 + ablations -> reports/results
    python -m research.cli review RUN_ID           # export a human-review CSV
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml


def cmd_prepare(a):
    from .ingestion import DATASETS, prepare_dataset

    for name in a.datasets or ["hans", "mnli", "anli_r1"]:
        p = prepare_dataset(name, n=a.n, force=a.force)
        print(f"{name}: {p} ({sum(1 for _ in open(p, encoding='utf-8'))} samples) — {DATASETS[name]['role']}")


def cmd_run(a):
    from .pipeline import ExperimentConfig, run_experiment

    cfg = ExperimentConfig(**yaml.safe_load(Path(a.config).read_text()))
    out = run_experiment(cfg, progress=lambda s: print(f"\r{s.get('phase')} {s.get('target_queries', '')}",
                                                       end="", flush=True))
    print(f"\nrun written to {out}")
    m = json.loads((out / "metrics.json").read_text())
    for name, mm in m["models"].items():
        print(f"{name}: orig acc {mm['original_accuracy']['rate']}, transformed acc {mm['transformed_accuracy']['rate']}, "
              f"unique failures {mm['unique_validated_failures']} / {mm['target_queries']} queries")


def cmd_study(a):
    from .evaluation import studies as st
    from .evaluation.report import write_report

    n_hans, n_mnli = (300, 300) if a.quick else (a.n, a.n)
    seeds = 5 if a.quick else a.seeds
    models = st.REAL_MODELS + st.SYNTH_MODELS
    print("baseline accuracy ...")
    st.baseline_table(["hans", "mnli", "anli_r1"], st.REAL_MODELS)
    results = {}
    for ds, n in (("hans", n_hans), ("mnli", n_mnli)):
        print(f"[{ds}] generating + validating interventions ...")
        ws = st.Workspace(ds, n, "full")
        results[ds] = ws
        (st.OUT / f"validation_{ds}.json").write_text(json.dumps(ws.validation_summary(), indent=2))
        print(f"[{ds}] RQ1 policy comparison ...")
        st.policy_comparison(ws, models, seeds=seeds)
        print(f"[{ds}] ablations ...")
        st.ablations(ws, st.Workspace(ds, n, "none"), st.Workspace(ds, n, "rules_only"),
                     st.REAL_MODELS, seeds=seeds)
    print("RQ2 attribution ...")
    st.attribution_study(list(results.values()))
    print("RQ3 predictive validity ...")
    st.predictive_validity(results["mnli"], models)
    print("writing report ...")
    print(write_report())


def cmd_review(a):
    from .utils import RUNS, read_jsonl
    from .validation.review import export_batch

    cands = [c for c in read_jsonl(RUNS / a.run_id / "candidates.jsonl") if c.get("validation")]
    print(export_batch(cands, per_cell=a.per_cell, name=f"review_{a.run_id}"))


def main():
    ap = argparse.ArgumentParser(prog="benchmark-forensics")
    sub = ap.add_subparsers(required=True)
    p = sub.add_parser("prepare")
    p.add_argument("datasets", nargs="*")
    p.add_argument("--n", type=int)
    p.add_argument("--force", action="store_true")
    p.set_defaults(fn=cmd_prepare)
    p = sub.add_parser("run")
    p.add_argument("config")
    p.set_defaults(fn=cmd_run)
    p = sub.add_parser("study")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--n", type=int, default=1000)
    p.add_argument("--seeds", type=int, default=10)
    p.set_defaults(fn=cmd_study)
    p = sub.add_parser("review")
    p.add_argument("run_id")
    p.add_argument("--per-cell", type=int, default=10)
    p.set_defaults(fn=cmd_review)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
