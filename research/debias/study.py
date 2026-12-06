"""RQ4 (Tier 3): does acting on the diagnosis remove the shortcut, and at what cost?

Design (everything but the objective held fixed):

* bases  two models the diagnosis flagged: bert-small-mnli (at chance on every HANS
         heuristic) and deberta-v3-xsmall-nli (fixed lexical overlap, still fails
         subsequence and constituent)
* arms   baseline (no further training) | mnli (control) | cad | poe, see train.py
* seeds  several per arm; every arm sees the same number of training examples and steps

Evaluation, none of it seen in training:

* held-out benchmarks: the *full* HANS evaluation set (30,000 pairs, every heuristic and
  subcase), MNLI dev-matched (did in-distribution accuracy suffer?) and ANLI R1
* re-run diagnosis: the framework's own validated test suites from the main study (HANS-
  and MNLI-dev-derived, identical tests for every model): failure rate per family, contrast
  consistency, and the diagnosed shortcut categories

Caveat reported with the results: the cad arm trains on the same *kinds* of edit the test
suite uses (from different sentences), so its gains on the test suite are partly
in-distribution. The full HANS set, built independently from templates, is the fair test.

Statistics: per-seed values with mean and range, and item-level paired bootstrap of each
arm against the control and the baseline (correctness averaged over seeds per item).
"""
from __future__ import annotations

import json
import time
from collections import Counter

import numpy as np

from ..evaluation.stats import paired_bootstrap, wilson
from ..ingestion import load_samples
from ..ingestion.labels import to_space
from ..utils import REPORTS, stable_hash
from .bias import BiasModel
from .data import build_counterfactuals, mnli_examples, mnli_slices
from .train import ARMS, FT_DIR, TrainConfig, finetune

OUT = REPORTS / "results" / "debias.json"
HEURISTICS = ("lexical_overlap", "subsequence", "constituent")


def _log(t0: float, msg: str) -> None:
    print(f"[{(time.time() - t0) / 60:6.1f} min] {msg}", flush=True)


def build_data(n_train: int, n_cf_source: int, n_bias: int, cap: int, seed: int, t0: float) -> dict:
    (a, b, c), prov = mnli_slices(n_train, n_cf_source, n_bias, seed)
    _log(t0, f"counterfactuals from {n_cf_source} MNLI training pairs ...")
    cf, cf_meta = build_counterfactuals(b, cap_per_family=cap, seed=seed)
    m = min(len(cf), n_train // 3)
    mnli_all = mnli_examples(a)
    _log(t0, f"bias-only model on {n_bias} pairs ...")
    bias = BiasModel().fit(c["premise"], c["hypothesis"], c["gold"])
    bias_probs = bias.proba(a["premise"], a["hypothesis"])
    sets = {"mnli": (mnli_all, None),
            "cad": (mnli_all[:n_train - m] + cf[:m], None),
            "poe": (mnli_all, bias_probs)}
    hans = load_samples("hans")
    mnli_dev = load_samples("mnli")
    info = {"mnli_train": prov, "counterfactuals": {**cf_meta, "used_in_cad": m,
                                                    "share_of_cad_training": round(m / n_train, 3),
                                                    "examples": [e.to_dict() for e in cf[:24]]},
            "bias_model": {"features": bias.coefficients(), "accuracy_mnli_dev": bias.accuracy(mnli_dev),
                           "accuracy_hans": bias.accuracy(hans),
                           "trained_on": f"MNLI train slice C ({n_bias} pairs)"},
            "n_train_per_arm": n_train}
    return {"sets": sets, "info": info}


def _correct(model: str, samples) -> np.ndarray:
    from ..models import get_model

    preds = get_model(model).predict([s.inputs for s in samples], batch_size=64)
    return np.array([to_space(p.label, s.label_space) == s.gold_label for p, s in zip(preds, samples)], bool)


def benchmarks(model: str, suites: dict) -> tuple[dict, dict]:
    """Accuracy summaries and the raw per-item correctness vectors (for paired tests)."""
    out, raw = {}, {}
    for name, samples in suites.items():
        ok = _correct(model, samples)
        raw[name] = ok
        lo, hi = wilson(int(ok.sum()), len(ok))
        row = {"accuracy": float(ok.mean()), "ci95": [lo, hi], "n": int(len(ok))}
        if name == "hans":
            for h in HEURISTICS:
                for g in ("entailment", "non_entailment"):
                    sel = np.array([s.meta.get("heuristic") == h and s.gold_label == g for s in samples])
                    row[f"{h}/{g}"] = float(ok[sel].mean()) if sel.any() else None
            ne = np.array([s.gold_label == "non_entailment" for s in samples])
            row["non_entailment"] = float(ok[ne].mean())
            row["entailment"] = float(ok[~ne].mean())
        out[name] = row
    return out, raw


def rediagnose(model: str, workspaces: dict) -> dict:
    """Run the framework's exhaustive test suite on the model and summarise the diagnosis."""
    from ..diagnosis.attribution import diagnose
    from ..diagnosis.features import failure_features
    from ..evaluation.metrics import model_metrics

    out = {}
    for name, ws in workspaces.items():
        att = ws.attempts(model, "exhaustive")
        mm = model_metrics(ws.samples, ws.baseline_dicts(model), att)
        cats: Counter = Counter()
        n_fail = 0
        for a in att:
            if a.get("failure"):
                n_fail += 1
                for c in diagnose(a, failure_features(a, None))["categories"]:
                    cats[c] += 1
        out[name] = {"failure_rate": {iv: r["failure"]["rate"] for iv, r in mm["by_intervention"].items()},
                     "tests": {iv: r["accepted_evaluated"] for iv, r in mm["by_intervention"].items()},
                     "overall_failure_rate": (n_fail / sum(1 for a in att if a.get("target_queried")))
                     if att else None,
                     "contrast_consistency": mm["contrast_consistency"]["consistency"],
                     "ece_transformed": mm["calibration"]["transformed"]["ece"],
                     "categories": dict(cats.most_common()), "failures": n_fail}
    return out


def _summ(values: list[float]) -> dict:
    v = [x for x in values if x is not None]
    return {"mean": float(np.mean(v)) if v else None, "min": float(min(v)) if v else None,
            "max": float(max(v)) if v else None, "seeds": v}


def run(bases=("bert-small-mnli", "deberta-v3-xsmall-nli"), arms=("mnli", "cad", "poe"), seeds=(0, 1, 2),
        n_train: int = 30_000, n_cf_source: int = 6_000, n_bias: int = 30_000, cap: int = 2_500,
        lr: dict | None = None, data_seed: int = 0, retrain: bool = False, study_n: int = 1000,
        t0: float | None = None) -> dict:
    from ..evaluation.studies import Workspace
    from ..ingestion.loaders import _hans
    from ..models import gpu
    from ..models.registry import refresh_finetuned

    t0 = t0 or time.time()
    lr = lr or {}
    data = build_data(n_train, n_cf_source, n_bias, cap, data_seed, t0)
    gpu.release_all()

    names: dict[str, dict] = {}
    for base in bases:
        for arm in arms:
            examples, bias_probs = data["sets"][arm]
            data_fp = stable_hash(arm, len(examples), *[e.premise + e.hypothesis for e in examples[:200]], n=12)
            for seed in seeds:
                cfg = TrainConfig(base, arm, seed, lr=lr.get(base, 2e-5))
                meta_p = FT_DIR / cfg.name / "meta.json"
                fresh = meta_p.exists() and json.loads(meta_p.read_text()).get("data_fp") == data_fp
                if retrain or not fresh:
                    _log(t0, f"fine-tuning {cfg.name} on {len(examples)} examples ...")
                    path = finetune(cfg, examples, bias_probs)
                    meta = json.loads((path / "meta.json").read_text())
                    meta["data_fp"] = data_fp
                    (path / "meta.json").write_text(json.dumps(meta, indent=2))
                else:
                    _log(t0, f"reusing {cfg.name}")
                names[cfg.name] = {"base": base, "arm": arm, "seed": seed}
    refresh_finetuned()

    _log(t0, "evaluation suites (full HANS, MNLI dev, ANLI R1) and the study's test suites ...")
    hans_full, _ = _hans(None, 0)
    suites = {"hans": hans_full, "mnli": load_samples("mnli"), "anli_r1": load_samples("anli_r1")}
    workspaces = {"hans": Workspace("hans", study_n), "mnli": Workspace("mnli", study_n)}

    result = {"design": {"bases": list(bases), "arms": {"baseline": "no further training", **ARMS},
                         "seeds": list(seeds), "n_train_per_arm": n_train,
                         "evaluation": {k: len(v) for k, v in suites.items()},
                         "test_suites": {k: len(ws.samples) for k, ws in workspaces.items()}},
              "data": data["info"], "bases": {}}
    for base in bases:
        _log(t0, f"evaluating {base} and its fine-tuned variants ...")
        models: dict[str, dict] = {}
        raw: dict[str, dict] = {}
        for name, info in [(base, {"base": base, "arm": "baseline", "seed": None})] + \
                [(n, i) for n, i in names.items() if i["base"] == base]:
            bench, raw[name] = benchmarks(name, suites)
            models[name] = {**info, "benchmarks": bench, "diagnosis": rediagnose(name, workspaces)}
            meta_p = FT_DIR / name / "meta.json"
            if meta_p.exists():
                m = json.loads(meta_p.read_text())
                models[name]["training"] = {k: m.get(k) for k in ("n_examples", "sources", "steps", "final_loss",
                                                                   "loss_curve", "train_seconds", "bf16")}
            gpu.release_all()
        result["bases"][base] = {"models": models, "arms": _arm_summary(models),
                                 "contrasts": _contrasts(models, raw, base, suites)}
        _write(result)
    _log(t0, f"wrote {OUT}")
    return result


METRICS = {
    "hans": lambda m: m["benchmarks"]["hans"]["accuracy"],
    "hans_non_entailment": lambda m: m["benchmarks"]["hans"]["non_entailment"],
    "hans_entailment": lambda m: m["benchmarks"]["hans"]["entailment"],
    **{f"hans_{h}_non_entailment": (lambda h: lambda m: m["benchmarks"]["hans"][f"{h}/non_entailment"])(h)
       for h in HEURISTICS},
    "mnli": lambda m: m["benchmarks"]["mnli"]["accuracy"],
    "anli_r1": lambda m: m["benchmarks"]["anli_r1"]["accuracy"],
    "suite_failure_hans": lambda m: m["diagnosis"]["hans"]["overall_failure_rate"],
    "suite_failure_mnli": lambda m: m["diagnosis"]["mnli"]["overall_failure_rate"],
    "consistency_hans": lambda m: m["diagnosis"]["hans"]["contrast_consistency"],
    "consistency_mnli": lambda m: m["diagnosis"]["mnli"]["contrast_consistency"],
}


def _arm_summary(models: dict) -> dict:
    out = {}
    for arm in ["baseline", *ARMS]:
        rows = [m for m in models.values() if m["arm"] == arm]
        if not rows:
            continue
        out[arm] = {k: _summ([f(m) for m in rows]) for k, f in METRICS.items()}
        out[arm]["family_failure"] = {ds: {iv: _summ([m["diagnosis"][ds]["failure_rate"].get(iv) for m in rows])["mean"]
                                           for iv in sorted({iv for m in rows for iv in m["diagnosis"][ds]["failure_rate"]})}
                                      for ds in ("hans", "mnli")}
        cats: Counter = Counter()
        for m in rows:
            cats.update(m["diagnosis"]["hans"]["categories"])
        out[arm]["hans_categories"] = {k: v / len(rows) for k, v in cats.most_common()}
    return out


def _contrasts(models: dict, raw: dict, base: str, suites: dict) -> dict:
    """Item-level paired bootstrap, correctness averaged over seeds per item."""
    def avg(arm, suite, mask=None):
        vecs = [raw[n][suite] for n, m in models.items() if m["arm"] == arm]
        if not vecs:
            return None
        v = np.mean(vecs, axis=0)
        return v[mask] if mask is not None else v

    ne = np.array([s.gold_label == "non_entailment" for s in suites["hans"]])
    targets = {"hans": ("hans", None), "hans_non_entailment": ("hans", ne), "mnli": ("mnli", None),
               "anli_r1": ("anli_r1", None)}
    out = {}
    for arm in ARMS:
        if avg(arm, "mnli") is None:
            continue
        out[arm] = {}
        for ref in ("baseline", "mnli"):
            if ref == arm:
                continue
            out[arm][f"vs_{ref}"] = {t: paired_bootstrap(avg(arm, s, mk), avg(ref, s, mk), n_boot=1000)
                                     for t, (s, mk) in targets.items()}
    return out


def _write(result: dict) -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2, default=float))
