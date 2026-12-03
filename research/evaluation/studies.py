"""Research studies answering RQ1-RQ4 (report Section 1) with the baselines and
ablations of Sections 10-11. Each study writes JSON to reports/results/.

RQ1  policy_comparison   fixed / random / ucb / linucb at equal target budgets,
                         many seeds; exhaustive (CheckList-style) as reference.
RQ2  attribution_study   flip-only vs rules vs logistic regression on synthetic
                         ground truth, grouped CV by parent sample; feature ablations.
RQ3  predictive_validity susceptibility scores on MNLI-derived tests vs error on
                         independently built HANS heuristics and ANLI.
RQ4  stability           results across models, datasets and seeds (in the tables).
Ablations: no validation (invalid-test inflation), rules-only validation,
no redundancy penalty, no context (linucb vs ucb), no confidence / structural features.
"""
from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import replace

import numpy as np

from ..diagnosis.attribution import CATEGORIES, LogRegAttributor, flip_only, rules
from ..diagnosis.features import FAILURE_FEATURE_NAMES, failure_features
from ..ingestion import load_samples
from ..ingestion.labels import to_space
from ..models.synthetic import SHORTCUT_CATEGORY
from ..pipeline import CandidateStore, ExperimentConfig, run_baseline, run_policy
from ..utils import REPORTS
from ..validation import Validator
from .stats import bootstrap_ci, paired_bootstrap, partial_spearman, spearman_ci, wilson

OUT = REPORTS / "results"
REAL_MODELS = ["bert-tiny-mnli", "bert-mini-mnli", "bert-small-mnli", "bert-medium-mnli", "distilbert-mnli"]
SYNTH_MODELS = ["synthetic-lexical_overlap", "synthetic-negation_cue",
                "synthetic-length_context", "synthetic-bag_of_bigrams"]


def _save(name: str, obj) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(obj, indent=2, default=float))


class Workspace:
    """Holds samples, validated candidates and baselines for one dataset so all
    studies reuse identical tests (and the prediction cache)."""

    def __init__(self, dataset: str, n: int | None, validation: str = "full", seed: int = 0):
        self.dataset = dataset
        samples = load_samples(dataset)
        rng = np.random.default_rng(seed)
        idx = rng.permutation(len(samples))
        self.samples = [samples[i] for i in idx[:n]] if n else samples
        self.cfg = ExperimentConfig(name=f"study-{dataset}", dataset=dataset, n_samples=n,
                                    validation=validation, seed=seed)
        self.store = CandidateStore(self.cfg.interventions, Validator(validation), seed)
        self.store.warm(self.samples)
        self._bl: dict = {}

    def baseline(self, model: str):
        if model not in self._bl:
            self._bl[model] = run_baseline(self.samples, model)
        return self._bl[model]

    def attempts(self, model: str, policy: str, seed: int = 0, **over):
        cfg = replace(self.cfg, **over) if over else self.cfg
        return run_policy(self.samples, model, self.baseline(model), self.store, cfg, policy, seed)

    def validation_summary(self) -> dict:
        per = defaultdict(lambda: defaultdict(int))
        for (sid, iv), (c, why, v) in self.store.all().items():
            per[iv][v.state if v else "not_applicable"] += 1
        return {k: dict(v) for k, v in per.items()}


# ------------------------------------------------------------------ RQ1

def policy_comparison(ws: Workspace, models: list[str], seeds: int = 10, budget_frac: float = 0.5,
                      k: int = 2, policies=("fixed", "random", "ucb", "linucb")) -> dict:
    res = {"dataset": ws.dataset, "n_samples": len(ws.samples), "per_sample_budget": k,
           "seeds": seeds, "models": {}}
    for m in models:
        ex = ws.attempts(m, "exhaustive")
        ex_q = sum(a["target_queried"] for a in ex)
        budget = max(10, int(ex_q * budget_frac))
        row = {"exhaustive": {"target_queries": ex_q, "unique_failures": sum(a.get("unique_failure", False) for a in ex)},
               "budget": budget, "policies": {}}
        per_seed = {}
        for p in policies:
            uf, eff, curves, fams, top_share, cover = [], [], [], [], [], []
            for sd in range(seeds):
                at = ws.attempts(m, p, seed=sd, budget=budget, per_sample_budget=k)
                q = sum(a["target_queried"] for a in at)
                fails = [a for a in at if a.get("unique_failure")]
                u = len(fails)
                uf.append(u)
                eff.append(u / q if q else 0.0)
                curves.append([[a["target_queries"], a["unique_failures"]] for a in at if a["target_queried"]])
                # diversity: does the policy find *different kinds* of failure, or mine one family?
                by_fam = defaultdict(int)
                for a in fails:
                    by_fam[a["intervention"]] += 1
                fams.append(len(by_fam))
                top_share.append(max(by_fam.values()) / u if u else 0.0)
                visited = {a["sample_id"] for a in at}
                cover.append(len({a["sample_id"] for a in fails}) / len(visited) if visited else 0.0)
            per_seed[p] = eff
            row["policies"][p] = {"unique_failures_mean": float(np.mean(uf)), "unique_failures_sd": float(np.std(uf)),
                                  "efficiency_mean": float(np.mean(eff)), "efficiency_ci95": bootstrap_ci(eff),
                                  "families_with_failures": float(np.mean(fams)),
                                  "top_family_share": float(np.mean(top_share)),
                                  "sample_coverage": float(np.mean(cover)),
                                  "curve": _mean_curve(curves, budget)}
        rnd = per_seed["random"]
        for p in policies:
            if p != "random":
                d = paired_bootstrap(per_seed[p], rnd)
                d["relative_gain"] = (np.mean(per_seed[p]) / np.mean(rnd) - 1) if np.mean(rnd) else None
                row["policies"][p]["vs_random"] = d
        res["models"][m] = row
    _save(f"rq1_policy_comparison_{ws.dataset}", res)
    return res


def _mean_curve(curves: list[list], budget: int, points: int = 20) -> list[list[float]]:
    xs = np.linspace(0, budget, points + 1)[1:]
    ys = []
    for x in xs:
        vals = []
        for c in curves:
            u = [uu for q, uu in c if q <= x]
            vals.append(u[-1] if u else 0)
        ys.append(float(np.mean(vals)))
    return [[float(x), y] for x, y in zip(xs, ys)]


# ------------------------------------------------------------------ ablations

def ablations(ws_full: Workspace, ws_none: Workspace, ws_rules: Workspace, models: list[str],
              seeds: int = 10, k: int = 2) -> dict:
    out = {"dataset": ws_full.dataset, "models": {}}
    full_state = {cid: v.state for (_, _), (c, _, v) in ws_full.store.all().items() if c and v
                  for cid in [c.candidate_id]}
    for m in models:
        row = {}
        for label, ws in (("full", ws_full), ("rules_only", ws_rules), ("none", ws_none)):
            ex = ws.attempts(m, "exhaustive")
            fails = [a for a in ex if a.get("failure")]
            inflated = [a for a in fails if full_state.get(a["candidate_id"]) != "accepted"]
            row[f"validation_{label}"] = {
                "evaluated": sum(a["target_queried"] for a in ex), "failures": len(fails),
                "failures_not_accepted_by_full_validation": len(inflated),
                "inflation_share": len(inflated) / len(fails) if fails else 0.0}
        budget = max(10, int(sum(a["target_queried"] for a in ws_full.attempts(m, "exhaustive")) * 0.5))
        for label, over in (("ucb", {}), ("ucb_no_redundancy_penalty", {"mu_redundancy": 0.0}),
                            ("ucb_query_cost_penalty", {"lambda_cost": 0.1})):
            eff = []
            for sd in range(seeds):
                at = ws_full.attempts(m, "ucb", seed=sd, budget=budget, per_sample_budget=k, **over)
                q = sum(a["target_queried"] for a in at)
                eff.append(sum(a.get("unique_failure", False) for a in at) / q if q else 0)
            row[label] = {"efficiency_mean": float(np.mean(eff)), "ci95": bootstrap_ci(eff)}
        out["models"][m] = row
    _save(f"ablations_{ws_full.dataset}", out)
    return out


# ------------------------------------------------------------------ RQ2

STRUCTURAL = {"overlap_after", "overlap_delta", "displacement_after", "negation_delta",
              "length_delta", "bigram_overlap_after"}
CONFIDENCE = {"conf_drop", "validation_conf"}
IV_ONLY = {n for n in FAILURE_FEATURE_NAMES if n.startswith("iv_")} | {"invariance_test"}


def _macro_f1(true: list[list[str]], pred: list[list[str]]) -> dict:
    from sklearn.metrics import f1_score, precision_score, recall_score
    from sklearn.preprocessing import MultiLabelBinarizer

    mlb = MultiLabelBinarizer(classes=CATEGORIES + ["unclassified"])
    Y, P = mlb.fit_transform(true), mlb.transform(pred)
    present = [i for i, c in enumerate(mlb.classes_) if Y[:, i].any()]
    return {"macro_f1": float(f1_score(Y[:, present], P[:, present], average="macro", zero_division=0)),
            "per_class": {mlb.classes_[i]: {"f1": float(f1_score(Y[:, i], P[:, i], zero_division=0)),
                                           "precision": float(precision_score(Y[:, i], P[:, i], zero_division=0)),
                                           "recall": float(recall_score(Y[:, i], P[:, i], zero_division=0)),
                                           "support": int(Y[:, i].sum())} for i in present}}


def attribution_study(workspaces: list[Workspace], folds: int = 5) -> dict:
    """Ground truth: a synthetic model's failure is caused by its known shortcut."""
    from sklearn.model_selection import GroupKFold

    from ..models.registry import get_model

    atts, feats, truth, groups = [], [], [], []
    for ws in workspaces:
        for m in SYNTH_MODELS:
            mdl = get_model(m)
            for a in ws.attempts(m, "exhaustive"):
                if not a.get("failure"):
                    continue
                atts.append(a)
                feats.append(failure_features(a))
                # the branch that produced the failing prediction is the true cause
                truth.append([mdl.mechanism(a["premise"], a["hypothesis"])])
                groups.append(a["sample_id"])
    if len(atts) < folds * 2:
        return {"error": "too few synthetic failures", "n": len(atts)}
    res = {"n_failures": len(atts),
           "truth_distribution": {c: sum(c in t for t in truth) for c in CATEGORIES},
           "flip_only": _macro_f1(truth, [flip_only(a, f) for a, f in zip(atts, feats)]),
           "rules": _macro_f1(truth, [rules(a, f)[0] for a, f in zip(atts, feats)])}

    def cv(names):
        pred = [None] * len(atts)
        for tr, te in GroupKFold(folds).split(feats, groups=groups):
            m = LogRegAttributor(names).fit([feats[i] for i in tr], [truth[i] for i in tr])
            for i, p in zip(te, m.predict([feats[i] for i in te])):
                pred[i] = p
        return _macro_f1(truth, pred)

    allf = list(FAILURE_FEATURE_NAMES)
    res["logreg"] = cv(allf)
    res["logreg_intervention_only"] = cv(sorted(IV_ONLY))
    res["ablation_no_structural"] = cv([n for n in allf if n not in STRUCTURAL])
    res["ablation_no_confidence"] = cv([n for n in allf if n not in CONFIDENCE])
    res["ablation_no_intervention_type"] = cv([n for n in allf if n not in IV_ONLY])
    res["logreg_coefficients"] = LogRegAttributor(allf).fit(feats, truth).coefficients()
    # model-level: does the top susceptibility category recover each synthetic model's shortcut?
    lvl = {}
    for m in SYNTH_MODELS:
        idx = [i for i, a in enumerate(atts) if a["model"] == m]
        counts = defaultdict(int)
        for i in idx:
            for c in rules(atts[i], feats[i])[0]:
                counts[c] += 1
        top = max(counts, key=counts.get) if counts else None
        planted = SHORTCUT_CATEGORY[m.split("synthetic-")[1]]
        lvl[m] = {"true": planted, "top_rule_category": top, "counts": dict(counts), "n_failures": len(idx),
                  "planted_branch_share": (sum(truth[i] == [planted] for i in idx) / len(idx)) if idx else None,
                  "true_top": max(CATEGORIES, key=lambda c: sum(truth[i] == [c] for i in idx)) if idx else None}
    res["model_level"] = lvl
    _save("rq2_attribution", res)
    return res


# ------------------------------------------------------------------ RQ3

def susceptibility(ws: Workspace, model: str) -> dict:
    ex = ws.attempts(model, "exhaustive")
    out = {}
    for iv in ws.cfg.interventions:
        e = [a for a in ex if a["intervention"] == iv and a.get("failure") is not None]
        out[iv] = sum(a["failure"] for a in e) / len(e) if e else None
    bl = ws.baseline(model)
    out["accuracy"] = float(np.mean([to_space(bl[s.sample_id].label, s.label_space) == s.gold_label
                                     for s in ws.samples]))
    return out


def challenge_errors(model: str, hans, anli) -> dict:
    out = {}
    bl = run_baseline(hans, model)
    for h in ("lexical_overlap", "subsequence", "constituent"):
        rs = [s for s in hans if s.meta.get("heuristic") == h and s.gold_label == "non_entailment"]
        out[f"hans_{h}_nonent_error"] = float(np.mean([to_space(bl[s.sample_id].label, s.label_space) != s.gold_label
                                                       for s in rs])) if rs else None
    bla = run_baseline(anli, model)
    out["anli_error"] = float(np.mean([bla[s.sample_id].label != s.gold_label for s in anli]))
    return out


PREDICTS = {  # diagnostic score -> held-out target it should predict
    "role_reversal": "hans_lexical_overlap_nonent_error",
    "negation": "anli_error",
    "distractor": "anli_error",
    "passivization": "hans_constituent_nonent_error",
}


def validity_tests(rows: dict, models: list[str]) -> dict:
    """RQ3 tests from per-model rows ({"scores": ..., "heldout": ...}).

    For each diagnostic -> held-out pair: the diagnostic's Spearman rho, the accuracy-only baseline's
    rho, and the diagnostic's partial rho controlling for accuracy (does it add anything beyond accuracy?).
    """
    tests = {}
    for score, target in PREDICTS.items():
        ok = [m for m in models if rows[m]["scores"].get(score) is not None
              and rows[m]["heldout"].get(target) is not None]
        xs = [rows[m]["scores"][score] for m in ok]
        ys = [rows[m]["heldout"][target] for m in ok]
        errs = [1 - rows[m]["scores"]["accuracy"] for m in ok]
        tests[f"{score}->{target}"] = {
            "diagnostic": spearman_ci(xs, ys),
            "accuracy_only_baseline": spearman_ci(errs, ys),
            "diagnostic_controlling_accuracy": partial_spearman(xs, ys, errs),
        }
    return tests


def refresh_validity(dataset: str = "mnli") -> dict:
    """Recompute the RQ3 tests from a saved result file without rerunning any model."""
    p = OUT / f"rq3_predictive_validity_{dataset}.json"
    res = json.loads(p.read_text())
    res["tests"] = validity_tests(res["models"], list(res["models"]))
    _save(f"rq3_predictive_validity_{dataset}", res)
    return res


def predictive_validity(source: Workspace, models: list[str]) -> dict:
    hans = load_samples("hans")
    anli = load_samples("anli_r1")
    rows = {m: {"scores": susceptibility(source, m), "heldout": challenge_errors(m, hans, anli)} for m in models}
    res = {"source": source.dataset, "models": rows, "tests": validity_tests(rows, models)}
    _save(f"rq3_predictive_validity_{source.dataset}", res)
    return res


# ------------------------------------------------------------------ baseline table

def baseline_table(datasets: list[str], models: list[str], n: int | None = None) -> dict:
    out = {}
    for d in datasets:
        samples = load_samples(d)[:n] if n else load_samples(d)
        for m in models:
            bl = run_baseline(samples, m)
            ok = [to_space(bl[s.sample_id].label, s.label_space) == s.gold_label for s in samples]
            lo, hi = wilson(sum(ok), len(ok))
            row = {"accuracy": float(np.mean(ok)), "ci95": [lo, hi], "n": len(ok)}
            if d == "hans":
                for h in ("lexical_overlap", "subsequence", "constituent"):
                    for g in ("entailment", "non_entailment"):
                        sub = [o for o, s in zip(ok, samples) if s.meta["heuristic"] == h and s.gold_label == g]
                        row[f"{h}/{g}"] = float(np.mean(sub)) if sub else None
            out.setdefault(d, {})[m] = row
    _save("baseline_accuracy", out)
    return out
