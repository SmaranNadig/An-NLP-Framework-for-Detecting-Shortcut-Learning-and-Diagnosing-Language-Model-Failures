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
from .stats import (bootstrap_ci, cohens_d_paired, holm, leave_one_out_spearman, paired_bootstrap,
                    partial_spearman, permutation_spearman, spearman_ci, wilson)

OUT = REPORTS / "results"
V1_REAL_MODELS = ["bert-tiny-mnli", "bert-mini-mnli", "bert-small-mnli", "bert-medium-mnli", "distilbert-mnli"]
REAL_MODELS = V1_REAL_MODELS + ["deberta-v3-xsmall-nli", "deberta-v3-small-nli", "deberta-v3-base-nli",
                                "deberta-v3-base-mnli", "deberta-v3-base-anli", "roberta-large-mnli",
                                "bart-large-mnli"]
POLICY_SET = ("fixed", "random", "ucb", "linucb", "thompson", "sw_ucb")
SYNTH_MODELS = ["synthetic-lexical_overlap", "synthetic-negation_cue",
                "synthetic-length_context", "synthetic-bag_of_bigrams"]


def _save(name: str, obj) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(obj, indent=2, default=float))


class Workspace:
    """Holds samples, validated candidates and baselines for one dataset so all
    studies reuse identical tests (and the prediction cache)."""

    def __init__(self, dataset: str, n: int | None, validation: str = "full", seed: int = 0,
                 judges: str = "ensemble"):
        self.dataset = dataset
        samples = load_samples(dataset)
        rng = np.random.default_rng(seed)
        idx = rng.permutation(len(samples))
        self.samples = [samples[i] for i in idx[:n]] if n else samples
        self.cfg = ExperimentConfig(name=f"study-{dataset}", dataset=dataset, n_samples=n,
                                    validation=validation, seed=seed, judges=judges)
        self.store = CandidateStore(self.cfg.interventions, Validator(validation, judges), seed)
        self.store.warm(self.samples)
        self._bl: dict = {}

    def baseline(self, model: str):
        if model not in self._bl:
            self._bl[model] = run_baseline(self.samples, model)
        return self._bl[model]

    def attempts(self, model: str, policy: str, seed: int = 0, oracle_lookup: dict | None = None, **over):
        cfg = replace(self.cfg, **over) if over else self.cfg
        return run_policy(self.samples, model, self.baseline(model), self.store, cfg, policy, seed,
                          oracle_lookup=oracle_lookup)

    def baseline_dicts(self, model: str) -> dict:
        return {k: v.to_dict() for k, v in self.baseline(model).items()}

    def choice_sets(self, k: int = 2) -> dict:
        """How much room does a selection policy have? Per sample, the number of arms that
        yield an accepted test. If that is <= the per-sample budget k, every policy ends up
        running the same tests and cannot differ (the MNLI situation)."""
        per = defaultdict(int)
        for (sid, iv), (c, why, v) in self.store.all().items():
            per[sid] += int(bool(v and v.accepted))
        sizes = [per[s.sample_id] for s in self.samples]
        return {"mean_accepted_arms_per_sample": float(np.mean(sizes)),
                "share_samples_with_at_most_k": float(np.mean([x <= k for x in sizes])),
                "share_samples_with_none": float(np.mean([x == 0 for x in sizes])),
                "histogram": {str(i): int(sum(x == i for x in sizes)) for i in range(max(sizes, default=0) + 1)},
                "k": k}

    def validation_summary(self) -> dict:
        per = defaultdict(lambda: defaultdict(int))
        for (sid, iv), (c, why, v) in self.store.all().items():
            per[iv][v.state if v else "not_applicable"] += 1
        return {k: dict(v) for k, v in per.items()}


# ------------------------------------------------------------------ RQ1

def policy_comparison(ws: Workspace, models: list[str], seeds: int = 10, budget_frac: float = 0.5,
                      k: int = 2, policies=POLICY_SET) -> dict:
    res = {"dataset": ws.dataset, "n_samples": len(ws.samples), "per_sample_budget": k,
           "seeds": seeds, "choice_sets": ws.choice_sets(k), "models": {}}
    policies = tuple(policies) + ("oracle",)
    for m in models:
        ex = ws.attempts(m, "exhaustive")
        lookup = {(a["sample_id"], a["intervention"]): float(a["failure"]) for a in ex
                  if a.get("failure") is not None}
        ex_q = sum(a["target_queried"] for a in ex)
        budget = max(10, int(ex_q * budget_frac))
        row = {"exhaustive": {"target_queries": ex_q, "unique_failures": sum(a.get("unique_failure", False) for a in ex)},
               "budget": budget, "policies": {}}
        per_seed = {}
        for p in policies:
            uf, eff, curves, fams, top_share, cover = [], [], [], [], [], []
            for sd in range(seeds):
                at = ws.attempts(m, p, seed=sd, budget=budget, per_sample_budget=k,
                                 oracle_lookup=lookup if p == "oracle" else None)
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
        orc = float(np.mean(per_seed["oracle"]))
        for p in policies:
            if p != "random":
                d = paired_bootstrap(per_seed[p], rnd)
                d["relative_gain"] = (np.mean(per_seed[p]) / np.mean(rnd) - 1) if np.mean(rnd) else None
                d["cohens_d"] = cohens_d_paired(per_seed[p], rnd)
                row["policies"][p]["vs_random"] = d
            # regret: share of the oracle's discovery efficiency the policy leaves on the table
            row["policies"][p]["regret_vs_oracle"] = (orc - np.mean(per_seed[p])) / orc if orc else None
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
              seeds: int = 10, k: int = 2, ws_legacy: Workspace | None = None) -> dict:
    out = {"dataset": ws_full.dataset, "models": {}}
    full_state = {cid: v.state for (_, _), (c, _, v) in ws_full.store.all().items() if c and v
                  for cid in [c.candidate_id]}
    for m in models:
        row = {}
        modes = [("full", ws_full), ("rules_only", ws_rules), ("none", ws_none)]
        if ws_legacy is not None:
            modes.append(("full_legacy_judge", ws_legacy))
        for label, ws in modes:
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
CUE_CATEGORIES = {"lexical_overlap_shortcut", "negation_failure", "irrelevant_context_sensitivity"}
GROUP_TO_CATEGORY = {"overlap": "lexical_overlap_shortcut", "negation": "negation_failure",
                     "prem_new": "irrelevant_context_sensitivity"}


def rules_with_occlusion(att: dict, f: dict) -> list[str]:
    """Cue categories (overlap / negation / irrelevant context) are decided by *occlusion
    evidence* (which words the decision actually rested on); structural categories (role,
    paraphrase, entity, subsequence, constituent, lexical semantics) still come from the
    linguistic rules. Threshold fixed a priori: a group needs >= 50% of the positive mass."""
    base = [c for c in rules(att, f)[0] if c not in CUE_CATEGORIES and c != "unclassified"]
    shares = {g: f.get(f"occl_{g}_share", 0.0) for g in GROUP_TO_CATEGORY}
    top = max(shares, key=shares.get)
    cue = [GROUP_TO_CATEGORY[top]] if f.get("occl_max_drop", 0) >= 0.05 and shares[top] >= 0.5 else []
    if not cue and not base:
        cue = [c for c in rules(att, f)[0] if c in CUE_CATEGORIES]
    return cue + base or ["unclassified"]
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

    from ..diagnosis.saliency import OCCLUSION_FEATURES, occlusion_features

    atts, feats, truth, groups = [], [], [], []
    for ws in workspaces:
        for m in SYNTH_MODELS:
            mdl = get_model(m)
            for a in ws.attempts(m, "exhaustive"):
                if not a.get("failure"):
                    continue
                atts.append(a)
                feats.append({**failure_features(a), **occlusion_features(mdl, a)})
                # the branch that produced the failing prediction is the true cause
                truth.append([mdl.mechanism(a["premise"], a["hypothesis"])])
                groups.append(a["sample_id"])
    if len(atts) < folds * 2:
        return {"error": "too few synthetic failures", "n": len(atts)}
    res = {"n_failures": len(atts),
           "truth_distribution": {c: sum(c in t for t in truth) for c in CATEGORIES},
           "flip_only": _macro_f1(truth, [flip_only(a, f) for a, f in zip(atts, feats)]),
           "rules": _macro_f1(truth, [rules(a, f)[0] for a, f in zip(atts, feats)]),
           "rules_with_occlusion": _macro_f1(truth, [rules_with_occlusion(a, f) for a, f in zip(atts, feats)])}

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
    res["logreg_plus_occlusion"] = cv(allf + OCCLUSION_FEATURES)
    res["logreg_occlusion_only"] = cv(OCCLUSION_FEATURES)
    res["logreg_coefficients"] = LogRegAttributor(allf + OCCLUSION_FEATURES).fit(feats, truth).coefficients()
    # model-level: does the top susceptibility category recover each synthetic model's shortcut?
    lvl = {}
    for m in SYNTH_MODELS:
        idx = [i for i, a in enumerate(atts) if a["model"] == m]
        counts = defaultdict(int)
        for i in idx:
            for c in rules(atts[i], feats[i])[0]:
                counts[c] += 1
        top = max(counts, key=counts.get) if counts else None
        oc = defaultdict(int)
        for i in idx:
            for c in rules_with_occlusion(atts[i], feats[i]):
                oc[c] += 1
        planted = SHORTCUT_CATEGORY[m.split("synthetic-")[1]]
        lvl[m] = {"true": planted, "top_rule_category": top, "counts": dict(counts), "n_failures": len(idx),
                  "top_rule_occlusion_category": max(oc, key=oc.get) if oc else None,
                  "planted_branch_share": (sum(truth[i] == [planted] for i in idx) / len(idx)) if idx else None,
                  "true_top": max(CATEGORIES, key=lambda c: sum(truth[i] == [c] for i in idx)) if idx else None}
    res["model_level"] = lvl
    _save("rq2_attribution", res)
    return res


# ------------------------------------------------------------------ RQ3

def susceptibility(ws: Workspace, model: str) -> dict:
    from ..models.registry import get_model
    from .artifacts import hypothesis_only_probe

    ex = ws.attempts(model, "exhaustive")
    out = {}
    for iv in ws.cfg.interventions:
        e = [a for a in ex if a["intervention"] == iv and a.get("failure") is not None]
        out[iv] = sum(a["failure"] for a in e) / len(e) if e else None
    bl = ws.baseline(model)
    out["accuracy"] = float(np.mean([to_space(bl[s.sample_id].label, s.label_space) == s.gold_label
                                     for s in ws.samples]))
    out["hypothesis_only"] = hypothesis_only_probe(get_model(model), ws.samples)["agreement_when_full_correct"]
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


PREDICTS = {  # diagnostic score -> held-out target it should predict (fixed before running v2)
    "role_reversal": "hans_lexical_overlap_nonent_error",
    "negation": "anli_error",
    "distractor": "anli_error",
    "passivization": "hans_constituent_nonent_error",
    # v2
    "subsequence": "hans_subsequence_nonent_error",
    "constituent": "hans_constituent_nonent_error",
    "hypernym": "hans_lexical_overlap_nonent_error",
    "hypothesis_only": "anli_error",
}
HELDOUT_SOURCE = {"anli_error": "anli"}  # held-out target -> training set that would leak it


def _eligible(model: str, target: str) -> bool:
    from ..models.registry import MODELS

    src = next((v for k, v in HELDOUT_SOURCE.items() if target.startswith(k)), None)
    return src is None or src not in MODELS.get(model, {}).get("trained_on", [])


def validity_tests(rows: dict, models: list[str]) -> dict:
    """RQ3 tests from per-model rows ({"scores": ..., "heldout": ...}).

    For each diagnostic -> held-out pair: the diagnostic's Spearman rho (bootstrap CI, asymptotic
    and permutation p), the accuracy-only baseline's rho, the diagnostic's partial rho controlling
    for accuracy (does it add anything beyond accuracy?), and a leave-one-model-out range.
    Models trained on the held-out set are excluded from that test. Holm-adjusted p-values are
    added across all tests (family-wise error)."""
    tests = {}
    for score, target in PREDICTS.items():
        ok = [m for m in models if rows[m]["scores"].get(score) is not None
              and rows[m]["heldout"].get(target) is not None and _eligible(m, target)]
        xs = [rows[m]["scores"][score] for m in ok]
        ys = [rows[m]["heldout"][target] for m in ok]
        errs = [1 - rows[m]["scores"]["accuracy"] for m in ok]
        d = spearman_ci(xs, ys)
        d["p_perm"] = permutation_spearman(xs, ys)["p_perm"] if len(ok) >= 3 else None
        tests[f"{score}->{target}"] = {
            "models": ok,
            "excluded_trained_on_heldout": [m for m in models if not _eligible(m, target)],
            "diagnostic": d,
            "accuracy_only_baseline": spearman_ci(errs, ys),
            "diagnostic_controlling_accuracy": partial_spearman(xs, ys, errs),
            "leave_one_model_out": leave_one_out_spearman(xs, ys, ok),
        }
    for key in ("p", "p_perm"):
        adj = holm({k: v["diagnostic"].get(key) for k, v in tests.items()})
        for k, v in tests.items():
            v["diagnostic"][f"{key}_holm"] = adj[k]
    adj = holm({k: v["diagnostic_controlling_accuracy"].get("p") for k, v in tests.items()})
    for k, v in tests.items():
        v["diagnostic_controlling_accuracy"]["p_holm"] = adj[k]
    return tests


def refresh_validity(dataset: str = "mnli") -> dict:
    """Recompute the RQ3 tests from a saved result file without rerunning any model."""
    p = OUT / f"rq3_predictive_validity_{dataset}.json"
    res = json.loads(p.read_text())
    res["tests"] = validity_tests(res["models"], list(res["models"]))
    real = [m for m in res["models"] if not m.startswith("synthetic-")]
    res["tests_real_models_only"] = validity_tests(res["models"], real)
    _save(f"rq3_predictive_validity_{dataset}", res)
    return res


def predictive_validity(source: Workspace, models: list[str]) -> dict:
    hans = load_samples("hans")
    anli = load_samples("anli_r1")
    rows = {m: {"scores": susceptibility(source, m), "heldout": challenge_errors(m, hans, anli)} for m in models}
    real = [m for m in models if not m.startswith("synthetic-")]
    res = {"source": source.dataset, "models": rows, "tests": validity_tests(rows, models),
           "tests_real_models_only": validity_tests(rows, real)}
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


# ------------------------------------------------------------------ v2 studies

def consistency_study(ws: Workspace, models: list[str]) -> dict:
    """Contrast consistency, calibration and per-family effect sizes on the exhaustive
    (CheckList-style) test suite, i.e. the same tests for every model."""
    from .metrics import model_metrics

    out = {"dataset": ws.dataset, "models": {}}
    for m in models:
        mm = model_metrics(ws.samples, ws.baseline_dicts(m), ws.attempts(m, "exhaustive"))
        out["models"][m] = {
            "original_accuracy": mm["original_accuracy"]["rate"],
            "transformed_accuracy": mm["transformed_accuracy"]["rate"],
            "contrast_consistency": mm["contrast_consistency"],
            "calibration": {k: {kk: v[kk] for kk in ("ece", "brier", "n")} for k, v in mm["calibration"].items()},
            "reliability_original": mm["calibration"]["original"]["bins"],
            "by_intervention": {iv: {k: r.get(k) for k in ("accuracy_drop_cohens_h", "mean_confidence_shift",
                                                           "mean_p_expected", "transformed_accuracy",
                                                           "matched_original_accuracy")}
                                | {"failure_rate": r["failure"]["rate"], "n": r["accepted_evaluated"]}
                                for iv, r in mm["by_intervention"].items()},
        }
    _save(f"robustness_{ws.dataset}", out)
    return out


def judge_reliability(ws: Workspace) -> dict:
    """How trustworthy is each judge? (1) accuracy on the original, gold-labelled items;
    (2) agreement with the rule-derived label on accepted transformed items, per family
    (on HANS the rules are exact by construction, so disagreement is a judge error);
    (3) pairwise Cohen's kappa between judges."""
    from sklearn.metrics import cohen_kappa_score

    from ..models.registry import JUDGE_SETS, get_model
    from ..validation.validator import _vote_in_space, aggregate

    names = JUDGE_SETS["ensemble"] + JUDGE_SETS["legacy"]
    cands = [(c, v) for (_, _), (c, _, v) in ws.store.all().items() if c and v and v.accepted]
    by_id = {s.sample_id: s for s in ws.samples}
    res = {"dataset": ws.dataset, "n_items": len(ws.samples), "n_accepted_tests": len(cands), "judges": {}}
    labels = {}
    for n in names:
        j = get_model(n)
        po = j.predict([s.inputs for s in ws.samples])
        pc = j.predict([c.inputs for c, _ in cands])
        orig_ok = [to_space(p.label, s.label_space) == s.gold_label for p, s in zip(po, ws.samples)]
        cl = [to_space(p.label, c.label_space) for p, (c, _) in zip(pc, cands)]
        labels[n] = (po, pc)
        per = defaultdict(list)
        for (c, _), lab in zip(cands, cl):
            per[c.intervention].append(lab == c.expected_label)
        res["judges"][n] = {"original_accuracy": float(np.mean(orig_ok)),
                            "agrees_with_rule_label": float(np.mean([lab == c.expected_label
                                                                     for lab, (c, _) in zip(cl, cands)])) if cands else None,
                            "by_intervention": {k: {"agreement": float(np.mean(v)), "n": len(v)} for k, v in per.items()}}
    ens = JUDGE_SETS["ensemble"]
    agg_o = [aggregate({n: labels[n][0][i] for n in ens}) for i in range(len(ws.samples))]
    agg_c = [aggregate({n: labels[n][1][i] for n in ens}) for i in range(len(cands))]
    per = defaultdict(list)
    for (c, _), v in zip(cands, agg_c):
        per[c.intervention].append(_vote_in_space(v, c.label_space) == c.expected_label)
    res["judges"]["ensemble_weighted_vote"] = {
        "original_accuracy": float(np.mean([_vote_in_space(v, s.label_space) == s.gold_label
                                            for v, s in zip(agg_o, ws.samples)])),
        "agrees_with_rule_label": float(np.mean([x for v in per.values() for x in v])) if cands else None,
        "by_intervention": {k: {"agreement": float(np.mean(v)), "n": len(v)} for k, v in per.items()}}
    kappa = {}
    for i, a in enumerate(ens):
        for b in ens[i + 1:]:
            la = [p.label for p in labels[a][0] + labels[a][1]]
            lb = [p.label for p in labels[b][0] + labels[b][1]]
            kappa[f"{a} vs {b}"] = float(cohen_kappa_score(la, lb))
    res["pairwise_kappa"] = kappa
    from ..validation.calibration import load_weights

    res["weights"] = {n: load_weights().get(n) for n in ens}
    unw = {n: {"nli3": 1.0, "nli2": 1.0} for n in ens}
    res["judges"]["ensemble_plain_majority"] = {
        "original_accuracy": float(np.mean([_vote_in_space(aggregate({n: labels[n][0][i] for n in ens}, unw),
                                                           s.label_space, unw) == s.gold_label
                                            for i, s in enumerate(ws.samples)])),
        "agrees_with_rule_label": float(np.mean([_vote_in_space(aggregate({n: labels[n][1][i] for n in ens}, unw),
                                                                c.label_space, unw) == c.expected_label
                                                 for i, (c, _) in enumerate(cands)])) if cands else None,
        "by_intervention": {}}
    _save(f"judges_{ws.dataset}", res)
    return res


def saliency_study(ws: Workspace, models: list[str], per_cell: int = 40, seed: int = 0) -> dict:
    """White-box check with Integrated Gradients: on failed vs passed tests of the same family,
    how much of the attribution toward the predicted label sits on overlapping words, new
    hypothesis words, premise-only context and negation cues?"""
    import random

    from ..diagnosis.saliency import GROUPS, integrated_gradients, group_shares, summarise
    from ..models.registry import get_model

    rng = random.Random(seed)
    out = {"dataset": ws.dataset, "method": "Integrated Gradients, 32 steps, [PAD] baseline",
           "per_cell": per_cell, "models": {}}
    for m in models:
        adapter = get_model(m)
        ex = [a for a in ws.attempts(m, "exhaustive") if a.get("failure") is not None]
        row, supported = {}, True
        for iv in sorted({a["intervention"] for a in ex}):
            cell = {}
            for outcome, flag in (("failed", True), ("passed", False)):
                pool = [a for a in ex if a["intervention"] == iv and a["failure"] == flag]
                rng.shuffle(pool)
                shares = []
                for a in pool[:per_cell]:
                    items = integrated_gradients(adapter, a["premise"], a["hypothesis"], a["pred_native"])
                    if items is None:
                        supported = False
                        break
                    shares.append(group_shares(items))
                if not supported:
                    break
                cell[outcome] = summarise(shares)
                cell[f"_{outcome}_raw"] = shares
            if not supported:
                break
            f, p_ = cell.get("_failed_raw", []), cell.get("_passed_raw", [])
            for g in GROUPS:
                if f and p_:
                    diff = float(np.mean([x[g] for x in f]) - np.mean([x[g] for x in p_]))
                    rs = np.random.default_rng(seed)
                    boots = [np.mean([f[i][g] for i in rs.integers(0, len(f), len(f))]) -
                             np.mean([p_[i][g] for i in rs.integers(0, len(p_), len(p_))]) for _ in range(1000)]
                    cell[f"{g}_diff_failed_minus_passed"] = {"diff": diff, "ci95": [float(np.quantile(boots, .025)),
                                                                                     float(np.quantile(boots, .975))]}
            cell.pop("_failed_raw", None)
            cell.pop("_passed_raw", None)
            row[iv] = cell
        out["models"][m] = row if supported else {"unsupported": "model does not accept inputs_embeds"}
    _save(f"rq2_saliency_{ws.dataset}", out)
    return out


def artifacts_study(models: list[str], mnli_ws: Workspace, n_train: int = 100_000) -> dict:
    from ..models.registry import get_model
    from .artifacts import competency_test, hypothesis_only_baseline, hypothesis_only_probe, mnli_train

    train, prov = mnli_train(n_train)
    res = {"train": prov,
           "hypothesis_only_baseline": hypothesis_only_baseline(
               train, {"mnli_dev": load_samples("mnli"), "anli_r1": load_samples("anli_r1")}),
           "competency_test": competency_test(train),
           "model_probe": {m: hypothesis_only_probe(get_model(m), mnli_ws.samples) for m in models}}
    _save("artifacts", res)
    return res
