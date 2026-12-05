"""Reliability weights for the judge ensemble.

A plain majority lets two weaker judges outvote the strongest one. With independent voters
of known accuracy p_j over K classes, the vote that maximises the probability of a correct
decision weights each judge by its log-odds (Nitzan & Paroush, 1982; Berend & Kontorovich, 2015):

    w_j = log((K - 1) * p_j / (1 - p_j))

The p_j are measured on a **held-aside calibration set that no study or experiment
evaluates on**: MNLI validation-*mismatched* pairs (3-class) and HANS pairs that are not in
the processed HANS subset (binary). Weights are written to configs/judge_weights.json and
committed, so every run uses identical weights. Accuracy is clipped to [0.05, 0.95] so no
single judge can become a dictator or be silenced completely.
"""
from __future__ import annotations

import json
import math
import random

from ..ingestion.labels import to_space
from ..schemas import NLI2, NLI3, Sample
from ..utils import ROOT

WEIGHTS_PATH = ROOT / "configs" / "judge_weights.json"
MNLI_MM = ("nyu-mll/glue", "bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c",
           "mnli/validation_mismatched-00000-of-00001.parquet")


def log_odds_weight(acc: float, k: int) -> float:
    p = min(max(acc, 0.05), 0.95)
    return max(0.0, math.log((k - 1) * p / (1 - p)))


def calibration_set(n_each: int = 500, seed: int = 7) -> tuple[list[Sample], dict]:
    import pandas as pd
    from huggingface_hub import hf_hub_download

    from ..ingestion.loaders import _hans, load_samples

    repo, rev, fname = MNLI_MM
    df = pd.read_parquet(hf_hub_download(repo, fname, revision=rev, repo_type="dataset"))
    df = df[df["label"] >= 0].sample(n=n_each, random_state=seed)
    mnli = [Sample(f"mnli_mm_{r['idx']}", "nli", "mnli_mm", rev[:12], "validation_mismatched",
                   NLI3[int(r["label"])], NLI3, premise=str(r["premise"]).strip(),
                   hypothesis=str(r["hypothesis"]).strip()) for r in df.to_dict("records")]
    used = {s.sample_id for s in load_samples("hans")}
    all_hans, _ = _hans(None, seed)
    pool = [s for s in all_hans if s.sample_id not in used]
    random.Random(seed).shuffle(pool)
    hans = pool[:n_each]
    return mnli + hans, {"mnli_mismatched": f"hf://datasets/{repo}@{rev}/{fname}", "n_mnli": len(mnli),
                         "hans_outside_processed_subset": len(hans), "seed": seed}


def calibrate(judges: list[str], n_each: int = 500, seed: int = 7) -> dict:
    from ..models.registry import get_model

    samples, prov = calibration_set(n_each, seed)
    out = {"method": "log-odds weighted majority, w = log((K-1) p / (1-p)), p clipped to [0.05, 0.95]",
           "calibration_set": prov, "judges": {}}
    for name in judges:
        preds = get_model(name).predict([s.inputs for s in samples])
        per = {}
        for space, key, k in ((NLI3, "mnli_3class", 3), (NLI2, "hans_binary", 2)):
            sub = [(p, s) for p, s in zip(preds, samples) if s.label_space == space]
            per[key] = sum(to_space(p.label, space) == s.gold_label for p, s in sub) / len(sub)
        out["judges"][name] = {"accuracy": per,
                               "weight_3class": log_odds_weight(per["mnli_3class"], 3),
                               "weight_binary": log_odds_weight(per["hans_binary"], 2)}
    WEIGHTS_PATH.write_text(json.dumps(out, indent=2))
    return out


_CACHE: dict | None = None


def load_weights() -> dict[str, dict[str, float]]:
    """{judge: {"nli3": w, "nli2": w}}; empty if not calibrated (=> equal weights)."""
    global _CACHE
    if _CACHE is None:
        if WEIGHTS_PATH.exists():
            d = json.loads(WEIGHTS_PATH.read_text())["judges"]
            _CACHE = {n: {"nli3": v["weight_3class"], "nli2": v["weight_binary"]} for n, v in d.items()}
        else:
            _CACHE = {}
    return _CACHE
