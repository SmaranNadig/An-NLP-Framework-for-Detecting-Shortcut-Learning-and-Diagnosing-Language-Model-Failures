"""Human review workflow.

`export_batch` writes a stratified sample (by intervention x validation state)
to CSV for a person to label. `load_annotations` reads it back, and
`review_quality` estimates how often automatically *accepted* candidates are
truly valid (precision) and how often *rejected/uncertain* ones were actually
fine, with Wilson intervals. Nothing in this module invents labels.
"""
from __future__ import annotations

import csv
import random
from collections import defaultdict
from pathlib import Path

from ..evaluation.stats import wilson
from ..utils import DATA

ANNOT = DATA / "annotations"
FIELDS = ["candidate_id", "intervention", "variant", "auto_state", "premise", "hypothesis",
          "orig_premise", "orig_hypothesis", "expected_label",
          "human_valid", "human_label", "human_category", "annotator", "notes"]


def export_batch(candidates: list[dict], per_cell: int = 10, seed: int = 0,
                 name: str = "review_batch") -> Path:
    cells: dict[tuple, list[dict]] = defaultdict(list)
    for c in candidates:
        cells[(c["intervention"], c["validation"]["state"])].append(c)
    rng = random.Random(seed)
    rows = []
    for k in sorted(cells):
        g = cells[k][:]
        rng.shuffle(g)
        rows += g[:per_cell]
    ANNOT.mkdir(parents=True, exist_ok=True)
    out = ANNOT / f"{name}.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for c in rows:
            w.writerow({"candidate_id": c["candidate_id"], "intervention": c["intervention"],
                        "variant": c["variant"], "auto_state": c["validation"]["state"],
                        "premise": c["premise"], "hypothesis": c["hypothesis"],
                        "orig_premise": c.get("orig_premise"), "orig_hypothesis": c.get("orig_hypothesis"),
                        "expected_label": c["expected_label"]})
    return out


def load_annotations(path: Path | None = None) -> list[dict]:
    files = [path] if path else sorted(ANNOT.glob("*.csv"))
    out = []
    for p in files:
        with open(p, encoding="utf-8") as f:
            out += [r for r in csv.DictReader(f) if (r.get("human_valid") or "").strip()]
    return out


def review_quality(annotations: list[dict]) -> dict:
    def yes(r):
        return r["human_valid"].strip().lower() in {"1", "y", "yes", "true", "valid"}

    out = {}
    for state in ("accepted", "uncertain", "rejected"):
        rs = [r for r in annotations if r["auto_state"] == state]
        k = sum(yes(r) for r in rs)
        lo, hi = wilson(k, len(rs))
        out[state] = {"n": len(rs), "human_valid": k, "rate": k / len(rs) if rs else None,
                      "ci95": [lo, hi]}
    label_rs = [r for r in annotations if yes(r) and r.get("human_label")]
    agree = sum(r["human_label"].strip() == r["expected_label"] for r in label_rs)
    out["expected_label_agreement"] = {"n": len(label_rs), "agree": agree,
                                       "rate": agree / len(label_rs) if label_rs else None}
    return out
