"""Dataset adapters. Each one downloads a pinned source, normalises it to
`Sample` records, writes `data/processed/<name>.jsonl` and a manifest holding
provenance, licence, label mapping and content hashes."""
from __future__ import annotations

import csv
import json
import random
import re
import urllib.request
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from ..schemas import NLI2, NLI3, SENT2, Sample
from ..utils import DATA, file_sha256, read_jsonl, write_jsonl
from .labels import canonical

RAW, PROCESSED = DATA / "raw", DATA / "processed"

# Original HANS repository (McCoy et al., 2019). The commit actually downloaded
# is resolved once and stored in the manifest; set HANS_COMMIT to re-pin it.
HANS_REPO = "tommccoy1/hans"
HANS_COMMIT: str | None = None


def _hans_commit() -> str:
    if HANS_COMMIT:
        return HANS_COMMIT
    req = urllib.request.Request(f"https://api.github.com/repos/{HANS_REPO}/commits/master",
                                 headers={"User-Agent": "benchmark-forensics"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)["sha"]


def _download(urls: list[str], dest: Path) -> str:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        return "cached"
    last = None
    for url in urls:
        try:
            urllib.request.urlretrieve(url, dest)
            return url
        except Exception as e:  # try next mirror / revision
            last = e
    raise RuntimeError(f"Could not download {dest.name}: {last}")


def _stratified(rows: list[Sample], key: Callable[[Sample], tuple], n: int | None,
                seed: int) -> list[Sample]:
    if n is None or n >= len(rows):
        return rows
    groups: dict[tuple, list[Sample]] = defaultdict(list)
    for r in rows:
        groups[key(r)].append(r)
    rng = random.Random(seed)
    per = max(1, n // len(groups))
    out = []
    for k in sorted(groups):
        g = groups[k][:]
        rng.shuffle(g)
        out.extend(g[:per])
    rng.shuffle(out)
    return out[:n]


def _detok(s: str) -> str:
    """HANS sentences are pre-tokenised ('waited .'); restore normal punctuation spacing."""
    s = re.sub(r"\s+([.,;:!?])", r"\1", s.strip())
    return re.sub(r"\s+(n't|'s)\b", r"\1", s)


def _hans(n: int | None, seed: int) -> tuple[list[Sample], dict]:
    raw = RAW / "hans_evaluation.txt"
    pin = RAW / "hans_commit.txt"
    if not pin.exists():
        pin.parent.mkdir(parents=True, exist_ok=True)
        pin.write_text(_hans_commit())
    commit = pin.read_text().strip()
    url = f"https://raw.githubusercontent.com/{HANS_REPO}/{commit}/heuristics_evaluation_set.txt"
    _download([url], raw)
    source = url
    rows = []
    with open(raw, encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for r in reader:
            rows.append(Sample(
                sample_id=f"hans_{r['pairID']}", task="nli", dataset="hans",
                dataset_version=commit[:12], split="evaluation",
                gold_label=canonical(r["gold_label"]), source_label=r["gold_label"],
                label_space=NLI2, premise=_detok(r["sentence1"]), hypothesis=_detok(r["sentence2"]),
                meta={"heuristic": r["heuristic"], "subcase": r["subcase"], "template": r["template"]},
            ))
    sub = _stratified(rows, lambda s: (s.meta["heuristic"], s.meta["subcase"]), n, seed)
    return sub, {"source": source, "raw_sha256": file_sha256(raw), "licence": "MIT (tommccoy1/hans)",
                 "label_map": {"entailment": "entailment", "non-entailment": "non_entailment"},
                 "strata": "heuristic x subcase", "full_size": len(rows)}


# Exact dataset-repo commits on the Hugging Face hub; only one parquet split is fetched.
HF_DATA = {
    "mnli": ("nyu-mll/glue", "bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c",
             "mnli/validation_matched-00000-of-00001.parquet", "validation_matched"),
    "anli_r1": ("facebook/anli", "8e4813d81f46d313dac7892e1c28076917cfcdf9",
                "plain_text/dev_r1-00000-of-00001.parquet", "dev_r1"),
    "sst2": ("nyu-mll/glue", "bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c",
             "sst2/validation-00000-of-00001.parquet", "validation"),
}


def _parquet(name: str):
    import pandas as pd
    from huggingface_hub import hf_hub_download

    repo, rev, fname, split = HF_DATA[name]
    path = hf_hub_download(repo, fname, revision=rev, repo_type="dataset")
    return pd.read_parquet(path), {"source": f"hf://datasets/{repo}@{rev}/{fname}", "revision": rev,
                                   "raw_sha256": file_sha256(Path(path))}, split, rev


def _hf_nli(name: str, n: int | None, seed: int) -> tuple[list[Sample], dict]:
    df, prov, split, rev = _parquet(name)
    names = NLI3  # GLUE/MNLI and ANLI both use 0=entailment, 1=neutral, 2=contradiction
    rows = []
    for i, r in enumerate(df.to_dict("records")):
        if int(r["label"]) < 0:  # unlabeled
            continue
        uid = r.get("uid") or r.get("idx", i)
        rows.append(Sample(
            sample_id=f"{name}_{uid}", task="nli", dataset=name, dataset_version=rev[:12],
            split=split, gold_label=names[int(r["label"])], source_label=str(r["label"]), label_space=NLI3,
            premise=str(r["premise"]).strip(), hypothesis=str(r["hypothesis"]).strip(),
        ))
    sub = _stratified(rows, lambda s: (s.gold_label,), n, seed)
    return sub, {**prov, "label_map": {0: "entailment", 1: "neutral", 2: "contradiction"},
                 "full_size": len(rows), "licence": "see dataset card"}


def _sst2(n: int | None, seed: int) -> tuple[list[Sample], dict]:
    df, prov, split, rev = _parquet("sst2")
    rows = [Sample(sample_id=f"sst2_{r['idx']}", task="sentiment", dataset="sst2",
                   dataset_version=rev[:12], split=split,
                   gold_label=SENT2[int(r["label"])], source_label=str(r["label"]), label_space=SENT2,
                   text=str(r["sentence"]).strip()) for r in df.to_dict("records")]
    sub = _stratified(rows, lambda s: (s.gold_label,), n, seed)
    return sub, {**prov, "label_map": {0: "negative", 1: "positive"}, "full_size": len(rows)}


def _custom(path: str, task: str, name: str) -> tuple[list[Sample], dict]:
    """Custom JSONL/CSV import. Required columns: premise+hypothesis (nli) or text
    (sentiment) and gold_label. Unknown labels raise instead of being guessed."""
    p = Path(path)
    if p.stat().st_size > 50 * 1024 * 1024:
        raise ValueError("Custom dataset larger than 50 MB")
    if p.suffix == ".jsonl":
        recs = list(read_jsonl(p))
    elif p.suffix == ".csv":
        with open(p, encoding="utf-8") as f:
            recs = list(csv.DictReader(f))
    else:
        raise ValueError("Custom datasets must be .jsonl or .csv")
    space = NLI3 if task == "nli" else SENT2
    rows = []
    for i, r in enumerate(recs):
        label = canonical(r["gold_label"])
        sp = NLI2 if label == "non_entailment" else space
        if task == "nli" and not (r.get("premise") and r.get("hypothesis")):
            raise ValueError(f"row {i}: premise/hypothesis required")
        if task != "nli" and not r.get("text"):
            raise ValueError(f"row {i}: text required")
        rows.append(Sample(sample_id=f"{name}_{r.get('sample_id', i)}", task=task, dataset=name,
                           dataset_version=file_sha256(p)[:12], split=r.get("split", "evaluation"),
                           gold_label=label, source_label=r["gold_label"], label_space=sp,
                           premise=r.get("premise"), hypothesis=r.get("hypothesis"), text=r.get("text"),
                           meta={k: v for k, v in r.items() if k not in
                                 {"premise", "hypothesis", "text", "gold_label", "sample_id", "split"}}))
    if len({len(r.label_space) for r in rows}) > 1:
        raise ValueError("Mixed binary and three-class labels in one dataset")
    return rows, {"source": str(p), "raw_sha256": file_sha256(p)}


DATASETS: dict[str, dict] = {
    "hans": {"task": "nli", "loader": lambda n, s: _hans(n, s), "default_n": 1500,
             "role": "controlled heuristic benchmark (McCoy et al., 2019)"},
    "mnli": {"task": "nli", "loader": lambda n, s: _hf_nli("mnli", n, s),
             "default_n": 1500, "role": "natural intervention source / in-distribution baseline"},
    "anli_r1": {"task": "nli", "loader": lambda n, s: _hf_nli("anli_r1", n, s),
                "default_n": 1000, "role": "adversarial held-out generalization"},
    "sst2": {"task": "sentiment", "loader": lambda n, s: _sst2(n, s), "default_n": 872,
             "role": "cross-task sentiment extension"},
}


def prepare_dataset(name: str, n: int | None = None, seed: int = 13, force: bool = False) -> Path:
    out = PROCESSED / f"{name}.jsonl"
    if out.exists() and not force:
        return out
    spec = DATASETS[name]
    rows, prov = spec["loader"](n if n is not None else spec["default_n"], seed)
    write_jsonl(out, (r.to_dict() for r in rows))
    manifest = {"name": name, "task": spec["task"], "role": spec["role"], "n": len(rows),
                "subset_seed": seed, "created": datetime.now(timezone.utc).isoformat(),
                "processed_sha256": file_sha256(out), **prov}
    (PROCESSED / f"{name}.manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    return out


def import_custom(path: str, task: str, name: str) -> Path:
    rows, prov = _custom(path, task, name)
    out = PROCESSED / f"{name}.jsonl"
    write_jsonl(out, (r.to_dict() for r in rows))
    manifest = {"name": name, "task": task, "role": "custom", "n": len(rows),
                "created": datetime.now(timezone.utc).isoformat(),
                "processed_sha256": file_sha256(out), **prov}
    (PROCESSED / f"{name}.manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    return out


def load_samples(name: str, limit: int | None = None) -> list[Sample]:
    path = PROCESSED / f"{name}.jsonl"
    if not path.exists():
        prepare_dataset(name)
    rows = [Sample.from_dict(d) for d in read_jsonl(path)]
    return rows[:limit] if limit else rows


def manifest(name: str) -> dict:
    p = PROCESSED / f"{name}.manifest.json"
    return json.loads(p.read_text()) if p.exists() else {}
