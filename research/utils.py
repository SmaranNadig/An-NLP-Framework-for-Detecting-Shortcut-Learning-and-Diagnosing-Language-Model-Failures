from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import sys
from importlib import metadata
from pathlib import Path
from typing import Any, Iterable, Iterator

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RUNS = ROOT / "experiments" / "runs"
REPORTS = ROOT / "reports"


def stable_hash(*parts: Any, n: int = 12) -> str:
    h = hashlib.sha256("\x1f".join(map(str, parts)).encode("utf-8"))
    return h.hexdigest()[:n]


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass


def write_jsonl(path: Path, rows: Iterable[dict]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def read_jsonl(path: Path) -> Iterator[dict]:
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def software_versions() -> dict[str, str]:
    pkgs = ["torch", "transformers", "datasets", "spacy", "sentence-transformers",
            "scikit-learn", "lemminflect", "numpy", "pandas", "en-core-web-sm"]
    out = {"python": sys.version.split()[0], "platform": platform.platform()}
    for p in pkgs:
        try:
            out[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            out[p] = "missing"
    try:
        import torch

        out["cuda"] = torch.version.cuda or "cpu"
        out["device"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    except Exception:
        pass
    return out


def code_version() -> str:
    """Git commit of the project if available, else a hash of the research sources."""
    try:
        import subprocess

        r = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--verify", "HEAD"],
                           capture_output=True, text=True, timeout=5)
        sha = r.stdout.strip()
        if r.returncode == 0 and len(sha) == 40:
            dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--", "research"],
                                   capture_output=True, text=True, timeout=5).stdout.strip()
            return sha + ("+dirty" if dirty else "")
    except Exception:
        pass
    h = hashlib.sha256()
    for p in sorted((ROOT / "research").rglob("*.py")):
        h.update(p.read_bytes())
    return "src-" + h.hexdigest()[:12]
