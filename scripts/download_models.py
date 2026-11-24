"""Download every checkpoint the study needs, pinned to an exact hub commit,
and write configs/models.lock.json with the resolved revisions.

Only the files needed for inference are fetched (one weight format, config,
tokenizer), which matters on slow connections."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

ORDER = [  # small first so the pipeline can be tested early
    "prajjwal1/bert-tiny-mnli", "prajjwal1/bert-mini-mnli", "sentence-transformers/all-MiniLM-L6-v2",
    "cross-encoder/nli-distilroberta-base", "distilgpt2", "prajjwal1/bert-small-mnli",
    "prajjwal1/bert-medium-mnli", "typeform/distilbert-base-uncased-mnli",
]


def main(repos: list[str]) -> None:
    api = HfApi()
    lock_path = ROOT / "configs" / "models.lock.json"
    lock = json.loads(lock_path.read_text()) if lock_path.exists() else {}
    for repo in repos:
        info = api.model_info(repo, files_metadata=True)
        names = {s.rfilename for s in info.siblings}
        weights = ["model.safetensors"] if "model.safetensors" in names else ["pytorch_model.bin"]
        allow = weights + ["*.json", "*.txt", "*.model", "merges.txt", "vocab.*", "1_Pooling/*", "modules.json"]
        t0 = time.time()
        snapshot_download(repo, revision=info.sha, allow_patterns=allow,
                          ignore_patterns=["training_args.bin", "onnx/*", "openvino/*", "*.h5", "*.msgpack", "*.ot"])
        lock[repo] = {"revision": info.sha, "weights": weights[0]}
        lock_path.write_text(json.dumps(lock, indent=2))
        print(f"{repo} @ {info.sha[:10]} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or ORDER)
