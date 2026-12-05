"""Download every checkpoint the study needs, pinned to an exact hub commit,
and write configs/models.lock.json with the resolved revisions.

Only the files needed for inference are fetched (one weight format, config,
tokenizer), which matters on slow connections."""
from __future__ import annotations

import json
import os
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
    # v2 targets
    "cross-encoder/nli-deberta-v3-xsmall", "cross-encoder/nli-deberta-v3-small", "cross-encoder/nli-deberta-v3-base",
    "MoritzLaurer/DeBERTa-v3-base-mnli", "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli",
    "FacebookAI/roberta-large-mnli", "facebook/bart-large-mnli",
    # v2 judge ensemble
    "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli",
    "ynie/roberta-large-snli_mnli_fever_anli_R1_R2_R3-nli", "Qwen/Qwen2.5-1.5B-Instruct",
]


def main(repos: list[str]) -> None:
    api = HfApi()
    lock_path = ROOT / "configs" / "models.lock.json"
    lock = json.loads(lock_path.read_text()) if lock_path.exists() else {}
    for repo in repos:
        info = api.model_info(repo, files_metadata=True)
        names = {s.rfilename for s in info.siblings}
        weights = ["model.safetensors"] if "model.safetensors" in names else ["pytorch_model.bin"]
        allow = weights + ["*.json", "*.txt", "*.model", "merges.txt", "vocab.*", "1_Pooling/*", "modules.json",
                           "spm.model", "tokenizer.*"]
        t0 = time.time()
        # Windows without Developer Mode cannot create symlinks; huggingface_hub then races
        # between parallel workers and fails (WinError 1314). One worker avoids the race.
        workers = 1 if os.name == "nt" else 8
        snapshot_download(repo, revision=info.sha, allow_patterns=allow, max_workers=workers,
                          ignore_patterns=["training_args.bin", "onnx/*", "openvino/*", "*.h5", "*.msgpack", "*.ot"])
        lock[repo] = {"revision": info.sha, "weights": weights[0]}
        lock_path.write_text(json.dumps(lock, indent=2))
        print(f"{repo} @ {info.sha[:10]} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or ORDER)
