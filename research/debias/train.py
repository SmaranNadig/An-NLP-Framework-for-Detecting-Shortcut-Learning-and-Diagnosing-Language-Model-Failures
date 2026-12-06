"""Fine-tuning loop for the debiasing arms, and the registry of fine-tuned checkpoints.

One loop, three objectives, identical everything else (data size, steps, optimiser,
schedule, seed), so differences between arms come from the objective alone:

    mnli  continue fine-tuning on MNLI pairs only (the control: "is it just more training?")
    cad   the same number of examples, part MNLI and part validated counterfactuals
    poe   MNLI pairs only, product-of-experts loss with the frozen bias-only model

Loss with label sets: an example may allow several labels (a HANS-style counterfactual only
says "not entailment"). The loss is -log of the total probability of the allowed labels, so a
model is never forced to pick between neutral and contradiction when the rule cannot.

Checkpoints are written to data/finetuned/<base>+<arm>-s<seed>/ with a meta.json, and the
model registry picks them up as ordinary target models, so a repaired model can be used in
experiments, the playground and the comparison pages like any other.
"""
from __future__ import annotations

import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from ..schemas import NLI3
from ..utils import DATA, stable_hash
from .data import Example

FT_DIR = DATA / "finetuned"
ARMS = {"mnli": "MNLI only (control)", "cad": "counterfactual augmentation", "poe": "product of experts"}


@dataclass
class TrainConfig:
    base: str
    arm: str
    seed: int = 0
    lr: float = 2e-5
    epochs: int = 1
    batch_size: int = 32
    max_length: int = 128
    warmup: float = 0.1
    weight_decay: float = 0.01

    @property
    def name(self) -> str:
        return f"{self.base}+{self.arm}-s{self.seed}"


def set_loss(log_probs, mask):
    """Mean negative log of the probability mass on each example's allowed labels."""
    import torch

    return -(torch.logsumexp(log_probs.masked_fill(~mask, float("-inf")), dim=-1)).mean()


def poe_log_probs(logits, log_bias):
    """Product of experts: combine in log space and renormalise."""
    return (logits.log_softmax(-1) + log_bias).log_softmax(-1)


def finetune(cfg: TrainConfig, examples: list[Example], bias_probs=None, progress=None) -> Path:
    """Fine-tune `cfg.base` on `examples`. `bias_probs` (n, 3, NLI3 order) is required for poe."""
    import numpy as np
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    from ..models import gpu
    from ..models.registry import MODELS, get_model, locked_revision

    if cfg.arm not in ARMS:
        raise ValueError(f"arm must be one of {list(ARMS)}")
    if cfg.arm == "poe" and bias_probs is None:
        raise ValueError("poe needs bias probabilities")
    spec = MODELS[cfg.base]
    idx2label = get_model(cfg.base).idx2label            # resolved & sanity-probed label order
    gpu.release_all()
    random.seed(cfg.seed), np.random.seed(cfg.seed), torch.manual_seed(cfg.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rev = spec.get("revision") or locked_revision(spec["hub_id"])
    tok = AutoTokenizer.from_pretrained(spec["hub_id"], revision=rev)
    model = AutoModelForSequenceClassification.from_pretrained(spec["hub_id"], revision=rev).to(dev)
    model.train()

    # model index -> NLI3 index, for label masks and for reordering the bias distribution
    col = [NLI3.index(idx2label[j]) for j in range(len(idx2label))]
    masks = np.array([[idx2label[j] in e.labels for j in range(len(col))] for e in examples])
    log_bias = None
    if bias_probs is not None and cfg.arm == "poe":
        log_bias = np.log(np.clip(np.asarray(bias_probs)[:, col], 1e-6, 1.0))

    order = list(range(len(examples)))
    steps = math.ceil(len(order) / cfg.batch_size) * cfg.epochs
    no_decay = ("bias", "LayerNorm.weight", "layer_norm.weight")
    groups = [{"params": [p for n, p in model.named_parameters() if not any(k in n for k in no_decay)],
               "weight_decay": cfg.weight_decay},
              {"params": [p for n, p in model.named_parameters() if any(k in n for k in no_decay)],
               "weight_decay": 0.0}]
    opt = torch.optim.AdamW(groups, lr=cfg.lr)
    sched = get_linear_schedule_with_warmup(opt, int(cfg.warmup * steps), steps)
    use_bf16 = dev == "cuda" and torch.cuda.is_bf16_supported()
    rng = random.Random(cfg.seed)
    losses, step, t0 = [], 0, time.time()
    for _ in range(cfg.epochs):
        rng.shuffle(order)
        for s in range(0, len(order), cfg.batch_size):
            idx = order[s:s + cfg.batch_size]
            enc = tok([examples[i].premise for i in idx], [examples[i].hypothesis for i in idx], truncation=True,
                      max_length=cfg.max_length, padding=True, return_tensors="pt").to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                logits = model(**enc).logits.float()
            lp = poe_log_probs(logits, torch.tensor(log_bias[idx], device=dev, dtype=torch.float32)) \
                if log_bias is not None else logits.log_softmax(-1)
            loss = set_loss(lp, torch.tensor(masks[idx], device=dev))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(), sched.step(), opt.zero_grad(set_to_none=True)
            losses.append(float(loss))
            step += 1
            if progress and step % 50 == 0:
                progress({"phase": f"training:{cfg.name}", "step": step, "steps": steps,
                          "loss": round(float(np.mean(losses[-50:])), 4)})

    out = FT_DIR / cfg.name
    out.mkdir(parents=True, exist_ok=True)
    model.config.id2label = {j: idx2label[j] for j in range(len(col))}
    model.config.label2id = {v: k for k, v in model.config.id2label.items()}
    model.save_pretrained(out)
    tok.save_pretrained(out)
    data_fp = stable_hash(len(examples), *[e.premise + "|" + e.hypothesis for e in examples[:50]], n=12)
    meta = {"name": cfg.name, "base": cfg.base, "base_hub_id": spec["hub_id"], "base_revision": rev,
            "arm": cfg.arm, "arm_label": ARMS[cfg.arm], "config": asdict(cfg), "n_examples": len(examples),
            "sources": _count(e.source for e in examples), "steps": steps,
            "final_loss": round(float(np.mean(losses[-50:])), 4) if losses else None,
            "loss_curve": [round(float(np.mean(losses[i:i + 25])), 4) for i in range(0, len(losses), 25)],
            "train_seconds": round(time.time() - t0, 1), "device": dev, "bf16": use_bf16,
            "label_map": [idx2label[j] for j in range(len(col))],
            "fingerprint": stable_hash(json.dumps(asdict(cfg)), data_fp, time.time(), n=12),
            "trained_on": sorted(set(spec.get("trained_on", ["mnli"])) | {"mnli"}),
            "params": spec.get("params"), "family": spec.get("family")}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    del model, opt
    if dev == "cuda":
        torch.cuda.empty_cache()
    return out


def _count(it) -> dict:
    d: dict = {}
    for x in it:
        d[x] = d.get(x, 0) + 1
    return d


def finetuned_specs() -> dict[str, dict]:
    """Registry entries for every checkpoint under data/finetuned/."""
    out = {}
    if not FT_DIR.exists():
        return out
    for meta_path in sorted(FT_DIR.glob("*/meta.json")):
        try:
            m = json.loads(meta_path.read_text())
        except (OSError, ValueError):
            continue
        out[m["name"]] = {"kind": "hf", "task": "nli", "hub_id": str(meta_path.parent), "revision": None,
                          "cache_tag": m["fingerprint"], "label_map": m["label_map"], "role": "target",
                          "family": f"{m.get('family')} · fine-tuned ({m['arm_label']})",
                          "params": m.get("params"), "trained_on": m.get("trained_on", ["mnli"]),
                          "finetuned": {k: m[k] for k in ("base", "arm", "arm_label", "n_examples", "sources",
                                                          "final_loss", "train_seconds")}
                          | {"seed": m["config"]["seed"]}}
    return out
