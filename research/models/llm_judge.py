"""Zero-shot NLI with an instruction-tuned causal LLM, used only as a *judge*.

Why an LLM in the judge ensemble: every sequence-classification NLI model we can run
was fine-tuned on MNLI-style crowdsourced data and can inherit its shortcuts (the v1
DistilRoBERTa judge agreed with the role-reversal label rule on 18 of 161 HANS pairs).
An instruction-tuned LLM that was never fine-tuned on MNLI fails in different ways, so
it makes the judge ensemble less correlated with the targets.

Scoring is deterministic: one forward pass, then the next-token probabilities of the
three answer words are renormalised (restricted-vocabulary classification; no sampling).
  yes   -> entailment      maybe -> neutral      no -> contradiction
"""
from __future__ import annotations

from ..schemas import NLI3
from .base import ModelAdapter, PredictionCache

SYSTEM = "You are a careful annotator for natural language inference."
PROMPT = ("Premise: {p}\nHypothesis: {h}\n\n"
          "Given only the premise, is the hypothesis true? Answer with one word: "
          "yes (the premise guarantees it), no (the premise rules it out), "
          "or maybe (the premise does not decide it).")
ANSWERS = {"entailment": ["yes", "Yes"], "neutral": ["maybe", "Maybe"], "contradiction": ["no", "No"]}


class LLMNLIJudge(ModelAdapter):
    task = "nli"
    labels = NLI3
    kind = "llm"

    def __init__(self, name: str, hub_id: str, revision: str | None = None, max_length: int = 384,
                 cache: PredictionCache | None = None, device: str | None = None):
        super().__init__(cache)
        self.name, self.hub_id, self.revision, self.max_length = name, hub_id, revision, max_length
        self._device = device
        self._state = None

    @property
    def _loaded(self):
        from . import gpu

        if self._state is None:
            self._state = self._load()
            if self._state[2] == "cuda":
                gpu.register(self, gpu.weight_bytes(self._state[1]))
        else:
            gpu.touch(self)
        return self._state

    def _load(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        dev = self._device or ("cuda" if torch.cuda.is_available() else "cpu")
        tok = AutoTokenizer.from_pretrained(self.hub_id, revision=self.revision)
        tok.padding_side = "left"
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        dtype = torch.float16 if dev == "cuda" else torch.float32
        mdl = AutoModelForCausalLM.from_pretrained(self.hub_id, revision=self.revision, dtype=dtype)
        mdl.eval().to(dev)
        ids = {}
        for lab, words in ANSWERS.items():
            ids[lab] = []
            for w in words:
                t = tok.encode(w, add_special_tokens=False)
                if len(t) == 1:
                    ids[lab].append(t[0])
            if not ids[lab]:
                raise RuntimeError(f"{self.name}: answer word for {lab} is not a single token")
        self._resolved = getattr(mdl.config, "_commit_hash", None) or self.revision
        return tok, mdl, dev, self._resolved, ids

    def unload(self) -> None:
        from . import gpu

        self._state = None
        gpu.forget(self)

    def _prompt(self, tok, p: str, h: str) -> str:
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": PROMPT.format(p=p, h=h)}]
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def _predict_batch(self, inputs):
        import torch

        tok, mdl, dev, _, ids = self._loaded
        texts = [self._prompt(tok, i[0], i[1]) for i in inputs]
        enc = tok(texts, return_tensors="pt", padding=True, truncation=True,
                  max_length=self.max_length).to(dev)
        with torch.inference_mode():
            logits = mdl(**enc).logits[:, -1, :].float()
        probs = logits.softmax(-1).cpu().numpy()
        out = []
        for row in probs:
            mass = {lab: float(sum(row[j] for j in js)) for lab, js in ids.items()}
            z = sum(mass.values()) or 1.0
            out.append({lab: mass[lab] / z for lab in NLI3})
        return out

    def predict(self, inputs, batch_size: int = 16):
        return super().predict(inputs, batch_size=batch_size)

    def describe(self) -> dict:
        from ..utils import stable_hash

        resolved = getattr(self, "_resolved", None) or self._loaded[3]
        return {"id": self.hub_id, "name": self.name, "kind": self.kind, "task": self.task,
                "revision": resolved, "tokenizer": self.hub_id, "max_length": self.max_length,
                "labels": list(self.labels), "fp16": True,
                "label_map": {"yes": "entailment", "maybe": "neutral", "no": "contradiction"},
                "prompt_hash": stable_hash(SYSTEM, PROMPT, n=12), "decoding": "restricted next-token scoring"}
