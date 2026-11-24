"""Model-based validators (all fallible, so they can only *downgrade* a candidate
to `uncertain`, never upgrade a rule failure):

* Fluency: GPT-2 mean token negative log-likelihood of the edited sentence,
  compared with the original. A large increase flags ungrammatical output.
* Semantic screening: Sentence-Transformers cosine similarity. Embeddings are
  largely insensitive to negation and argument order, so this is a screen for
  topic drift, not a test of equivalence (we measure that insensitivity too).
* Independent NLI judge: a stronger NLI model of a different family checks the
  transformed pair against the expected label; for meaning-preserving edits it
  also checks mutual entailment between the old and new sentence.
"""
from __future__ import annotations

from functools import lru_cache


class Fluency:
    """Causal-LM fluency with DistilGPT-2 (Sanh et al., 2019)."""

    model_id = "distilgpt2"

    @lru_cache(maxsize=1)
    def _load(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        from ..models.registry import locked_revision

        dev = "cuda" if torch.cuda.is_available() else "cpu"
        rev = locked_revision(self.model_id)
        tok = AutoTokenizer.from_pretrained(self.model_id, revision=rev)
        mdl = AutoModelForCausalLM.from_pretrained(self.model_id, revision=rev).eval().to(dev)
        return tok, mdl, dev

    @lru_cache(maxsize=20_000)
    def nll(self, text: str) -> float:
        import torch

        tok, mdl, dev = self._load()
        ids = tok(tok.bos_token + text, return_tensors="pt").input_ids.to(dev)
        with torch.inference_mode():
            return float(mdl(ids, labels=ids).loss)


class Embedder:
    model_id = "sentence-transformers/all-MiniLM-L6-v2"

    @lru_cache(maxsize=1)
    def _load(self):
        from sentence_transformers import SentenceTransformer

        from ..models.registry import locked_revision

        return SentenceTransformer(self.model_id, revision=locked_revision(self.model_id))

    @lru_cache(maxsize=20_000)
    def _vec(self, text: str):
        return self._load().encode(text, normalize_embeddings=True)

    def cosine(self, a: str, b: str) -> float:
        return float(self._vec(a) @ self._vec(b))
