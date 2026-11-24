"""Test-selection policies over intervention families (the bandit "arms").

* fixed   - predetermined intervention order (a template test suite)
* random  - uniform over the untried arms of the current sample
* ucb     - non-contextual UCB1: mean_j + c * sqrt(log(t+1) / n_j)
* linucb  - contextual disjoint LinUCB (Li et al., 2010) over linguistic features
            of the sample and the target model's original response

Every `choose` returns (arm, selection_probability) so the action log supports
off-policy analysis. Deterministic policies report probability 1.0.
"""
from __future__ import annotations

import math
import random

import numpy as np


class Policy:
    name = "base"

    def __init__(self, arms: list[str], seed: int = 0):
        self.arms = list(arms)
        self.rng = random.Random(seed)

    def choose(self, context: np.ndarray | None, available: list[str]) -> tuple[str, float]:
        raise NotImplementedError

    def update(self, context: np.ndarray | None, arm: str, reward: float) -> None:
        pass

    def state(self) -> dict:
        return {}


class FixedPolicy(Policy):
    name = "fixed"

    def choose(self, context, available):
        return next(a for a in self.arms if a in available), 1.0


class RandomPolicy(Policy):
    name = "random"

    def choose(self, context, available):
        return self.rng.choice(sorted(available)), 1.0 / len(available)


class UCBPolicy(Policy):
    name = "ucb"

    def __init__(self, arms, seed=0, c: float = 0.5):
        super().__init__(arms, seed)
        self.c = c
        self.n = {a: 0 for a in arms}
        self.total = {a: 0.0 for a in arms}
        self.t = 0

    def score(self, a: str) -> float:
        if self.n[a] == 0:
            return math.inf
        return self.total[a] / self.n[a] + self.c * math.sqrt(math.log(self.t + 1) / self.n[a])

    def choose(self, context, available):
        scores = {a: self.score(a) for a in available}
        best = max(scores.values())
        ties = sorted(a for a, s in scores.items() if s == best)
        return self.rng.choice(ties), 1.0 / len(ties)

    def update(self, context, arm, reward):
        self.t += 1
        self.n[arm] += 1
        self.total[arm] += reward

    def state(self):
        return {a: {"n": self.n[a], "mean": self.total[a] / self.n[a] if self.n[a] else None} for a in self.arms}


class LinUCBPolicy(Policy):
    name = "linucb"

    def __init__(self, arms, seed=0, alpha: float = 0.5, dim: int | None = None, ridge: float = 1.0):
        super().__init__(arms, seed)
        self.alpha, self.dim, self.ridge = alpha, dim, ridge
        self.A: dict[str, np.ndarray] = {}
        self.b: dict[str, np.ndarray] = {}

    def _init(self, d: int):
        self.dim = d
        for a in self.arms:
            self.A[a] = np.eye(d) * self.ridge
            self.b[a] = np.zeros(d)

    def choose(self, context, available):
        x = np.asarray(context, float)
        if not self.A:
            self._init(len(x))
        scores = {}
        for a in available:
            Ainv = np.linalg.inv(self.A[a])
            theta = Ainv @ self.b[a]
            scores[a] = float(theta @ x + self.alpha * math.sqrt(x @ Ainv @ x))
        best = max(scores.values())
        ties = sorted(a for a, s in scores.items() if abs(s - best) < 1e-12)
        return self.rng.choice(ties), 1.0 / len(ties)

    def update(self, context, arm, reward):
        x = np.asarray(context, float)
        if not self.A:
            self._init(len(x))
        self.A[arm] += np.outer(x, x)
        self.b[arm] += reward * x


POLICIES = {"fixed": FixedPolicy, "random": RandomPolicy, "ucb": UCBPolicy, "linucb": LinUCBPolicy}


def make_policy(name: str, arms: list[str], seed: int, **kw) -> Policy:
    cls = POLICIES[name]
    if name == "ucb":
        return cls(arms, seed, c=kw.get("ucb_c", 0.5))
    if name == "linucb":
        return cls(arms, seed, alpha=kw.get("linucb_alpha", 0.5))
    return cls(arms, seed)
