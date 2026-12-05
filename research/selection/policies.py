"""Test-selection policies over intervention families (the bandit "arms").

* fixed   - predetermined intervention order (a template test suite)
* random  - uniform over the untried arms of the current sample
* ucb     - non-contextual UCB1: mean_j + c * sqrt(log(t+1) / n_j)
* linucb  - contextual disjoint LinUCB (Li et al., 2010) over linguistic features
            of the sample and the target model's original response
* thompson - Beta-Bernoulli Thompson sampling (Thompson, 1933; Chapelle & Li, 2011);
            success = the pull found a new validated failure
* sw_ucb  - sliding-window UCB (Garivier & Moulines, 2011): statistics over the last W
            pulls only, for non-stationary rewards (failures in a family "dry up" as the
            unique ones are found)
* oracle  - study-only upper bound: knows from the exhaustive run which arms fail on
            each sample. Used to report regret, never as a real policy.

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


class ThompsonPolicy(Policy):
    """Beta(1 + successes, 1 + failures) per arm. The selection probability of the chosen
    arm is estimated by Monte Carlo so the action log stays usable for off-policy analysis."""
    name = "thompson"

    def __init__(self, arms, seed=0, mc: int = 200):
        super().__init__(arms, seed)
        self.np_rng = np.random.default_rng(seed)
        self.a = {a: 1.0 for a in arms}
        self.b = {a: 1.0 for a in arms}
        self.mc = mc

    def choose(self, context, available):
        av = sorted(available)
        draws = {x: self.np_rng.beta(self.a[x], self.b[x]) for x in av}
        arm = max(draws, key=draws.get)
        sims = np.stack([self.np_rng.beta(self.a[x], self.b[x], self.mc) for x in av])
        prob = float((sims.argmax(0) == av.index(arm)).mean())
        return arm, max(prob, 1.0 / self.mc)

    def update(self, context, arm, reward):
        if reward > 0:
            self.a[arm] += 1
        else:
            self.b[arm] += 1

    def state(self):
        return {a: {"alpha": self.a[a], "beta": self.b[a]} for a in self.arms}


class SlidingWindowUCBPolicy(UCBPolicy):
    name = "sw_ucb"

    def __init__(self, arms, seed=0, c: float = 0.5, window: int = 200):
        super().__init__(arms, seed, c)
        self.window = window
        self.hist: list[tuple[str, float]] = []

    def update(self, context, arm, reward):
        self.hist.append((arm, reward))
        if len(self.hist) > self.window:
            self.hist.pop(0)
        self.t = len(self.hist)
        self.n = {a: 0 for a in self.arms}
        self.total = {a: 0.0 for a in self.arms}
        for a, r in self.hist:
            self.n[a] += 1
            self.total[a] += r


class OraclePolicy(Policy):
    """Picks, for the current sample, an arm known (from the exhaustive run) to fail.
    `lookup[(sample_id, arm)]` is 1.0 for a validated failure, 0.0 for an evaluated
    non-failure and absent when the arm produced no valid test."""
    name = "oracle"

    def __init__(self, arms, seed=0, lookup: dict | None = None):
        super().__init__(arms, seed)
        self.lookup = lookup or {}
        self.sample_id = None

    def observe_sample(self, sample) -> None:
        self.sample_id = sample.sample_id

    def choose(self, context, available):
        def value(a):
            v = self.lookup.get((self.sample_id, a))
            return 2.0 if v == 1.0 else (-1.0 if v is None else 0.0)  # failing > valid > not applicable
        return max(sorted(available), key=value), 1.0


POLICIES = {"fixed": FixedPolicy, "random": RandomPolicy, "ucb": UCBPolicy, "linucb": LinUCBPolicy,
            "thompson": ThompsonPolicy, "sw_ucb": SlidingWindowUCBPolicy}
STUDY_ONLY = {"oracle": OraclePolicy}


def make_policy(name: str, arms: list[str], seed: int, **kw) -> Policy:
    if name == "oracle":
        return OraclePolicy(arms, seed, lookup=kw.get("oracle_lookup"))
    cls = POLICIES[name]
    if name == "ucb":
        return cls(arms, seed, c=kw.get("ucb_c", 0.5))
    if name == "sw_ucb":
        return cls(arms, seed, c=kw.get("ucb_c", 0.5), window=kw.get("sw_window", 200))
    if name == "linucb":
        return cls(arms, seed, alpha=kw.get("linucb_alpha", 0.5))
    return cls(arms, seed)
