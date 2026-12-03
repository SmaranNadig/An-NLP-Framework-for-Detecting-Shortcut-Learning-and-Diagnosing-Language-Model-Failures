"""Uncertainty estimates used everywhere results are reported."""
from __future__ import annotations

import math
from typing import Callable, Sequence

import numpy as np


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float | None, float | None]:
    """Wilson score interval for a binomial proportion."""
    if n == 0:
        return None, None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return round(c - h, 4), round(c + h, 4)


def bootstrap_ci(values: Sequence[float], stat: Callable = np.mean, n_boot: int = 2000,
                 seed: int = 0, alpha: float = 0.05) -> tuple[float | None, float | None]:
    v = np.asarray(values, dtype=float)
    if len(v) == 0:
        return None, None
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(n_boot, len(v)))
    stats = np.array([stat(v[i]) for i in idx])
    return float(np.quantile(stats, alpha / 2)), float(np.quantile(stats, 1 - alpha / 2))


def paired_bootstrap(a: Sequence[float], b: Sequence[float], n_boot: int = 2000, seed: int = 0) -> dict:
    """Mean of (a - b) over paired units, with CI and a two-sided bootstrap p-value."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    assert len(a) == len(b)
    if len(a) == 0:
        return {"mean_diff": None, "ci95": [None, None], "p": None, "n": 0}
    d = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    means = d[idx].mean(1)
    p = 2 * min((means <= 0).mean(), (means >= 0).mean())
    return {"mean_diff": float(d.mean()), "ci95": [float(np.quantile(means, .025)), float(np.quantile(means, .975))],
            "p": float(min(1.0, p)), "n": int(len(d))}


def mcnemar(a_correct: Sequence[bool], b_correct: Sequence[bool]) -> dict:
    """Exact McNemar test for two classifiers on the same examples."""
    from scipy.stats import binomtest

    b01 = sum(1 for x, y in zip(a_correct, b_correct) if x and not y)
    b10 = sum(1 for x, y in zip(a_correct, b_correct) if y and not x)
    n = b01 + b10
    p = binomtest(b01, n, 0.5).pvalue if n else 1.0
    return {"a_only": b01, "b_only": b10, "p": float(p)}


def spearman_ci(x: Sequence[float], y: Sequence[float], n_boot: int = 2000, seed: int = 0) -> dict:
    from scipy.stats import spearmanr

    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3:
        return {"rho": None, "ci95": [None, None], "p": None, "n": int(len(x))}
    rho, p = spearmanr(x, y)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        i = rng.integers(0, len(x), len(x))
        if len(set(x[i])) > 1 and len(set(y[i])) > 1:
            boots.append(spearmanr(x[i], y[i])[0])
    return {"rho": float(rho), "p": float(p), "n": int(len(x)),
            "ci95": [float(np.quantile(boots, .025)), float(np.quantile(boots, .975))] if boots else [None, None]}


def _rank(v: np.ndarray) -> np.ndarray:
    from scipy.stats import rankdata

    return rankdata(v)


def _partial_r(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> float | None:
    """Correlation of x and y after a linear fit on z is removed from both (on ranks)."""
    rx, ry, rz = _rank(x), _rank(y), _rank(z)
    a = np.column_stack([np.ones_like(rz), rz])
    ex = rx - a @ np.linalg.lstsq(a, rx, rcond=None)[0]
    ey = ry - a @ np.linalg.lstsq(a, ry, rcond=None)[0]
    d = math.sqrt(float(ex @ ex) * float(ey @ ey))
    return float(ex @ ey / d) if d > 1e-12 else None


def partial_spearman(x: Sequence[float], y: Sequence[float], z: Sequence[float],
                     n_boot: int = 2000, seed: int = 0) -> dict:
    """Spearman correlation of x and y controlling for z.

    Answers: does x still track y once z (e.g. plain accuracy) is known? The p-value uses a
    t-test with n - 3 degrees of freedom; the CI is a bootstrap over units.
    """
    from scipy.stats import t as t_dist

    x, y, z = (np.asarray(v, float) for v in (x, y, z))
    n = len(x)
    if n < 4:
        return {"rho": None, "ci95": [None, None], "p": None, "n": int(n)}
    r = _partial_r(x, y, z)
    if r is None:
        return {"rho": None, "ci95": [None, None], "p": None, "n": int(n)}
    r_c = max(min(r, 0.999999), -0.999999)
    t = r_c * math.sqrt((n - 3) / (1 - r_c * r_c))
    p = float(2 * t_dist.sf(abs(t), n - 3))
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        if min(len(set(x[i])), len(set(y[i])), len(set(z[i]))) > 2:
            b = _partial_r(x[i], y[i], z[i])
            if b is not None:
                boots.append(b)
    return {"rho": float(r), "p": p, "n": int(n),
            "ci95": [float(np.quantile(boots, .025)), float(np.quantile(boots, .975))] if boots else [None, None]}
