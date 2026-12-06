"""GPU residency for Hugging Face models.

The v2 study uses ~12 target models plus three judges. Together they do not fit in a
6 GB laptop GPU, so loaded models are kept in least-recently-used order and the oldest
are released once their total weight size passes a budget. Predictions are cached on
disk, so reloading an evicted model is rare and does not change any result.

Budget: env BF_GPU_BUDGET_GB (default 4.0 GB of weights).
"""
from __future__ import annotations

import gc
import os
from collections import OrderedDict

_RESIDENT: "OrderedDict[int, tuple[object, int]]" = OrderedDict()


def budget_bytes() -> float:
    return float(os.environ.get("BF_GPU_BUDGET_GB", "4.0")) * 1e9


def weight_bytes(module) -> int:
    return sum(p.numel() * p.element_size() for p in module.parameters())


def register(adapter, nbytes: int) -> None:
    _RESIDENT[id(adapter)] = (adapter, nbytes)
    _RESIDENT.move_to_end(id(adapter))
    _evict(keep=adapter)


def touch(adapter) -> None:
    if id(adapter) in _RESIDENT:
        _RESIDENT.move_to_end(id(adapter))


def forget(adapter) -> None:
    _RESIDENT.pop(id(adapter), None)


def resident() -> list[str]:
    return [getattr(a, "name", "?") for a, _ in _RESIDENT.values()]


def _evict(keep) -> None:
    while len(_RESIDENT) > 1 and sum(b for _, b in _RESIDENT.values()) > budget_bytes():
        key, (adapter, _) = next(iter(_RESIDENT.items()))
        if adapter is keep:  # never evict the model being loaded
            _RESIDENT.move_to_end(key)
            continue
        del _RESIDENT[key]
        adapter.unload()
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:  # pragma: no cover
        pass


def release_all() -> None:
    """Unload every resident model, e.g. to free the GPU for fine-tuning."""
    for adapter, _ in list(_RESIDENT.values()):
        adapter.unload()
    _RESIDENT.clear()
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:  # pragma: no cover
        pass
