"""Backend selection for VideoTurbo's integrated model operators."""

import os
from functools import lru_cache
from importlib import import_module

_BACKENDS = ("triton", "tilelang", "pytorch")


def get_backend() -> str:
    """Resolve the single inference-operator backend from the environment."""
    backend = os.getenv("VIDEOTURBO_BACKEND", "triton").strip().lower()
    if backend not in _BACKENDS:
        choices = ", ".join(_BACKENDS)
        raise ValueError(
            f"VIDEOTURBO_BACKEND must be one of {choices}, got {backend!r}"
        )
    return backend


@lru_cache(maxsize=None)
def load_kernel(backend: str, module: str, function: str):
    """Load only the accelerated implementation that the caller selected."""
    return getattr(import_module(f".{backend}_kernel.{module}", __package__), function)
