"""woof's Metal arrays in and out of a torch-4dvar run on MPS, through ``woof.grad.bridge`` (DLPack).

A frame (static fields, the history, the background or the frames the model makes it from) may hold arrays of woof's
Metal facade (the MLX-backed CuPy interface) instead of NumPy. On the way in each facade array becomes an MPS tensor
that shares its buffer, zero-copy (``bridge.to_torch``: MLX's queue is drained before torch reads it); the model's
``prepare`` then takes it as it is (same device, the float32 it already has), so a background made on the Metal GPU
reaches the run's device B, operators and solver without a host round-trip. A float64 facade array is refused there
(torch-MPS has no float64): hand float32, or NumPy.

On the way out (``to_facade``) an MPS tensor becomes a facade array by one device copy (MLX cannot wrap a torch
buffer; ``bridge.from_torch``), never through the host.

NumPy and torch values pass through unchanged, so a run whose inputs hold no facade array (every CUDA and CPU run) is
untouched by this module.
"""
from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Sequence


def is_facade(a: Any) -> bool:
    return bool(getattr(type(a), "__woof_facade__", False))


def has_facade(*frames: Optional[Any]) -> bool:
    """Whether any value of any frame (a mapping, or a sequence of mappings) is a facade array."""
    for f in frames:
        if f is None:
            continue
        for m in (f if isinstance(f, (list, tuple)) else [f]):
            if any(is_facade(v) for v in m.values()):
                return True
    return False


def frame_to_device(frame: Optional[Mapping[str, Any]]) -> Optional[Dict[str, Any]]:
    """Facade arrays -> MPS tensors sharing their buffers (zero-copy); other values unchanged."""
    if frame is None:
        return None
    from woof.grad import bridge

    return {k: (bridge.to_torch(v) if is_facade(v) else v) for k, v in frame.items()}


def frames_to_device(frames: Optional[Sequence[Mapping[str, Any]]]):
    return None if frames is None else [frame_to_device(f) for f in frames]


def to_facade(tensors: Mapping[str, Any], like: Any) -> Dict[str, Any]:
    """MPS tensors -> facade arrays (one device copy each, after torch's queue drains). ``like``: any facade array."""
    from woof.grad import bridge

    return {k: bridge.from_torch(t.detach(), like) for k, t in tensors.items()}
