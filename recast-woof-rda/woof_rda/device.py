"""Which device WOOF-RDA runs on, and how much memory it has: CUDA (nvidia-smi) or Metal (woof's MLX backend).

On CUDA every caller keeps its own nvidia-smi query, byte for byte as before; this module only answers
``is_metal()`` for them.  On Metal (``woof.backend`` selects ``mlx``: an Apple GPU, with ``import cupy``
served by woof's CuPy facade and the RawModule kernels translated to Metal) there is no nvidia-smi, so:

* the device list is the one Metal GPU, index 0, named by MLX, with ``compute_cap`` ``"metal"``;
* "free" is what this process could still allocate on the GPU: the device's recommended working set less what
  MLX holds now, and never more than the host's available memory (unified memory: other processes' use shows
  up there, not in MLX's counters);
* "used" is MLX's active memory in this process (a forecast subprocess is not counted; nvidia-smi counted every
  process on the card);
* multi-card work (``--gpus a,b``, the /dev/shm pinned-DMA halo communicator ``ShmComm`` that the distributed
  and global drivers share) is refused by name: a Mac has one GPU and no CUDA IPC, host registration or stream
  memory operations.

``WOOF_BACKEND`` picks the backend as it does for the rest of woof (``woof.backend.requested``); without woof's
backend module (never the case inside recast-woof) the answer is CUDA, upstream's only device.
"""
from __future__ import annotations

import re
import subprocess
import sys
from typing import Any, Dict, List, Sequence

from .errors import InsufficientVramError, RefusedInputError

GIB = float(1024 ** 3)


def backend() -> str:
    """The woof backend this process selects (``cuda``, ``mlx``, ``host``, ...), without installing it."""
    try:
        from woof.backend import requested
    except ImportError:
        return "cuda"
    return requested()  # a bad WOOF_BACKEND raises woof's BackendUnavailable, as everywhere else in woof


def is_metal() -> bool:
    return backend() == "mlx"


def _mlx():
    import mlx.core as mx

    return mx


def _device_info() -> Dict[str, Any]:
    mx = _mlx()
    return dict((getattr(mx, "device_info", None) or mx.metal.device_info)())


def host_available_bytes() -> int | None:
    """Free + inactive + purgeable + speculative pages (macOS vm_stat), or None when it cannot be read."""
    try:
        out = subprocess.check_output(["vm_stat"], text=True, timeout=5.0)
    except Exception:
        return None
    m = re.search(r"page size of (\d+) bytes", out)
    page = int(m.group(1)) if m else 16384
    pages = 0
    for key in ("Pages free", "Pages inactive", "Pages purgeable", "Pages speculative"):
        m = re.search(rf"^{key}:\s+(\d+)\.", out, re.M)
        if m:
            pages += int(m.group(1))
    return pages * page if pages else None


def metal_memory_bytes() -> tuple[int, int]:
    """(free, total) bytes this process can use on the Metal GPU (see the module docstring)."""
    mx = _mlx()
    info = _device_info()
    total = int(info.get("max_recommended_working_set_size") or info.get("memory_size") or 0)
    active = int(mx.get_active_memory()) if hasattr(mx, "get_active_memory") else 0
    free = max(total - active, 0)
    host = host_available_bytes()
    if host is not None:
        free = min(free, host)
    return free, total


def metal_gpus() -> List[Dict[str, Any]]:
    """The doctor's GPU rows on Metal: the one Apple GPU, index 0."""
    try:
        free, total = metal_memory_bytes()
        name = str(_device_info().get("device_name") or "Apple GPU")
    except Exception:
        return []
    return [{
        "index": 0,
        "name": name,
        "total_gib": round(total / GIB, 2),
        "free_gib": round(free / GIB, 2),
        "compute_cap": "metal",
    }]


def metal_free_gib(gpu_ids: Sequence[int]) -> Dict[int, float]:
    """{0: free GiB} on Metal; any other index is refused as a GPU that is not there."""
    refuse_multi_gpu_on_metal(gpu_ids, "this run")
    for g in gpu_ids:
        if int(g) != 0:
            raise InsufficientVramError(f"GPU VRAM CHECK FAILED: GPU {g} not present (Metal has one GPU, index 0)")
    try:
        free, _ = metal_memory_bytes()
    except Exception as exc:
        raise InsufficientVramError(f"GPU VRAM CHECK FAILED: unable to query the Metal GPU ({exc})") from exc
    return {0: free / GIB}


def metal_used_mib() -> float:
    """MLX's active memory in this process, MiB (the Metal stand-in for nvidia-smi memory.used)."""
    mx = _mlx()
    return float(mx.get_active_memory()) / (1024.0 * 1024.0) if hasattr(mx, "get_active_memory") else 0.0


def metal_process_bytes() -> int:
    """What this process holds of the Metal GPU's memory: MLX's buffers in use and those it keeps for reuse.

    The facade holds an array until its value is encoded, also one already dropped: those are encoded first, as the
    pool's own count does."""
    arrays = sys.modules.get("woof.backend.facade._array")
    if arrays is not None and arrays.PENDING:
        arrays.flush_pending()
    mx = _mlx()
    return int(mx.get_active_memory()) + int(mx.get_cache_memory())


def refuse_on_metal(what: str, why: str = "it needs more than one CUDA card") -> None:
    """Refuse a CUDA-only piece of WOOF-RDA by name when running on Metal."""
    if is_metal():
        raise RefusedInputError(f"REFUSED ON METAL: {what} is CUDA-only ({why}); Metal runs one GPU")


def refuse_multi_gpu_on_metal(gpu_ids: Sequence[int], what: str) -> None:
    if len(list(gpu_ids)) > 1:
        refuse_on_metal(f"{what} on {len(list(gpu_ids))} GPUs", "a Mac has one GPU")
