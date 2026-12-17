"""Locate the CUDA toolkit compiler (nvcc) in one place."""
from __future__ import annotations

import os
import shutil
from collections.abc import Mapping
from pathlib import Path

#: Fixed install locations tried after PATH, $CUDA_HOME/bin and $CUDA_PATH/bin.
FIXED_ROOTS = ("/usr/local/cuda", "/opt/cuda")


class NvccNotFound(FileNotFoundError):
    """nvcc is on none of the places searched; ``tried`` lists them."""

    def __init__(self, tried):
        self.tried = tuple(tried)
        super().__init__("nvcc not found; tried: " + "; ".join(self.tried)
                         + ". Put nvcc on PATH or set CUDA_HOME / CUDA_PATH to the toolkit root.")


def _candidates(env):
    yield "PATH", None
    for var in ("CUDA_HOME", "CUDA_PATH"):
        root = env.get(var)
        if root:
            yield f"${var}/bin/nvcc", Path(root) / "bin" / "nvcc"
    for root in FIXED_ROOTS:
        yield f"{root}/bin/nvcc", Path(root) / "bin" / "nvcc"


def find_nvcc(env: Mapping[str, str] | None = None) -> str | None:
    """Path of the first nvcc found, or None; see ``require_nvcc`` for the error."""
    return _search(os.environ if env is None else env)[0]


def require_nvcc(env: Mapping[str, str] | None = None) -> str:
    """Path of nvcc: PATH, then $CUDA_HOME/bin, $CUDA_PATH/bin, /usr/local/cuda/bin, /opt/cuda/bin.

    Raises NvccNotFound (a FileNotFoundError) listing everything tried.
    """
    found, tried = _search(os.environ if env is None else env)
    if found is None:
        raise NvccNotFound(tried)
    return found


def toolkit_root(env: Mapping[str, str] | None = None) -> Path | None:
    """The toolkit root (the directory holding ``bin/nvcc``) of the nvcc ``find_nvcc`` picks, or None.

    For builds that link against the toolkit's libraries (``lib``, ``lib64/stubs``), so they name
    the same toolkit as the nvcc every other route runs.
    """
    nvcc = find_nvcc(env)
    # Resolved, so a packaged /usr/bin/nvcc symlink names its toolkit, not /usr.
    return None if nvcc is None else Path(nvcc).resolve().parent.parent


def _search(env):
    tried = []
    for label, path in _candidates(env):
        if path is None:
            hit = shutil.which("nvcc", path=env.get("PATH", ""))
            tried.append("PATH (" + (env.get("PATH") or "<unset>") + ")")
        else:
            hit = str(path) if path.is_file() and os.access(path, os.X_OK) else None
            tried.append(label + (f" = {path}" if label.startswith("$") else ""))
        if hit:
            return hit, tried
    return None, tried
