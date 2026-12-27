"""Where the Earth-2 runner keeps compiled kernels between runs (HealDA v2 on CUDA).

HealDA v2 compiles its network with torch.compile and Triton on every first use. torch keeps the result
in the temporary folder, which a reboot or a new container empties, and the next analysis compiles again.
:func:`configure` puts both caches beside the weights instead, in one folder per combination of
everything that decides the compiled code or its tuning: torch, Triton, CUDA, driver, GPU, Python, the
model's code and its weights. Any change starts an empty folder, so old code is never read.

Two processes may share a folder: torch and Triton write each file under a temporary name and rename it.
Loaded by file path into the Earth2Studio interpreter; it imports nothing from woof.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import platform
import tempfile

INDUCTOR, TRITON, TRITON_HOME = "TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR", "TRITON_HOME"


def given_settings(environ=os.environ):
    """The caller's own cache settings. Read before torch is imported: torch sets ``INDUCTOR`` itself."""
    return {name: environ[name] for name in (INDUCTOR, TRITON, TRITON_HOME) if environ.get(name)}


def _version(name):
    from importlib.metadata import PackageNotFoundError, version
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def _driver(path="/proc/driver/nvidia/version"):
    try:
        return Path(path).read_text(encoding="utf-8").splitlines()[0].strip()
    except (OSError, IndexError):
        return None


def cache_key(torch, *, model, code, weights):
    """What the compiled code depends on; ``None`` when the driver cannot be read (then nothing is kept)."""
    driver = _driver()
    if driver is None:
        return None
    major, minor = torch.cuda.get_device_capability()
    return {"model": model, "code": {name: _version(name) for name in code}, "weights": weights,
            "torch": str(torch.__version__), "triton": _version("triton"), "cuda": torch.version.cuda,
            "driver": driver, "gpu": torch.cuda.get_device_name(), "capability": f"{major}.{minor}",
            "python": platform.python_version()}


def _usable(folder):
    """Create ``folder`` and prove a file can be written and renamed in it."""
    folder.mkdir(parents=True, exist_ok=True)
    handle, name = tempfile.mkstemp(dir=folder, prefix=".probe-")
    os.close(handle)
    os.replace(name, name + ".done")
    os.remove(name + ".done")


def configure(root, key, given, environ=os.environ):
    """Point torch and Triton at ``root/<digest of key>``; returns the receipt's record.

    A location in ``given`` (:func:`given_settings`) is left alone. If the folder cannot be used, or the key
    is ``None``, torch's own defaults stay in force: the analysis runs, and compiles as before."""
    ours = [name for name in (INDUCTOR, TRITON)
            if name not in given and not (name == TRITON and TRITON_HOME in given)]
    if not ours:
        return {"location": "caller", "directories": dict(given)}
    if key is None:
        return {"location": "torch default", "why": "the NVIDIA driver version could not be read"}
    text = json.dumps(key, indent=2, sort_keys=True)
    folder = Path(root) / hashlib.sha256(text.encode()).hexdigest()[:20]
    paths = {INDUCTOR: folder / "inductor", TRITON: folder / "triton"}
    try:
        for name in ours:
            _usable(paths[name])
        note = folder / "key.json"
        if not note.exists():
            temporary = folder / f".key-{os.getpid()}.tmp"
            temporary.write_text(text + "\n", encoding="utf-8")
            os.replace(temporary, note)
    except OSError as error:
        return {"location": "torch default", "why": f"{folder} is not writable: {error}"}
    for name in ours:
        environ[name] = str(paths[name])
    return {"location": "weight cache", "directories": {name: str(paths[name]) for name in ours},
            **({"caller": dict(given)} if given else {})}
