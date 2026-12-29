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
import shutil
import tempfile

INDUCTOR, TRITON, TRITON_HOME = "TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR", "TRITON_HOME"
# HealDA v2 fills about 85 MB; a disk that ran full while compiling would stop the analysis
FREE_BYTES = 1 << 30


def given_settings(environ=os.environ):
    """The caller's own cache settings. Read before torch is imported: torch sets ``INDUCTOR`` itself."""
    return {name: environ[name] for name in (INDUCTOR, TRITON, TRITON_HOME) if environ.get(name)}


def _version(name):
    """A distribution's version, with the commit where it was installed from git (HealDA's version is fixed)."""
    from importlib.metadata import PackageNotFoundError, distribution
    try:
        found = distribution(name)
    except PackageNotFoundError:
        return None
    try:
        commit = json.loads(found.read_text("direct_url.json") or "{}").get("vcs_info", {}).get("commit_id")
    except (ValueError, AttributeError):
        commit = None
    return f"{found.version}+{commit}" if commit else found.version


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
    """Create ``folder`` and prove that data can be written and renamed in it, with room to spare."""
    folder.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(folder).free
    if free < FREE_BYTES:
        raise OSError(f"{free / 2**20:.0f} MiB free, {FREE_BYTES / 2**20:.0f} needed")
    handle, name = tempfile.mkstemp(dir=folder, prefix=".probe-")
    try:
        with os.fdopen(handle, "wb") as stream:
            stream.write(bytes(1 << 20))
        os.replace(name, name + ".done")
        name += ".done"
    finally:
        os.remove(name)


def configure(root, key, given, environ=os.environ):
    """Point torch and Triton at ``root/<digest of key>``; returns the receipt's record.

    A location in ``given`` (:func:`given_settings`) is left alone. Torch's own covers the Triton files of the
    code it generates, so with it set nothing changes at all. If the folder cannot be used, or the key
    is ``None``, torch's own defaults stay in force: the analysis runs, and compiles as before."""
    ours = [INDUCTOR] if TRITON in given or TRITON_HOME in given else [INDUCTOR, TRITON]
    if INDUCTOR in given:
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
        return {"location": "torch default", "why": f"{folder} cannot be used: {error}"}
    for name in ours:
        environ[name] = str(paths[name])
    return {"location": "weight cache", "directories": {name: str(paths[name]) for name in ours},
            **({"caller": dict(given)} if given else {})}
