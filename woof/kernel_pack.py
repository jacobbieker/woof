"""Compiler-bound pack codec shared with hex (gpuwm.kernel-pack/v1)."""
from __future__ import annotations

import hashlib
import json
import lzma
import os
from pathlib import Path
import tempfile
import time

SCHEMA = "gpuwm.kernel-pack/v1"
MAX_ENTRIES = 16000


def digest(arguments) -> str:
    return hashlib.sha256(json.dumps(arguments, sort_keys=True).encode("utf-8")).hexdigest()


#: Decompressed copies of the ``.xz`` packs, one per pack file (path, size and
#: mtime), so a process start reads the plain JSON instead of spending seconds
#: in LZMA (the 55 MB and 68 MB packs took 4.5 s per ``woof`` process on pb).
#: ``WOOF_PACK_PLAIN_CACHE=0`` turns it off; a copy that is missing, unreadable
#: or not valid JSON is decompressed again.  Every entry's digest is checked
#: in :func:`read` either way.
PLAIN_KEEP = 8


def _plain_dir() -> Path | None:
    if os.environ.get("WOOF_PACK_PLAIN_CACHE", "").lower() in ("0", "off", "false", "no"):
        return None
    # woof.kernel_warm_pack.cache_root's directory (not imported: this codec stays standalone)
    root = os.environ.get("WOOF_KERNEL_CACHE") or Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "woof" / "kernels"
    return Path(root).expanduser() / "pack-plain"


def _plain_store(directory: Path, name: str, data: bytes) -> None:
    try:
        directory.mkdir(parents=True, exist_ok=True)
        handle, temporary = tempfile.mkstemp(prefix=".plain.", dir=directory)
        try:
            with os.fdopen(handle, "wb") as stream:
                stream.write(data)
            os.replace(temporary, directory / name)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
        copies = sorted(directory.glob("*.json"), key=lambda f: f.stat().st_mtime_ns, reverse=True)
        for old in copies[PLAIN_KEEP:]:
            old.unlink(missing_ok=True)
        stale = time.time() - 3600.0   # a writer killed mid-copy leaves its temporary
        for old in directory.glob(".plain.*"):
            if old.stat().st_mtime < stale:
                old.unlink(missing_ok=True)
    except OSError:
        pass   # a read-only or full cache only costs the decompression next time


def _load(path: Path):
    path = Path(path)
    if not str(path).endswith(".xz"):
        return json.loads(path.read_bytes().decode("utf-8"))
    directory = _plain_dir()
    name = None
    if directory is not None:
        try:
            st = path.stat()
            name = hashlib.sha256(f"{path.resolve()}|{st.st_size}|{st.st_mtime_ns}".encode()).hexdigest() + ".json"
            document = json.loads((directory / name).read_bytes().decode("utf-8"))
            try:
                os.utime(directory / name)   # most recently used: eviction keeps it
            except OSError:
                pass
            return document
        except (OSError, ValueError, RuntimeError):
            pass
    data = lzma.decompress(path.read_bytes())
    document = json.loads(data.decode("utf-8"))
    if name is not None:
        _plain_store(directory, name, data)
    return document


def compiler_of(path) -> dict | None:
    """The identity a pack was built under, or None when the file is unreadable."""
    try:
        document = _load(Path(path))
    except (OSError, ValueError, lzma.LZMAError):
        return None
    compiler = document.get("compiler") if isinstance(document, dict) else None
    return compiler if isinstance(compiler, dict) else None


def read(path, compiler) -> list[dict]:
    document = _load(Path(path))
    if not isinstance(document, dict) or document.get("schema") != SCHEMA:
        raise ValueError(f"{path}: not a {SCHEMA} document")
    if document.get("compiler") != compiler:
        raise ValueError(f"{path}: built for compiler {document.get('compiler')!r}, "
                         f"this process has {compiler!r}")
    records = document.get("entries")
    if not isinstance(records, list) or len(records) > MAX_ENTRIES:
        raise ValueError(f"{path}: entries missing or over {MAX_ENTRIES}")
    rows = []
    for record in records:
        arguments = record.get("arguments") if isinstance(record, dict) else None
        if not isinstance(arguments, dict) or record.get("sha256") != digest(arguments):
            raise ValueError(f"{path}: an entry does not match its recorded digest")
        rows.append(arguments)
    return rows


def write(path, compiler, entries) -> None:
    path = Path(path)
    entries = list(entries)
    if len(entries) > MAX_ENTRIES:
        raise ValueError(f"{len(entries)} entries exceed the {MAX_ENTRIES} cap")
    document = {"schema": SCHEMA, "compiler": compiler,
                "entries": [{"sha256": digest(row), "arguments": row} for row in entries]}
    data = (json.dumps(document, sort_keys=True) + "\n").encode("utf-8")
    if str(path).endswith(".xz"):
        data = lzma.compress(data, preset=9 | lzma.PRESET_EXTREME)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix=".kernel-pack.", dir=path.parent)
    try:
        with os.fdopen(handle, "wb") as stream:
            stream.write(data)
        # mkstemp creates 0600; a pack is package data every user must read.
        os.chmod(temporary, 0o644)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
