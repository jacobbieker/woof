"""metal-woof's native programs, unpacked once from the one archive its wheel carries.

The Mac wheel holds ``recast_woof_native/bridges.tar.xz`` instead of the
directory ``bridges``: 17 MB in place of 40 MB, because the programs share most
of their code, and PyPI refuses a wheel above 104,857,600 bytes.  The first
command that needs one unpacks all of them, about 105 MB, into

    ``$WOOF_NATIVE_DIR`` or ``$XDG_CACHE_HOME/woof/native`` (``~/.cache/woof/native``)

in a folder named by the archive's SHA-256.  Nothing is downloaded.  The set is
written to a temporary folder beside it, checked against its ``BUNDLE.json``
and then renamed, so a second process or an interrupted start never sees half
of it.  Later starts compare each file's size and time with what was unpacked;
a file that is missing or was changed is hashed, and replaced if it differs.
Sets of earlier versions stay until the user deletes their folders.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import lzma
import os
import shutil
import tarfile
import tempfile
import time
from pathlib import Path

ARCHIVE_NAME = "bridges.tar.xz"
DIRECTORY_ENV = "WOOF_NATIVE_DIR"
MANIFEST = "BUNDLE.json"
#: What was unpacked: size, time and digest of each file, written last.
RECORD = "unpacked.json"


class UnpackError(RuntimeError):
    """The programs could not be put in place; ``remedy`` is the line that helps, None for a new install."""

    def __init__(self, text: str, remedy: str | None = None):
        super().__init__(text)
        self.remedy = remedy


def root() -> Path:
    """The folder that holds one sub-folder per unpacked set."""

    chosen = os.environ.get(DIRECTORY_ENV)
    if chosen:
        return Path(chosen).expanduser().absolute()
    cache = Path(os.environ.get("XDG_CACHE_HOME") or "")
    # The XDG rule: a relative path is ignored.  It would name another folder in every working directory.
    return (cache if cache.is_absolute() else Path.home() / ".cache") / "woof" / "native"


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _row(path: Path, sha256: str) -> dict:
    state = path.stat()
    return {"bytes": state.st_size, "mtime_ns": state.st_mtime_ns, "sha256": sha256}


def _write_record(directory: Path, rows: dict) -> None:
    handle, name = tempfile.mkstemp(prefix=".record-", dir=directory)
    with os.fdopen(handle, "w", encoding="utf-8") as stream:
        json.dump(rows, stream, indent=1, sort_keys=True)
    os.chmod(name, 0o644)  # a folder several users share: each reads the record
    os.replace(name, directory / RECORD)


def _extract(archive: Path, directory: Path) -> dict:
    """Unpack ``archive`` into the new ``directory`` and check it; the record's rows."""

    with tarfile.open(archive, "r:xz") as members:
        for member in members:
            if not member.isfile() or Path(member.name).name != member.name:
                raise UnpackError(f"{archive} holds {member.name!r}, which is not a plain file")
            target = directory / member.name
            with members.extractfile(member) as source, target.open("xb") as stream:  # type: ignore[union-attr]
                shutil.copyfileobj(source, stream, 1 << 20)
            target.chmod(0o644 if member.name.endswith(".json") else 0o755)
    declared = {row["filename"]: row["sha256"]
                for row in json.loads((directory / MANIFEST).read_text(encoding="utf-8"))["artifacts"]}
    rows = {path.name: _row(path, _sha256(path)) for path in sorted(directory.iterdir())}
    wrong = sorted(name for name, sha256 in declared.items() if rows.get(name, {}).get("sha256") != sha256)
    if wrong or set(rows) != {*declared, MANIFEST}:
        raise UnpackError(f"{archive} does not hold the programs its {MANIFEST} names: "
                          f"{', '.join(wrong or sorted(set(rows) ^ {*declared, MANIFEST}))}")
    return rows


def _read_record(directory: Path) -> dict | None:
    """The record's rows; None when it is not there, cannot be read or does not list the manifest's files."""

    try:
        rows = json.loads((directory / RECORD).read_text(encoding="utf-8"))
        declared = json.loads((directory / MANIFEST).read_text(encoding="utf-8"))["artifacts"]
        whole = set(rows) == {MANIFEST, *(row["filename"] for row in declared)} and all(
            type(row["bytes"]) is int and type(row["mtime_ns"]) is int and type(row["sha256"]) is str
            for row in rows.values())
        return rows if whole else None
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


def _damaged(directory: Path, rows: dict) -> tuple[list[str], bool]:
    """(files that are missing or hold other bytes, whether a time alone moved)."""

    bad, touched = [], False
    for name, row in rows.items():
        path = directory / name
        try:
            state = path.stat()
            if state.st_size == row["bytes"] and state.st_mtime_ns == row["mtime_ns"] and (
                    name.endswith(".json") or state.st_mode & 0o100):
                continue
            if state.st_size != row["bytes"] or _sha256(path) != row["sha256"]:
                bad.append(name)
            else:
                touched = True
                if not name.endswith(".json") and not state.st_mode & 0o100:
                    path.chmod(0o755)
        except OSError:
            bad.append(name)
    return bad, touched


def _clear_leftovers(folder: Path) -> None:
    """Remove the temporary folders of unpackings that were killed more than a day ago; they were never a set."""

    for path in folder.glob(".unpacking-*"):
        with contextlib.suppress(OSError):
            if time.time() - path.stat().st_mtime > 86400:
                shutil.rmtree(path, ignore_errors=True)


def _put_in_place(archive: Path, directory: Path) -> None:
    rows = _read_record(directory)
    if rows is not None:
        bad, touched = _damaged(directory, rows)
        if not bad:
            if touched:
                with contextlib.suppress(OSError):  # only saves the next start the hashing: the set is whole
                    _write_record(directory, {name: _row(directory / name, row["sha256"]) for name, row in rows.items()})
            return
    directory.parent.mkdir(parents=True, exist_ok=True)
    _clear_leftovers(directory.parent)
    fresh = Path(tempfile.mkdtemp(prefix=".unpacking-", dir=directory.parent))
    try:
        rows = _extract(archive, fresh)
        _write_record(fresh, rows)
        fresh.chmod(0o755)
        try:
            fresh.rename(directory)
            return
        except OSError:
            if not directory.is_dir():
                raise
        # The folder is there: another process was first, or files in it are damaged.  Each file is replaced
        # whole, so a program that is running keeps the one it opened.
        held = _read_record(directory)
        bad = rows if held is None else _damaged(directory, held)[0]
        if not bad:
            return
        for name in bad:
            os.replace(fresh / name, directory / name)
        _write_record(directory, {name: _row(directory / name, row["sha256"]) for name, row in rows.items()})
    finally:
        shutil.rmtree(fresh, ignore_errors=True)


def unpacked(archive: Path) -> Path:
    """The folder with ``archive``'s programs, unpacked and checked if it is not there yet."""

    try:
        checksum = _sha256(archive)
    except OSError as error:
        raise UnpackError(f"woof's native programs could not be unpacked: {archive} cannot be read: {error}") from error
    try:
        directory = root() / checksum
    except RuntimeError as error:  # pathlib found no home folder
        raise UnpackError(f"woof's native programs have no folder to be unpacked into: {error}.  "
                          f"{DIRECTORY_ENV} names one", f"export {DIRECTORY_ENV}=/path/to/a/folder") from error
    try:
        _put_in_place(archive, directory)
    except (OSError, EOFError, ValueError, KeyError, TypeError, tarfile.TarError, lzma.LZMAError) as error:
        text = f"woof's native programs could not be unpacked into {directory}: {error}"
        if isinstance(error, OSError):
            raise UnpackError(f"{text}.  They need about 105 MB there; {DIRECTORY_ENV} names another folder",
                              f"export {DIRECTORY_ENV}=/path/to/a/folder") from error
        raise UnpackError(f"{text}.  The archive {archive} is damaged") from error
    return directory


def pack(directory: Path, archive: Path) -> int:
    """Write ``directory``'s files as ``archive``, the same bytes for the same files; its size."""

    import io

    files = sorted(path for path in directory.iterdir() if path.is_file())
    if MANIFEST not in {path.name for path in files}:
        raise SystemExit(f"{directory} holds no {MANIFEST}: stage the programs first (tools/stage_wheel_bridges.py)")
    # One stream with a window larger than the whole set: the programs repeat each other's code.
    filters = [{"id": lzma.FILTER_LZMA2, "preset": 9 | lzma.PRESET_EXTREME, "dict_size": 1 << 27}]
    with lzma.open(archive, "wb", filters=filters) as stream, tarfile.open(fileobj=stream, mode="w") as members:
        for path in files:
            payload = path.read_bytes()
            member = tarfile.TarInfo(path.name)
            member.size, member.mode = len(payload), 0o644 if path.suffix == ".json" else 0o755
            members.addfile(member, io.BytesIO(payload))
    return archive.stat().st_size


__all__ = ["ARCHIVE_NAME", "DIRECTORY_ENV", "UnpackError", "pack", "root", "unpacked"]
