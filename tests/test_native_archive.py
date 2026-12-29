"""metal-woof's programs travel as one archive and are unpacked once (woof/native_archive.py)."""

from __future__ import annotations

import hashlib
import json
import multiprocessing
import os
import stat
from pathlib import Path

import pytest

from woof import native_archive as na

pytestmark = pytest.mark.skipif(os.name == "nt", reason="only metal-woof, for macOS, carries the archive")

FILES = {"rw_tool": b"\x7fprogram" * 4000, "librw_a.dylib": b"library a" * 3000, "librw_b.dylib": b"library b" * 3000}


@pytest.fixture
def archive(tmp_path, monkeypatch):
    staged = tmp_path / "bridges"
    staged.mkdir()
    for name, payload in FILES.items():
        (staged / name).write_bytes(payload)
    rows = [{"filename": name, "sha256": hashlib.sha256(payload).hexdigest()} for name, payload in FILES.items()]
    (staged / na.MANIFEST).write_text(json.dumps({"artifacts": rows}))
    path = tmp_path / na.ARCHIVE_NAME
    na.pack(staged, path)
    monkeypatch.setenv(na.DIRECTORY_ENV, str(tmp_path / "cache"))
    return path


def _whole(directory: Path) -> bool:
    return all((directory / name).read_bytes() == payload for name, payload in FILES.items())


def test_the_set_is_in_a_folder_named_by_the_archives_checksum_and_can_run(archive, tmp_path):
    directory = na.unpacked(archive)
    assert directory == tmp_path / "cache" / hashlib.sha256(archive.read_bytes()).hexdigest()
    assert _whole(directory)
    for name in FILES:
        assert stat.S_IMODE((directory / name).stat().st_mode) == 0o755
    assert stat.S_IMODE((directory / na.RECORD).stat().st_mode) == 0o644
    assert [p.name for p in directory.parent.iterdir()] == [directory.name]  # no temporary folder is left


def test_the_same_files_pack_to_the_same_bytes(archive, tmp_path):
    na.pack(tmp_path / "bridges", tmp_path / "again.tar.xz")
    assert (tmp_path / "again.tar.xz").read_bytes() == archive.read_bytes()


def test_a_second_start_writes_nothing(archive, monkeypatch):
    directory = na.unpacked(archive)
    before = {p.name: p.stat().st_mtime_ns for p in directory.iterdir()}
    monkeypatch.setattr(na, "_extract", lambda *a: pytest.fail("unpacked again"))
    assert na.unpacked(archive) == directory
    assert {p.name: p.stat().st_mtime_ns for p in directory.iterdir()} == before


@pytest.mark.parametrize("damage", ["deleted", "shorter", "same size", "record gone", "not executable"])
def test_a_damaged_set_is_put_right(archive, damage):
    directory = na.unpacked(archive)
    tool = directory / "rw_tool"
    if damage == "deleted":
        tool.unlink()
    elif damage == "shorter":
        tool.write_bytes(b"half")
    elif damage == "same size":
        tool.write_bytes(b"X" * len(FILES["rw_tool"]))
        os.utime(tool, (1, 1))  # a write within one clock tick of the unpacking would keep the old time
    elif damage == "record gone":
        (directory / na.RECORD).unlink()
        tool.write_bytes(b"half")
    else:
        tool.chmod(0o644)
    assert na.unpacked(archive) == directory and _whole(directory)
    assert os.access(tool, os.X_OK)


@pytest.mark.parametrize("record", ["no size", "a program not listed", "not a table"])
def test_a_record_that_is_not_whole_is_made_again(archive, record):
    directory = na.unpacked(archive)
    rows = json.loads((directory / na.RECORD).read_text())
    (directory / "rw_tool").unlink()
    if record == "no size":
        del rows["rw_tool"]["bytes"]
    elif record == "a program not listed":
        del rows["rw_tool"]
    else:
        rows["rw_tool"] = 7
    (directory / na.RECORD).write_text(json.dumps(rows))
    assert na.unpacked(archive) == directory and _whole(directory)
    assert set(json.loads((directory / na.RECORD).read_text())) == {*FILES, na.MANIFEST}


def test_the_slower_of_two_starts_writes_nothing_into_a_whole_set(archive, monkeypatch):
    """The set may be another user's, whole and not writable here."""
    directory, real = na.root() / na._sha256(archive), na._extract

    def beaten(source, target):
        monkeypatch.setattr(na, "_extract", real)
        na.unpacked(source)
        monkeypatch.setattr(na, "_write_record", lambda folder, rows: folder == directory and pytest.fail("written"))
        return real(source, target)

    monkeypatch.setattr(na, "_extract", beaten)
    assert na.unpacked(archive) == directory and _whole(directory)


def test_an_archive_that_cannot_be_read_asks_for_a_new_install(tmp_path):
    with pytest.raises(na.UnpackError, match="cannot be read") as refusal:
        na.unpacked(tmp_path / "absent.tar.xz")
    assert refusal.value.remedy is None


def test_an_interrupted_start_leaves_no_set_behind(archive, monkeypatch, tmp_path):
    real = na._extract

    def stops(source, target):
        real(source, target)
        raise KeyboardInterrupt

    monkeypatch.setattr(na, "_extract", stops)
    with pytest.raises(KeyboardInterrupt):
        na.unpacked(archive)
    assert not list((tmp_path / "cache").iterdir())
    monkeypatch.setattr(na, "_extract", real)
    assert _whole(na.unpacked(archive))


def _start(archive, gate, results):
    gate.wait()
    directory = na.unpacked(archive)
    results.put(_whole(directory))


def test_processes_that_start_together_all_get_the_whole_set(archive, tmp_path):
    context = multiprocessing.get_context("fork")
    gate, results = context.Barrier(6), context.Queue()
    workers = [context.Process(target=_start, args=(archive, gate, results)) for _ in range(6)]
    for worker in workers:
        worker.start()
    assert [results.get(timeout=60) for _ in workers] == [True] * 6
    for worker in workers:
        worker.join()
    assert len(list((tmp_path / "cache").iterdir())) == 1


def test_a_folder_that_cannot_be_written_is_named_with_the_way_out(archive, tmp_path, monkeypatch):
    blocked = tmp_path / "a file"
    blocked.write_text("")
    monkeypatch.setenv(na.DIRECTORY_ENV, str(blocked))
    with pytest.raises(na.UnpackError) as refusal:
        na.unpacked(archive)
    assert str(blocked) in str(refusal.value) and na.DIRECTORY_ENV in str(refusal.value)
    assert refusal.value.remedy == f"export {na.DIRECTORY_ENV}=/path/to/a/folder"


def test_a_full_disk_is_named_and_leaves_nothing(archive, tmp_path, monkeypatch):
    import errno

    def full(*_args):
        raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))

    monkeypatch.setattr(na.shutil, "copyfileobj", full)
    with pytest.raises(na.UnpackError, match="No space left"):
        na.unpacked(archive)
    assert not list((tmp_path / "cache").iterdir())


def test_a_relative_cache_folder_is_not_used(tmp_path, monkeypatch):
    monkeypatch.delenv(na.DIRECTORY_ENV, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_CACHE_HOME", "cache")
    assert na.root() == tmp_path / ".cache" / "woof" / "native"
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    assert na.root() == tmp_path / "cache" / "woof" / "native"


def test_an_account_without_a_home_folder_is_told_the_setting(archive, monkeypatch):
    def none(_cls):
        raise RuntimeError("Could not determine home directory.")

    monkeypatch.delenv(na.DIRECTORY_ENV, raising=False)
    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
    monkeypatch.setattr(na.Path, "home", classmethod(none))
    with pytest.raises(na.UnpackError, match="no folder") as refusal:
        na.unpacked(archive)
    assert refusal.value.remedy == f"export {na.DIRECTORY_ENV}=/path/to/a/folder"


def test_a_damaged_archive_asks_for_a_new_install(archive):
    archive.write_bytes(archive.read_bytes()[:-200])
    with pytest.raises(na.UnpackError) as refusal:
        na.unpacked(archive)
    assert "damaged" in str(refusal.value) and refusal.value.remedy is None


def test_an_archive_with_changed_bytes_is_damaged_too(archive):
    held = bytearray(archive.read_bytes())
    held[len(held) // 2:len(held) // 2 + 16] = b"\xff" * 16
    archive.write_bytes(held)
    with pytest.raises(na.UnpackError, match="damaged"):
        na.unpacked(archive)


@pytest.mark.skipif(getattr(os, "geteuid", lambda: 1)() == 0, reason="root writes anywhere")
def test_a_whole_set_in_a_folder_nobody_may_write_is_used(archive, monkeypatch):
    directory = na.unpacked(archive)
    os.utime(directory / "rw_tool", (1, 1))
    monkeypatch.setattr(na, "_extract", lambda *a: pytest.fail("unpacked again"))
    directory.chmod(0o555)
    try:
        assert na.unpacked(archive) == directory
    finally:
        directory.chmod(0o755)


def test_only_old_leftovers_of_killed_unpackings_go(archive, tmp_path):
    old, new = tmp_path / "cache" / ".unpacking-old", tmp_path / "cache" / ".unpacking-new"
    for folder in (old, new):
        folder.mkdir(parents=True)
        (folder / "half").write_bytes(b"x")
    os.utime(old, (1, 1))
    na.unpacked(archive)
    assert not old.exists() and new.exists()


def test_an_older_set_is_left_alone(archive, tmp_path):
    older = tmp_path / "cache" / ("0" * 64)
    older.mkdir(parents=True)
    (older / "rw_tool").write_bytes(b"old")
    na.unpacked(archive)
    assert (older / "rw_tool").read_bytes() == b"old"


@pytest.fixture
def installed(archive, tmp_path, monkeypatch):
    """A metal-woof whose package holds the archive."""
    from woof import native_package

    package = tmp_path / "recast_woof_native"
    package.mkdir()
    (package / "VERSION").write_text("1.2.13.7\n")
    archive.rename(package / na.ARCHIVE_NAME)
    monkeypatch.setattr(native_package, "_located", lambda: package)
    monkeypatch.setattr(native_package, "mixed_install", lambda: None)
    monkeypatch.setattr(native_package, "carrier", lambda: "metal-woof")
    monkeypatch.setattr("woof.data_assets._required_version", lambda name: "1.2.13.7")
    native_package.installed.cache_clear()
    yield native_package
    native_package.installed.cache_clear()


def test_the_installed_package_answers_with_the_unpacked_folder(installed, tmp_path):
    state = installed.installed()
    assert state.problem is None and state.directory.parent == tmp_path / "cache" and _whole(state.directory)


def test_woof_go_stops_with_the_folder_and_the_setting(installed, tmp_path, monkeypatch):
    from woof import bridge_assets, bridges

    blocked = tmp_path / "a file"
    blocked.write_text("")
    monkeypatch.setenv(na.DIRECTORY_ENV, str(blocked))
    library = next(a for a in bridge_assets.BUNDLED_ARTIFACTS if a.kind == "library" and not a.on_demand)
    monkeypatch.setattr(bridge_assets, "BUNDLED_ARTIFACTS", (library,))
    monkeypatch.setattr(bridges, "_package_parent", lambda: tmp_path / "no checkout")
    monkeypatch.delenv(library.env_var, raising=False)
    own = tmp_path / "own library"
    own.write_bytes(b"built here")
    with monkeypatch.context() as chosen:       # a library the user names is used, whatever the archive's state
        chosen.setenv(library.env_var, str(own))
        chosen.setattr(bridges, "checked_library", lambda name, path: used.append(path))
        used = []
        bridges.check_startup_bridges()
        assert used == [own.resolve()]
    with pytest.raises(bridges.StaleBridgeError) as refusal:
        bridges.check_startup_bridges()
    assert str(blocked) in str(refusal.value) and f"export {na.DIRECTORY_ENV}=" in str(refusal.value)
    assert installed.install_command().startswith(f"export {na.DIRECTORY_ENV}=")


def test_a_damaged_archive_asks_for_the_same_version_again(installed, tmp_path):
    from woof import doctor

    archive = tmp_path / "recast_woof_native" / na.ARCHIVE_NAME
    archive.write_bytes(archive.read_bytes()[:-200])
    line = "pip install --force-reinstall --no-deps metal-woof==1.2.13.7"
    assert installed.installed().remedy == line == installed.install_command()
    check = doctor._native_package_check()
    assert check.status == "missing" and line in str(check.__dict__) and "recast-woof-rda" not in check.detail
