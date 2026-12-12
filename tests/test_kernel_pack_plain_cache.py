"""kernel_pack keeps a decompressed copy of each .xz pack and reads it on the next load."""

from __future__ import annotations

import lzma
import os

import pytest

from woof import kernel_pack as kp


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv("WOOF_KERNEL_CACHE", str(tmp_path / "cache"))
    monkeypatch.delenv("WOOF_PACK_PLAIN_CACHE", raising=False)
    return tmp_path / "cache" / "pack-plain"


def _pack(tmp_path, name="p.json.xz", rows=({"a": 1}, {"b": "x"})):
    path = tmp_path / name
    kp.write(path, {"nvrtc": [12, 8]}, list(rows))
    return path


def test_second_load_reads_the_plain_copy(tmp_path, cache, monkeypatch):
    path = _pack(tmp_path)
    assert kp.read(path, {"nvrtc": [12, 8]}) == [{"a": 1}, {"b": "x"}]
    copies = list(cache.glob("*.json"))
    assert len(copies) == 1
    monkeypatch.setattr(kp.lzma, "decompress", lambda data: pytest.fail("decompressed again"))
    assert kp.read(path, {"nvrtc": [12, 8]}) == [{"a": 1}, {"b": "x"}]


def test_a_changed_pack_gets_a_new_copy_and_a_bad_copy_is_redone(tmp_path, cache):
    path = _pack(tmp_path)
    kp.read(path, {"nvrtc": [12, 8]})
    path2 = _pack(tmp_path, rows=({"c": 2},))
    os.utime(path2, ns=(1, 1))
    assert kp.read(path2, {"nvrtc": [12, 8]}) == [{"c": 2}]
    for copy in cache.glob("*.json"):
        copy.write_bytes(b"{not json")
    assert kp.read(path2, {"nvrtc": [12, 8]}) == [{"c": 2}]


def test_tampered_copy_still_fails_the_digest(tmp_path, cache):
    path = _pack(tmp_path)
    kp.read(path, {"nvrtc": [12, 8]})
    (copy,) = cache.glob("*.json")
    copy.write_bytes(copy.read_bytes().replace(b'"a": 1', b'"a": 2'))
    with pytest.raises(ValueError, match="digest"):
        kp.read(path, {"nvrtc": [12, 8]})


def test_opt_out_and_unwritable_cache(tmp_path, cache, monkeypatch):
    path = _pack(tmp_path)
    monkeypatch.setenv("WOOF_PACK_PLAIN_CACHE", "0")
    assert kp.read(path, {"nvrtc": [12, 8]}) == [{"a": 1}, {"b": "x"}]
    assert not cache.exists()
    monkeypatch.delenv("WOOF_PACK_PLAIN_CACHE")
    cache.parent.mkdir(parents=True)
    cache.write_text("a file, not a directory")
    assert kp.read(path, {"nvrtc": [12, 8]}) == [{"a": 1}, {"b": "x"}]


def test_a_rewritten_copy_eviction_and_a_corrupt_pack(tmp_path, cache, monkeypatch):
    path = _pack(tmp_path)
    kp.read(path, {"nvrtc": [12, 8]})
    (copy,) = cache.glob("*.json")
    copy.write_bytes(b"{not json")
    kp.read(path, {"nvrtc": [12, 8]})
    assert copy.read_bytes().startswith(b"{") and b"entries" in copy.read_bytes()
    monkeypatch.setattr(kp, "PLAIN_KEEP", 2)
    for k in range(4):
        other = _pack(tmp_path, name=f"o{k}.json.xz", rows=({"k": k},))
        kp.read(other, {"nvrtc": [12, 8]})
    assert len(list(cache.glob("*.json"))) == 2
    stale = cache / ".plain.dead"
    stale.write_bytes(b"x")
    os.utime(stale, (1, 1))
    kp.read(_pack(tmp_path, name="last.json.xz"), {"nvrtc": [12, 8]})
    assert not stale.exists()
    bad = tmp_path / "bad.json.xz"
    bad.write_bytes(b"not xz")
    with pytest.raises(lzma.LZMAError):
        kp.read(bad, {"nvrtc": [12, 8]})
    assert kp.compiler_of(bad) is None
