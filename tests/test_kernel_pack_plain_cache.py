"""kernel_pack keeps a decoded copy of each .xz pack under CuPy's kernel cache and reads it on the next load."""

from __future__ import annotations

import lzma
import os

import pytest

from woof import kernel_pack as kp


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv("CUPY_CACHE_DIR", str(tmp_path / "cache"))
    return tmp_path / "cache" / kp.DECODED_SUBDIR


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


def test_a_tampered_copy_is_never_believed(tmp_path, cache):
    """The entry digests are checked on every read: a copy that disagrees is dropped and the pack decoded again."""
    path = _pack(tmp_path)
    kp.read(path, {"nvrtc": [12, 8]})
    (copy,) = cache.glob("*.json")
    honest = copy.read_bytes()
    tampered = honest.replace(b'"a": 1', b'"a": 2').replace(b'"a":1', b'"a":2')
    assert tampered != honest
    copy.write_bytes(tampered)
    assert kp.read(path, {"nvrtc": [12, 8]}) == [{"a": 1}, {"b": "x"}]
    assert copy.read_bytes() == honest


def test_an_unwritable_cache_still_reads_the_pack(tmp_path, cache):
    path = _pack(tmp_path)
    cache.parent.mkdir(parents=True)
    cache.write_text("a file, not a directory")
    assert kp.read(path, {"nvrtc": [12, 8]}) == [{"a": 1}, {"b": "x"}]


def test_a_rewritten_copy_and_a_corrupt_pack(tmp_path, cache):
    path = _pack(tmp_path)
    kp.read(path, {"nvrtc": [12, 8]})
    (copy,) = cache.glob("*.json")
    copy.write_bytes(b"{not json")
    kp.read(path, {"nvrtc": [12, 8]})
    assert copy.read_bytes().startswith(b"{") and b"entries" in copy.read_bytes()
    bad = tmp_path / "bad.json.xz"
    bad.write_bytes(b"not xz")
    with pytest.raises(lzma.LZMAError):
        kp.read(bad, {"nvrtc": [12, 8]})
    assert kp.compiler_of(bad) is None


@pytest.mark.parametrize("value", ["0", "off", "False", "no"])
def test_the_opt_out_neither_reads_nor_writes_a_copy(tmp_path, cache, monkeypatch, value):
    monkeypatch.setenv("WOOF_PACK_PLAIN_CACHE", value)
    path = _pack(tmp_path)
    assert kp.read(path, {"nvrtc": [12, 8]}) == [{"a": 1}, {"b": "x"}]
    assert not cache.exists()
    monkeypatch.delenv("WOOF_PACK_PLAIN_CACHE")
    kp.read(path, {"nvrtc": [12, 8]})
    (copy,) = cache.glob("*.json")
    copy.write_bytes(b"{not json")
    monkeypatch.setenv("WOOF_PACK_PLAIN_CACHE", value)
    assert kp.read(path, {"nvrtc": [12, 8]}) == [{"a": 1}, {"b": "x"}]
    assert copy.read_bytes() == b"{not json"
