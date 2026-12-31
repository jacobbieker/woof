"""woof.io.parallel_npz writes the archive np.savez writes, byte for byte, from many threads."""
from __future__ import annotations

import zipfile

import numpy as np
import pytest

from woof.io import parallel_npz


def _payload():
    rng = np.random.default_rng(7)
    big = rng.standard_normal((5, 1100, 1700), dtype=np.float32)       # 37 MB: crosses a piece
    return {
        "__header__": np.frombuffer(b'{"format_version": 9}', dtype=np.uint8),
        "acoustic/ww_pp": big,
        "driver/scalar": np.float64(3.25),
        "state/empty": np.zeros((0, 4), np.float32),
        "state/fortran": np.asfortranarray(rng.standard_normal((40, 30))),
        "state/strided": rng.standard_normal((50, 60))[::2, ::3],
        "state/ints": np.arange(1000, dtype=np.int64).reshape(10, 100),
        "state/bool": rng.standard_normal(999) > 0,
        "state/nan": np.array([np.nan, -0.0, np.inf, 1e-45], np.float32),
    }


@pytest.mark.parametrize("workers", [1, 6])
def test_archive_is_np_savez_byte_for_byte(tmp_path, monkeypatch, workers):
    payload = _payload()
    reference = tmp_path / "savez.npz"
    with reference.open("wb") as stream:
        np.savez(stream, **payload)
    written = tmp_path / "parallel.npz"
    monkeypatch.setattr(parallel_npz, "PIECE_BYTES", 1 << 20)          # many pieces per member
    size = parallel_npz.write_npz(written, payload, workers=workers)
    assert size == written.stat().st_size
    assert written.read_bytes() == reference.read_bytes()
    with zipfile.ZipFile(written) as archive:
        assert archive.testzip() is None
    with np.load(written, allow_pickle=False) as data:
        assert data.files == list(payload)
        for key, value in payload.items():
            stored = data[key]
            assert stored.dtype == np.asarray(value).dtype and stored.shape == np.shape(value)
            assert stored.tobytes() == np.ascontiguousarray(value).tobytes()


def test_crc32_combine():
    import os
    import zlib
    a, b = os.urandom(12345), os.urandom(3 << 20)
    assert parallel_npz.crc32_combine(zlib.crc32(a), zlib.crc32(b), len(b)) == zlib.crc32(a + b)
    assert parallel_npz.crc32_combine(zlib.crc32(a), zlib.crc32(b""), 0) == zlib.crc32(a)


def test_zip64_end_records_match_np_savez(tmp_path, monkeypatch):
    """Archives past 2 GiB (a 3 km member restart is ~3.5 GB) take zipfile's ZIP64 branches:
    offsets in the central directory's extra field, the ZIP64 end record and its locator.
    Lowering the limit in both writers exercises those branches on a small archive."""
    import zipfile as zipfile_module
    limit = 1 << 20
    monkeypatch.setattr(zipfile_module, "ZIP64_LIMIT", limit)
    monkeypatch.setattr(parallel_npz, "_ZIP64_LIMIT", limit)
    monkeypatch.setattr(parallel_npz, "PIECE_BYTES", 1 << 18)
    rng = np.random.default_rng(11)
    payload = {f"state/f{i}": rng.standard_normal((300, 400)).astype(np.float32) for i in range(12)}
    payload["state/big"] = rng.standard_normal((3, 700, 700))          # one member past the limit
    reference = tmp_path / "savez.npz"
    np.savez(reference, **payload)
    written = tmp_path / "parallel.npz"
    parallel_npz.write_npz(written, payload, workers=4)
    assert b"PK\x06\x06" in reference.read_bytes()[-200:]               # the branch really ran
    assert written.read_bytes() == reference.read_bytes()


def test_members_staged_through_one_buffer_keep_their_own_bytes(tmp_path):
    """A checkpoint's device members are staged through ONE reused host buffer
    (woof.io.restart._StagedMember): each turns into an array only when asked,
    by overwriting that buffer and returning a view of it.  The writer must ask
    for each member immediately before writing it, as np.savez does.  The
    breakage this prevents: the parallel writer materialised every member first,
    so every staged member of a 1.1.3 checkpoint carried the bytes of the last
    one staged (found by the mlx backend's restart test, where a resumed run
    then read another field's values as its surface heat flux)."""
    shared = np.empty(64, dtype=np.uint8)

    class Staged:
        def __init__(self, value):
            self._value = value

        def __array__(self, dtype=None, copy=None):
            out = shared[:self._value.nbytes].view(self._value.dtype).reshape(self._value.shape)
            out[...] = self._value
            return out

    rng = np.random.default_rng(5)
    values = {f"fields/m{i}": rng.standard_normal((2, 3)).astype(np.float32) for i in range(4)}
    written = tmp_path / "staged.npz"
    parallel_npz.write_npz(written, {k: Staged(v) for k, v in values.items()}, workers=2)
    with np.load(written) as archive:
        for key, value in values.items():
            np.testing.assert_array_equal(archive[key], value, err_msg=key)
    reference = tmp_path / "savez.npz"
    np.savez(reference, **values)
    assert written.read_bytes() == reference.read_bytes()

def test_staged_members_keep_their_own_bytes_in_a_compressed_archive(tmp_path):
    """The threaded compressed writer takes each staged member only after the
    pieces of the one before it are written."""
    from woof.io.restart import _StagedMember

    shared = np.empty(1 << 16, dtype=np.uint8)
    rng = np.random.default_rng(6)
    values = {f"fields/m{i}": rng.standard_normal((64, 128)).astype(np.float32) for i in range(6)}

    class Staged(_StagedMember):
        def __init__(self, value):
            self._value = value

        def __array__(self, dtype=None, copy=None):
            out = shared[:self._value.nbytes].view(self._value.dtype).reshape(self._value.shape)
            out[...] = self._value
            return out

    path = tmp_path / "staged-compressed.npz"
    parallel_npz.write_compressed_npz(path, {k: Staged(v) for k, v in values.items()})
    with np.load(path) as archive:
        for key, value in values.items():
            np.testing.assert_array_equal(archive[key], value, err_msg=key)



# ------------------------------------------------------------------- pieces read on many threads

def test_the_pieces_the_threads_read_are_arrays_of_their_own():
    """THE BREAKAGE THIS PREVENTS (3 km with three storm-following 1 km nests, first checkpoint, 21 Dec 2026): the
    data was one ``memoryview`` and every piece a slice of it; slices made and dropped on the worker threads counted
    themselves on the buffer they share, and on a free-threaded Python the count raced, the buffer was let go and the
    writer stopped with "operation forbidden on released memoryview object"."""
    for value in (np.arange(12, dtype=np.float32).reshape(3, 4), np.asfortranarray(np.ones((3, 4))), np.zeros(0)):
        _header, data = parallel_npz._npy_parts(value)
        assert isinstance(data, np.ndarray) and data.dtype == np.uint8 and data.ndim == 1
        piece = data[0:8]
        assert isinstance(piece, np.ndarray)


@pytest.mark.skipif(getattr(__import__("sys"), "_is_gil_enabled", lambda: True)(),
                    reason="the race needs a free-threaded Python")
def test_a_compressed_archive_written_on_many_threads_keeps_its_buffers(tmp_path, monkeypatch):
    """Before the fix this lost 27 of 300 archives on a free-threaded 3.14 with 16 threads."""
    monkeypatch.setenv("WOOF_NPZ_WRITE_THREADS", "16")
    rng = np.random.default_rng(7)
    arrays = {f"state/a{i:03d}": (rng.standard_normal((200, 200)).astype(np.float32) if i % 3
                                  else np.zeros((200, 200), np.float32)) for i in range(90)}
    path = tmp_path / "race.npz"
    for _ in range(100):
        parallel_npz.write_compressed_npz(path, arrays)
    with np.load(path) as back:
        assert all(np.array_equal(back[key], value) for key, value in arrays.items())
