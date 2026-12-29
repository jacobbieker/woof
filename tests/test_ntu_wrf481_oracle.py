"""NTU (mp 56) ``ntu_version = "wrf_481"`` against native WRF 4.8.1.

The breakages these tests prevent: the v4.8.1 transcription or its parallel
layout drifting from the native module (every prognostic, surface and
diagnostic word of the batches in tests/data/oracles/ntu481, provenance.json),
and the device LOG_GAMMA drifting from the correctly rounded lgammaf that
gfortran's intrinsic is on the referee's C library (glibc >= 2.43).  The
wrf_480 rows are the harness control: the same driver against native v4.8.0.
"""
from __future__ import annotations

import gzip
import math
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

from conftest import requires_gpu

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "tests/data/oracles/ntu481"


def _require_exact():
    """The native replay is exact-mode only: the default arm compiles NTU
    without --fmad=false (woof.core.ntu.compile_options), so contractions
    move words, as the quirk policy allows."""
    from woof import wrf_exact
    from woof.numerics import is_strict
    if not (is_strict() and wrf_exact.ENABLED):
        pytest.skip("bitwise native replay runs in exact mode (GPUWM_WRF_EXACT=1)")


def _replay(tmp_path, batch, version, native):
    sys.path.insert(0, str(ROOT))
    from tools.ntu_wrf481_oracle.run_gpu import run
    path = tmp_path / f"batch_{batch}.bin"
    path.write_bytes(gzip.decompress((DATA / f"batch_{batch}.bin.gz").read_bytes()))
    out = tmp_path / f"{batch}.{version}.out"
    run(path, out, version)
    got = np.fromfile(out, dtype="<u4")
    want = np.frombuffer(gzip.decompress(
        (DATA / f"batch_{batch}.{native}.out.gz").read_bytes()), dtype="<u4")
    assert got.size == want.size
    return int(np.count_nonzero(got != want))


@pytest.mark.gpu
@requires_gpu
@pytest.mark.parametrize("batch", ("A", "C", "D", "E", "L"))
def test_ntu_481_matches_native_481_every_word(tmp_path, batch):
    _require_exact()
    assert _replay(tmp_path, batch, "wrf_481", "wrf481") == 0


@pytest.mark.gpu
@requires_gpu
@pytest.mark.parametrize("batch", ("C", "D", "E"))
def test_ntu_480_control_matches_native_480(tmp_path, batch):
    _require_exact()
    assert _replay(tmp_path, batch, "wrf_480", "wrf480") == 0


@pytest.mark.gpu
@requires_gpu
def test_both_replays_run_in_exact_mode_whatever_this_process_runs():
    """THE BREAKAGE (1.2.12): the kernel's field table grew by rho_dry and the replay tool lacked it.  The tests above skip
    outside exact mode, where every battery runs them, so no word was compared until somebody asked for exact mode."""
    from woof import backend
    if backend.active() != "cuda":
        pytest.skip("NTU's exact words are compared on CUDA: Metal had not built the exact unit after 24 minutes")
    import _numerics_child
    _numerics_child.run(__file__, ["test_ntu_481_matches_native_481_every_word", "test_ntu_480_control_matches_native_480"],
                        "strict", "1")


def _lgammaf_reference(words):
    """Correctly rounded lgammaf from the binary64 lgamma, or None where the
    binary64 value is too near a binary32 rounding boundary to decide."""
    out = []
    for w in words:
        x = struct.unpack("<f", struct.pack("<I", int(w)))[0]
        try:
            y = math.lgamma(x)
        except (ValueError, OverflowError):
            y = math.inf
        if not math.isfinite(y):
            out.append(np.float32(y))
            continue
        with np.errstate(over="ignore"):
            f = np.float32(y)
        if not np.isfinite(f):
            out.append(f)
            continue
        lo, hi = np.nextafter(f, np.float32(-np.inf)), np.nextafter(f, np.float32(np.inf))
        gap = min(abs(float(f) - float(lo)), abs(float(hi) - float(f))) / 2
        near = min(abs(y - (float(f) + float(lo)) / 2), abs(y - (float(f) + float(hi)) / 2))
        out.append(None if near <= 4 * math.ulp(y) or gap == 0 else f)
    return out


@pytest.mark.gpu
@requires_gpu
def test_ntu_481_lgammaf_is_correctly_rounded():
    """A sample of the exhaustive check (tools/ntu_wrf481_oracle/
    lgammaf_exhaustive.py, 0 of 2^32 words on glibc 2.44), on this device."""
    import cupy as cp
    from tools.ntu_wrf481_oracle.lgammaf_exhaustive import device_source
    listed = {0x3B7C53AA: 0x40B1D661, 0x77AC5674: 0x7ACF27B3}
    rng = np.random.default_rng(481)
    words = np.concatenate([
        np.arange(0, 1 << 32, 65521, dtype=np.uint64).astype(np.uint32),
        rng.integers(0, 1 << 32, 16384, dtype=np.uint64).astype(np.uint32),
        np.array([1, 2, 0x7FFFFF, 0x800001, 0x80800000 - 1, 0x00800000,
                  0x3F800000, 0x40000000, 0xBF800000, 0xC0200000,
                  0x7F7FFFFF, 0x7BC4FFFF, *listed], dtype=np.uint32)])
    module = cp.RawModule(code=device_source(), options=("-std=c++17", "--ftz=false"))
    out = cp.empty(words.size, dtype=cp.float32)
    module.get_function("ntu_lgammaf_list")(
        ((words.size + 127) // 128,), (128,),
        (cp.asarray(words), out, np.int64(words.size)))
    got = cp.asnumpy(out)
    for word, bits in listed.items():
        assert got[np.nonzero(words == word)[0][0]].view(np.uint32) == bits
    bad = []
    for word, g, r in zip(words, got, _lgammaf_reference(words)):
        if r is None or int(word) in listed:
            continue
        if not (np.isnan(g) and np.isnan(r)) and g.view(np.uint32) != r.view(np.uint32):
            bad.append((hex(int(word)), float(g), float(r)))
    assert not bad, bad[:8]
