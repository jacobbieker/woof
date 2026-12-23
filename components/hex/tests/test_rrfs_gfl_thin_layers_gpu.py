"""The RRFS Grell-Freitas copy on six columns of thin layers, against its native MPAS driver.

THE BREAKAGE THIS PREVENTS: gf_max and gf_min kept a NaN first operand where the native build's maxss/minss return
the second. The downdraft's gamma function overflows on thin layers, and two of these six columns, finite in native
MPAS, came back NaN. The same edits as woof/core/gfl_873b414.py carry them.
"""
from pathlib import Path
import sys

import numpy as np
import pytest

from woof.hex.mpasphys.rrfs import cu_gfl_bf6a4b0 as gfl

ROOT = Path(__file__).resolve().parents[3]
POST = Path(__file__).parent / "data/oracles/gfl_rrfs_overflow/post_95_crgamma.bin"
#: log10f and atanf words of these two follow the engine's newer glibc, not the native build's 2.39.
OTHER_LIBRARY_WORDS = ("cldfrac_cu", "refl10cm_cu")


def test_it_runs_the_same_max_min_as_the_wrf_copy():
    from woof.core import gfl_873b414 as wrf
    for name in ("gf_max", "gf_min"):
        line, = [x for x in gfl._SUPPORT.splitlines() if f"inline auto {name}(" in x]
        assert line in wrf._SUPPORT
    site = "M_1542 = gf_max(M_1542, D_9451);"
    assert gfl._SCHEME_SOURCE.count(site) == wrf._SCHEME_SOURCE.count(site) == 1


@pytest.mark.gpu
def test_thin_layers_give_the_native_drivers_words():
    cp = pytest.importorskip("cupy")
    sys.path.insert(0, str(ROOT / "tools/gfl_873b414"))
    from replay_gfl import read_pre
    d, a, (ncol, levels, _) = read_pre(ROOT / "tests/data/oracles/gfl_wrf480_overflow/pre_95.bin")
    f = {}
    for name in gfl.FIELDS:
        kind = np.int32 if name in gfl.INTEGER_FIELDS else np.float32
        if name == "chem3d_in":
            continue
        if name in gfl.SCALAR_FIELDS:
            f[name] = kind(0 if name in ("ichoice_shallow", "num_chem", "sub3d") else d[name])
        elif name in a:
            f[name] = cp.asarray(np.ascontiguousarray(a[name][0].T).astype(kind))
        elif name in ("dxcell", "areacell"):
            f[name] = cp.full(ncol, d["dxcell"] * (d["dxcell"] if name == "areacell" else 1), dtype=kind)
        else:
            f[name] = cp.zeros(ncol if name in gfl.SURFACE_FIELDS else (ncol, levels), dtype=kind)
    gfl.launch_columns(f, ncol=ncol, nz=levels - 1, pbl_scheme="bl_ysu",
                       row_dx_first=cp.asarray([d["dxcell"]], dtype=cp.float32))
    words = np.fromfile(POST, "<u4")
    at, wrong = 0, {}
    for name in gfl.FIELDS:
        if name in gfl.SCALAR_FIELDS or name in ("chem3d_in", "dxcell", "areacell"):
            continue
        shape = (ncol,) if name in gfl.SURFACE_FIELDS else (ncol, levels)
        want = words[at:at + int(np.prod(shape))].reshape(shape)
        at += want.size
        got = cp.asnumpy(f[name])
        same = got.view(np.uint32) == want
        if name not in gfl.INTEGER_FIELDS:
            want = want.view(np.float32)
            same |= np.isnan(got) & np.isnan(want)
            if name in OTHER_LIBRARY_WORDS:
                same = np.isfinite(got) == np.isfinite(want)
        if not same.all():
            wrong[name] = np.argwhere(~same)[:4].tolist()
    assert at == words.size
    assert not wrong
