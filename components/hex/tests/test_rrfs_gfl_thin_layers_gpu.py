"""The RRFS Grell-Freitas copy on six columns of thin layers, against its native MPAS driver.

THE BREAKAGE THIS PREVENTS: gf_max and gf_min kept a NaN first operand where the native build's maxss/minss return
the second. The downdraft's gamma function overflows on thin layers, and two of these six columns, finite in native
MPAS, came back NaN. At 400 even levels native returns NaN itself in three, and the port returns it in the same three. The same edits as woof/core/gfl_873b414.py carry them.
"""
from pathlib import Path
import os
import subprocess
import sys

import numpy as np
import pytest

from woof.hex.mpasphys.rrfs import cu_gfl_bf6a4b0 as gfl

ROOT = Path(__file__).resolve().parents[3]
ORACLE = Path(__file__).parent / "data/oracles/gfl_rrfs_overflow"
#: log10f and atanf words of these two follow the engine's newer glibc, not the native build's 2.39.
OTHER_LIBRARY_WORDS = ("cldfrac_cu", "refl10cm_cu")


def test_it_runs_the_same_max_min_as_the_wrf_copy():
    from woof.core import gfl_873b414 as wrf
    for name in ("gf_max", "gf_min"):
        line, = [x for x in gfl._SUPPORT.splitlines() if f"inline auto {name}(" in x]
        assert line in wrf._SUPPORT
    site = "M_1542 = gf_max(M_1542, D_9451);"
    assert gfl._SCHEME_SOURCE.count(site) == wrf._SCHEME_SOURCE.count(site) == 1


def _columns(levels):
    """The scheme's output fields on the six columns, as NumPy arrays."""
    cp = pytest.importorskip("cupy")
    sys.path.insert(0, str(ROOT / "tools/gfl_873b414"))
    from replay_gfl import read_pre
    d, a, (ncol, levels, _) = read_pre(ROOT / f"tests/data/oracles/gfl_wrf480_overflow/pre_{levels}.bin")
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
    return {name: cp.asnumpy(f[name]) for name in gfl.FIELDS
            if name not in gfl.SCALAR_FIELDS and name not in ("chem3d_in", "dxcell", "areacell")}


@pytest.mark.gpu
@pytest.mark.parametrize("levels", (95, 400))
def test_thin_layers_give_the_native_drivers_words(levels):
    words = np.fromfile(ORACLE / f"post_{levels}_crgamma.bin", "<u4")
    at, wrong = 0, {}
    for name, got in _columns(levels).items():
        want = words[at:at + got.size].reshape(got.shape)
        at += want.size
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


@pytest.mark.gpu
def test_the_native_words_hold_in_fast_numerics():
    """Fast is the production default and conftest.py forces strict: the same words from a fast child process."""
    pytest.importorskip("cupy")
    code = ("import os, conftest, woof\n"
            "os.environ['GPUWM_NUMERICS'] = os.environ['WOOF_NUMERICS'] = 'fast'\n"
            "from woof.hex import numerics\n"
            "numerics.set_mode('fast', source='test')\n"
            "import test_rrfs_gfl_thin_layers_gpu as t\n"
            "[t.test_thin_layers_give_the_native_drivers_words(n) for n in (95, 400)]\n"
            "print('ran', numerics.mode())\n")
    here = str(Path(__file__).parent)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join((here, str(ROOT), os.environ.get("PYTHONPATH", ""))))
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, cwd=ROOT, timeout=1800)
    assert done.returncode == 0 and done.stdout.split()[-2:] == ["ran", "fast"], (done.stdout + done.stderr)[-4000:]
