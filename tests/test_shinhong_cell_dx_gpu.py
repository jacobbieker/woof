"""Shin-Hong reads one grid spacing per column on a hex mesh.

WRF 4.8's bl_shinhong.F90 takes its spacing per column (``dxmeter(its:ite)``)
and WRF's driver fills every column with the one ``dx``.  A hex mesh's cells
differ in size, so the column seam hands the scheme each cell's own spacing
(the ``gf_dx_column`` carrier Grell-Freitas and New Tiedtke read).  These
tests hold three things:

* the per-column unit (``SHINHONG_CELL_DX``) gives each column the words of
  a one-``dx`` launch at its own spacing, under fast and strict arithmetic
  and under GPUWM_WRF_EXACT=1, on the WRF 4.8 oracle corpus's columns with
  its six grid spacings mixed in every launch;
* on the generic column seam a column whose cell has the nominal spacing
  keeps its words, and a coarser one is mixed at its own spacing;
* the 4.6.1 generation, whose scheme takes one ``dx, dy``, is refused by
  name on a mesh whose cells differ, and runs on a uniform one.

The words against the native WRF 4.8.1 objects, per-column launch included,
are in tests/test_shinhong480_replay_gpu.py.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from conftest import requires_gpu

TREE = Path(__file__).resolve().parents[1]
CORPUS = TREE / "tests" / "data" / "oracles" / "shinhong480_columns" / "corpus.bin.gz"

_IDENTITY = r"""
import json, os, sys
sys.path.insert(0, 'tests')
from woof import numerics; numerics._mode = os.environ['GPUWM_NUMERICS']
from test_shinhong_cell_dx_gpu import _identity
json.dump(_identity(sys.argv[1]), open(sys.argv[2], 'w'))
"""


def _identity(corpus):
    """Per-column launches against one-``dx`` launches, word for word."""
    import numpy as np
    from tools.shinhong480_oracle.columns import _groups, read_v2, run_port

    recs = read_v2(corpus)
    # The corpus pairs each grid spacing with its own time step, so no
    # launch would mix spacings: hand the columns the six spacings in turn,
    # whatever their time step, so that every launch mixes them.
    spacings = sorted({float(r["scalars"]["dx"]) for r in recs})
    for i, r in enumerate(recs):
        r["scalars"] = dict(r["scalars"])
        r["scalars"]["dx"] = np.float32(spacings[i % len(spacings)])
    shared = [idx for idx in _groups(recs, by_dx=False).values()
              if len({float(recs[i]["scalars"]["dx"]) for i in idx}) > 1]
    out = {"columns": len(recs),
           "mixed_launches": len(shared),
           "mixed_columns": sum(len(idx) for idx in shared)}
    for generation in ("wrf_481", "wrf_480"):
        one = run_port(recs, generation=generation)
        per = run_port(recs, generation=generation, column_dx=True)
        words = different = 0
        for a, b in zip(one, per):
            for name in a:
                x = np.ascontiguousarray(np.atleast_1d(a[name]))
                y = np.ascontiguousarray(np.atleast_1d(b[name]))
                words += x.size
                different += int((x.view(np.uint32) != y.view(np.uint32)).sum())
        out[generation] = {"words": words, "different": different}
    return out


@requires_gpu
@pytest.mark.parametrize("mode", ["fast", "strict", "exact"])
def test_a_column_launched_with_others_keeps_the_words_of_its_own_spacing(
        tmp_path, mode):
    env = {k: v for k, v in os.environ.items()
           if k not in ("GPUWM_NUMERICS", "GPUWM_WRF_EXACT")}
    env["GPUWM_NUMERICS"] = "strict" if mode == "exact" else mode
    if mode == "exact":
        env["GPUWM_WRF_EXACT"] = "1"
    report = tmp_path / "report.json"
    run = subprocess.run(
        [sys.executable, "-c", _IDENTITY, str(CORPUS), str(report)],
        cwd=TREE, env=env, capture_output=True, text=True)
    assert run.returncode == 0, run.stderr[-3000:]
    got = json.loads(report.read_text())
    # The corpus's six grid spacings share launches once dx is per column.
    assert got["mixed_launches"] >= 1 and got["mixed_columns"] > 100, got
    for generation in ("wrf_481", "wrf_480"):
        assert got[generation]["words"] > 500000, got
        assert got[generation]["different"] == 0, got


def _seam(physics, dx_column=None):
    from mpas_column_physics_cases import build, selections
    construct = {} if dx_column is None else {"dx_column_m": dx_column}
    selection = selections()["pbl.shinhong"]
    assert selection["bl_pbl_physics"] == 11
    # A skin 10 K over the first level: a convective boundary layer, where
    # the scale-aware partition reads the spacing (a stable one does not).
    from mpas_column_physics_cases import NCOL
    warm = {"tsk": np.full(NCOL, 310.0, np.float32)}
    return build(dict(selection, **physics), extra_surface=warm, **construct)


def _graded():
    from mpas_column_physics_cases import NCOL
    # 12 km (the seam's nominal dx_m, the finest cell) in the even columns,
    # coarser cells up to 48 km in the odd ones.
    dx = np.full(NCOL, 12000.0, np.float32)
    dx[1::2] = np.float32(12000.0) * np.asarray([1.5, 2.0, 3.0, 4.0],
                                                np.float32)[: len(dx[1::2])]
    return dx


@requires_gpu
def test_on_the_column_seam_each_cell_is_mixed_at_its_own_spacing():
    import cupy as cp
    from mpas_column_physics_cases import run

    dx = _graded()
    nominal = run(cp, _seam({}), 2)
    graded_seam = _seam({}, dx)
    assert graded_seam._driver.gf_dx_column is not None
    graded = run(cp, graded_seam, 2)
    fine = dx == np.float32(12000.0)
    for step, (a, b) in enumerate(zip(nominal, graded)):
        for name in ("du", "dv", "dtheta", "dqv"):
            x, y = a[name], b[name]
            # A cell at the nominal spacing keeps every word.
            assert np.array_equal(x[:, fine].view(np.uint32),
                                  y[:, fine].view(np.uint32)), (step, name)
    # A coarser cell is mixed at its own spacing: its tendencies move.
    moved = [name for name in ("du", "dv", "dtheta", "dqv")
             if not np.array_equal(nominal[0][name][:, ~fine],
                                   graded[0][name][:, ~fine])]
    assert moved, "no Shin-Hong tendency read the coarser cells' spacing"


@requires_gpu
def test_the_461_generation_is_refused_on_a_graded_mesh_and_runs_on_a_uniform_one():
    import cupy as cp
    from mpas_column_physics_cases import NCOL, run

    with pytest.raises(ValueError, match="shinhong_version = 'wrf_461' takes one dx"):
        _seam({"shinhong_version": "wrf_461"}, _graded())
    uniform = np.full(NCOL, 12000.0, np.float32)
    frames = run(cp, _seam({"shinhong_version": "wrf_461"}, uniform), 1)
    assert np.all(np.isfinite(frames[0]["dtheta"]))


def test_the_refusal_reads_only_shinhong_and_its_461_generation():
    from types import SimpleNamespace
    from woof.core.shinhong_generations import column_spacing_refusal

    graded = np.asarray([3000.0, 6000.0], np.float32)
    uniform = np.asarray([3000.0, 3000.0], np.float32)

    def cfg(pbl, version):
        return SimpleNamespace(bl_pbl_physics=pbl, shinhong_version=version)

    assert column_spacing_refusal(cfg(1, "wrf_461"), graded, 3000.0) is None
    assert column_spacing_refusal(cfg(11, "wrf_481"), graded, 3000.0) is None
    assert column_spacing_refusal(cfg(11, "wrf_480"), graded, 3000.0) is None
    assert column_spacing_refusal(cfg(11, "wrf_461"), None, 3000.0) is None
    assert column_spacing_refusal(cfg(11, "wrf_461"), uniform, 3000.0) is None
    why = column_spacing_refusal(cfg(11, "wrf_461"), graded, 3000.0)
    assert "3000 m to 6000 m" in why and "wrf_481" in why
