"""GOCART DMS ocean emission (dmsemis_opt=1) against WRF v4.8.1, bit for bit,
and its seawater DMS sources.

``tools/chem_wrf481_oracle/dms/run_dms.F90`` drives the byte-unmodified
``gocart_dmsemis`` / ``srcdms`` (chem/module_gocart_dmsemis.F) on a 40 x 2
patch: land and water, seawater DMS 0-20 nM, 10 m winds in all three Liss and
Merlivat bands and on both edges, skin temperatures -2 to 32 C, a lowest layer
under 12 m (the layer wind), three time steps (one fractional: ifix) and grid
spacings, two consecutive steps each: 6 cases.  The port is the
``chem_dms_gocart`` kernel; every DMS word must equal the Fortran's.
"""
from pathlib import Path
import hashlib

import numpy as np
import pytest

from conftest import requires_gpu
from woof.verify.chem_oracle import load

ROOT = Path(__file__).resolve().parent / "data/oracles/chem/dms"


def test_fixture_pins():
    lines = (ROOT / "oracle-sha256sums.txt").read_text().splitlines()
    assert len(lines) == 6 * 20
    for line in lines:
        digest, name = line.split(maxsplit=1)
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, name


def test_recorded_case_coverage():
    cases = load(ROOT)
    assert len(cases) == 6
    for name, f in cases.items():
        if name.endswith("_step_2"):
            assert np.array_equal(f["chem_before"], cases[name[:-1] + "1"]["chem_after"])
        moved = f["chem_after"][:, 0, :, 1] != f["chem_before"][:, 0, :, 1]
        land = f["xland"] < 1.5
        assert not moved[land].any() and moved[~land].sum() > 60
        # only the lowest level of the DMS row changes
        assert np.array_equal(f["chem_after"][:, 1:], f["chem_before"][:, 1:])
    assert {float(f["dt"]) for f in cases.values()} == {60.0, 90.5, 600.0}


@requires_gpu
@pytest.mark.gpu
def test_wrf_driver_parity():
    import cupy as cp
    from woof.core.chem_dms import launch_dms

    dev = lambda a: cp.asarray(np.ascontiguousarray(a, dtype=np.float32))
    k3 = lambda a: dev(a.transpose(1, 2, 0))
    for name, f in sorted(load(ROOT).items()):
        dms = k3(f["chem_before"][:, :, :, 1])
        nz = dms.shape[0]
        p8w = np.concatenate([f["p8w"].transpose(1, 2, 0),
                              f["p8w"].transpose(1, 2, 0)[-1:]])
        launch_dms(dms, dms_0=dev(f["dms_0"].T), tsk=dev(f["tsk"].T),
                   xland=dev(f["xland"].T), u10=dev(f["u10"].T), v10=dev(f["v10"].T),
                   u_phy=k3(f["u_phy"]), v_phy=k3(f["v_phy"]), dz8w=k3(f["dz8w"]),
                   p8w=dev(p8w), dx=float(f["dx"]), dt=float(f["dt"]), g=float(f["g"]))
        want = np.ascontiguousarray(f["chem_after"][:, :, :, 1].transpose(1, 2, 0))
        np.testing.assert_array_equal(cp.asnumpy(dms).view(np.uint32),
                                      want.view(np.uint32), err_msg=name)
        assert nz == 3


def test_climatology_sampling_is_ocean_bilinear_and_periodic():
    from woof.core.chem_dms import sample_climatology
    field = np.full((180, 360), np.nan)
    field[90, 0], field[90, 359], field[91, 0], field[91, 359] = 1.0, 3.0, 5.0, np.nan
    # 0.5 N, 0 E sits between columns 359 (359.5 E) and 0 (0.5 E), rows 90/91
    got = sample_climatology(field, np.array([0.5, 1.0, -60.0]), np.array([0.0, 0.5, 20.0]))
    assert got.dtype == np.float32
    assert got[0] == np.float32(2.0)          # row 90: mean of 1 and 3
    assert got[1] == np.float32(3.0)          # (1 + 5) / 2 on column 0.5 E
    assert got[2] == 0.0                      # no ocean corner: no DMS


def test_the_wang2020_pin_is_refused_when_the_file_differs(tmp_path):
    from woof.core.chem_dms import WANG2020, fetch_wang2020
    bad = tmp_path / WANG2020["file"]
    bad.write_bytes(b"x" * 10)
    with pytest.raises(ValueError, match="pinned"):
        fetch_wang2020(tmp_path)
    assert WANG2020["licence"] == "CC-BY-4.0"


def test_gocart_bg_dms_record_is_the_mass_points(tmp_path):
    """Record 1 of prep_chem_sources' file, staggered (ny+1, nx+1), cropped as
    convert_emiss.F:408 copies it; either byte order."""
    from woof.chem_gocart_bg import dms_field
    ny, nx = 3, 4
    dms = np.arange((ny + 1) * (nx + 1), dtype=np.float32).reshape(ny + 1, nx + 1)
    for order in (">", "<"):
        blob = b""
        for a in (dms, np.zeros(3 * dms.size, np.float32)):
            raw = a.astype(f"{order}f4").tobytes()
            mark = np.array([len(raw)], f"{order}i4").tobytes()
            blob += mark + raw + mark
        path = tmp_path / f"wrf_gocart_backg{order == '<'}"
        path.write_bytes(blob)
        np.testing.assert_array_equal(dms_field(path, ny, nx), dms[:ny, :nx])


@requires_gpu
@pytest.mark.gpu
def test_the_dms_process_fills_dms_0_once_and_emits(tmp_path, monkeypatch):
    """emission.dms under dmsemis_opt = 1: DMS_0 from the climatology's start
    month at the first step (kept after), then the oracle's arithmetic."""
    from datetime import datetime
    from types import SimpleNamespace

    import cupy as cp
    from scipy.io import savemat
    from woof.chem_table import chem_names, load_sets
    from woof.core import chem_dms
    from woof.core.chem_context import ChemContext

    clim = np.full((180, 360, 12), np.nan)
    clim[:, :, 6] = 2.5
    savemat(tmp_path / "c.mat", {"DMS": clim})
    monkeypatch.setattr(chem_dms, "fetch_wang2020", lambda: tmp_path / "c.mat")
    f = load(ROOT)["variant_1_step_1"]
    table = load_sets(chem_names("gocart_simple"), ())
    (row,) = chem_dms.rows(table)
    dev = lambda a: cp.asarray(np.ascontiguousarray(a, dtype=np.float32))
    k3 = lambda a: dev(a.transpose(1, 2, 0))
    state = SimpleNamespace(chem=SimpleNamespace(), start_time=datetime(2026, 7, 3))
    setattr(state, row.state_attr, k3(f["chem_before"][:, :, :, 1]))
    ny, nx = f["tsk"].T.shape
    diag = {"dms_0": cp.zeros((ny, nx), cp.float32), "dms_0_ready": cp.zeros((ny, nx), cp.float32),
            "sulfur_xlat": cp.full((ny, nx), 10.0, cp.float32),
            "sulfur_xlong": cp.full((ny, nx), 200.0, cp.float32)}
    p8w = np.concatenate([f["p8w"].transpose(1, 2, 0), f["p8w"].transpose(1, 2, 0)[-1:]])
    prep = {"u_phy": k3(f["u_phy"]), "v_phy": k3(f["v_phy"]), "dz8w": k3(f["dz8w"]), "p8w": dev(p8w)}
    phys = {k: dev(f[k].T) for k in ("tsk", "xland", "u10", "v10")}
    cfg = SimpleNamespace(dmsemis_opt=1, chem_sources="", dx=float(f["dx"]))
    ctx = ChemContext(state, cfg, table, prep=prep, physics_fields=phys, diag=diag)
    assert chem_dms.requires(SimpleNamespace(dmsemis_opt=0)) == ()
    chem_dms.init(ctx)
    chem_dms.step(ctx, float(f["dt"]), 1)
    assert bool(cp.all(diag["dms_0"] == np.float32(2.5)))
    assert state.chem.dms_0_receipt["month"] == 7
    want = k3(f["chem_before"][:, :, :, 1])
    chem_dms.launch_dms(want, dms_0=diag["dms_0"], tsk=phys["tsk"], xland=phys["xland"],
                        u10=phys["u10"], v10=phys["v10"], u_phy=prep["u_phy"],
                        v_phy=prep["v_phy"], dz8w=prep["dz8w"], p8w=prep["p8w"],
                        dx=float(f["dx"]), dt=float(f["dt"]))
    np.testing.assert_array_equal(cp.asnumpy(getattr(state, row.state_attr)), cp.asnumpy(want))
    diag["dms_0"][...] = 7.0           # carried, not refilled (a restart's init)
    chem_dms.init(ctx)
    chem_dms.step(ctx, float(f["dt"]), 2)
    assert bool(cp.all(diag["dms_0"] == 7.0))
