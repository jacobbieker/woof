"""University of Cologne dust emission (dust_opt=4) against WRF v4.8.1, bit
for bit.

``tools/chem_wrf481_oracle/uoc/run_uoc_dust.F90`` drives the byte-unmodified
``uoc_dust_driver`` / ``qf03_driver`` / ``psd_create`` (chem/module_uoc_dust.F,
module_qf03.F, module_soilpsd.F) on a 40 x 2 patch: every soil texture 1-12
alone and mixed, a dominant category with no top-soil fraction and a cell with
no texture 1-12 at all (both diagnostics carried from the previous cell), zero,
dry, wet and > 1 soil moisture, vegetation cover up to the 0.95 cap, friction
velocities under and over threshold, no and tiny erodibility; dust_schme 1-3
crossed with sf_surface_physics 2 (Noah), 3 (RUC), 4 (Noah-MP) and 1 (the
driver's own thr), two consecutive steps each: 24 cases.  The port is the
``chem_dust_uoc`` kernel; every dust mixing ratio, EDUST accumulator and the
UST_T / ROUGH_COR / SMOIS_COR diagnostics must equal the Fortran's words.
"""
from pathlib import Path
import hashlib

import numpy as np
import pytest

from conftest import requires_gpu
from woof.core.chem_dust import uoc_air_dry_moisture, uoc_imod
from woof.verify.chem_oracle import load

ROOT = Path(__file__).resolve().parent / "data/oracles/chem/uoc_dust"


def test_fixture_pins():
    lines = (ROOT / "oracle-sha256sums.txt").read_text().splitlines()
    assert len(lines) == 24 * 27
    for line in lines:
        digest, name = line.split(maxsplit=1)
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, name


def test_air_dry_moisture_matches_wrf_drysmc():
    """The wr each land scheme hands qf03 is the DRYSMC the driver used."""
    seen = set()
    for f in load(ROOT).values():
        sf = int(f["sf_surface_physics"])
        assert np.array_equal(uoc_air_dry_moisture(sf), f["drysmc_used"]), sf
        seen.add(sf)
    assert seen == {1, 2, 3, 4}
    with pytest.raises(ValueError):
        uoc_air_dry_moisture(6)
    assert [uoc_imod(s) for s in (1, 2, 3, 0, 9)] == [1, 2, 3, 2, 2]


def test_recorded_case_coverage():
    cases = load(ROOT)
    assert len(cases) == 24
    for name, f in cases.items():
        if name.endswith("_step_2"):
            prev = cases[name[:-1] + "1"]
            assert np.array_equal(f["chem_before"], prev["chem_after"])
            assert np.array_equal(f["edust_before"], prev["edust_after"])
    f = cases["schme_2_sf_2_step_1"]
    after, before = f["chem_after"][:, 0, :, 1:6], f["chem_before"][:, 0, :, 1:6]
    moved = np.any(after != before, axis=-1)
    assert moved.sum() > 20 and (~moved).sum() > 10
    # the carried diagnostics are exercised: cells 20, 21 (dominant soil not
    # in 1-12 or absent) and 26 (no texture 1-12)
    assert f["smois_cor_after"][19, 0] == f["smois_cor_after"][18, 0]
    # the three schemes give different emissions
    a = [cases[f"schme_{m}_sf_2_step_1"]["edust_after"] for m in (1, 2, 3)]
    assert not np.array_equal(a[0], a[1]) and not np.array_equal(a[1], a[2])


@requires_gpu
@pytest.mark.gpu
def test_wrf_driver_parity():
    import cupy as cp
    from woof.core.chem_dust import launch_dust_uoc, uoc_psd_table

    table = uoc_psd_table()
    dev = lambda a, dt=np.float32: cp.asarray(np.ascontiguousarray(a, dtype=dt))
    checked = 0
    for name, f in sorted(load(ROOT).items()):
        species = [dev(f["chem_before"][:, :, :, 1 + n].transpose(1, 2, 0)) for n in range(5)]
        edust = [dev(f["edust_before"][:, 0, :, 1 + n].T) for n in range(5)]
        diag = {k: dev(f[k + "_before"].T) for k in ("ust_t", "rough_cor", "smois_cor")}
        flags = cp.zeros(diag["ust_t"].shape, cp.int32)
        launch_dust_uoc(
            species, edust,
            soilctop=dev(f["soil_top_cat"].transpose(1, 2, 0)),
            erod=dev(f["erod"].transpose(2, 1, 0)),
            smois=dev(f["smois_before"][:, 0, :].T), ust=dev(f["ust"].T),
            vegfra=dev(f["vegfra"].T), isltyp=dev(f["isltyp"].T, np.int32),
            rho_phy=dev(f["rho_phy"].transpose(1, 2, 0)),
            dz8w=dev(f["dz8w"].transpose(1, 2, 0)),
            ust_t=diag["ust_t"], rough_cor=diag["rough_cor"],
            smois_cor=diag["smois_cor"], set_flags=flags, table=table,
            wr=uoc_air_dry_moisture(int(f["sf_surface_physics"])),
            imod=int(f["imod"]), dt=float(f["dt"]), g=float(f["g"]))
        for n in range(5):
            want = f["chem_after"][:, :, :, 1 + n].transpose(1, 2, 0)
            np.testing.assert_array_equal(cp.asnumpy(species[n]).view(np.uint32),
                                          np.ascontiguousarray(want).view(np.uint32), err_msg=f"{name} dust_{n+1}")
            want = f["edust_after"][:, 0, :, 1 + n].T
            np.testing.assert_array_equal(cp.asnumpy(edust[n]).view(np.uint32),
                                          np.ascontiguousarray(want).view(np.uint32), err_msg=f"{name} edust{n+1}")
        for k in diag:
            np.testing.assert_array_equal(cp.asnumpy(diag[k]).view(np.uint32),
                                          np.ascontiguousarray(f[k + "_after"].T).view(np.uint32), err_msg=f"{name} {k}")
        checked += 1
    assert checked == 24


@requires_gpu
@pytest.mark.gpu
def test_the_dust_process_runs_the_scheme_as_wrf():
    """emission.dust under dust_opt = 4 (init and step through the chem
    context, statics from the process arrays) gives the oracle's words."""
    from types import SimpleNamespace

    import cupy as cp
    from woof.chem_table import chem_names, load_sets
    from woof.core import chem_dust
    from woof.core.chem_context import ChemContext

    f = load(ROOT)["schme_3_sf_3_step_1"]
    table = load_sets(chem_names("gocart_simple"), ())
    rows = chem_dust.rows(table)
    T = lambda a: cp.asarray(np.ascontiguousarray(a, dtype=np.float32))
    state = SimpleNamespace(chem=SimpleNamespace())
    for n, r in enumerate(rows):
        setattr(state, r.state_attr, T(f["chem_before"][:, :, :, 1 + n].transpose(1, 2, 0)))
    ny, nx = f["ust"].T.shape
    diag = {"edust": T(np.stack([f["edust_before"][:, 0, :, 1 + n].T for n in range(5)])),
            "dust_statics_ready": cp.ones((ny, nx), cp.float32)}
    for k in (1, 2, 3):
        diag[f"dust_erod_{k}"] = T(f["erod"][:, :, k - 1].T)
    for k in range(1, 13):
        diag[f"dust_soilctop_{k}"] = T(f["soil_top_cat"][:, k - 1, :].T)
    for k in ("ust_t", "rough_cor", "smois_cor"):
        diag["uoc_" + k] = T(f[k + "_before"].T)
    prep = {"rho": T(f["rho_phy"].transpose(1, 2, 0)), "dz8w": T(f["dz8w"].transpose(1, 2, 0))}
    phys = {"smois": T(f["smois_before"].transpose(1, 2, 0)), "ust": T(f["ust"].T),
            "vegfra": T(f["vegfra"].T), "isltyp": cp.asarray(f["isltyp"].T.astype(np.int32))}
    cfg = SimpleNamespace(dust_opt=4, dust_schme=3, sf_surface_physics=3)
    ctx = ChemContext(state, cfg, table, prep=prep, physics_fields=phys, diag=diag)
    chem_dust.init(ctx)
    chem_dust.step(ctx, float(f["dt"]), 1)
    for n, r in enumerate(rows):
        want = np.ascontiguousarray(f["chem_after"][:, :, :, 1 + n].transpose(1, 2, 0))
        np.testing.assert_array_equal(cp.asnumpy(getattr(state, r.state_attr)).view(np.uint32),
                                      want.view(np.uint32))
    np.testing.assert_array_equal(cp.asnumpy(diag["uoc_smois_cor"]).view(np.uint32),
                                  np.ascontiguousarray(f["smois_cor_after"].T).view(np.uint32))
