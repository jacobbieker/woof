"""WRF-Chem's subgrid convective transport of the chem species (chem_conv_tr =
1, grelldrvct) against WRF v4.8.1, word for word.

tools/chem_wrf471_oracle/ctrans/run_ctrans.F90 calls the unmodified
grelldrvct (chem/module_ctrans_grell.F and phys/module_cu_gd.F, compiled
whole at -O0) as chem_driver does, once per package (radm2, radm2sorg,
gocart_simple, dust), on 32 columns of 36 levels: conditionally unstable
soundings under a drawn convective rain, every eighth column dry and every
fifth without rain.  Each package's chem is graded after the call with
conv_tr_wetscav = 0 and with conv_tr_wetscav = 1: every species, every
level, every column, as float32 words.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import requires_gpu
from woof.verify.chem_oracle import load

ROOT = Path(__file__).resolve().parents[1] / "tests/data/oracles/chem/ctrans"
PACKAGES = {"radm2": 1, "radm2sorg": 2, "gocart_simple": 300, "dust": 401}


def _engine(a):
    """Fortran (i, k, j) -> WOOF (k, j, i), mass levels only."""
    return np.ascontiguousarray(np.transpose(a, (1, 2, 0)), dtype=np.float32)


def _plane(a):
    return np.ascontiguousarray(np.transpose(a, (1, 0)), dtype=np.float32)


def test_fixture_checksums_and_coverage():
    for line in (ROOT / "oracle-sha256sums.txt").read_text().splitlines():
        digest, rel = line.split()
        assert hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() == digest, rel
    cases = load(ROOT)
    assert sorted(cases) == sorted(PACKAGES)
    for name, case in cases.items():
        changed = (case["chem_ws1"] != case["chem_in"]).any(axis=(1, 2, 3))
        # Convection in some columns, none in the dry or rainless ones.
        assert changed.sum() >= 8, name
        assert not changed[(case["raincv"][:, 0] == 0)].any(), name
        assert not changed[7::8].any(), name
        # Wet scavenging changes the result wherever there is convection.
        assert ((case["chem_ws0"] != case["chem_ws1"]).any(axis=(1, 2, 3))
                == changed).all(), name


def test_package_species_are_wrfs():
    from woof import chem_table
    from woof.core.chem_ctrans import KEY, PACKAGES as WRF
    for name, opt in PACKAGES.items():
        table = chem_table.load_sets([name])
        rows = {r.name for r in table.rows_for(KEY)}
        assert rows == {r.name for r in table.transported}, name
        assert rows == set(WRF[opt][1]), name
    for name in ("smoke", "gocart_primary", "cams_aq", "tracer_test"):
        assert not chem_table.load_sets([name]).rows_for(KEY), name


def test_aq_gas_ratio_rules():
    from woof.core.chem_ctrans import aq_table
    rows = [SimpleNamespace(name=n) for n in
            ("so2", "sulf", "dms", "msa", "p25", "bc1", "bc2", "oc2", "seas_3", "p10")]
    mode, params = aq_table(rows, 300)
    assert mode.tolist() == [1, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    assert params[:, 0].tolist() == [np.float32(1.2), 1.0, 0.0, 0.0, 0.5, 0.0,
                                     np.float32(0.8), np.float32(0.8), 1.0, 0.5]
    mode, params = aq_table([SimpleNamespace(name=n) for n in
                             ("hno3", "ho2", "so4aj", "so4ai", "nu0")], 2)
    assert mode.tolist() == [1, 0, 0, 0, 0]
    assert params[:, 0].tolist() == [np.float32(2.6e6), 0.0, 1.0, 0.5, 0.5]
    with pytest.raises(ValueError, match="not a species"):
        aq_table([SimpleNamespace(name="smoke")], 300)


@requires_gpu
@pytest.mark.parametrize("package", sorted(PACKAGES))
@pytest.mark.parametrize("wetscav", [0, 1])
def test_transport_matches_wrf_word_for_word(package, wetscav):
    import cupy as cp
    from woof.core.chem_ctrans import PACKAGES as WRF, aq_table, launch_ctrans

    data = load(ROOT)[package]
    opt = PACKAGES[package]
    species = WRF[opt][1]
    chem_in = data["chem_in"]
    nx, nk, ny, nchem = chem_in.shape
    assert nchem == len(species) + 1
    nz = nk - 1
    met = {k: cp.asarray(_engine(data[k][:, :nz])) for k in
           ("t_phy", "p_phy", "qv", "u_phy", "v_phy")}
    z1 = cp.asarray(_plane(data["z_at_w"][:, 0, :]))
    raincv = cp.asarray(_plane(data["raincv"]))
    rows = [cp.asarray(_engine(chem_in[:, :nz, :, n + 1])) for n in range(len(species))]
    mode, params = aq_table([SimpleNamespace(name=n) for n in species], opt)
    launch_ctrans(rows, z1=z1, raincv=raincv, dt=float(data["dt"]), wetscav=wetscav,
                  aq_mode=mode, aq_params=params, tile=13, **met)
    want = data[f"chem_ws{wetscav}"]
    bad = []
    for n, (name, row) in enumerate(zip(species, rows)):
        expect = _engine(want[:, :nz, :, n + 1])
        got = cp.asnumpy(row)
        if not np.array_equal(got.view(np.uint32), expect.view(np.uint32)):
            bad.append((name, int((got.view(np.uint32) != expect.view(np.uint32)).sum())))
    assert not bad, bad
