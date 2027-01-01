"""The IFS vertical-diffusion oracle fixtures (tools/ifs_vdf_oracle): sha256, shapes and coverage.

The words WOOF's port of OpenIFS CY48R1.1 VDFMAIN (the IFS EDMF turbulent diffusion) is graded against:
VDFMAIN's arguments at entry and exit, the surface seam SURFEXCDRIVER hands it and the fields after each
of its sections, recorded in the SCM with the IFS flux boundary condition.  Checked here: each grid's .npz
matches the manifest's sha256, the arrays have the column shapes, and the columns reach every regime a
port must hold (the four boundary-layer types, the EDMF updraft, turbulent orographic form drag on land
columns, subgrid-orography drag coefficients, stable columns without a plume).
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

DATA = Path(__file__).resolve().parents[1] / "tests" / "data" / "ifs_vdf_oracle"
MANIFEST = json.loads((DATA / "manifest.json").read_text())
GRIDS = {"L137.npz": 137, "L91.npz": 91}


@pytest.mark.parametrize("name", sorted(GRIDS))
def test_each_grid_matches_its_recorded_sha256(name):
    assert hashlib.sha256((DATA / name).read_bytes()).hexdigest() == MANIFEST["sha256"][name]


@pytest.mark.parametrize("name,nlev", sorted(GRIDS.items()))
def test_shapes_and_flux_boundary_condition(name, nlev):
    with np.load(DATA / name, allow_pickle=False) as d:
        ncol = d["meta.case"].size
        assert (d["in.KLEV"] == nlev).all() and (d["in.KLON"] == 1).all()
        assert d["grid.vah"].shape == d["grid.vbh"].shape == (nlev + 1,)
        for k in ("in.PTM1", "in.PQM1", "in.PUM1", "in.PVM1", "in.PGEOM1", "in.PAPM1", "out.PTE", "out.PQE",
                  "out.PVOM", "out.PVOL", "excu.PKH", "excu.PKM", "excu.ZCFM", "excu.ZCFH", "tofd.ZTOFDC"):
            assert d[k].shape == (nlev, ncol) and d[k].dtype == np.float64, k
        for k in ("in.PAPHM1", "in.PGEOH", "plume.ZMFLX", "out.PDIFTS", "out.PDIFTQ", "out.PSTRTU"):
            assert d[k].shape == (nlev + 1, ncol), k
        assert d["sfc.ZCFHTI"].shape == (9, ncol)
        # VDFMAIN never sets these: PEVAPMU at entry, and the lowest level of ZCFH (snan, the surface goes
        # through the tiles) and of PKM (the caller's memory; generate.py records NaN)
        unset = {"in.PEVAPMU"}
        lowest = {"excu.ZCFH", "excu.PKM", "out.PKM"}
        for k in d.files:
            if d[k].dtype == np.float64 and k not in unset:
                assert np.isfinite(d[k][:-1] if k in lowest else d[k]).all(), k
        assert all(np.isnan(d[k][-1]).all() for k in lowest)
        assert (d["setup.LLSFCFLX"] == 1).all() and (d["setup.LWDS"] == 0).all()
        assert (d["setup.RVDIFTS"] == 1.5).all()
        # the flux boundary condition: kinematic heat flux from the external flux (VDFMAIN 5.4)
        rho = d["in.PAPHM1"][-1] / (287.0597 * d["in.PTM1"][-1] * (1 + 0.608 * d["in.PQM1"][-1]))
        assert np.allclose(d["flx.ZKHFL"] * rho * 1004.709,  # RVTMP2 = 0 in the IFS
                           d["setup.ZEXTSHF"], rtol=1e-3, atol=1e-9)


def test_regimes_covered():
    types, plume, tofd, sso = set(), 0, 0, 0
    for name in GRIDS:
        with np.load(DATA / name, allow_pickle=False) as d:
            types |= set(d["excu.KPBLTYPE"].tolist())
            plume += int((d["plume.ZMFLX"].max(axis=0) > 0).sum())
            tofd += int((np.abs(d["tofd.ZTOFDC"]).max(axis=0) > 0).sum())
            sso += int((np.abs(d["in.PSOBETA"]).max(axis=0) > 0).sum())
            stable = d["excu.KPBLTYPE"] == 0
            assert not (d["plume.ZMFLX"].max(axis=0)[stable] > 0).any()
    assert types == {0, 1, 2, 3}
    assert plume >= 8 and tofd >= 4 and sso >= 1
