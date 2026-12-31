"""The IFS gravity-wave drag oracle fixtures (tools/ifs_gwd_oracle): sha256, shapes and coverage.

The words WOOF's port of OpenIFS CY48R1.1 GWDRAG (Lott-Miller subgrid orography) and GWDRAG_WMS
(non-orographic) is graded against.  Checked here: each grid's .npz matches the manifest's sha256,
the arrays have the column shapes, and the drawn columns reach every regime the port must hold
(wave drag, low-level blocking, undragged columns, non-orographic drag on and off by grid length).
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

DATA = Path(__file__).resolve().parents[1] / "tests" / "data" / "ifs_gwd_oracle"
MANIFEST = json.loads((DATA / "manifest.json").read_text())
GRIDS = {"L137.npz": 137, "L69.npz": 69}


@pytest.mark.parametrize("name", sorted(GRIDS))
def test_each_grid_matches_its_recorded_sha256(name):
    assert hashlib.sha256((DATA / name).read_bytes()).hexdigest() == MANIFEST["sha256"][name]


@pytest.mark.parametrize("name,nlev", sorted(GRIDS.items()))
def test_shapes_and_regimes(name, nlev):
    with np.load(DATA / name, allow_pickle=False) as d:
        ncol = d["in_hstd"].size
        assert d["in_vah"].shape == d["in_vbh"].shape == (nlev + 1,)
        for k in ("ap", "geo", "t", "u", "v"):
            assert d["in_" + k].shape == (nlev, ncol)
        assert d["in_aph"].shape == (nlev + 1, ncol)
        for k in ("soteu", "sotev", "sobeta", "tenu", "tenv"):
            assert d["out_" + k].shape == (nlev, ncol) and d["out_" + k].dtype == np.float64
        for k in ("fluxu", "fluxv"):
            assert d["out_" + k].shape == (nlev + 1, ncol)
        assert all(np.all(np.isfinite(d[k])) for k in d.files)
        sso = np.abs(d["out_soteu"]).max(axis=0) > 0
        blocked = d["out_sobeta"].max(axis=0) > 0
        nonoro = np.abs(d["out_tenu"]).max(axis=0) > 0
        assert 0 < sso.sum() < ncol and 0 < blocked.sum() < ncol and 0 < nonoro.sum() < ncol
        dx = 2 * 6371229.0 * np.sqrt(np.pi * d["in_gaw"])
        assert not nonoro[dx < 3.5e3].any() and nonoro[dx > 30e3].all()
        assert 1 <= d["out_ngwdtop"][0] < d["out_nlaunch"][0] < d["out_nktopg"][0] <= nlev
