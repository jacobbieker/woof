"""WRF-Chem's MEGAN v2.04 biogenic emissions (bio_emiss_opt = 3) against WRF
v4.8.1, word for word.

tools/chem_wrf481_oracle/megan/run_megan.F90 runs the unmodified
bio_emissions_megan2 (chem/module_bioemi_megan2.F with module_data_megan2.F
and module_data_mgn2mech.F, compiled whole) and add_biogenics
(chem/module_emissions_anthropogenics.F, compiled whole) for RADM2SORG on 24
x 10 columns in six cases (every month boundary kind, January's previous
month December, hours before and after midnight, every leaf-age branch, the
315 K clamp).  add_biogenics runs twice on the same e_bio.  Every e_bio slot
and every touched chem word after each add must equal the Fortran's binary32
word; the oracle itself checks that nothing else changed.
"""
from __future__ import annotations

import hashlib
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import requires_gpu
from woof.verify.chem_oracle import load

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / "tests/data/oracles/chem/megan"
CASES = (1, 2, 3, 4, 5, 6)


def _plane(a):
    """Fortran (i, j) -> WOOF (j, i)."""
    return np.ascontiguousarray(np.transpose(a, (1, 0)), dtype=np.float32)


def _months(a):
    """Fortran (i, j, month) -> WOOF (month, j, i)."""
    return np.ascontiguousarray(np.transpose(a, (2, 1, 0)), dtype=np.float32)


def test_fixture_checksums_and_coverage():
    for line in (ROOT / "oracle-sha256sums.txt").read_text().splitlines():
        digest, rel = line.split()
        assert hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() == digest, rel
    cases = load(ROOT)
    from woof.core.chem_megan import ROWS
    months = set()
    for c in CASES:
        case = cases[f"case{c}"]
        assert int(case["ebio_rest_zero"]) == 1
        assert int(case["upper_unchanged"]) == 1 and int(case["rest_unchanged"]) == 1
        assert (case["t2"] > 315).any() and (case["t2"] < 200).any()
        assert (case["e_bio"] != 0).any(axis=(0, 1)).all()
        months.add(int(case["month"]))
        # rows: the chem index of each stored slot, in ROWS order.
        assert case["rows"].shape == (len(ROWS),)
    assert 1 in months and 12 in months


def test_tables_module_is_the_oracles_words():
    subprocess.run([sys.executable, str(REPO / "tools/chem_wrf481_oracle/megan/make_tables.py"),
                    "--check"], check=True)


def test_folded_constants_and_clock_are_gfortrans():
    from woof.core.chem_megan import current_month, folded_constants, previous_month, tmidh
    k = folded_constants()
    # gfortran's folded words (-fdump-tree-original of the oracle build).
    assert k.view(np.uint32).tolist() == np.array(
        [1.74532793462276458740234375e-2, 6.28318023681640625, 6.28,
         2.383, -0.39775621891021728515625], dtype=np.float32).view(np.uint32).tolist()
    assert previous_month(1) == 12 and previous_month(7) == 6
    # Start of the run, 0Z: xtime = dtstep/120 min, so the midpoint hour.
    assert tmidh(0.0, 0.0, 60.0) == np.float32(0.5) / np.float32(60.0)

    def ctx(start, secs):
        return SimpleNamespace(cfg=SimpleNamespace(start_time=start), state=SimpleNamespace(),
                               clock=SimpleNamespace(curr_secs=secs, julday=0, gmt=0.0))
    assert current_month(ctx(datetime(2026, 1, 31, 23), 3600.0)) == 2


def test_rows_are_the_if_chain_rows():
    from woof import chem_table
    from woof.core.chem_megan import KEY, ROWS, conversion_entries
    for name in ("radm2", "radm2sorg"):
        table = chem_table.load_sets([name])
        assert sorted(r.name for r in table.rows_for(KEY)) == sorted(ROWS)
    for name in ("gocart_simple", "dust", "cams_aq", "smoke"):
        assert not chem_table.load_sets([name]).rows_for(KEY)
    # Every slot receives at least one conversion entry.
    assert {slot for slot, _, _ in conversion_entries()} == set(range(len(ROWS)))


@requires_gpu
@pytest.mark.parametrize("case", CASES)
def test_megan_matches_wrf_word_for_word(case):
    import cupy as cp
    from woof.core.chem_megan import ROWS, launch_megan, tmidh

    data = load(ROOT)[f"case{case}"]
    chem_in = data["chem_in"]                      # (nx, ny, 15), level kts
    nx, ny, nslot = chem_in.shape
    assert nslot == len(ROWS)
    rows = [cp.asarray(_plane(chem_in[..., s])[None]) for s in range(nslot)]
    e_bio = cp.full((nslot, ny, nx), np.nan, dtype=cp.float32)
    inputs = {"isop": cp.asarray(_plane(data["msebio_isop"])),
              "pftp": cp.asarray(np.stack([_plane(data[f"pftp_{k}"])
                                           for k in ("bt", "nt", "sb", "hb")])),
              "mlai": cp.asarray(_months(data["mlai"])),
              "mtsa": cp.asarray(_months(data["mtsa"])),
              "mswdown": cp.asarray(_months(data["mswdown"]))}
    dtstep = float(np.float32(data["dtstep"]))
    kwargs = dict(inputs=inputs, month=int(data["month"]),
                  t2=cp.asarray(_plane(data["t2"])),
                  swdown=cp.asarray(_plane(data["swdown"])),
                  rho1=cp.asarray(_plane(data["rho_phy"])),
                  dz1=cp.asarray(_plane(data["dz8w"])),
                  xlat=cp.asarray(_plane(data["xlat"])),
                  xlong=cp.asarray(_plane(data["xlong"])),
                  julday=int(data["julday"]),
                  tmidh_hours=tmidh(float(data["curr_secs"]), float(data["gmt"]), dtstep),
                  dtstep=dtstep)
    launch_megan(rows, e_bio, compute=True, **kwargs)
    want = np.stack([_plane(data["e_bio"][..., s]) for s in range(nslot)])
    got = cp.asnumpy(e_bio)
    bad = [ROWS[s] for s in range(nslot)
           if not np.array_equal(got[s].view(np.uint32), want[s].view(np.uint32))]
    assert not bad, bad
    for step, compute in (("chem_step1", None), ("chem_step2", False)):
        if compute is not None:
            launch_megan(rows, e_bio, compute=compute, **kwargs)
        for s, row in enumerate(rows):
            expect = _plane(data[step][..., s])
            assert np.array_equal(cp.asnumpy(row)[0].view(np.uint32),
                                  expect.view(np.uint32)), (step, ROWS[s])


def test_input_file_is_read_and_refused_by_name(tmp_path):
    from netCDF4 import Dataset
    from woof.core.chem_megan import MeganInputError, read_input

    path = tmp_path / "wrfbiochemi_d01"
    ny, nx = 3, 4
    with Dataset(path, "w") as ds:
        ds.createDimension("Time", None)
        ds.createDimension("months", 12)
        ds.createDimension("south_north", ny)
        ds.createDimension("west_east", nx)
        for i, name in enumerate(("MSEBIO_ISOP", "PFTP_BT", "PFTP_NT", "PFTP_SB", "PFTP_HB")):
            ds.createVariable(name, "f4", ("Time", "south_north", "west_east"))[0] = i + 1
        for i, name in enumerate(("MLAI", "MTSA", "MSWDOWN")):
            v = ds.createVariable(name, "f4", ("Time", "months", "south_north", "west_east"))
            v[0] = np.arange(12, dtype=np.float32)[:, None, None] + 100 * i
    got = read_input(path, ny, nx)
    assert got["isop"].shape == (ny, nx) and (got["isop"] == 1).all()
    assert got["pftp"].shape == (4, ny, nx) and got["pftp"][3, 0, 0] == 5
    assert got["mtsa"].shape == (12, ny, nx) and got["mtsa"][11, 2, 3] == 111
    with pytest.raises(MeganInputError, match="another domain"):
        read_input(path, ny + 1, nx)
    with pytest.raises(MeganInputError, match="does not exist"):
        read_input(tmp_path / "absent", ny, nx)


def test_config_admits_megan_only_with_its_input():
    from dataclasses import replace
    from woof.config import ConfigurationRefused, RunConfig, validate_chem_config

    base = RunConfig(nx=12, ny=10, nz=6, dx=3000.0, dy=3000.0, ztop=12000.0,
                     dt=18.0, run_seconds=60.0, chem_sets="radm2", chem_conv_tr=0, bl_pbl_physics=1,
                     bio_emiss_opt=3)
    with pytest.raises(ConfigurationRefused, match="bio_emiss_input"):
        validate_chem_config(base)
    validate_chem_config(replace(base, bio_emiss_input="/data/wrfbiochemi_d01"))
    with pytest.raises(ConfigurationRefused, match="read only by bio_emiss_opt"):
        validate_chem_config(replace(base, bio_emiss_opt=1,
                                     bio_emiss_input="/data/wrfbiochemi_d01"))
    with pytest.raises(ConfigurationRefused, match="MEGAN-CLM"):
        validate_chem_config(replace(base, bio_emiss_opt=4))


def test_hex_route_refuses_megan_by_name():
    from woof.hex.chem_wrf import knobs
    with pytest.raises(ValueError, match="MPAS mesh"):
        knobs({"chem_sets": "radm2", "chem_conv_tr": 0, "bio_emiss_opt": 3})
    assert knobs({"chem_sets": "radm2", "chem_conv_tr": 0, "bio_emiss_opt": 1})["bio_emiss_opt"] == 1


def test_beis_is_refused_by_name_without_its_opt_in(monkeypatch):
    from woof.config import ConfigurationRefused, RunConfig, validate_chem_config

    monkeypatch.delenv("WOOF_ENABLE_WRFCHEM_PNNL", raising=False)
    base = RunConfig(nx=12, ny=10, nz=6, dx=3000.0, dy=3000.0, ztop=12000.0, dt=18.0, run_seconds=60.0,
                     chem_sets="radm2", chem_conv_tr=0, bl_pbl_physics=1, bio_emiss_opt=2,
                     bio_emiss_input="/data/wrfbiochemi_d01")
    with pytest.raises(ConfigurationRefused, match="optional WRF-Chem package"):
        validate_chem_config(base)
