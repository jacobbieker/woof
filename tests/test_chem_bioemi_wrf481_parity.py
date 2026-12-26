"""WRF-Chem's simple Guenther biogenic emissions (bio_emiss_opt = 1) against
WRF v4.8.1, word for word.

tools/chem_wrf471_oracle/bioemi/run_bioemi.F90 runs the unmodified
bio_emissions (chem/module_bioemi_simple.F, compiled whole) and
add_biogenics (chem/module_emissions_anthropogenics.F, compiled whole) on
25 x 8 columns.  Column i has USGS class i, so every class of the tables
and every branch of biogen and biosplit runs.  Five cases cover summer, the
season's two edges (julday 90 and 270 are summer) and winter (30 and 271),
each with its own step.  add_biogenics runs twice on the same e_bio.  Every
e_bio slot the RADM2 rows read must equal the Fortran's float32 word, and so
must every chem row after each add, the rows no biogenic touches included.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest

from conftest import requires_gpu
from woof.verify.chem_oracle import load

ROOT = Path(__file__).resolve().parents[1] / "tests/data/oracles/chem/bioemi"
#: Registry package radm2sorg (registry.chem:3930), after the index-1 dummy
#: (tools/chem_wrf471_oracle/bioemi/stub_bioemi.F90).
CHEM = ("so2,sulf,no2,no,o3,hno3,h2o2,ald,hcho,op1,op2,paa,ora1,ora2,nh3,n2o5,no3,"
        "pan,hc3,hc5,hc8,eth,co,ol2,olt,oli,tol,xyl,aco3,tpan,hono,hno4,ket,gly,mgly,"
        "dcb,onit,csl,iso,hcl,ho,ho2,so4aj,so4ai,nh4aj,nh4ai,no3aj,no3ai,naaj,naai,"
        "claj,clai,orgaro1j,orgaro1i,orgaro2j,orgaro2i,orgalk1j,orgalk1i,orgole1j,"
        "orgole1i,orgba1j,orgba1i,orgba2j,orgba2i,orgba3j,orgba3i,orgba4j,orgba4i,"
        "orgpaj,orgpai,ecj,eci,p25j,p25i,antha,seas,soila,nu0,ac0,corn").split(",")
CASES = (1, 2, 3, 4, 5)


def _index(name):
    """0-based position of ``name`` in the oracle's chem axis (p_name - 1)."""
    return CHEM.index(name) + 1


def _engine(a):
    """Fortran (i, k, j) -> WOOF (k, j, i)."""
    return np.ascontiguousarray(np.transpose(a, (1, 2, 0)), dtype=np.float32)


def _plane(a):
    """Fortran (i, j) -> WOOF (j, i)."""
    return np.ascontiguousarray(np.transpose(a, (1, 0)))


def test_fixture_checksums_and_coverage():
    for line in (ROOT / "oracle-sha256sums.txt").read_text().splitlines():
        digest, rel = line.split()
        assert hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() == digest, rel
    cases = load(ROOT)
    from woof.core.chem_bioemi import NLU, winter
    seasons = set()
    for c in CASES:
        case = cases[f"case{c}"]
        assert sorted(set(case["ivgtyp"].ravel())) == list(range(1, NLU + 1))
        assert (case["gsw"] == 0).any() and (case["gsw"] > 900).any()
        seasons.add(winter(int(case["julday"])))
    assert seasons == {True, False}
    assert [int(cases[f"case{c}"]["julday"]) for c in CASES] == [180, 30, 90, 270, 271]


def test_season_and_cadence_are_wrfs():
    from woof.core.chem_bioemi import bio_due, stepbioe, winter
    assert [winter(d) for d in (89, 90, 270, 271)] == [True, False, False, True]
    # chemics_init.F:642-647: max(nint(bioemdt*60./dt), 1), half away from 0.
    assert stepbioe(0.0, 60.0) == 1
    assert stepbioe(30.0, 60.0) == 30
    assert stepbioe(1.25, 60.0) == 1 and stepbioe(1.5, 60.0) == 2
    assert stepbioe(0.1, 60.0) == 1
    assert [bio_due(k, 2.0, 60.0) for k in (1, 2, 3, 4, 5)] == [True, True, False, True, False]


def test_the_season_day_is_chem_drivers_ijulian():
    """bio_emissions reads ifix(grid%julian): the current day of year from 0,
    advancing through the run (chem/chem_driver.F:349)."""
    from datetime import datetime
    from types import SimpleNamespace
    from woof.core.chem_bioemi import wrf_ijulian

    def ctx(start, secs):
        return SimpleNamespace(cfg=SimpleNamespace(start_time=start), state=SimpleNamespace(),
                               clock=SimpleNamespace(curr_secs=secs, julday=0, gmt=0.0))
    assert wrf_ijulian(ctx(datetime(2026, 1, 1, 0), 0.0)) == 0
    assert wrf_ijulian(ctx(datetime(2026, 3, 31, 18), 0.0)) == 89      # day 90, winter
    assert wrf_ijulian(ctx(datetime(2026, 3, 31, 18), 6 * 3600.0)) == 90  # next day: summer
    assert wrf_ijulian(ctx(datetime(2026, 6, 21, 12), 0.0)) == 171


def test_rows_are_the_add_biogenics_rows():
    from woof import chem_table
    from woof.core.chem_bioemi import KEY, ROWS
    for name in ("radm2", "radm2sorg"):
        table = chem_table.load_sets([name])
        assert sorted(r.name for r in table.rows_for(KEY)) == sorted(ROWS)
    for name in ("gocart_simple", "dust", "cams_aq", "smoke"):
        assert not chem_table.load_sets([name]).rows_for(KEY)


@requires_gpu
@pytest.mark.parametrize("case", CASES)
def test_biogenics_match_wrf_word_for_word(case):
    import cupy as cp
    from woof.core.chem_bioemi import ROWS, launch_bioemi

    data = load(ROOT)[f"case{case}"]
    chem_in = data["chem_in"]
    nx, nz, ny, _ = chem_in.shape
    rows = [cp.asarray(_engine(chem_in[..., _index(n)])) for n in ROWS]
    e_bio = cp.zeros((len(ROWS), ny, nx), dtype=cp.float32)
    t_phy, p_phy, dz8w = (_engine(data[k]) for k in ("t_phy", "p_phy", "dz8w"))
    kwargs = dict(t1=cp.asarray(t_phy[0]), p1=cp.asarray(p_phy[0]),
                  gsw=cp.asarray(_plane(data["gsw"]).astype(np.float32)),
                  ivgtyp=cp.asarray(_plane(data["ivgtyp"]).astype(np.int32)),
                  dz1=cp.asarray(dz8w[0]), julday=int(data["julday"]),
                  dtstep=float(np.float32(data["dtstep"])))
    launch_bioemi(rows, e_bio, compute=True, **kwargs)
    # e_bio(i, j, p_x - 1): the slot add_biogenics reads for row x.
    want = np.stack([_plane(data["e_bio"][:, :, _index(n) - 1]) for n in ROWS])
    got = cp.asnumpy(e_bio)
    assert np.array_equal(got.view(np.uint32), want.astype(np.float32).view(np.uint32)), \
        [ROWS[i] for i in range(len(ROWS)) if not np.array_equal(got[i], want[i])]
    for step, compute in (("chem_step1", None), ("chem_step2", False)):
        if compute is not None:
            launch_bioemi(rows, e_bio, compute=compute, **kwargs)
        for name, row in zip(ROWS, rows):
            expect = _engine(data[step][..., _index(name)])
            assert np.array_equal(cp.asnumpy(row).view(np.uint32), expect.view(np.uint32)), \
                (step, name)
    # Every other row of the package is untouched by add_biogenics (index 0
    # is WRF's dummy, which its CBMZ p_par line writes for RADM2).
    others = [n for n in CHEM if n not in ROWS]
    for name in others:
        assert np.array_equal(data["chem_step2"][..., _index(name)],
                              chem_in[..., _index(name)]), name
    # Levels above kts are untouched.
    assert np.array_equal(data["chem_step2"][:, 1:], chem_in[:, 1:])


@requires_gpu
def test_a_class_outside_the_tables_is_refused():
    import cupy as cp
    from woof.core.chem_bioemi import ROWS, launch_bioemi
    rows = [cp.zeros((2, 1, 2), dtype=cp.float32) for _ in ROWS]
    e_bio = cp.zeros((len(ROWS), 1, 2), dtype=cp.float32)
    plane = cp.full((1, 2), 290.0, dtype=cp.float32)
    with pytest.raises(ValueError, match="lake class 28"):
        launch_bioemi(rows, e_bio, t1=plane, p1=plane * 300, gsw=plane, dz1=plane,
                      ivgtyp=cp.asarray(np.array([[11, 28]], dtype=np.int32)),
                      julday=180, dtstep=60.0, compute=True)


@requires_gpu
@pytest.mark.parametrize("case", CASES)
def test_correct_mode_adds_ket_once_and_nothing_else_moves(case):
    """Finding FQ23 (``bioemi_ket_added_once``): every row but ket is WRF's
    word; ket is WRF's minus exactly one add of its biogenic flux, i.e. WRF's
    word is ``ket + e_bio(ket)*conv_rho`` on top of this port's, in binary32
    (add_biogenics :325 then :351-353)."""
    import cupy as cp
    from woof.core.chem_bioemi import ROWS, launch_bioemi

    data = load(ROOT)[f"case{case}"]
    chem_in = data["chem_in"]
    nx, nz, ny, _ = chem_in.shape
    rows = [cp.asarray(_engine(chem_in[..., _index(n)])) for n in ROWS]
    e_bio = cp.zeros((len(ROWS), ny, nx), dtype=cp.float32)
    t_phy, p_phy, dz8w = (_engine(data[k]) for k in ("t_phy", "p_phy", "dz8w"))
    dtstep = np.float32(data["dtstep"])
    kwargs = dict(t1=cp.asarray(t_phy[0]), p1=cp.asarray(p_phy[0]),
                  gsw=cp.asarray(_plane(data["gsw"]).astype(np.float32)),
                  ivgtyp=cp.asarray(_plane(data["ivgtyp"]).astype(np.int32)),
                  dz1=cp.asarray(dz8w[0]), julday=int(data["julday"]),
                  dtstep=float(dtstep), ket_once=True)
    conv_rho = dtstep / (dz8w[0] * np.float32(60.0))
    flux = _plane(data["e_bio"][:, :, _index("ket") - 1]).astype(np.float32) * conv_rho
    moved = 0
    for step, compute in (("chem_step1", True), ("chem_step2", False)):
        launch_bioemi(rows, e_bio, compute=compute, **kwargs)
        for name, row in zip(ROWS, rows):
            got = cp.asnumpy(row)
            wrf = _engine(data[step][..., _index(name)])
            if name != "ket":
                assert np.array_equal(got.view(np.uint32), wrf.view(np.uint32)), (step, name)
                continue
            # Above kts nothing is added.
            assert np.array_equal(got[1:].view(np.uint32), wrf[1:].view(np.uint32)), step
            assert np.array_equal((got[0] + flux).view(np.uint32), wrf[0].view(np.uint32)), step
            moved += int(np.count_nonzero(got[0] != wrf[0]))
        # The next add starts from WRF's state for every row, so each step's
        # difference is that step's one add.
        for i, name in enumerate(ROWS):
            rows[i][...] = cp.asarray(_engine(data[step][..., _index(name)]))
    assert moved > 0


def test_the_correction_reaches_the_launch_only_where_it_is_on():
    from dataclasses import replace

    from woof import correct_mode
    from woof.config import RunConfig
    from woof.quirk_corrections import run_reads

    base = RunConfig(nx=8, ny=8, nz=12, dx=3000.0, dy=3000.0, ztop=12000.0, dt=10.0,
                     run_seconds=60.0, chem_sets="radm2", bio_emiss_opt=1,
                     bl_pbl_physics=1, sf_sfclay_physics=1)
    assert base.bioemi_ket_added_once is correct_mode.CORRECT_KEYS_DEFAULT
    assert run_reads(base, "bioemi_ket_added_once") is True
    assert run_reads(replace(base, bioemi_ket_added_once=False), "bioemi_ket_added_once") is False
    exact = correct_mode.resolve("exact").settings
    assert exact["bioemi_ket_added_once"] is False
    assert run_reads(replace(base, **exact), "bioemi_ket_added_once") is False
    # Read only where the Guenther biogenics run.
    assert run_reads(replace(base, bio_emiss_opt=0), "bioemi_ket_added_once") is False
