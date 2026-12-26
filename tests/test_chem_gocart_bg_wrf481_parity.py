"""WRF-Chem's own GOCART background oxidant file, read as WRF v4.8.1 reads it.

wrf-gocart-bg is an opt-in alternative to cams-oxidants for backg_oh,
backg_h2o2 and backg_no3: prep_chem_sources' -gocartBG.bin carried onto the
run's levels as chem/convert_emiss.F does (word for word against the oracle
in tests/data/oracles/chem/gocart_bg), or convert_emiss's
wrfchemi_gocart_bg_d01 copied as real.exe copies it.  Host only.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from woof import chem_gocart_bg as bg
from woof.chem_table import load_sets
from woof.core import chem_sulfur

ORACLE = Path(__file__).parent / "data" / "oracles" / "chem" / "gocart_bg"
CASES = ("case1", "case2", "case3")
OUTPUTS = {"OH": "backg_oh", "H2O2": "backg_h2o2", "NO3": "backg_no3"}


def _case(name):
    case = ORACLE / name
    ide, jde, kde, p_top, p00 = case.joinpath("dims.txt").read_text().split()
    nx, ny, nz = int(ide) - 1, int(jde) - 1, int(kde) - 1
    return SimpleNamespace(
        dir=case, nx=nx, ny=ny, nz=nz, p_top=float(p_top), p00=float(p00),
        ht=np.fromfile(case / "ht.f32", np.float32).reshape(ny, nx),
        znu=np.fromfile(case / "znu.f32", np.float32),
        want={key: np.fromfile(case / f"{stem}.f32", np.float32).reshape(nz, ny, nx)
              for key, stem in OUTPUTS.items()},
        pb=np.fromfile(case / "pb.f32", np.float32).reshape(nz, ny, nx))


def _words(a):
    return np.asarray(a, np.float32).view(np.uint32)


def test_fixture_digests():
    for line in (ORACLE / "oracle-sha256sums.txt").read_text().splitlines():
        digest, rel = line.split()
        assert hashlib.sha256((ORACLE / rel).read_bytes()).hexdigest() == digest, rel


@pytest.mark.parametrize("name", CASES)
def test_convert_emiss_levels_match_wrf481_word_for_word(name):
    case = _case(name)
    native = bg.read_prep_chem(case.dir / "wrf_gocart_backg", case.nx, case.ny)
    assert native["byte_order"] == "big"
    fields, pb = bg.convert_emiss_levels(native, case.ht, case.znu, case.p_top,
                                         p00=case.p00)
    assert np.array_equal(_words(pb), _words(case.pb))
    for key, want in case.want.items():
        assert np.array_equal(_words(fields[key]), _words(want)), key


def _little_endian(blob: bytes) -> bytes:
    out, at = [], 0
    while at < len(blob):
        n = int(np.frombuffer(blob, ">i4", 1, at)[0])
        body = np.frombuffer(blob, ">f4", n // 4, at + 4).astype("<f4").tobytes()
        marker = np.asarray([n], "<i4").tobytes()
        out.append(marker + body + marker)
        at += n + 8
    return b"".join(out)


def test_little_endian_file_reads_the_same(tmp_path):
    case = _case("case1")
    path = tmp_path / "wrf_gocart_backg"
    path.write_bytes(_little_endian((case.dir / "wrf_gocart_backg").read_bytes()))
    fields, receipt = bg.oxidant_fields(path, ht=case.ht, znu=case.znu,
                                        p_top=case.p_top, nz=case.nz)
    assert receipt["byte_order"] == "little"
    for key, want in case.want.items():
        assert np.array_equal(_words(fields[key]), _words(want))


def test_file_for_another_domain_is_refused():
    case = _case("case1")
    with pytest.raises(bg.GocartBgError, match="another domain"):
        bg.read_prep_chem(case.dir / "wrf_gocart_backg", case.nx + 1, case.ny)


def test_target_above_gocart_level_54_is_refused():
    case = _case("case1")
    native = bg.read_prep_chem(case.dir / "wrf_gocart_backg", case.nx, case.ny)
    # GOCART levels that stop at about 500 hPa leave the upper model levels
    # with no bracket in convert_emiss.F.
    native["lev"] = np.geomspace(0.99, 0.5, bg.IKLEV).astype(np.float32)
    with pytest.raises(bg.GocartBgError, match="stale"):
        bg.convert_emiss_levels(native, case.ht, case.znu, case.p_top,
                                p00=case.p00)


def _write_wrfchemi(path, fields):
    from netCDF4 import Dataset
    nz, ny, nx = next(iter(fields.values())).shape
    with Dataset(path, "w") as ds:
        ds.createDimension("Time", None)
        ds.createDimension("bottom_top", nz)
        ds.createDimension("south_north", ny)
        ds.createDimension("west_east", nx)
        for key, values in fields.items():
            var = ds.createVariable(f"BACKG_{key}", "f4",
                                    ("Time", "bottom_top", "south_north", "west_east"))
            var[0] = values


def test_wrfchemi_gocart_bg_is_copied_as_real_exe_reads_it(tmp_path):
    case = _case("case2")
    path = tmp_path / "wrfchemi_gocart_bg_d01"
    _write_wrfchemi(path, case.want)
    fields, receipt = bg.oxidant_fields(path, ht=case.ht, znu=case.znu,
                                        p_top=case.p_top, nz=case.nz)
    assert "real.exe" in receipt["operator"]
    for key, want in case.want.items():
        assert np.array_equal(_words(fields[key]), _words(want))
    with pytest.raises(bg.GocartBgError, match="another domain"):
        bg.read_wrfchemi(path, case.nz + 1, case.ny, case.nx)


def test_find_file_refuses_none_and_two(tmp_path):
    with pytest.raises(bg.GocartBgError, match="does not ship or download"):
        bg.find_file(tmp_path)
    (tmp_path / "wrf_gocart_backg").write_bytes(b"x")
    assert bg.find_file(tmp_path).name == "wrf_gocart_backg"
    (tmp_path / "run-T-2024-07-01-000000-g1-gocartBG.bin").write_bytes(b"x")
    with pytest.raises(bg.GocartBgError, match="keep exactly one"):
        bg.find_file(tmp_path)


def test_log10f_array_is_glibc_log10f():
    from woof.core.noahmp_libm import log10f, log10f_array
    rng = np.random.default_rng(3)
    x = np.concatenate([rng.uniform(1e-6, 2e3, 20000).astype(np.float32),
                        np.asarray([1.0, 10.0, 1e-40, 0.0], np.float32)])
    want = np.asarray([log10f(v) for v in x], np.float32)
    assert np.array_equal(_words(log10f_array(x)), _words(want))


def _door_cfg(sets, sources):
    from woof.config import RunConfig
    return RunConfig(nx=12, ny=10, nz=49, dx=3000.0, dy=3000.0,
                     ztop=20000.0, dt=18.0, run_seconds=3600.0,
                     chem_sets=sets, chem_sources=sources,
                     bl_pbl_physics=1, sf_sfclay_physics=1,
                     sf_surface_physics=2, chem_conv_tr=0)


@pytest.mark.parametrize("sets", ["gocart_lite", "gocart_simple"])
def test_opt_in_passes_the_door_and_cams_stays_the_default(sets):
    from woof.config import validate_chem_config
    from woof.namelist_chem import _sources_for
    validate_chem_config(_door_cfg(sets, bg.SOURCE))
    assert chem_sulfur.refusal(SimpleNamespace(chem_sets=sets,
                                               chem_sources=bg.SOURCE)) is None
    table = load_sets((sets,), (bg.SOURCE,))
    _species, oxidants = chem_sulfur._roles(table)
    for row in oxidants.values():
        assert row.boundary[0]["source"] == "cams-oxidants"
        assert row.boundary[1]["source"] == bg.SOURCE
    assert "cams-oxidants" in _sources_for(sets, {})
    assert bg.SOURCE not in _sources_for(sets, {})


def test_both_oxidant_sources_are_refused():
    from woof.config import validate_chem_config
    with pytest.raises(ValueError, match="not both"):
        validate_chem_config(_door_cfg("gocart_simple", f"cams-oxidants,{bg.SOURCE}"))


def test_hex_refuses_the_wrf_grid_file_by_name():
    from woof.hex import chem_wrf
    for sources in ((bg.SOURCE,), ("cams-oxidants", bg.SOURCE)):
        table = load_sets(("gocart_simple",), sources)
        with pytest.raises(ValueError, match="hex mesh"):
            chem_wrf._prescribed_source(table, table.prescribed[0])
    table = load_sets(("gocart_simple",), ("cams-oxidants",))
    assert chem_wrf._prescribed_source(table, table.prescribed[0]).name == "cams-oxidants"


def check_start_frame_fill(tmp_path, monkeypatch, xp):
    """The start frame fills the three rows; a boundary frame fills none.
    ``xp`` is the state's array module (the GPU twin passes CuPy)."""
    from woof.chem_source_init import fill_boundary_sources
    case = _case("case3")
    directory = tmp_path / bg.SOURCE
    directory.mkdir()
    (directory / "wrf_gocart_backg").write_bytes(
        (case.dir / "wrf_gocart_backg").read_bytes())
    monkeypatch.setenv("WOOF_CHEM_SOURCE_CACHE", str(tmp_path))
    table = load_sets(("gocart_lite",), (bg.SOURCE,))
    _species, oxidants = chem_sulfur._roles(table)
    state = SimpleNamespace(chem=SimpleNamespace(table=table), ht=xp.asarray(case.ht),
                            znu=xp.asarray(case.znu), p_top=np.float32(case.p_top))
    for row in oxidants.values():
        setattr(state, row.state_attr, xp.zeros((case.nz, case.ny, case.nx), np.float32))
    cfg = SimpleNamespace(chem_sources=bg.SOURCE)
    assert fill_boundary_sources(state, cfg, valid_time=None, latlon=None,
                                 pressure=None, frame="boundary") == []
    assert not any(bool(xp.any(getattr(state, r.state_attr))) for r in oxidants.values())
    receipts = fill_boundary_sources(state, cfg, valid_time=None, latlon=None,
                                     pressure=None, frame="initial")
    assert [r["source"] for r in receipts] == [bg.SOURCE]
    assert sorted(receipts[0]["rows"]) == sorted(r.name for r in oxidants.values())
    for role, key in (("oh", "OH"), ("h2o2", "H2O2"), ("no3", "NO3")):
        got = getattr(state, oxidants[role].state_attr)
        assert type(got).__module__.split(".")[0] == xp.__name__
        got = got.get() if hasattr(got, "get") else got
        assert np.array_equal(_words(got), _words(case.want[key])), role


def test_start_frame_fills_rows_and_boundary_frames_do_not(tmp_path, monkeypatch):
    check_start_frame_fill(tmp_path, monkeypatch, np)
