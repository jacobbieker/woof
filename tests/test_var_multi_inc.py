"""WRFDA's multi_inc (MRI-4DVar) port, :mod:`woof.da.var.multi_inc` and ``analyse(multi_inc=...)``.

Breakage this prevents:

- the innovation files drifting from WRFDA's ``E22.13`` layout (stage 2 of a
  WRFDA run reading woof's stage 1, or the reverse);
- ``read_iv`` losing WRFDA's matching (first five id characters, 1e-6 in
  latitude and longitude, first match, unmatched reports kept);
- ``thin``/``bilin``/``bdy`` changing the grid rules, staggering or the
  increment arithmetic;
- ``analyse`` running a multi_inc stage it should refuse, or stage 1 needing a
  ``be.dat``.

With ``WOOF_WRFDA_MULTI_INC_RUN`` (``tools/wrfda_oracle/run_multi_inc.sh NAME``'s
``$W/run/NAME``: the ``-prep``, ``-s1`` and ``-s2`` directories next to it) the
tools are compared word for word with WRFDA's ``da_thin``, ``da_bdy`` and
``da_bilin``, and the innovation files byte for byte with stage 1's.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from woof.da.var import multi_inc as mi
from woof.da.var.obs_wrfda import Field, ObsType, WrfdaObs

netCDF4 = pytest.importorskip("netCDF4")


@pytest.mark.parametrize("x, text", [
    (1.5, "0.1500000000000E+01"), (-2.25e-120, "-0.2250000000000-119"), (0.0, "0.0000000000000E+00"),
    (-0.0, "-0.0000000000000E+00"), (123456.789, "0.1234567890000E+06"), (1e100, "0.1000000000000+101"),
    (0.3, "0.3000000000000E+00"), (-9.87654321098765, "-0.9876543210988E+01"),
])
def test_e22_13_is_gfortrans(x, text):
    assert mi._e22_13(x) == text.rjust(22)
    assert mi._read_e(mi._e22_13(x)) == pytest.approx(x, rel=1e-12, abs=0)


def _iv(ids=("72469", "KDEN12345", "72469"), lats=(40.0, 41.0, 40.0), lons=(-105.0, -104.0, -105.0),
        plocal=None):
    n = len(ids)
    synop = ObsType("synop", info={"id": np.array(ids, dtype=object), "lat": np.array(lats), "lon": np.array(lons),
                                   "levels": np.ones(n, dtype=np.int64)},
                    coords={"h": np.arange(n, dtype=np.float64) * 10.0},
                    fields={k: Field(inv=np.arange(n, dtype=np.float64) + j, qc=np.zeros(n, dtype=np.int64),
                                     error=np.full(n, 1.0 + j)) for j, k in enumerate(("u", "v", "t", "p", "q"))})
    lv = np.array([3, 2])
    sound = ObsType("sound", info={"id": np.array(["91765", "91766"], dtype=object), "lat": np.array([10.0, 11.0]),
                                   "lon": np.array([20.0, 21.0]), "levels": lv},
                    coords={"h": np.linspace(100, 500, 5), "p": np.linspace(9e4, 5e4, 5)},
                    fields={k: Field(inv=np.linspace(-1, 1, 5) * (j + 1), qc=np.array([0, -88, 0, 1, 0]),
                                     error=np.full(5, 2.0)) for j, k in enumerate(("u", "v", "t", "q"))})
    return WrfdaObs(types={"synop": synop, "sound": sound}, ntotal={"synop": n, "sound": 2}, analysis_minutes=0.0,
                    plocal=plocal)


def test_write_read_roundtrip_and_matching(tmp_path):
    iv = _iv()
    paths = mi.write_iv(iv, tmp_path)
    assert [p.name for p in paths] == ["gts_omb.001.synop", "gts_omb.001.sound"]
    lines = paths[0].read_text().splitlines()
    assert lines[0] == f"{'synop':>20s}{3:8d}"
    assert lines[1] == f"{1:8d}72469{mi._e22_13(40.0)}{mi._e22_13(-105.0)}"
    assert lines[3][:13] == f"{2:8d}KDEN1"          # the id cut to five characters
    snd = paths[1].read_text().splitlines()
    assert snd[1][:16] == f"{1:8d}{3:8d}" and len(snd) == 1 + 2 + 5
    # stage 2: the same reports with other values; WRFDA's are read back in
    low = _iv()
    for t in low.types.values():
        for f in t.fields.values():
            f.inv[:] = 99.0
            f.qc[:] = 5
    found = []
    got = mi.read_iv(low, tmp_path, found=found, match="wrfda")
    # WRFDA: KDEN12345 is never matched (the whole id against the file's five characters);
    # the second 72469 at the same place takes the first record (the first match)
    assert [m for name, _, m in found if name == "synop"] == [True, False, True]
    s = got.types["synop"]
    assert s.fields["u"].inv.tolist() == [0.0, 99.0, 0.0]
    assert s.fields["u"].qc.tolist() == [0, 5, 0]
    found = []
    s = mi.read_iv(low, tmp_path, found=found).types["synop"]   # the default: five characters each,
    assert [m for name, _, m in found if name == "synop"] == [True, True, True]
    assert s.fields["u"].inv.tolist() == [0.0, 1.0, 2.0]   # and the second 72469 takes the second record
    assert s.fields["t"].error.tolist() == [3.0, 3.0, 3.0]
    np.testing.assert_array_equal(got.types["sound"].fields["v"].inv, iv.types["sound"].fields["v"].inv)
    np.testing.assert_array_equal(got.types["sound"].fields["q"].qc, iv.types["sound"].fields["q"].qc)
    np.testing.assert_array_equal(got.types["sound"].coords["p"], iv.types["sound"].coords["p"])
    assert low.types["synop"].fields["u"].inv[0] == 99.0   # a copy


def test_read_iv_tolerance_and_missing_files(tmp_path):
    mi.write_iv(_iv(), tmp_path)
    off = _iv(lats=(40.0 + 2e-6, 41.0, 40.0 + 5e-7))
    found = []
    mi.read_iv(off, tmp_path, found=found)
    assert [m for name, _, m in found if name == "synop"] == [False, True, True]
    with pytest.raises(ValueError, match="match must be"):
        mi.read_iv(off, tmp_path, match="id")
    (tmp_path / "gts_omb.001.sound").unlink()
    with pytest.raises(FileNotFoundError, match="gts_omb.001.sound is missing"):
        mi.read_iv(_iv(), tmp_path)


def test_fgat_slots_are_files(tmp_path):
    iv = _iv(plocal={"synop": np.array([0, 2, 2, 3]), "sound": np.array([0, 0, 2, 2])})
    names = sorted(p.name for p in mi.write_iv(iv, tmp_path))
    assert names == ["gts_omb.001.synop", "gts_omb.002.sound", "gts_omb.003.synop"]
    assert (tmp_path / "gts_omb.003.synop").read_text().splitlines()[1].startswith(f"{3:8d}")
    got = mi.read_iv(iv, tmp_path)
    np.testing.assert_array_equal(got.types["synop"].fields["p"].inv, iv.types["synop"].fields["p"].inv)


def test_lightning_records(tmp_path):
    """The lightning file, in the layout da_search_obs.inc:743-768 reads (WRFDA's own writer
    heads it ``radar`` and stops on the QC flag's edit descriptor): no id, reports paired by
    position, per slot; a report stage 1 did not have keeps its low-resolution values."""
    def liv(scale, lats=(40.0, 41.0, 40.0)):
        nl = 2
        flds = {v: Field(scale * (np.arange(3.0 * nl) + 10 * k), np.array([0, -88, 1, -3, 0, 2]) * int(scale == 1.0),
                         np.where(np.arange(3 * nl) == 1, -888888.0, scale + k))
                for k, v in enumerate(("w", "div", "qv"))}
        info = {"id": np.array(["a", "b", "c"]), "lat": np.array(lats), "lon": np.full(3, -105.0),
                "levels": np.full(3, nl)}
        t = ObsType("lightning", info=info, coords={"height": np.arange(3.0 * nl)}, fields=flds)
        return WrfdaObs(types={"lightning": t}, ntotal={"lightning": 3}, analysis_minutes=0.0,
                        plocal={"lightning": np.array([0, 2, 3])})

    paths = mi.write_iv(liv(1.0), tmp_path)
    assert [p.name for p in paths] == ["gts_omb.001.lightning", "gts_omb.002.lightning"]
    lines = paths[0].read_text().splitlines()
    assert lines[0] == f"{'lightning':>20s}{2:8d}" and len(lines) == 1 + 2 * 3
    assert lines[1] == f"{1:8d}{2:8d}{mi._e22_13(40.0)}{mi._e22_13(-105.0)}"
    assert len(lines[2]) == 3 * (4 * 22 + 8)                     # 3(E22.13,I8,3E22.13)
    for match in ("id5", "wrfda"):
        found = []
        got = mi.read_iv(liv(7.0, (40.0, 41.5, 40.0)), tmp_path, found=found, match=match).types["lightning"]
        assert [m for _, _, m in found] == [True, False, True]
        for v in ("w", "div", "qv"):
            ref, low = liv(1.0).types["lightning"].fields[v], liv(7.0).types["lightning"].fields[v]
            for part in ("inv", "qc", "error"):
                a, r, b = (getattr(f, part) for f in (got.fields[v], ref, low))
                np.testing.assert_array_equal(a, np.concatenate([r[:2], b[2:4], r[4:]]))


def test_unported_types_are_refused(tmp_path):
    iv = _iv()
    iv.types["radar"] = ObsType("radar", info={"levels": np.ones(1)}, coords={}, fields={})
    with pytest.raises(NotImplementedError, match="radar"):
        mi.write_iv(iv, tmp_path)


def _wrf(path, nx, ny, nz=2, *, seed=0, bump=0.0):
    """A small wrfinput-like file (mass nx x ny), every variable linear in i, j plus ``bump``."""
    rng = np.random.default_rng(seed)
    with netCDF4.Dataset(path, "w", format="NETCDF3_64BIT_OFFSET") as d:
        for k, n in (("Time", None), ("DateStrLen", 19), ("west_east", nx), ("south_north", ny),
                     ("west_east_stag", nx + 1), ("south_north_stag", ny + 1), ("bottom_top", nz),
                     ("bottom_top_stag", nz + 1)):
            d.createDimension(k, n)
        d.setncatts({"WEST-EAST_GRID_DIMENSION": np.int32(nx + 1), "SOUTH-NORTH_GRID_DIMENSION": np.int32(ny + 1),
                     "DX": np.float32(60000), "DY": np.float32(60000), "DT": np.float32(360), "TITLE": "test"})
        t = d.createVariable("Times", "S1", ("Time", "DateStrLen"))
        t[0] = netCDF4.stringtochar(np.array(["2008-02-05_12:00:00"], dtype="S19"))
        spec = {"U": (("bottom_top", "south_north", "west_east_stag"), "XLONG_U XLAT_U"),
                "V": (("bottom_top", "south_north_stag", "west_east"), "XLONG_V XLAT_V"),
                "T": (("bottom_top", "south_north", "west_east"), "XLONG XLAT"),
                "MU": (("south_north", "west_east"), "XLONG XLAT"),
                "XLAT": (("south_north", "west_east"), None),
                "ZNU": (("bottom_top",), None)}
        for k, (dims, coords) in spec.items():
            v = d.createVariable(k, "f4", ("Time", *dims))
            if coords:
                v.coordinates = coords
            shape = [len(d.dimensions[x]) for x in dims]
            if len(shape) >= 2:
                jj, ii = np.meshgrid(np.arange(shape[-2]), np.arange(shape[-1]), indexing="ij")
                a = np.broadcast_to(2.0 * ii + 3.0 * jj + bump, shape).copy()
            else:
                a = np.arange(shape[0], dtype=np.float64)
            v[0] = (a + rng.standard_normal(shape) * 0).astype(np.float32)
        d.createVariable("RDX", "f4", ("Time",))[0] = 1 / 60000.0
        d.createVariable("ITIMESTEP", "i4", ("Time",))[0] = 0


def test_thin_grid_rules_and_staggering(tmp_path):
    _wrf(tmp_path / "fg", 6, 9)            # staggered 7 x 10: (n - 1) mod 3 = 0
    mi.thin(tmp_path / "fg", tmp_path / "lo", 3)
    with netCDF4.Dataset(tmp_path / "fg") as a, netCDF4.Dataset(tmp_path / "lo") as b:
        assert (len(b.dimensions["west_east"]), len(b.dimensions["south_north"])) == (2, 3)
        assert (len(b.dimensions["west_east_stag"]), len(b.dimensions["south_north_stag"])) == (3, 4)
        np.testing.assert_array_equal(b["T"][0], a["T"][0][:, 1::3, 1::3])      # mass: from the 2nd
        np.testing.assert_array_equal(b["U"][0], a["U"][0][:, 1::3, 0::3])      # U: x staggered from the 1st
        np.testing.assert_array_equal(b["V"][0], a["V"][0][:, 0::3, 1::3])
        np.testing.assert_array_equal(b["XLAT"][0], a["XLAT"][0][1::3, 1::3])
        np.testing.assert_array_equal(b["ZNU"][0], a["ZNU"][0])
        assert b["RDX"][0] == np.float32(np.float64(np.float32(1 / 60000.0)) / 3)
        assert b.getncattr("WEST-EAST_GRID_DIMENSION") == 3 and b.getncattr("DX") == 180000.0
        assert b.getncattr("DX").dtype == np.float64
    _wrf(tmp_path / "bad", 7, 9)
    with pytest.raises(ValueError, match=r"\( n - 1 \) mod 3"):
        mi.thin(tmp_path / "bad", tmp_path / "x", 3)
    with pytest.raises(ValueError, match="odd"):
        mi.thin(tmp_path / "fg", tmp_path / "x", 2)


def _bdy_case(tmp_path, nx, ny, nz, bw):
    """fg, fg02 (6 h later) and a reference wrfbdy layout, random fields."""
    rng = np.random.default_rng(7)
    dims = (("Time", None), ("DateStrLen", 19), ("west_east", nx), ("south_north", ny), ("west_east_stag", nx + 1),
            ("south_north_stag", ny + 1), ("bottom_top", nz), ("bottom_top_stag", nz + 1))
    fields = {}
    for name, when in (("fg", "2008-02-05_12:00:00"), ("fg02", "2008-02-05_18:00:00")):
        f = fields[name] = {"T": rng.normal(300, 5, (nz, ny, nx)), "U": rng.normal(0, 10, (nz, ny, nx + 1)),
                            "MU": rng.normal(0, 500, (ny, nx)), "MUB": rng.normal(9e4, 100, (ny, nx)),
                            "MAPFAC_U": rng.uniform(0.9, 1.1, (ny, nx + 1)), "W": rng.normal(0, 1, (nz + 1, ny, nx))}
        with netCDF4.Dataset(tmp_path / name, "w", format="NETCDF3_64BIT_OFFSET") as d:
            for k, n in dims:
                d.createDimension(k, n)
            d.TITLE = "test"
            d.createVariable("Times", "S1", ("Time", "DateStrLen"))[0] = netCDF4.stringtochar(
                np.array([when], dtype="S19"))
            for k, a in f.items():
                dd = {(nz, ny, nx): ("bottom_top", "south_north", "west_east"),
                      (nz, ny, nx + 1): ("bottom_top", "south_north", "west_east_stag"),
                      (nz + 1, ny, nx): ("bottom_top_stag", "south_north", "west_east"),
                      (ny, nx): ("south_north", "west_east"), (ny, nx + 1): ("south_north", "west_east_stag")}[a.shape]
                d.createVariable(k, "f8", ("Time", *dd))[0] = a
    with netCDF4.Dataset(tmp_path / "ref", "w", format="NETCDF3_64BIT_OFFSET") as d:
        for k, n in (*dims, ("bdy_width", bw)):
            d.createDimension(k, n)
        d.createVariable("Times", "S1", ("Time", "DateStrLen"))
        for t in ("this", "next"):
            d.createVariable(f"md___{t}bdytimee_x_t_d_o_m_a_i_n_m_e_t_a_d_a_t_a_", "S1", ("Time", "DateStrLen"))
        along = {"X": ("south_north", "south_north"), "Y": ("west_east", "west_east_stag")}
        for side in ("XS", "XE", "YS", "YE"):
            mass, ustag = along[side[0]]
            for base, z, a in (("T", "bottom_top", mass), ("U", "bottom_top", ustag),
                               ("W", "bottom_top_stag", mass), ("MU", None, mass)):
                for kind in ("B", "BT"):
                    d.createVariable(f"{base}_{kind}{side}", "f8",
                                     ("Time", "bdy_width", *((z,) if z else ()), a))
    return fields


def test_bdy_coupling_and_tendencies_offline(tmp_path):
    """da_bdy's arithmetic on a synthetic case, computed here independently: coupled T and
    U (U with its mass averaged to the U points and divided by MAPFAC_U), MU's perturbation,
    zero tables, fg02's mass formed with fg's MUB, tendencies over the 6 h, the east and
    north strips counted inward from the edge."""
    nx, ny, nz, bw, dt = 6, 4, 3, 2, 21600.0   # nx != ny + 1: da_bdy takes a strip as staggered by its length
    f = _bdy_case(tmp_path, nx, ny, nz, bw)
    a, b = f["fg"], f["fg02"]
    tot1, tot2 = a["MU"] + a["MUB"], b["MU"] + a["MUB"]
    mi.bdy(tmp_path / "fg", tmp_path / "fg02", tmp_path / "ref", tmp_path / "out")

    def u_mass(tot):   # mass on U points along x: ends copied, interior averaged
        m = np.empty((ny, nx + 1))
        m[:, 1:nx] = 0.5 * (tot[:, :-1] + tot[:, 1:])
        m[:, 0], m[:, nx] = tot[:, 0], tot[:, nx - 1]
        return m

    t1, t2 = a["T"] * tot1, b["T"] * tot2
    u1, u2 = a["U"] * u_mass(tot1) / a["MAPFAC_U"], b["U"] * u_mass(tot2) / a["MAPFAC_U"]
    with netCDF4.Dataset(tmp_path / "out") as o:
        for w in range(bw):
            # west and east: (z, y) columns, east counted from the last column
            np.testing.assert_allclose(o["T_BXS"][0, w], t1[:, :, w], rtol=1e-13)
            np.testing.assert_allclose(o["T_BXE"][0, w], t1[:, :, nx - 1 - w], rtol=1e-13)
            np.testing.assert_allclose(o["T_BTXE"][0, w], (t2 - t1)[:, :, nx - 1 - w] / dt, rtol=1e-11)
            # south and north: (z, x) rows
            np.testing.assert_allclose(o["T_BYS"][0, w], t1[:, w, :], rtol=1e-13)
            np.testing.assert_allclose(o["T_BYE"][0, w], t1[:, ny - 1 - w, :], rtol=1e-13)
            np.testing.assert_allclose(o["U_BYS"][0, w], u1[:, w, :], rtol=1e-13)
            np.testing.assert_allclose(o["U_BTYS"][0, w], (u2 - u1)[:, w, :] / dt, rtol=1e-11)
            np.testing.assert_allclose(o["MU_BXS"][0, w], a["MU"][:, w], rtol=1e-13)
            np.testing.assert_allclose(o["MU_BTYE"][0, w], (b["MU"] - a["MU"])[ny - 1 - w, :] / dt, rtol=1e-11)
        # U on the west strip: the stencil averages across the width (U point w between mass w-1 and w)
        m = np.concatenate([tot1[:, :1], 0.5 * (tot1[:, :bw - 1] + tot1[:, 1:bw])], axis=1)
        np.testing.assert_allclose(o["U_BXS"][0], np.transpose(a["U"][:, :, :bw] * m / a["MAPFAC_U"][:, :bw],
                                                                (2, 0, 1)), rtol=1e-13)
        assert not np.any(o["W_BXS"][:]) and not np.any(o["W_BTYE"][:])
        assert netCDF4.chartostring(o["md___nextbdytimee_x_t_d_o_m_a_i_n_m_e_t_a_d_a_t_a_"][0]) == "2008-02-05_18:00:00"


def test_bilin_identity_and_linear_increment(tmp_path):
    _wrf(tmp_path / "hi", 6, 9, bump=1.0)
    mi.thin(tmp_path / "hi", tmp_path / "lo", 3)
    mi.bilin(tmp_path / "lo", tmp_path / "lo", tmp_path / "hi", tmp_path / "same", 3)
    with netCDF4.Dataset(tmp_path / "hi") as a, netCDF4.Dataset(tmp_path / "same") as b:
        for k in ("U", "V", "T", "MU"):
            np.testing.assert_array_equal(a[k][:], b[k][:])
    # a constant increment comes back constant everywhere (the padding repeats the edges)
    _wrf(tmp_path / "an", 2, 3, bump=0.0)
    with netCDF4.Dataset(tmp_path / "lo") as lo, netCDF4.Dataset(tmp_path / "an", "a") as an:
        for k in ("U", "V", "T", "MU"):
            an[k][:] = lo[k][:] + np.float32(0.5)
    mi.bilin(tmp_path / "lo", tmp_path / "an", tmp_path / "hi", tmp_path / "out", 3)
    with netCDF4.Dataset(tmp_path / "hi") as a, netCDF4.Dataset(tmp_path / "out") as b:
        for k in ("U", "V", "T", "MU"):
            np.testing.assert_allclose(np.asarray(b[k][:], np.float64) - a[k][:], 0.5, atol=1e-5)
    with pytest.raises(ValueError, match=r"m = \(n-1\)\*3\+1"):
        mi.bilin(tmp_path / "lo", tmp_path / "an", tmp_path / "lo", tmp_path / "x", 3)


def test_bilin_block_is_bilinear():
    old = np.array([[0.0, 3.0], [6.0, 9.0]])
    new = mi._bilin_block(old, 3)
    i, j = np.meshgrid(np.arange(4), np.arange(4), indexing="ij")
    np.testing.assert_allclose(new, 2.0 * i + 1.0 * j, rtol=0, atol=1e-14)


def test_stage2_time_step():
    assert mi.stage2_time_step(180000, 3600) == 900      # 6 dx = 1080 -> 900
    assert mi.stage2_time_step(27000, 3600) == 150       # 162 -> 150
    assert mi.stage2_time_step(9000, 3600) == 50         # 54 -> 50


def test_analyse_refusals(tmp_path):
    from woof.da.var.analysis import _multi_inc_refusals, analyse

    with pytest.raises(ValueError, match="multi_inc must be 0, 1 or 2"):
        analyse(None, "ob", "fg", multi_inc=3)
    with pytest.raises(ValueError, match="needs omb_dir"):
        analyse(None, "ob", "fg", multi_inc=1)
    with pytest.raises(NotImplementedError, match="max_ext_its = 2"):
        analyse(None, "ob", "fg", multi_inc=2, omb_dir=tmp_path, max_ext_its=2)
    with pytest.raises(NotImplementedError, match="radiances"):
        analyse(None, "ob", "fg", multi_inc=2, omb_dir=tmp_path, radiances=[object()])
    from types import SimpleNamespace

    with pytest.raises(ValueError, match="uses no B"):
        analyse(None, "ob", "fg", multi_inc=1, omb_dir=tmp_path, hybrid=SimpleNamespace(use_4denvar=False))
    with pytest.raises(NotImplementedError, match="4DEnVar"):
        analyse(None, "ob", "fg", multi_inc=2, omb_dir=tmp_path, hybrid=SimpleNamespace(use_4denvar=True))
    with pytest.raises(ValueError, match="stage 1 writes the innovations and has no control"):
        _multi_inc_refusals(1, tmp_path, max_ext_its=1, radiances=None, ensemble=None, hybrid=None, xb_override=None,
                            var4d=SimpleNamespace(lbc=True))
    with pytest.raises(ValueError, match="give the options to stage 1"):
        analyse(None, "ob", "fg", multi_inc=2, omb_dir=tmp_path, lightning_options=object())


def test_cli_lightning_options_belong_to_stage1(tmp_path):
    from types import SimpleNamespace

    from woof.var_cli import _lightning_kwargs

    ob = tmp_path / "ob.lightning"
    ob.write_text("x")
    def args(stage, use="w,div,qv", rate=None):
        return SimpleNamespace(lightning_obs=ob, fgat_lightning_obs=[], fgat_obs=[], lightning_use=use,
                               min_flashrate=rate, lightning_min_rh=None, multi_inc=stage)
    for kw in (dict(use="w"), dict(rate=3.0)):
        assert _lightning_kwargs(args(1, **kw), fgat=False)[0]["lightning_options"] is not None
        with pytest.raises(ValueError, match="give them to --multi-inc 1"):
            _lightning_kwargs(args(2, **kw), fgat=False)
    got, recipe = _lightning_kwargs(args(2), fgat=False)
    assert got == {"lightning": ob} and recipe["options"] == "stage 1's (--omb-dir)"


# --------------------------------------------------------------------------- against WRFDA's tools
def _run():
    d = os.environ.get("WOOF_WRFDA_MULTI_INC_RUN")
    if not d:
        pytest.skip("WOOF_WRFDA_MULTI_INC_RUN is not set (tools/wrfda_oracle/run_multi_inc.sh)")
    d = Path(d)
    return d.parent / f"{d.name}-prep", d.parent / f"{d.name}-s1", d.parent / f"{d.name}-s2"


def _same_files(a, b):
    with netCDF4.Dataset(a) as x, netCDF4.Dataset(b) as y:
        x.set_auto_maskandscale(False)
        y.set_auto_maskandscale(False)
        assert {k: len(v) for k, v in x.dimensions.items()} == {k: len(v) for k, v in y.dimensions.items()}
        assert list(x.variables) == list(y.variables)
        for k in x.ncattrs():
            assert np.array_equal(np.asarray(x.getncattr(k)), np.asarray(y.getncattr(k))), k
        for k in x.variables:
            assert x[k].dtype == y[k].dtype, k
            np.testing.assert_array_equal(x[k][:], y[k][:], err_msg=k)


def test_thin_bdy_bilin_word_exact_against_wrfda(tmp_path):
    prep, _, s2 = _run()
    for src, ref in (("fg_hires", "fg_lores"), ("fg02_hires", "fg02_lores")):
        mi.thin(prep / src, tmp_path / ref, 3)
        _same_files(tmp_path / ref, prep / ref)
    for fg, fg02, ref in (("fg_hires", "fg02_hires", "bdy_hires"), ("fg_lores", "fg02_lores", "bdy_lores")):
        mi.bdy(prep / fg, prep / fg02, prep / "wrfbdy_orig", tmp_path / ref)
        _same_files(tmp_path / ref, prep / ref)
    mi.bilin(prep / "fg_lores", s2 / "wrfvar_output", prep / "fg_hires", tmp_path / "hires", 3, missing="wrfda")
    _same_files(tmp_path / "hires", prep / "wrfvar_output_hires")


def test_innovation_files_byte_for_byte_against_wrfda(tmp_path):
    """WRFDA's stage-1 files read into woof's observation set (every report found) and
    written back are the same text, but for the ``sens``/``imp`` columns."""
    from woof.da.var import fgat as fm
    from woof.da.var import obs_wrfda as ow
    from woof.da.var.analysis import read_first_guess

    _, s1, _ = _run()
    fg = read_first_guess(s1 / "fg")
    proj = ow.LambertWRFDA.from_attributes(fg.attrs)
    wobs = fm.read_obs_ascii_fgat([s1 / f"ob{n:02d}.ascii" for n in range(1, 8)], proj,
                                  time_window_min="2008-02-05_12:00:00", time_window_max="2008-02-05_18:00:00",
                                  analysis_date="2008-02-05_12:00:00")
    found = []
    mi.read_iv(wobs, s1, found=found, match="wrfda")
    # WRFDA finds exactly the reports whose ids fit in five characters
    for name, r, m in found:
        assert m == (len(str(wobs.types[name].info["id"][r]).strip()) <= 5), (name, r)
    found = []
    iv = mi.read_iv(wobs, s1, found=found)
    missed = [(n, r) for n, r, m in found if not m]
    assert not missed, missed[:10]
    paths = mi.write_iv(iv, tmp_path)
    ref = sorted(p.name for p in s1.glob("gts_omb.*"))
    assert sorted(p.name for p in paths) == ref
    for name in ref:
        assert _no_sens_imp(tmp_path / name) == _no_sens_imp(s1 / name), name


def _no_sens_imp(path):
    """The file's text without the ``sens`` and ``imp`` columns (WRFDA writes whatever its
    reader left there, -888888 or 0, which nothing reads back into the minimisation)."""
    name = path.name.split(".", 2)[2]
    multi, cnames, fnames = mi.OMB_TYPES[name]
    out, lines = [], path.read_text().splitlines()
    out.append(lines[0])
    pos = 1
    while pos < len(lines):
        head = lines[pos]
        out.append(head)
        nlev = int(head[8:16]) if multi else 1
        for line in lines[pos + 1:pos + 1 + nlev]:
            c = 22 * len(cnames)
            keep = [line[:c]] + [line[c + 96 * k:c + 96 * k + 52] for k in range(len(fnames))]
            out.append("".join(keep))
        pos += 1 + nlev
    return out


def test_lightning_stages_make_the_one_shot_analysis(tmp_path):
    """Stage 1 and stage 2 on one grid (the oracle's 30x20 stage-2 inputs, 3D-Var, lightning alone) start
    from the cost and gradient of the analysis without stages, to the files' 14 digits, and follow it; the
    innovations stage 2 uses are the files' (doubled there, Jo at the start is four times as large)."""
    import re

    import _var_lightning_case as case
    from woof.da.var.analysis import analyse

    d = os.environ.get("WOOF_WRFDA_MULTI_INC_RUN")
    if not d:
        pytest.skip("WOOF_WRFDA_MULTI_INC_RUN is not set (tools/wrfda_oracle/run_multi_inc.sh)")
    lane = Path(f"{d}-s2")
    ob = case.write(lane / "fg", tmp_path / "ob.lightning", points=((8.3, 6.6, 45.0, 7), (14.7, 9.2, 25.0, 3),
                                                                    (20.1, 12.4, 12.0, 0), (17.6, 5.9, 1.0, 2)))
    obs = WrfdaObs(types={}, ntotal={}, analysis_minutes=0.0)
    num = r"(-?\d\.\d+D[+-]\d+)"

    def go(**kw):
        lines = []
        r = analyse(lane / "be.dat", obs, lane / "fg", lightning=ob, check_rh=0, write=lines.append, **kw)
        m = re.search(rf"Starting cost function:\s+{num}, Gradient=\s+{num}", "\n".join(lines))
        return r, [float(x.replace("D", "e")) for x in m.groups()]

    omb = tmp_path / "omb"
    stage1 = analyse(None, obs, lane / "fg", lightning=ob, multi_inc=1, omb_dir=omb)
    assert [Path(p).name for p in stage1.omb] == ["gts_omb.001.lightning"]
    one, (j0, g0) = go()
    two, start = go(multi_inc=2, omb_dir=omb)
    assert j0 > 0 and start == pytest.approx([j0, g0], rel=1e-11)
    for k in ("U", "V", "T", "QVAPOR"):
        np.testing.assert_allclose(two.wrf[k], one.wrf[k], rtol=1e-6, err_msg=k)
    path = omb / "gts_omb.001.lightning"
    lines = path.read_text().splitlines()
    for n, s in enumerate(lines):
        if len(s) == 3 * 96:   # a level: 3(E22.13,I8,3E22.13), the innovation first
            lines[n] = "".join(mi._e22_13(2.0 * float(s[96 * v:96 * v + 22])) + s[96 * v + 22:96 * (v + 1)]
                               for v in range(3))
    path.write_text("\n".join(lines) + "\n")
    _, doubled = go(multi_inc=2, omb_dir=omb)
    assert doubled[0] == pytest.approx(4.0 * j0, rel=1e-11)


def test_stage1_drops_an_earlier_runs_files_and_stage2_wants_the_lightning(tmp_path):
    from woof.da.var.analysis import _multi_inc_refusals

    kept = [tmp_path / f"gts_omb.{n}" for n in ("001.synop", "001.lightning", "001.other", "note")]
    for p in (*kept, tmp_path / "gts_omb.002.lightning", tmp_path / "gts_omb.001.sound"):
        p.write_text("x")
    assert sorted(p.name for p in mi.drop_stale(tmp_path, kept[:2])) == ["gts_omb.001.sound", "gts_omb.002.lightning"]
    assert sorted(tmp_path.iterdir()) == sorted(kept)
    kw = dict(max_ext_its=1, radiances=None, ensemble=None, hybrid=None, xb_override=None)
    with pytest.raises(ValueError, match="holds stage 1's lightning"):
        _multi_inc_refusals(2, tmp_path, **kw)
    _multi_inc_refusals(2, tmp_path, lightning="ob.lightning", **kw)
    _multi_inc_refusals(1, tmp_path, **kw)
    kept[1].unlink()
    _multi_inc_refusals(2, tmp_path, **kw)


@pytest.mark.parametrize("var4d", (False, True))
def test_lightning_stages_over_slots(tmp_path, var4d):
    """The same over three slots (FGAT, and 4D-Var with the identity TL), a report beside the east edge whose
    divergence stage 1 leaves out: each slot's file is read, and an edge divergence in use is refused."""
    import dataclasses
    import re

    import _var_lightning_case as case
    from woof.da.var import fourd as f4
    from woof.da.var.analysis import analyse, read_first_guess
    from woof.da.var.lightning_wrfda import LightningOptions

    d = os.environ.get("WOOF_WRFDA_MULTI_INC_RUN")
    if not d:
        pytest.skip("WOOF_WRFDA_MULTI_INC_RUN is not set (tools/wrfda_oracle/run_multi_inc.sh)")
    lane = Path(f"{d}-s2")
    fg = read_first_guess(lane / "fg")
    slots = [dataclasses.replace(fg, times=f"2008-02-05_{12 + n}:00:00") for n in range(3)]
    points = (((8.3, 6.6, 45.0, 7),), ((14.7, 9.2, 25.0, 3), (17.6, 5.9, 12.0, 2)), ((28.4, 12.4, 45.0, 7),))
    obs = [case.write(lane / "fg", tmp_path / f"ob{n + 1:02d}.lightning", date=slots[n].times, points=p)
           for n, p in enumerate(points)]
    conv = [lane / f"ob{n:02d}.ascii" for n in (1, 2, 3)]
    num = r"(-?\d\.\d+D[+-]\d+)"
    no_div = LightningOptions(use_div=False)

    def go(options=None, **kw):
        lines = []
        v = {"var4d": f4.Var4D(model=f4.IdentityModel(), var4d_bin=3600, time_step=900)} if var4d else {}
        r = analyse(None if kw.get("multi_inc") == 1 else lane / "be.dat", conv, slots[0], fgat=slots,
                    time_window=(slots[0].times, slots[2].times), lightning=obs, lightning_options=options,
                    check_rh=0, ntmax=2, write=lines.append, **v, **kw)
        m = re.search(rf"Starting cost function:\s+{num}, Gradient=\s+{num}", "\n".join(lines))
        return r, [float(x.replace("D", "e")) for x in m.groups()] if m else None

    omb = tmp_path / "omb"
    stage1, _ = go(no_div, multi_inc=1, omb_dir=omb)
    assert sorted(Path(p).name for p in stage1.omb if str(p).endswith("lightning")) == [
        f"gts_omb.00{n}.lightning" for n in (1, 2, 3)]
    one, start = go(no_div)
    two, staged = go(multi_inc=2, omb_dir=omb)
    assert staged == pytest.approx(start, rel=1e-11) and two.lightning == one.lightning
    path = omb / "gts_omb.003.lightning"
    lines = path.read_text().splitlines()
    level = [n for n, s in enumerate(lines) if len(s) == 3 * 96]
    for n in level:
        lines[n] = mi._e22_13(2.0 * float(lines[n][:22])) + lines[n][22:]   # w's innovation
    path.write_text("\n".join(lines) + "\n")
    assert go(multi_inc=2, omb_dir=omb)[1][0] > start[0] + 1.0
    for n in level:   # the divergence in use: value, qc 0
        s = lines[n]
        lines[n] = s[:96] + mi._e22_13(1.0e-4) + f"{0:8d}" + mi._e22_13(1.0e-4) + s[96 + 52:]
    path.write_text("\n".join(lines) + "\n")
    with pytest.raises(ValueError, match="divergence stencil leaves"):
        go(multi_inc=2, omb_dir=omb)
