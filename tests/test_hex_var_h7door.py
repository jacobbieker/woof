"""woof.hex.var (H7 door): ``woof hex var`` with an ensemble or hybrid covariance (3DEnVar under
``cost type: 3dvar``, 4DEnVar under ``cost type: 4denvar``).

The synthetic tests (the H5a mesh) run everywhere: the CLI must be the Python API word for word.  The
MPAS-JEDI tests need ``WOOF_MPASJEDI_H7_DATA`` (see tests/test_hex_var_h7_bump.py) and the ``bump`` opt-in
for the BUMP localisation: the CLI on the four H7 lanes (3denvar, 4denvar, 3dhybrid, 4dhybrid), equal to the
Python API word for word and to MPAS-JEDI's log to 1e-10.  The ``rda`` kinds need WOOF-RDA (and a GPU for
``RdaB``).
"""
from __future__ import annotations

import itertools
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pytest
from conftest import requires_gpu

from woof import optin
from woof.hex.var import varchange as vc

from tests.test_hex_var_h5a import case, mesh  # noqa: F401  (fixtures)
from tests.test_hex_var_h6b import WINDOW, _ioda, _main

H7_DATA = os.environ.get("WOOF_MPASJEDI_H7_DATA")
SLOT_DATES = ("2018-04-14_21.00.00", "2018-04-15_00.00.00", "2018-04-15_03.00.00")
NMEM = 4


# ---------------------------------------------------------------------------------------------
# helpers: the CLI result against the Python API's
# ---------------------------------------------------------------------------------------------
def _fields(path):
    from woof.hex.var import increment_io as io
    from woof.hex.var.threedvar import BACKGROUND_FIELDS

    return io.read_fields(path, BACKGROUND_FIELDS, optional=("u10", "v10", *vc.HYDROMETEORS))


def _api_run(geom_file, backgrounds, B, spaces_cfg, loops, *, mode="exact", slots=None):
    """What the door runs, through the API: 3D-Var (``backgrounds`` one path) or 4DEnVar (a list)."""

    from woof.hex.var import ioda
    from woof.hex.var.geometry import HexVarGeometry
    from woof.hex.var.obs import ObsSpaceConfig

    geom = HexVarGeometry.from_mpas_file(geom_file)
    spaces = [ObsSpaceConfig(ioda.read_obs_space(Path(o["file"]), *WINDOW, name=o["name"]), list(o["simulated variables"]),
                             dict(o["obs operator"]), dict(o["linear obs operator"]) if o.get("linear obs operator") else None,
                             filters=[dict(f) for f in o.get("obs filters") or ()]) for o in spaces_cfg]
    if slots is None:
        from woof.hex.var.threedvar import HexThreeDVar

        var = HexThreeDVar(geom, _fields(backgrounds), B(geom), spaces, mode=mode)
    else:
        from woof.hex.var.envar import HexEnVar4D

        var = HexEnVar4D(geom, [_fields(b) for b in backgrounds], B(geom), spaces, slots=slots, mode=mode)
    return geom, var, var.run(loops, tolerance=1e-10)


def _assert_same(out: Path, geom, var, res, backgrounds, tmp: Path, *, four_d: bool) -> dict:
    """The CLI's receipt, increments and analyses are the API's, to the last bit."""

    from woof.hex.var import increment_io as io
    from woof.hex.var.threedvar import analysis_fields

    receipt = json.loads((out / "receipt.json").read_text())
    assert len(receipt["loops"]) == len(res.loops)
    for got, lp in zip(receipt["loops"], res.loops):
        ev = lp.evaluation
        assert got["j"] == ev.j and got["jb"] == ev.jb and got["jo"] == ev.jo and got["nobs"] == ev.nobs
        assert got["quadratic_j"] == [float(c) for c in lp.solve.cost] and got["iterations"] == lp.solve.iterations
    assert receipt["final"]["j"] == res.final.j and receipt["final"]["jo"] == res.final.jo
    for k, lp in enumerate(res.loops):
        parts = var.slot_states(lp.dx) if four_d else [lp.dx]
        for t, dx in enumerate(parts):
            name = f"increment.loop{k + 1}.slot{t}.nc" if four_d else f"increment.loop{k + 1}.nc"
            ref = tmp / f"api.{name}"
            io.write_analysis_increment(ref, dx, n_edges=geom.n_edges)
            a, b = io.read_analysis_increment(out / name), io.read_analysis_increment(ref)
            assert a.keys() == b.keys() and all(np.array_equal(a[n], b[n]) for n in a), (k, t)
    from netCDF4 import Dataset

    states = var.slot_states(res.state) if four_d else [res.state]
    for t, (state, bgfile) in enumerate(zip(states, backgrounds if four_d else [backgrounds])):
        ref = tmp / f"api.analysis.{t}.nc"
        io.write_analysis(bgfile, {k: np.asarray(v) for k, v in analysis_fields(state).items()}, ref)
        got = out / (f"analysis.slot{t}.nc" if four_d else "analysis.nc")
        with Dataset(got) as a, Dataset(ref) as b:
            assert set(a.variables) == set(b.variables)
            for n in a.variables:
                assert np.array_equal(np.asarray(a[n][:]), np.asarray(b[n][:])), (t, n)
    return receipt


# ---------------------------------------------------------------------------------------------
# synthetic: ensemble, hybrid, 3D and 4D, on the H5a mesh
# ---------------------------------------------------------------------------------------------
def _write_members(root: Path, case, dates: tuple[str, ...], n: int = NMEM) -> None:
    """``root/memNN/EnsForCov.<date>.nc``: the case's mpasout with theta, wind and surface pressure perturbed."""

    from netCDF4 import Dataset

    rng = np.random.default_rng(11)
    for m in range(1, n + 1):
        for k, d in enumerate(dates):
            f = root / f"mem{m:02d}" / f"EnsForCov.{d}.nc"
            f.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(case["mpasout"], f)
            with Dataset(f, "r+") as ds:
                for name, scale in (("theta", 1.5), ("uReconstructZonal", 2.0), ("surface_pressure", 100.0)):
                    v = np.asarray(ds[name][:])
                    ds[name][:] = v + scale * (1.0 + 0.1 * k) * rng.standard_normal(v.shape)


def _config(root: Path, case, ioda: Path, covariance: str, *, cost: str = "3dvar", extra: str = "", loops: int = 2) -> Path:
    four_d = cost == "4denvar"
    slots = ", ".join(str(case["mpasout"]) for _ in SLOT_DATES)
    cfg = root / f"{cost}.yaml"
    cfg.write_text(f"""
window: {{begin: '{WINDOW[0]}', end: '{WINDOW[1]}'}}
geometry: {case['geometry']}
{f"slot backgrounds: [{slots}]" if four_d else f"background: {case['mpasout']}"}
mode: exact
{f"cost type: {cost}" if four_d else ""}
{"subwindow: PT3H" if four_d else ""}
covariance:
{covariance}
observations:
- name: Radiosonde
  file: {ioda}
  simulated variables: [airTemperature]
  obs operator: {{name: VertInterp}}
outer loops:
{chr(10).join("- {ninner: 4}" for _ in range(loops))}
{extra}""", encoding="utf-8")
    return cfg


def _members_yaml(root: Path, n: int = NMEM) -> str:
    return "\n".join(f"  - {{filename: {root}/mem{m:02d}/EnsForCov.$Y-$M-$D_$h.$m.$s.nc}}" for m in range(1, n + 1))


def _obs(ioda: Path) -> list[dict]:
    return [{"name": "Radiosonde", "file": str(ioda), "simulated variables": ["airTemperature"],
             "obs operator": {"name": "VertInterp"}}]


def _members_api(root: Path, dates, n: int = NMEM):
    from woof.hex.var import ensemble as ens

    out = [[ens.read_member(root / f"mem{m:02d}" / f"EnsForCov.{d}.nc") for d in dates] for m in range(1, n + 1)]
    return out if len(dates) > 1 else [m[0] for m in out]


@pytest.mark.parametrize("kind", ["ensemble", "hybrid"])
@pytest.mark.parametrize("four_d", [False, True])
def test_the_cli_is_the_api_on_synthetic_ensembles(tmp_path, case, kind, four_d):
    from woof.hex.var import bmatrix as bm
    from woof.hex.var import ensemble as ens
    from woof.hex.var.fgat import Slots
    from woof.hex.var.hybrid import HybridB, TimeDuplicatedB

    dates = SLOT_DATES if four_d else (SLOT_DATES[1],)
    _write_members(tmp_path / "ens", case, dates)
    ioda = _ioda(tmp_path, case, 86400 + 1200)
    ens_yaml = f"  kind: ensemble\n  members:\n{_members_yaml(tmp_path / 'ens')}"
    if kind == "ensemble":
        cov = ens_yaml
    else:
        indented = "\n".join("      " + ln[2:] if ln.startswith("  ") else ln for ln in ens_yaml.splitlines())
        cov = ("  kind: hybrid\n  components:\n"
               "  - covariance: {kind: mpas static, var scaling: {air_temperature: 2.0}}\n    weight: {value: 0.3}\n"
               "  - covariance:\n" + indented + "\n    weight: {value: 0.7}")
    cfg = _config(tmp_path, case, ioda, cov, cost="4denvar" if four_d else "3dvar")
    assert _main(str(cfg), "--out", str(tmp_path / "out")) == 0
    members = _members_api(tmp_path / "ens", dates)

    def B(geom):
        e = ens.EnsembleB(members)
        if kind == "ensemble":
            return e
        static = bm.MpasStaticB(vc.ANALYSIS_VARIABLES, {vc.T: 2.0}, mode="exact")
        return HybridB([(0.3, TimeDuplicatedB(static, 3) if four_d else static), (0.7, e)])

    backgrounds = [case["mpasout"]] * 3 if four_d else case["mpasout"]
    geom, var, res = _api_run(case["geometry"], backgrounds, B, _obs(ioda), (4, 4),
                              slots=Slots.make(*WINDOW, 10800) if four_d else None)
    receipt = _assert_same(tmp_path / "out", geom, var, res, backgrounds, tmp_path, four_d=four_d)
    assert receipt["covariance"]["kind"] == kind and (receipt.get("cost_type") == "4denvar") == four_d
    assert receipt["final"]["nobs"] == {"Radiosonde": 2} and res.final.j < res.loops[0].evaluation.j
    if four_d:
        assert sorted(p.name for p in (tmp_path / "out").glob("analysis*.nc")) == \
            ["analysis.nc", "analysis.slot0.nc", "analysis.slot1.nc", "analysis.slot2.nc"]
        assert (tmp_path / "out" / "analysis.nc").read_bytes() == (tmp_path / "out" / "analysis.slot1.nc").read_bytes()


def test_per_slot_member_lists_are_the_template(tmp_path, case):
    """``filename: [one file per slot]`` reads the same members as the date template."""

    _write_members(tmp_path / "ens", case, SLOT_DATES)
    ioda = _ioda(tmp_path, case, 86400 + 1200)
    tmpl = _config(tmp_path, case, ioda, f"  kind: ensemble\n  members:\n{_members_yaml(tmp_path / 'ens')}", cost="4denvar")
    listed = "\n".join(
        f"  - filename: [{', '.join(str(tmp_path / 'ens' / f'mem{m:02d}' / f'EnsForCov.{d}.nc') for d in SLOT_DATES)}]"
        for m in range(1, NMEM + 1))
    other = tmp_path / "list"
    other.mkdir()
    lst = _config(other, case, ioda, f"  kind: ensemble\n  members:\n{listed}", cost="4denvar")
    assert _main(str(tmpl), "--out", str(tmp_path / "a")) == 0 and _main(str(lst), "--out", str(tmp_path / "b")) == 0
    a = json.loads((tmp_path / "a" / "receipt.json").read_text())
    b = json.loads((tmp_path / "b" / "receipt.json").read_text())
    assert a["final"] == b["final"] and a["loops"] == b["loops"]


def test_rda_ensemble_through_the_cli(tmp_path, case):
    pytest.importorskip("woof_rda.engines.global_4dvar.balanced_hybrid_b")
    from woof.hex.var import ensemble as ens

    _write_members(tmp_path / "ens", case, (SLOT_DATES[1],))
    ioda = _ioda(tmp_path, case, 86400 + 1200)
    opts = "{n_loc_nodes: 80, L_h_km: 2500.0, L_v_levels: 3.0, device: false}"
    cfg = _config(tmp_path, case, ioda, f"  kind: rda ensemble\n  members:\n{_members_yaml(tmp_path / 'ens')}\n  options: {opts}")
    assert _main(str(cfg), "--out", str(tmp_path / "out")) == 0
    members = _members_api(tmp_path / "ens", (SLOT_DATES[1],))
    geom, var, res = _api_run(case["geometry"], case["mpasout"],
                              lambda g: ens.RdaEnsembleB(ens.unit_xyz(g["latCell"], g["lonCell"]), members,
                                                         n_loc_nodes=80, L_h_km=2500.0, L_v_levels=3.0, device=False),
                              _obs(ioda), (4, 4))
    _assert_same(tmp_path / "out", geom, var, res, case["mpasout"], tmp_path, four_d=False)


# ---------------------------------------------------------------------------------------------
# refusals
# ---------------------------------------------------------------------------------------------
def test_refusals(tmp_path, case, capsys):
    _write_members(tmp_path / "ens", case, SLOT_DATES)
    ioda = _ioda(tmp_path, case, 86400 + 1200)
    members = _members_yaml(tmp_path / "ens")
    counter = itertools.count()

    def refuses(cfg: Path, fragment: str) -> None:
        capsys.readouterr()
        assert _main(str(cfg), "--out", str(tmp_path / f"out{next(counter)}")) == 2
        assert fragment in capsys.readouterr().err, fragment

    def make(cov: str, name: str, **kw) -> Path:
        d = tmp_path / name
        d.mkdir()
        return _config(d, case, ioda, cov, **kw)

    ens3 = f"  kind: ensemble\n  members:\n{members}"
    ens4 = dict(cost="4denvar")
    refuses(make(f"  kind: ensemble\n  members:\n{_members_yaml(tmp_path / 'ens', 1)}", "one"), "at least 2")
    refuses(make("  kind: ensemble", "none"), "members is a list")
    refuses(make(f"  kind: ensemble\n  members:\n{members}\n  surprise: 1", "stray"), "not a key of this covariance")
    refuses(make(f"  kind: ensemble\n  members:\n{members}\n  inflation value: big", "inf"), "inflation value is a finite number")
    for i, bad in enumerate(("0", "-1.5", ".nan", ".inf")):
        refuses(make(f"  kind: ensemble\n  members:\n{members}\n  inflation value: {bad}", f"inf{i}"), "inflation value is a finite")
    refuses(make("  kind: rda ensemble\n  members:\n" + members + "\n  options: [1, 2]", "opt1"), "options is a mapping")
    refuses(make("  kind: rda ensemble\n  members:\n" + members + "\n  options: {dtype: notadtype}", "opt2"), "not a numpy dtype")
    refuses(make(f"  kind: ensemble\n  members:\n{members}\n  localization: {{kind: gaspari}}", "loc"), "localization kind")
    refuses(make(f"  kind: ensemble\n  members:\n{members}\n  localization: {{kind: nicas, nicas: nope.nc}}", "loc2"),
            "bump" if optin.unavailable_reason("bump") else "does not exist")
    refuses(make("  kind: ensemble\n  members:\n  - {filename: nope.nc}\n  - {filename: nope2.nc}", "missing"),
            "does not exist")
    refuses(make("  kind: ensemble\n  members:\n  - {filename: [a.nc, b.nc]}\n  - {filename: [a.nc, b.nc]}", "list3d"),
            "one per slot of a 4D run")
    refuses(make("  kind: ensemble\n  members:\n  - {filename: [a.nc, b.nc]}\n  - {filename: [a.nc, b.nc]}", "list2", **ens4),
            "3 slots here")
    refuses(make(f"  kind: ensemble\n  members:\n  - {{filename: x.nc, date: now}}\n  - {{filename: y.nc}}", "mkey"),
            "members[0]")
    # the cost type and the covariance have to agree
    refuses(make(ens3, "fgat", cost="3dvar", extra="cost type: 3dfgat\ntstep: 10800\nslot backgrounds: "
                 f"[{', '.join([str(case['mpasout'])] * 3)}]"), "3DEnVar")
    refuses(make("  kind: mpas static", "static4d", **ens4), "is 3D")
    refuses(make(ens3, "sub3d", extra="subwindow: PT3H"), "subwindow belongs to cost type 4denvar")
    refuses(make(ens3, "tstep4d", extra="tstep: 10800", **ens4), "belongs to the other cost types")
    refuses(_drop(make(ens3, "nosub", **ens4), "subwindow: PT3H"), "give subwindow")
    refuses(_drop(make(ens3, "nosubwin", **ens4), "subwindow: PT3H", "subwindow: PT3H\nbackground: " + str(case["mpasout"])),
            "no background key")
    refuses(_drop(make(ens3, "two", **ens4), f"slot backgrounds: [{', '.join([str(case['mpasout'])] * 3)}]",
                  f"slot backgrounds: [{case['mpasout']}, {case['mpasout']}]"), "3 files are needed")
    refuses(_drop(make(ens3, "subwin", **ens4), "subwindow: PT3H", "subwindow: PT4H"), "not a whole number")
    # hybrids
    comp = "  - covariance: {kind: mpas static}\n    weight: {value: 0.5}"
    refuses(make("  kind: hybrid", "h0"), "components is a list")
    refuses(make(f"  kind: hybrid\n  components:\n{comp}\n  stray: 1", "h1"), "not a key of this covariance")
    refuses(make("  kind: hybrid\n  components:\n  - covariance: {kind: mpas static}", "h2"), "give covariance and weight")
    refuses(make("  kind: hybrid\n  components:\n  - covariance: {kind: mpas static}\n    weight: {increment: x.nc}", "h3"),
            "not ported")
    refuses(make("  kind: hybrid\n  components:\n  - covariance: {kind: mpas static}\n    weight: {value: -1}", "h4"),
            "non-negative")
    refuses(make("  kind: hybrid\n  components:\n  - covariance: {kind: mpas static}\n    weight: banana", "h5"),
            "non-negative")
    refuses(make("  kind: hybrid\n  components:\n  - covariance:\n      kind: hybrid\n    weight: {value: 1}", "h6"),
            "inside a hybrid")
    refuses(make("  kind: hybrid\n  components:\n  - covariance: {kind: mpas static, var scaling: {nope: 1}}\n"
                 "    weight: {value: 1}", "h7"), "not analysis variables")
    refuses(make("  kind: rda hybrid\n  static: {init: x}", "r0"), "give static")
    refuses(make("  kind: rda hybrid\n  static: {kind: nicas}\n  ensemble: {}", "r1"), "static is kind rda")
    refuses(make("  kind: rda hybrid\n  beta_ens: 1.5\n  static: {}\n  ensemble: {}", "r2"), "beta_ens is a number")
    refuses(make("  kind: rda ensemble\n  members:\n" + members + "\n  options: {bogus: 1}", "r3"), "not a key")
    refuses(make("  kind: banana", "k"), "rda hybrid")


def _drop(path: Path, old: str, new: str = "") -> Path:
    text = path.read_text(encoding="utf-8")
    assert old in text, old
    path.write_text(text.replace(old, new), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------------------------
# MPAS-JEDI 4.0.1: the four H7 lanes through the CLI
# ---------------------------------------------------------------------------------------------
LANES = ("3denvar", "3dhybrid", "4denvar", "4dhybrid")
FILES = {"Radiosonde": "sondes_obs_2018041500_m.nc4", "GnssroRefNCEP": "gnssro_obs_2018041500_s.nc4",
         "SfcCorrected": "sfc_obs_2018041500_m.nc4", "Satwind": "satwind_obs_2018041500_m.nc4"}


def _lane_config(lane: str, data: Path, root: Path) -> tuple[Path, list[dict]]:
    import yaml

    ref = Path(__file__).resolve().parents[1] / f"tools/mpasjedi_oracle/h7/{lane}_h7.yaml"
    observers = yaml.safe_load(ref.read_text())["cost function"]["observations"]["observers"]
    obs = []
    for o in observers:
        skip = {"observation alias file"}
        ent = {"name": o["obs space"]["name"], "file": str(data / "obs" / FILES[o["obs space"]["name"]]),
               "simulated variables": o["obs space"]["simulated variables"],
               "obs operator": {k: v for k, v in o["obs operator"].items() if k not in skip},
               "obs filters": o.get("obs filters") or []}
        if o.get("linear obs operator"):
            ent["linear obs operator"] = {k: v for k, v in o["linear obs operator"].items() if k not in skip}
        obs.append(ent)
    four_d = lane.startswith("4d")
    ens_block = {"kind": "ensemble", "members": [{"filename": str(data / "ens" / f"mem{m:02d}" / "EnsForCov.$Y-$M-$D_$h.$m.$s.nc")}
                                                  for m in range(1, 6)],
                 "localization": {"kind": "nicas", "nicas": str(data / "bump" / "mpas_bumploc_nicas_local_000001-000001.nc")}}
    if lane.endswith("hybrid"):
        static = {"kind": "nicas", "nicas": str(data / "bump" / "mpas_bumpcov_nicas_local_000001-000001.nc"),
                  "stddev": str(data / "bump" / "mpas.stddev.2018-04-15_00.00.00.nc")}
        cov = {"kind": "hybrid", "components": [{"covariance": static, "weight": {"value": 0.5}},
                                                  {"covariance": ens_block, "weight": {"value": 0.5}}]}
    else:
        cov = ens_block
    cfg = {"window": {"begin": WINDOW[0], "end": WINDOW[1]}, "geometry": str(data / "x1.2562.invariant.nc"), "mode": "exact",
           "covariance": cov, "observations": obs, "outer loops": [{"ninner": 10, "gradient norm reduction": 1e-10}] * 2}
    if four_d:
        cfg.update({"cost type": "4denvar", "subwindow": "PT3H",
                    "slot backgrounds": [str(data / f"mpasout.{d}.nc") for d in SLOT_DATES]})
    else:
        cfg["background"] = str(data / f"mpasout.{SLOT_DATES[1]}.nc")
    path = root / f"{lane}.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return path, obs


@pytest.mark.parametrize("lane", LANES)
def test_cli_on_the_h7_lanes(tmp_path, lane):
    if not H7_DATA:
        pytest.skip("WOOF_MPASJEDI_H7_DATA is not set")
    if optin.unavailable_reason("bump") is not None:
        pytest.skip(optin.unavailable_reason("bump"))
    from woof.hex.var import bmatrix as bm
    from woof.hex.var import ensemble as ens
    from woof.hex.var.fgat import Slots
    from woof.hex.var.hybrid import HybridB, TimeDuplicatedB

    data = Path(H7_DATA)
    cfg, obs = _lane_config(lane, data, tmp_path)
    assert _main(str(cfg), "--out", str(tmp_path / "out")) == 0
    four_d = lane.startswith("4d")
    members = _members_for(data, four_d)

    def B(geom):
        loc = ens.NicasLocalization.from_file(data / "bump" / "mpas_bumploc_nicas_local_000001-000001.nc")
        e = ens.EnsembleB(members, loc)
        if lane.endswith("envar"):
            return e
        static = bm.NicasB.from_files(data / "bump" / "mpas_bumpcov_nicas_local_000001-000001.nc",
                                      data / "bump" / "mpas.stddev.2018-04-15_00.00.00.nc")
        return HybridB([(0.5, TimeDuplicatedB(static, 3) if four_d else static), (0.5, e)])

    backgrounds = [data / f"mpasout.{d}.nc" for d in SLOT_DATES] if four_d else data / f"mpasout.{SLOT_DATES[1]}.nc"
    geom, var, res = _api_run(data / "x1.2562.invariant.nc", backgrounds, B, obs, (10, 10),
                              slots=Slots.make(*WINDOW, 10800) if four_d else None)
    receipt = _assert_same(tmp_path / "out", geom, var, res, backgrounds, tmp_path, four_d=four_d)
    # and MPAS-JEDI's own costs (tests/test_hex_var_h7_bump.py: 1e-10 on every Jo, Jb and J)
    from tests.test_hex_var_h7_bump import _jo_log

    ref = _jo_log(data / "h7" / f"h7_{lane}.run.ref", len(obs))
    ours = receipt["loops"] + [receipt["final"]]
    assert len(ref) == len(ours) == 3
    for (r, jb, j), e in zip(ref, ours):
        for name, (jo, nobs) in r.items():
            assert e["nobs"][name] == nobs, name
            assert abs(e["jo"][name] - jo) <= 1e-10 * max(1.0, abs(jo)), (name, e["jo"][name], jo)
        assert abs(e["jb"] - jb) <= 1e-10 * max(1e-6, abs(jb)), (e["jb"], jb)
        assert abs(e["j"] - j) <= 1e-10 * abs(j), (e["j"], j)


def _members_for(data: Path, four_d: bool):
    from woof.hex.var import ensemble as ens

    if four_d:
        return [[ens.read_member(data / "ens" / f"mem{m:02d}" / f"EnsForCov.{d}.nc") for d in SLOT_DATES] for m in range(1, 6)]
    return [ens.read_member(data / "ens" / f"mem{m:02d}" / f"EnsForCov.{SLOT_DATES[1]}.nc") for m in range(1, 6)]


@requires_gpu
def test_cli_rda_hybrid_on_the_h7_data(tmp_path):
    """The production hybrid (RdaB + RdaEnsembleB, beta_ens) through the CLI is the API's."""


    if not H7_DATA:
        pytest.skip("WOOF_MPASJEDI_H7_DATA is not set")
    pytest.importorskip("woof_rda.engines.global_4dvar.balanced_hybrid_b")
    import yaml

    from woof.hex.var import bmatrix as bm
    from woof.hex.var import ensemble as ens
    from woof.hex.var.hybrid import rda_hybrid_b

    data = Path(H7_DATA)
    cfg, obs = _lane_config("3denvar", data, tmp_path)
    doc = yaml.safe_load(cfg.read_text())
    stddev = {vc.T: 1.0, vc.SH: 5e-4, vc.UZ: 2.0, vc.UM: 2.0, vc.PS: 100.0}
    opts = {"n_loc_nodes": 80, "L_h_km": 2500.0, "L_v_levels": 3.0}
    doc["covariance"] = {"kind": "rda hybrid", "beta_ens": 0.25,
                         "static": {"init": str(data / "x1.2562.invariant.nc"), "stddev": stddev},
                         "ensemble": {"members": doc["covariance"]["members"], "options": opts}}
    doc["observations"] = doc["observations"][:1]
    doc["outer loops"] = [{"ninner": 3}]
    cfg.write_text(yaml.safe_dump(doc, sort_keys=False))
    assert _main(str(cfg), "--out", str(tmp_path / "out")) == 0
    members = _members_for(data, False)

    def B(geom):
        return rda_hybrid_b(bm.RdaB(data / "x1.2562.invariant.nc", vc.ANALYSIS_VARIABLES, stddev=stddev, normalise=None,
                                    synoptic=None),
                            ens.RdaEnsembleB(ens.unit_xyz(geom["latCell"], geom["lonCell"]), members, vc.ANALYSIS_VARIABLES, **opts),
                            beta_ens=0.25)

    receipt = json.loads((tmp_path / "out" / "receipt.json").read_text())
    geom, var, res = _api_run(data / "x1.2562.invariant.nc", data / f"mpasout.{SLOT_DATES[1]}.nc", B, obs[:1], (3,))
    # the GPU hybrid builds its ensemble factor with run-to-run differences near 1e-7 (seen CLI vs API on pb),
    # (WOOF_DETERMINISTIC=1 does not remove it: RdaEnsembleB's CUDA noise), so this lane is a tolerance gate; the oracle lanes above are the word gates
    assert receipt["final"]["j"] == pytest.approx(res.final.j, rel=1e-6)
    assert receipt["loops"][0]["quadratic_j"] == pytest.approx([float(c) for c in res.loops[0].solve.cost], rel=1e-6)
