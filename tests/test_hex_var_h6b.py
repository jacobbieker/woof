"""woof.hex.var (H6b): ``woof hex var`` with ``cost type: 3dfgat|4dfgat`` (the door over H6's FGAT code).

The synthetic tests run everywhere (the H5a mesh and files, CPU only).  The MPAS-JEDI 4.0.1 test runs
when ``WOOF_MPASJEDI_H6_DATA`` names the H6 oracle directory (see ``tests/test_hex_var_h6.py``): the
CLI, on the 3dfgat and 4dfgat ctests' observations, UFO filters and MPASstatic B, in exact mode.
"""
from __future__ import annotations

import itertools
import json
import os
from pathlib import Path

import numpy as np
import pytest

from woof.hex.var import varchange as vc

from tests.test_hex_var_h5a import case, mesh  # noqa: F401  (fixtures)

WINDOW = ("2018-04-14T21:00:00Z", "2018-04-15T03:00:00Z")


def _main(*args: str) -> int:
    from woof.hex.cli import main

    return main(["var", *args])


def _ioda(root: Path, case, seconds: int) -> Path:
    """One radiosonde report ``seconds`` after 2018-04-14T00:00Z, with an observed value off the background."""

    from netCDF4 import Dataset

    path = root / "obs.nc4"
    with Dataset(path, "w") as ds:
        ds.createDimension("Location", 2)
        g = ds.createGroup("MetaData")
        var = g.createVariable("dateTime", "i8", ("Location",))
        var.units = "seconds since 2018-04-14T00:00:00Z"
        var[:] = np.array([seconds, seconds + 600], np.int64)
        for name, value in (("latitude", (10.0, 12.0)), ("longitude", (20.0, 22.0)), ("pressure", (50000.0, 60000.0))):
            g.createVariable(name, "f8", ("Location",))[:] = np.array(value)
        for group, value in (("ObsValue", 260.0), ("ObsError", 1.0)):
            ds.createGroup(group).createVariable("airTemperature", "f8", ("Location",))[:] = np.array([value] * 2)
    return path


def _config(root: Path, case, ioda: Path, *, extra: str = "", background: bool = True, slots: int = 9, form: str = "mpasout",
            cost: str = "3dfgat", tstep: str = "2700") -> Path:
    cfg = root / f"{cost}.yaml"
    cfg.write_text(f"""
window: {{begin: '{WINDOW[0]}', end: '{WINDOW[1]}'}}
geometry: {case['geometry']}
{f"background: {case[form]}" if background else ""}
mode: exact
cost type: {cost}
tstep: {tstep}
slot backgrounds: [{', '.join([str(case[form])] * slots)}]
covariance: {{kind: mpas static, var scaling: {{air_temperature: 2.0}}}}
observations:
- name: Radiosonde
  file: {ioda}
  simulated variables: [airTemperature]
  obs operator: {{name: VertInterp}}
outer loops:
- {{ninner: 4}}
{extra}""", encoding="utf-8")
    return cfg


def _plain(cfg: Path, root: Path) -> Path:
    text = "".join(ln + "\n" for ln in cfg.read_text().splitlines()
                   if not ln.startswith(("cost type", "tstep", "slot backgrounds")))
    out = root / "plain.yaml"
    out.write_text(text, encoding="utf-8")
    return out


@pytest.mark.parametrize("cost, anchor", [("3dfgat", 4), ("4dfgat", 0)])
def test_the_anchor_slot_is_the_background(tmp_path, case, monkeypatch, cost, anchor):
    """Slot files in time order (distinguishable states); the analysis background defaults to the
    window midpoint (3dfgat) or start (4dfgat) slot, and the trajectory keeps the file order."""

    import shutil

    from netCDF4 import Dataset

    from woof.hex.var import fgat

    files = []
    for k in range(9):
        f = tmp_path / f"slot{k}.nc"
        shutil.copyfile(case["init_with_pressure"], f)
        with Dataset(f, "r+") as ds:
            ds["theta"][:] = np.asarray(ds["theta"][:]) * (1.0 + 0.01 * k)
        files.append(f)
    cfg = _config(tmp_path, case, _ioda(tmp_path, case, 86400 + 1200), background=False, cost=cost)
    cfg.write_text(cfg.read_text().replace("slot backgrounds: [", "slot backgrounds: [" + ", ".join(map(str, files)) + "] #["),
                   encoding="utf-8")
    seen = {}

    class Spy(fgat.HexFGAT):
        def __init__(self, geom, trajectory, B, spaces, **kw):
            seen["theta"] = [float(np.asarray(t["theta"]).mean()) for t in trajectory]
            seen["background"] = float(np.asarray(kw["background"][vc.TH]).mean())
            seen["kind"] = kw["kind"]
            raise fgat.FgatRefusal("spy")

    monkeypatch.setattr(fgat, "HexFGAT", Spy)
    assert _main(str(cfg), "--out", str(tmp_path / "out")) == 2
    assert seen["kind"] == cost and seen["theta"] == sorted(seen["theta"]) and len(set(seen["theta"])) == 9
    assert seen["background"] == seen["theta"][anchor]


@pytest.mark.parametrize("cost", ["3dfgat", "4dfgat"])
def test_a_constant_trajectory_is_the_3dvar_run(tmp_path, case, cost):
    ioda = _ioda(tmp_path, case, 86400 + 1200)
    cfg = _config(tmp_path, case, ioda, cost=cost, background=cost == "4dfgat", form="init_with_pressure")
    plain = _plain(_config(tmp_path, case, ioda, cost=cost, form="init_with_pressure"), tmp_path)
    assert _main(str(cfg), "--out", str(tmp_path / "fgat"), "--bundle", str(tmp_path / "bundle"),
                 "--mesh-id", "synthetic") == 0
    assert _main(str(plain), "--out", str(tmp_path / "ref")) == 0
    got = json.loads((tmp_path / "fgat" / "receipt.json").read_text())
    ref = json.loads((tmp_path / "ref" / "receipt.json").read_text())
    assert got["cost_type"] == cost and got["tstep_s"] == 2700 and "cost_type" not in ref
    assert got["final"]["nobs"] == ref["final"]["nobs"] == {"Radiosonde": 2}
    assert got["final"]["j"] < got["loops"][0]["j"] or got["loops"][0]["jb"] == 0.0
    for a, b in zip(got["loops"], ref["loops"]):
        assert a["nobs"] == b["nobs"]
        assert abs(a["j"] - b["j"]) <= 1e-12 * abs(b["j"]), (a["j"], b["j"])
        assert abs(a["jo"]["Radiosonde"] - b["jo"]["Radiosonde"]) <= 1e-12 * b["jo"]["Radiosonde"]
    if cost == "3dfgat":   # one outer loop's linearisation either way: the analysis is the same to rounding
        from netCDF4 import Dataset

        with Dataset(tmp_path / "fgat" / "analysis.nc") as a, Dataset(tmp_path / "ref" / "analysis.nc") as b:
            for n in ("theta", "qv", "rho"):
                x, y = np.asarray(a[n][:], np.float64), np.asarray(b[n][:], np.float64)
                assert np.abs(x - y).max() <= 1e-6 * np.abs(y).max()
    manifest = json.loads((tmp_path / "bundle" / "manifest.json").read_text())
    assert f"hex-{cost}" in json.dumps(manifest)
    assert list(manifest["notes"]) == [cost]   # the bundle's notes carry the cost type's name


def test_the_full_linear_form_is_opt_in(tmp_path, case, capsys):
    """``linearisation: full`` reaches the run and its receipt; exact mode refuses it, as it does a typo."""

    ioda = _ioda(tmp_path, case, 86400 + 1200)
    cfg = _config(tmp_path, case, ioda, form="init_with_pressure")
    text = cfg.read_text()
    receipts = {}
    for name in ("ufo", "full"):
        cfg.write_text(text.replace("mode: exact", f"mode: correct\nlinearisation: {name}"), encoding="utf-8")
        assert _main(str(cfg), "--out", str(tmp_path / name)) == 0
        receipts[name] = json.loads((tmp_path / name / "receipt.json").read_text())
    assert receipts["full"]["linearisation"] == "full" and "linearisation" not in receipts["ufo"]
    assert receipts["full"]["loops"][0]["j"] == receipts["ufo"]["loops"][0]["j"]    # the same nonlinear cost
    assert receipts["full"]["final"]["j"] < receipts["full"]["loops"][0]["j"]
    assert receipts["full"]["loops"][0]["quadratic_j"][-1] != receipts["ufo"]["loops"][0]["quadratic_j"][-1]
    capsys.readouterr()
    for old, new, why in (("mode: exact", "mode: exact\nlinearisation: full", "no MPAS-JEDI counterpart"),
                          ("mode: exact", "mode: correct\nlinearisation: tangent", "ufo or full")):
        cfg.write_text(text.replace(old, new), encoding="utf-8")
        assert _main(str(cfg), "--out", str(tmp_path / "no")) == 2
        assert why in capsys.readouterr().err


def test_refusals(tmp_path, case, capsys):
    ioda = _ioda(tmp_path, case, 86400)
    base = _config(tmp_path, case, ioda)
    counter = itertools.count()

    def refuses(cfg: Path, fragment: str) -> None:
        capsys.readouterr()
        out = tmp_path / f"o{next(counter)}"
        assert _main(str(cfg), "--out", str(out)) == 2
        assert fragment in capsys.readouterr().err, fragment

    def edit(old: str, new: str, name: str) -> Path:
        p = tmp_path / name
        p.write_text(base.read_text().replace(old, new), encoding="utf-8")
        return p

    refuses(edit("cost type: 3dfgat", "cost type: 4dpsas", "a.yaml"), "cost type: '4dpsas'")
    refuses(edit("tstep: 2700\n", "", "b.yaml"), "give tstep")
    refuses(edit("tstep: 2700", "tstep: PT50M", "c.yaml"), "not a whole number")
    refuses(edit("tstep: 2700", "tstep: banana", "d.yaml"), "not seconds or an ISO 8601 duration")
    refuses(edit("tstep: 2700", "tstep: 1350.5", "e.yaml"), "positive whole number")
    (tmp_path / "s").mkdir()
    refuses(_config(tmp_path / "s", case, ioda, slots=8), "9 files are needed")
    refuses(edit("tstep: 2700", "tstep: 7200", "f.yaml"), "midpoint")            # 3dfgat: no slot at the midpoint
    refuses(edit("air_temperature: 2.0", "air_temperature: -1.0", "g.yaml"), "magnitude")
    refuses(edit("air_temperature: 2.0", "not_a_variable: 1.0", "h.yaml"), "not analysis variables")
    refuses(edit("var scaling:", "var_scaling:", "i.yaml"), "takes only var scaling")
    plain = _plain(base, tmp_path)
    stray = tmp_path / "stray.yaml"
    stray.write_text(plain.read_text() + "tstep: 2700\n", encoding="utf-8")
    refuses(stray, "belong to cost type 3dfgat or 4dfgat")


H6_DATA = os.environ.get("WOOF_MPASJEDI_H6_DATA")


@pytest.mark.parametrize("kind", ["3dfgat", "4dfgat"])
def test_cli_on_the_mpasjedi_ctests(tmp_path, kind):
    """The CLI on the ctest's observations and UFO filters, with slot backgrounds that are MPAS-JEDI's own
    ``State::write`` files (binary64 states without pressure_base: the background's f32 one is used), so
    the first-loop costs only roughly agree with the dumped-trajectory run (test_hex_var_h6.py, 1e-10, the
    parity gate): a few borderline QC decisions flip.  This gates the door's wiring, not the arithmetic."""

    if not H6_DATA:
        pytest.skip("WOOF_MPASJEDI_H6_DATA is not set")
    import yaml

    data = Path(H6_DATA)
    ref = Path(__file__).resolve().parents[1] / f"tools/mpasjedi_oracle/h6/{kind}_h6.yaml"
    observers = yaml.safe_load(ref.read_text())["cost function"]["observations"]["observers"]
    files = {"Radiosonde": "sondes_obs_2018041500_m.nc4", "GnssroRefNCEP": "gnssro_obs_2018041500_s.nc4",
             "SfcCorrected": "sfc_obs_2018041500_m.nc4"}
    obs = []
    for o in observers:
        skip = {"observation alias file"}
        ent = {"name": o["obs space"]["name"], "file": str(data / "obs" / files[o["obs space"]["name"]]),
               "simulated variables": o["obs space"]["simulated variables"],
               "obs operator": {k: v for k, v in o["obs operator"].items() if k not in skip},
               "obs filters": o.get("obs filters") or []}
        if o.get("linear obs operator"):
            ent["linear obs operator"] = {k: v for k, v in o["linear obs operator"].items() if k not in skip}
        obs.append(ent)
    states = data / "h6" / "states"
    stamps = ["21.00.00", "21.45.00", "22.30.00", "23.15.00", "00.00.00", "00.45.00", "01.30.00", "02.15.00", "03.00.00"]
    days = ["2018-04-14"] * 4 + ["2018-04-15"] * 5
    slot_files = [states / f"mpas.h6_4dfgat.{d}_{s}.nc" for d, s in zip(days, stamps)]
    cfg = tmp_path / f"{kind}.yaml"
    cfg.write_text(yaml.safe_dump({
        "window": {"begin": WINDOW[0], "end": WINDOW[1]}, "geometry": str(data / "x1.2562.invariant.nc"),
        "background": str(data / "mpasout.2018-04-14_21.00.00.nc"), "mode": "exact", "cost type": kind,
        "tstep": "PT45M", "slot backgrounds": [str(p) for p in slot_files], "covariance": {"kind": "mpas static"},
        "pressure base": str(data / "mpasout.2018-04-14_21.00.00.nc"), "observations": obs,
        "outer loops": [{"ninner": 10, "gradient norm reduction": 1e-10}] * (2 if kind == "4dfgat" else 1)}))
    assert _main(str(cfg), "--out", str(tmp_path / "out")) == 0
    receipt = json.loads((tmp_path / "out" / "receipt.json").read_text())
    from tests.test_hex_var_h6 import _jo_log

    want, _jb = _jo_log(data / "h6" / f"h6_{kind}.run.ref")[0]
    got = receipt["loops"][0]
    for name, (jo, nobs) in want.items():
        if name != "Radiosonde":   # the others are sensitive to the surface/base pressure the slot files lack
            continue
        assert abs(got["nobs"][name] - nobs) <= max(1, 0.02 * nobs), (name, got["nobs"][name], nobs)
        assert abs(got["jo"][name] - jo) <= 2e-2 * jo, (kind, name, got["jo"][name], jo)

    # the door is the Python API on the same files, word for word
    from woof.hex.var import bmatrix as bm
    from woof.hex.var import fgat, ioda
    from woof.hex.var import increment_io as io
    from woof.hex.var.geometry import HexVarGeometry
    from woof.hex.var.obs import ObsSpaceConfig
    from woof.hex.var.threedvar import BACKGROUND_FIELDS, state_from_background

    geom = HexVarGeometry.from_mpas_file(data / "x1.2562.invariant.nc")
    bgf = data / "mpasout.2018-04-14_21.00.00.nc"
    names = [n for n in BACKGROUND_FIELDS if n != "pressure_base"]

    def read(path):
        f = io.read_fields(path, names, optional=("u10", "v10", *vc.HYDROMETEORS))
        f.update(io.read_fields(bgf, ["pressure_base"]))
        return f

    spaces = [ObsSpaceConfig(ioda.read_obs_space(Path(o["file"]), *WINDOW, name=o["name"]), o["simulated variables"],
                             o["obs operator"], o.get("linear obs operator"), filters=o["obs filters"]) for o in obs]
    slots = fgat.Slots.make(*WINDOW, 2700)
    traj = [read(f) for f in slot_files]
    anchor = read(bgf)
    api = fgat.HexFGAT(geom, traj, bm.MpasStaticB(mode="exact"), spaces, slots=slots, kind=kind,
                       background=state_from_background(anchor), mode="exact").run(
        (10, 10) if kind == "4dfgat" else (10,), tolerance=1e-10)
    for a, b in zip(receipt["loops"], api.loops):
        assert a["j"] == b.evaluation.j and a["jo"] == b.evaluation.jo and a["nobs"] == b.evaluation.nobs
    assert receipt["final"]["j"] == api.final.j
