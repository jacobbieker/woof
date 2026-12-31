"""woof.hex.var.var4d: hex 4D-Var, by an identical-twin experiment.

There is no external 4D-Var for MPAS (MPAS-JEDI has no tangent-linear MPAS), so the driver's gates are its own
cost function's gradient and an identical twin: a truth made by an increment to the background, observed through
the window, must be recovered better than the background, and better than by 4DFGAT, whose identity model does not
move the increment.  The driver's logic runs everywhere with a small linear stand-in for the window; the twin runs
on CUDA with ``WOOF_MPASJEDI_H7_DATA`` (see ``tests/test_hex_var_window.py``).
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from woof.hex.var import bmatrix as bm
from woof.hex.var import varchange as vc
from woof.hex.var.fgat import HexFGAT
from woof.hex.var.fourd import FourDRefusal, IdentityModel
from woof.hex.var.ioda import ObsSpace
from woof.hex.var.obs import HexObsTerm, ObsSpaceConfig
from woof.hex.var.threedvar import add_increment_state, analysis_fields
from woof.hex.var.var4d import HexVar4D, OuterLoopRaisedJ, outer_change
from woof.hex.var.window import HexWindowModel
from tests.test_hex_var_h5a import case, mesh  # noqa: F401  (fixtures)
from tests.test_hex_var_window import DATA, window  # noqa: F401

SONDE = ("airTemperature", "windEastward", "windNorthward", "specificHumidity")
ERROR = {"airTemperature": 0.5, "windEastward": 1.0, "windNorthward": 1.0, "specificHumidity": 2e-4}


def _spaces(geom, slots, n, seed=0):
    """``n`` seeded reports per slot after the first, anywhere on the sphere between 900 and 250 hPa."""

    rng = np.random.default_rng(seed)
    m = n * (slots.n - 1)
    meta = {"latitude": np.degrees(np.arcsin(rng.uniform(-1, 1, m))), "longitude": rng.uniform(0, 360, m),
            "pressure": rng.uniform(25000.0, 90000.0, m)}
    groups = {"MetaData": meta, "ObsValue": {v: np.zeros(m) for v in SONDE},
              "ObsError": {v: np.full(m, e) for v, e in ERROR.items()}}
    obs = ObsSpace("twin", groups, m, np.ones(m, dtype=bool), np.repeat(slots.times[1:], n))
    return [ObsSpaceConfig(obs, list(SONDE), {"name": "VertInterp"})]


def _observe(geom, slots, states, spaces):
    from woof.hex.var.fgat import Trajectory

    term = HexObsTerm(geom, Trajectory(slots, states, None), spaces)
    for j, v in enumerate(SONDE):
        spaces[0].obs.groups["ObsValue"][v] = term.spaces[0].hofx[:, j].copy()
    return spaces


def _wave(geom, amplitude=1.0):
    lat, lon = geom["latCell"][:, None], geom["lonCell"][:, None]
    k = (np.arange(geom.n_levels) + 0.5) / geom.n_levels
    shape = np.cos(lat) ** 2 * np.sin(np.pi * k)
    return {vc.T: 2.0 * amplitude * shape * np.cos(3 * lon), vc.UZ: 5.0 * amplitude * shape * np.sin(2 * lon),
            vc.UM: 4.0 * amplitude * shape * np.cos(4 * lon)}


def _b(humidity=1e-12):
    return bm.MpasStaticB(var_scaling={vc.T: 2.0, vc.SH: humidity, vc.UZ: 9.0, vc.UM: 9.0, vc.PS: 1e2})


class HumidityB:
    """``_b`` with a humidity error of a tenth of the background's humidity in each cell."""

    def __init__(self, state):
        self.block = bm.StdDevBlock({vc.SH: 0.1 * np.maximum(state[vc.SH], 0.0) + 1e-8})
        self.rest = _b(1.0)
        self.variables = self.rest.variables

    def multiply(self, dx):
        return self.rest.multiply(self.block.multiply(self.block.multiply(dx)))

    def inverse_multiply(self, dx):
        return self.rest.inverse_multiply(self.block.inverse(self.block.inverse(dx)))


def _gradient(var, state, dx, h):
    """(d/dh of the nonlinear Jo along dx by differences, the driver's own gradient dotted with dx)."""

    def jo(s):
        var._qc = None
        term, invvar, ydep = var._obs(s)
        return 0.5 * float(np.dot(ydep, ydep * invvar))

    var._qc = None
    term, invvar, ydep = var._obs(state)
    g = term.ad(ydep * invvar)
    up, down = (jo(add_increment_state(var.geom, state, {k: s * h * v for k, v in dx.items()})) for s in (1, -1))
    return (up - down) / (2 * h), sum(float(np.sum(g[k] * v)) for k, v in dx.items())


# ---------------------------------------------------------------------------------------------
# the driver with a stand-in window (every host)
# ---------------------------------------------------------------------------------------------
class Persistence:
    """A window whose forecast is its start state: the driver is then HexFGAT's 4DFGAT."""

    class Run(IdentityModel):
        variables = start = at_slots = None

    def __init__(self, slots):
        self.slots, self.starts = slots, []

    def run(self, fields, state):
        assert "w" in fields
        self.starts.append(fields)
        r = self.Run()
        r.states = [dict(state) for _ in range(self.slots.n)]
        return r


@pytest.fixture(scope="module")
def small():
    from woof.hex.graded_mesh import graded_sphere_mesh
    from woof.hex.var.fgat import Slots
    from woof.hex.var.geometry import HexVarGeometry

    mesh = graded_sphere_mesh(level=2, dtype=np.float64)  # noqa: F811
    n, nlev = mesh.arrays["latCell"].size, 8
    geom = HexVarGeometry.from_mesh(mesh, zgrid=np.broadcast_to(np.linspace(0.0, 16000.0, nlev + 1), (n, nlev + 1)).copy())
    p = 101325.0 * np.exp(-geom.zmid / 7600.0)
    t = np.maximum(290.0 - 0.0065 * geom.zmid, 216.0)
    qv = np.full(p.shape, 1e-4)
    zero = np.zeros(p.shape)
    fields = {"theta": t * (vc.P0 / p) ** vc.KAPPA, "qv": qv, "rho": p / (vc.RGAS * t), "pressure_base": p, "pressure_p": zero,
              "surface_pressure": p[:, 0] * 1.05, "uReconstructZonal": zero + 10.0, "uReconstructMeridional": zero,
              "u": np.zeros((geom.n_edges, nlev)), "w": np.zeros((n, nlev + 1))}
    return geom, Slots(0, 7200, 3600), fields


def test_a_window_that_stands_still_is_4dfgat(small):
    geom, slots, fields = small
    model = Persistence(slots)
    spaces = _spaces(geom, slots, 60)
    var = HexVar4D(geom, fields, _b(), spaces, model=model)
    truth = add_increment_state(geom, var.xb, _wave(geom))
    _observe(geom, slots, [truth] * slots.n, spaces)
    got = var.run((6, 6), tolerance=1e-8)
    ref = HexFGAT(geom, [fields] * slots.n, _b(), spaces, slots=slots, kind="4dfgat").run((6, 6), tolerance=1e-8)
    for a, b in zip([*(lp.evaluation for lp in got.loops), got.final], [*(lp.evaluation for lp in ref.loops), ref.final]):
        assert abs(a.j - b.j) <= 1e-9 * abs(b.j) and a.nobs == b.nobs
    # 0.21 on the level-2 sphere since it closes (zoom 6.2, not an
    # overlapping-kite zoom 12); the bound asks for a fourfold drop.
    assert got.final.j < 0.25 * got.loops[0].evaluation.j
    # one run per outer loop and one at the analysis, each from that loop's own start
    assert len(model.starts) == 3
    assert np.array_equal(model.starts[-1]["theta"], analysis_fields(got.state)["theta"])
    assert model.starts[-1]["w"] is fields["w"]


def test_refusals(small):
    geom, slots, fields = small
    with pytest.raises(FourDRefusal, match="no tangent-linear MPAS"):
        HexVar4D(geom, fields, _b(), [], model=None, mode="exact")
    with pytest.raises(FourDRefusal, match="w included"):
        HexVar4D(geom, {k: v for k, v in fields.items() if k != "w"}, _b(), [], model=None)
    # an operator on fields the core does not forecast would see the window start's in every slot
    scaled = ObsSpaceConfig(_spaces(geom, slots, 5)[0].obs, ["windEastward"], {
        "name": "VertInterp", "hofx scaling field": "wind_reduction_factor_at_10m", "hofx scaling field group": "GeoVaLs"})
    with pytest.raises(FourDRefusal, match="does not forecast"):
        HexVar4D(geom, {**fields, "u10": np.ones(geom.n_cells), "v10": np.ones(geom.n_cells)}, _b(), [scaled], model=None)
    plain = {"name": "VertInterp"}
    skin = [{"filter": "Domain Check", "where": [{"variable": {"name": "GeoVaLs/skin_temperature_at_surface"}, "minvalue": 270.0}]}]
    for extra in ({"linear_operator": scaled.operator}, {"filters": skin}):
        with pytest.raises(FourDRefusal, match="does not forecast"):
            HexVar4D(geom, fields, _b(), [ObsSpaceConfig(scaled.obs, ["windEastward"], plain, **extra)], model=None)


# ---------------------------------------------------------------------------------------------
# woof hex var, cost type 4dvar
# ---------------------------------------------------------------------------------------------
def _door(tmp_path, case):  # noqa: F811
    """A 4dvar configuration over the synthetic files (4DFGAT's, less its slot files and mode exact)."""

    from tests.test_hex_var_h6b import _config, _ioda

    cfg = _config(tmp_path, case, _ioda(tmp_path, case, 86400 + 1200), cost="4dvar", tstep="3600", form="init_with_pressure")
    text = "".join(ln + "\n" for ln in cfg.read_text().splitlines() if not ln.startswith("slot backgrounds"))
    text = text.replace("2018-04-14T21:00:00Z", "2018-04-15T00:00:00Z")   # when the files are valid
    cfg.write_text(text.replace("mode: exact", "mode: correct\nwindow model: {dt: 600, config: {config_smdiv: 0.2}}"))
    return cfg


def test_the_door_runs_the_window(tmp_path, case, monkeypatch):  # noqa: F811
    """The configuration reaches the window model and the receipt (a stand-in window, so that every host runs it)."""

    import json

    from woof.hex.var import window as W
    from tests.test_hex_var_h6b import _main

    made = []

    class Stub(Persistence):
        def __init__(self, geom, grid_file, reference_file, slots, *, dt, config=None):
            super().__init__(slots)
            self.dt, self.settings, self.files = dt, dict(config), (str(grid_file), str(reference_file))
            made.append(self)

    monkeypatch.setattr(W, "HexWindowModel", Stub)
    assert _main(str(_door(tmp_path, case)), "--out", str(tmp_path / "out")) == 0
    model, = made
    assert model.files == (str(case["geometry"]), str(case["init_with_pressure"]))
    assert model.slots.tstep == 3600 and model.slots.n == 4 and len(model.starts) >= 2
    got = json.loads((tmp_path / "out" / "receipt.json").read_text())
    assert got["cost_type"] == "4dvar" and got["tstep_s"] == 3600
    assert got["window_model"] == {"dt_s": 600.0, "settings": {"config_smdiv": 0.2}}
    for lp, after in zip(got["loops"], [*got["loops"][1:], got["final"]]):
        assert lp["j_change"] == after["j"] - lp["j"]
        assert lp["predicted_j_change"] == lp["quadratic_j"][-1] - lp["quadratic_j"][0]
    assert got["final"]["nobs"] == {"Radiosonde": 2} and got["final"]["j"] < got["loops"][0]["j"]


def test_the_door_checks_the_backgrounds_time(tmp_path, case, monkeypatch, capsys):  # noqa: F811
    import shutil

    from netCDF4 import Dataset

    from woof.hex.var import window as W
    from tests.test_hex_var_h6b import _main

    class Stub(Persistence):
        dt, settings = 600.0, {}

        def __init__(self, geom, grid_file, reference_file, slots, **_):
            super().__init__(slots)

    monkeypatch.setattr(W, "HexWindowModel", Stub)
    bg = tmp_path / "bg.nc"
    shutil.copyfile(case["init_with_pressure"], bg)
    cfg = _door(tmp_path, {**case, "init_with_pressure": bg})
    for stamp, code in (("2018-04-15_00:00:00", 0), ("2018-04-14_21:00:00", 2)):
        with Dataset(bg, "r+") as ds:
            row = np.frombuffer(stamp.ljust(ds["xtime"].shape[-1]).encode(), dtype="S1")
            ds["xtime"][:] = row[None] if ds["xtime"].ndim == 2 else row
        capsys.readouterr()
        assert _main(str(cfg), "--out", str(tmp_path / f"t{code}")) == code
    assert "valid at 2018-04-14_21:00:00" in capsys.readouterr().err

    from woof.hex.var.door import VarConfigRefusal, _starts_at

    for begin, ok in (("2018-04-14T21:00:00Z", True), ("2018-04-14T21:00Z", True), ("2018-04-15T00:00:00+03:00", True),
                      ("2018-04-14T21:00:00", True), ("2018-04-14T21:00:00+03:00", False)):
        if ok:
            _starts_at(bg, begin)
        else:
            with pytest.raises(VarConfigRefusal, match="valid at"):
                _starts_at(bg, begin)


def test_the_door_refuses(tmp_path, case, capsys):  # noqa: F811
    from tests.test_hex_var_h6b import _main

    cfg = _door(tmp_path, case)
    text = cfg.read_text()
    model = "window model: {dt: 600, config: {config_smdiv: 0.2}}"
    for old, new, why in (("mode: correct", "mode: exact", "no mode exact"),
                          (model, "", "give window model"),
                          (model, "window model: {dt: fast}", "dt is a number"),
                          (model, "window model: {dt: 600, steps: 3}", "takes dt and config"),
                          (model, "window model: {dt: 7}", "whole number"),
                          ("tstep: 3600", "", "give tstep"),
                          ("cost type: 4dvar", "cost type: 3dvar", "window model belongs")):
        assert old in text
        cfg.write_text(text.replace(old, new))
        capsys.readouterr()
        assert _main(str(cfg), "--out", str(tmp_path / "no")) == 2, new
        assert why in capsys.readouterr().err, why


# ---------------------------------------------------------------------------------------------
# the identical twin (CUDA, x1.2562)
# ---------------------------------------------------------------------------------------------
TWIN = (vc.T, vc.UZ, vc.UM, vc.SH)


def _truth_error(geom, state):
    """The twin's initial error: waves in temperature and wind, and a tenth of the humidity."""

    lat, lon = geom["latCell"][:, None], geom["lonCell"][:, None]
    column = np.sin(np.pi * (np.arange(geom.n_levels) + 0.5) / geom.n_levels)
    return {**_wave(geom), vc.SH: 0.1 * np.maximum(state[vc.SH], 0.0) * np.cos(lat) ** 2 * np.cos(2 * lon) * column}


def _twin(geom, model, fields, state, run):
    truth0 = add_increment_state(geom, state, _truth_error(geom, state))
    truth = model.run({**fields, **analysis_fields(truth0)}, truth0)
    spaces = _observe(geom, model.slots, truth.states, _spaces(geom, model.slots, 1500))
    return SimpleNamespace(geom=geom, model=model, fields=fields, state=state, run=run, truth0=truth0, truth=truth,
                           spaces=spaces)


@pytest.fixture(scope="module")
def twin(window):  # noqa: F811
    return _twin(*window)


@pytest.fixture(scope="module")
def unlimited(window):  # noqa: F811
    """The same twin, truth included, in a window without the monotonic limiter."""

    geom, on, fields, state, _ = window
    root = Path(DATA)
    model = HexWindowModel(geom, root / "x1.2562.invariant.nc", root / "mpasout.2018-04-14_21.00.00.nc", on.slots,
                           dt=on.dt, config={"config_monotonic": False})
    return _twin(geom, model, fields, state, model.run(fields, state))


def test_the_gradient_is_that_of_the_cost(twin):
    var = HexVar4D(twin.geom, twin.fields, HumidityB(twin.state), twin.spaces, model=twin.model, linearisation="full")
    fd, ad = _gradient(var, twin.state, _truth_error(twin.geom, twin.state), 0.1)
    print("gradient", fd, ad, abs(fd / ad - 1))
    assert abs(fd / ad - 1) < 5e-3


def _recovers(twin):
    """Runs the twin: the analysis is closer to the truth than the background and than 4DFGAT's, variable by variable.
    (Surface pressure has no error in the twin and no observation.)"""

    geom, B = twin.geom, HumidityB(twin.state)

    def error(state, truth):
        return {v: float(np.sqrt(np.mean((state[v] - truth[v]) ** 2))) for v in TWIN}

    var = HexVar4D(geom, twin.fields, B, twin.spaces, model=twin.model, linearisation="full")
    r = var.run((15, 15), tolerance=1e-6, log=print)
    last = twin.model.slots.n - 1
    end = {"background": error(twin.run.states[last], twin.truth.states[last]),
           "4dvar": error(var.trajectory.states[last], twin.truth.states[last])}
    fgat = HexFGAT(geom, twin.run.states, B, twin.spaces, slots=twin.model.slots, kind="4dfgat",
                   background=twin.state, linearisation="full").run((30,), tolerance=1e-6)
    start = {"background": error(twin.state, twin.truth0), "4dvar": error(r.state, twin.truth0),
             "4dfgat": error(fgat.state, twin.truth0)}
    print("start", start, "end", end)
    for v in TWIN:
        assert start["4dvar"][v] < start["background"][v], v
        assert start["4dvar"][v] < start["4dfgat"][v], v
        assert end["4dvar"][v] < end["background"][v], v
    return var, B, r


@pytest.mark.filterwarnings("ignore::woof.hex.var.var4d.OuterLoopRaisedJ")
def test_it_recovers_an_identical_twin(twin):
    """The core's default settings.  Its monotonic limiter does not answer to grid-scale humidity increments as its
    tangent linear does, so the second loop may raise J a little (3.4 of 2237 on x1.2562; docs/var.md): what is gated
    here is the analysis, and the minimum in the next test."""

    _, _, r = _recovers(twin)
    first, second = r.loops[0].evaluation.j, r.loops[1].evaluation.j
    assert r.final.j - second < 0.01 * (first - second)   # the second loop keeps the first one's gain


def test_without_the_limiter_it_stops_at_the_minimum(unlimited):
    """Each loop changes J as its inner loop predicted, and the analysis is the cost's minimum: the Hessian is at
    least B^-1, so g^T B g / 2 bounds how far J lies above its minimum, and an excess of 1/2 is one standard deviation
    of the analysis error.  Below 1, the minimiser's own error is smaller than the uncertainty the analysis claims."""

    var, B, r = _recovers(unlimited)
    for predicted, actual in (outer_change(lp, ev) for lp, ev in zip(r.loops, [r.loops[1].evaluation, r.final])):
        assert actual < 0.0 and abs(actual - predicted) < 0.1 * abs(predicted), (predicted, actual)
    total = {k: sum(lp.dx[k] for lp in r.loops) for k in r.loops[0].dx}
    term, invvar, ydep = var._obs(r.state)
    g, gb = term.ad(ydep * invvar), B.inverse_multiply(total)
    g = {k: g[k] + gb[k] for k in total}
    bg = B.multiply(g)
    left = float(sum(np.sum(g[k] * bg[k]) for k in g))
    print("g^T B g at the analysis", left)
    assert left < 1.0


def test_a_rise_in_j_is_reported_by_name(small):
    """The second loop's forecast answers against its increment: the log has both changes and the warning its name."""

    geom, slots, fields = small
    spaces = _spaces(geom, slots, 40)

    class Contrary(Persistence):
        def run(self, fields, state):
            r = super().run(fields, state)
            if len(self.starts) > 2:
                r.states = [{**s, vc.T: s[vc.T] + 5.0} for s in r.states]
            return r

    lines = []
    var = HexVar4D(geom, fields, _b(), spaces, model=Contrary(slots), linearisation="full")
    _observe(geom, slots, [add_increment_state(geom, var.xb, _wave(geom))] * slots.n, spaces)
    with pytest.warns(OuterLoopRaisedJ, match="outer loop 2 raised J"):
        r = var.run((3, 3), log=lines.append)
    predicted, actual = outer_change(r.loops[1], r.final)
    assert predicted <= 0.0 < actual
    assert sum("J changed by" in ln and "predicted" in ln for ln in lines) == 2
