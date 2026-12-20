"""woof.hex.var (H6): FGAT on hex, 3D-FGAT and 4DFGAT (lane L-id), and MPAS-JEDI's MPASstatic B.

The synthetic tests run everywhere.  The MPAS-JEDI 4.0.1 parity tests run when
``WOOF_MPASJEDI_H6_DATA`` names a directory holding ``x1.2562.invariant.nc``, the ctest background
``mpasout.2018-04-14_21.00.00.nc``, the ctest IODA files under ``obs/``
(``sondes_obs_2018041500_m.nc4``, ``gnssro_obs_2018041500_s.nc4``, ``sfc_obs_2018041500_m.nc4``)
and the dump ``tools/mpasjedi_oracle/dump_h6.sh`` writes under ``h6/`` (pb:
/mnt/NVME2/woof-work/scratch/hexvarb/h6data).  They need no opt-in: the FGAT ctests use the
MPASstatic B.
"""
from __future__ import annotations

import dataclasses
import os
import re
from pathlib import Path

import numpy as np
import pytest

from woof.hex.var import bmatrix as bm
from woof.hex.var import fgat
from woof.hex.var import varchange as vc
from woof.hex.var.obs import HexObsTerm, ObsSpaceConfig

T0 = 1523739600            # 2018-04-14T21:00:00Z
WINDOW = 21600
TSTEP = 2700


def _rel(a, b) -> float:
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    scale = np.abs(b).max()
    return float(np.abs(a - b).max() / scale) if scale > 0 else float(np.abs(a).max())


# ---------------------------------------------------------------------------------------------
# slots
# ---------------------------------------------------------------------------------------------
def test_slots_follow_oops_sub_windows():
    s = fgat.Slots.make(T0, T0 + WINDOW, TSTEP)
    assert s.n == 9 and s.midpoint == 4 and s.times[-1] == T0 + WINDOW
    t = T0 + np.array([0, 1, 1350, 1351, 4050, 4051, 20250, 20251, 21600, 21601, -5])
    assert s.slot_of(t).tolist() == [-1, 0, 0, 1, 1, 2, 7, 8, 8, -1, -1]
    assert s == fgat.Slots.make("2018-04-14T21:00:00Z", "2018-04-15T03:00:00Z", 2700.0)
    odd = fgat.Slots.make(T0, T0 + 3 * 2701, 2701)        # half = 1350 s: 1 s gaps between slots
    assert odd.slot_of(T0 + np.array([1350, 1351, 1352])).tolist() == [0, -1, 1]
    with pytest.raises(fgat.FgatRefusal):
        fgat.Slots.make(T0, T0 + WINDOW, 2600)            # not a whole number of steps
    with pytest.raises(fgat.FgatRefusal):
        fgat.Slots.make(T0, T0, TSTEP)
    with pytest.raises(fgat.FgatRefusal):
        fgat.Slots.make(T0, T0 + 3 * TSTEP, TSTEP).midpoint   # the midpoint is between steps
    with pytest.raises(fgat.FgatRefusal):
        fgat.Slots.make(T0, T0 + WINDOW, 1.5)


# ---------------------------------------------------------------------------------------------
# the obs term about a trajectory (synthetic mesh, state and obs from the H2a tests)
# ---------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def setup():
    import tests.test_hex_var_h2a as h2a

    geom = h2a.geom.__wrapped__()
    state = h2a.state.__wrapped__(geom)
    rng = np.random.default_rng(5)
    spaces = []
    for c in h2a.spaces.__wrapped__():
        n = c.obs.n_locs
        times = T0 + rng.integers(1, WINDOW + 1, n)
        times[: min(n, 3)] = T0 + np.array([1350, 1351, WINDOW])[: min(n, 3)]   # the slot edges
        spaces.append(dataclasses.replace(c, obs=dataclasses.replace(c.obs, times=times)))
    slots = fgat.Slots.make(T0, T0 + WINDOW, TSTEP)
    return h2a, geom, state, spaces, slots


def _slot_states(state, n, scale=1.0):
    out = []
    for k in range(n):
        s = dict(state)
        s[vc.T] = state[vc.T] + scale * 0.3 * k
        s[vc.UZ] = state[vc.UZ] * (1.0 + scale * 0.05 * k)
        s[vc.SH] = state[vc.SH] * (1.0 + scale * 0.02 * k)
        out.append(s)
    return out


def test_a_constant_trajectory_is_the_3dvar_term(setup):
    h2a, geom, state, spaces, slots = setup
    plain = HexObsTerm(geom, state, spaces)
    rng = np.random.default_rng(1)
    x = h2a._increment(geom, rng)
    y = rng.standard_normal(plain.d.size)
    for linear in (slots.midpoint, None):
        t = HexObsTerm(geom, fgat.Trajectory(slots, [state] * slots.n, linear), spaces)
        for a in ("d", "err", "mask", "hofx"):
            assert np.array_equal(getattr(t, a), getattr(plain, a)), (linear, a)
        assert np.array_equal(t.tl(x), plain.tl(x))
        ad, ref = t.ad(y), plain.ad(y)
        for k in ref:
            if linear is None:   # per-slot adjoint: the same sums in another order
                assert _rel(ad[k], ref[k]) < 1e-13, k
            else:
                assert np.array_equal(ad[k], ref[k]), k


def test_each_observation_sees_its_slot_state(setup):
    h2a, geom, state, spaces, slots = setup
    states = _slot_states(state, slots.n)
    t = HexObsTerm(geom, fgat.Trajectory(slots, states, None), spaces)
    rng = np.random.default_rng(2)
    x = h2a._increment(geom, rng)
    tl = t.tl(x)
    for k in range(slots.n):
        ref = HexObsTerm(geom, states[k], spaces)
        rtl = ref.tl(x)
        for sp, (a, b) in zip(spaces, zip(t.offsets[:-1], t.offsets[1:])):
            nv = len(sp.simulated)
            rows = np.repeat(slots.slot_of(sp.obs.times) == k, nv)
            assert np.array_equal(t.hofx[a:b][rows], ref.hofx[a:b][rows]), (k, sp.obs.name)
            assert np.array_equal(t.mask[a:b][rows], ref.mask[a:b][rows])
            assert np.array_equal(tl[a:b][rows], rtl[a:b][rows]), (k, sp.obs.name)
    # 3D-FGAT: H(x) per slot, the linear GetValues about the midpoint state for every observation
    t3 = HexObsTerm(geom, fgat.Trajectory(slots, states, slots.midpoint), spaces)
    assert np.array_equal(t3.hofx, t.hofx)
    # the linear GetValues is taken about the midpoint state (3D-FGAT) or each slot's (4DFGAT):
    # only virtual temperature's depends on the state here
    from woof.hex.var.geovals import TV, LinearGetValues

    interp = t.spaces[0].interp
    slot = slots.slot_of(spaces[0].obs.times)
    per = fgat.Trajectory(slots, states, None).linear_get_values(geom, interp, (TV,), slot).tl(x)[TV]
    mid = fgat.Trajectory(slots, states, slots.midpoint).linear_get_values(geom, interp, (TV,), slot).tl(x)[TV]
    assert np.array_equal(mid, LinearGetValues(geom, states[slots.midpoint], interp, (TV,)).tl(x)[TV])
    for k in range(slots.n):
        want = LinearGetValues(geom, states[k], interp, (TV,)).tl(x)[TV]
        assert np.array_equal(per[slot == k], want[slot == k])
    assert not np.array_equal(per, mid)


def test_the_per_slot_adjoint(setup):
    h2a, geom, state, spaces, slots = setup
    rng = np.random.default_rng(4)
    for linear in (None, slots.midpoint):
        t = HexObsTerm(geom, fgat.Trajectory(slots, _slot_states(state, slots.n, 2.0), linear), spaces)
        for _ in range(3):
            x = h2a._increment(geom, rng)
            y = rng.standard_normal(t.d.size)
            assert h2a._dot_ok(float(np.dot(t.tl(x), y)), h2a._dot(x, t.ad(y))) < h2a.DOT_TOL


def test_fgat_needs_times(setup):
    h2a, geom, state, spaces, slots = setup
    bare = [dataclasses.replace(spaces[0], obs=dataclasses.replace(spaces[0].obs, times=None))]
    with pytest.raises(fgat.FgatRefusal):
        HexObsTerm(geom, fgat.Trajectory(slots, [state] * slots.n, None), bare)
    with pytest.raises(fgat.FgatRefusal):
        fgat.Trajectory(slots, [state] * 3, None)


# ---------------------------------------------------------------------------------------------
# the drivers
# ---------------------------------------------------------------------------------------------
def _scaled_b():
    return bm.MpasStaticB(var_scaling={vc.T: 0.5, vc.SH: 1e-6, vc.UZ: 2.0, vc.UM: 2.0, vc.PS: 1e4})


def _model_state(state):
    s = dict(state)
    s[vc.QV] = vc.q_to_w(s[vc.SH])
    s[vc.TH] = s[vc.T] * (100000.0 / s[vc.P]) ** 0.2857
    s[vc.RHO] = s[vc.P] / (287.0 * s[vc.T])
    return s


def test_mpas_static_b():
    rng = np.random.default_rng(0)
    x = {v: rng.standard_normal(7 if v in vc.SURFACE else (7, 3)) for v in vc.ANALYSIS_VARIABLES}
    ident = bm.MpasStaticB()
    for v, a in ident.multiply(x).items():
        assert np.array_equal(a, x[v]) and a is not x[v]
    b = bm.MpasStaticB(var_scaling={vc.T: 4.0})
    assert np.array_equal(b.multiply(x)[vc.T], 4.0 * x[vc.T])
    assert np.array_equal(b.inverse_multiply(b.multiply(x))[vc.T], x[vc.T])
    exact = bm.MpasStaticB(var_scaling={vc.T: 4.0}, mode="exact")   # MPAS-JEDI's B^-1 is a copy
    assert np.array_equal(exact.inverse_multiply(x)[vc.T], x[vc.T])
    with pytest.raises(bm.BRefusal):
        bm.MpasStaticB(var_scaling={vc.T: 0.0})


def test_b_mode_must_match_the_run_mode(setup):
    # an exact run with a correct-mode MpasStaticB (the default) mixed modes silently (torch-hex TH40a)
    from woof.hex.var.hybrid import HybridB
    from woof.hex.var.threedvar import HexThreeDVar, ThreeDVarRefusal

    _h2a, geom, state, spaces, _slots = setup
    s = _model_state(state)
    for B in (bm.MpasStaticB(), HybridB([(1.0, bm.MpasStaticB())])):
        with pytest.raises(ThreeDVarRefusal, match="mode='exact'"):
            HexThreeDVar(geom, s, B, spaces, mode="exact")
    HexThreeDVar(geom, s, bm.MpasStaticB(mode="exact"), spaces, mode="exact")
    with pytest.raises(ThreeDVarRefusal, match="mode='correct'"):
        HexThreeDVar(geom, s, bm.MpasStaticB(mode="exact"), spaces)


def test_3dfgat_on_a_constant_trajectory_is_3dvar(setup):
    from woof.hex.var.threedvar import HexThreeDVar

    _h2a, geom, state, spaces, slots = setup
    s = _model_state(state)
    ref = HexThreeDVar(geom, s, _scaled_b(), spaces).run((4, 3), tolerance=1e-8)
    got = fgat.HexFGAT(geom, [s] * slots.n, _scaled_b(), spaces, slots=slots, kind="3dfgat").run(
        (4, 3), tolerance=1e-8)
    for a, b in zip(got.loops, ref.loops):
        assert a.evaluation.j == b.evaluation.j
        for v in a.dx:
            assert np.array_equal(a.dx[v], b.dx[v])
    assert got.final.j == ref.final.j


def test_4dfgat_relinearises_and_takes_a_runner(setup):
    from woof.hex.var.threedvar import HexThreeDVar, add_increment_state

    _h2a, geom, state, spaces, slots = setup
    s = _model_state(state)
    ref = HexThreeDVar(geom, s, _scaled_b(), spaces).run((4,), tolerance=1e-8)
    got = fgat.HexFGAT(geom, [s] * slots.n, _scaled_b(), spaces, slots=slots, kind="4dfgat").run(
        (4,), tolerance=1e-8)
    assert abs(got.final.j - ref.final.j) <= 1e-12 * ref.final.j
    for v in ref.loops[0].dx:
        assert _rel(got.loops[0].dx[v], ref.loops[0].dx[v]) < 1e-12

    states = [_model_state(x) for x in _slot_states(state, slots.n)]
    calls = []

    def runner(x0, k):
        calls.append(k)
        return [add_increment_state(geom, st, {v: x0[v] - states[0][v] for v in vc.ANALYSIS_VARIABLES})
                for st in states]

    var = fgat.HexFGAT(geom, states, _scaled_b(), spaces, slots=slots, kind="4dfgat", runner=runner)
    r = var.run((3, 3), tolerance=1e-8)
    assert calls == [1, 2]
    assert r.final.j < r.loops[0].evaluation.j
    # without a runner: every slot background gets each loop's increment through add_incr
    nr = fgat.HexFGAT(geom, states, _scaled_b(), spaces, slots=slots, kind="4dfgat")
    rn = nr.run((3,), tolerance=1e-8)
    want = add_increment_state(geom, states[5], rn.loops[0].dx)
    assert all(np.array_equal(nr._current[5][v], want[v]) for v in vc.ANALYSIS_VARIABLES)
    with pytest.raises(fgat.FgatRefusal):
        fgat.HexFGAT(geom, states, _scaled_b(), spaces, slots=slots, kind="3dfgat", runner=runner)
    with pytest.raises(fgat.FgatRefusal):
        fgat.HexFGAT(geom, states, _scaled_b(), spaces, slots=slots, kind="4dvar")


# ---------------------------------------------------------------------------------------------
# MPAS-JEDI 4.0.1 parity (the 3dfgat and 4dfgat ctests)
# ---------------------------------------------------------------------------------------------
H6_DATA = os.environ.get("WOOF_MPASJEDI_H6_DATA")
FILES = {"Radiosonde": "sondes_obs_2018041500_m.nc4", "GnssroRefNCEP": "gnssro_obs_2018041500_s.nc4",
         "SfcCorrected": "sfc_obs_2018041500_m.nc4"}
TAGS = {"Radiosonde": "sondes", "GnssroRefNCEP": "gnssroref", "SfcCorrected": "sfc"}


@pytest.fixture(scope="module")
def oracle():
    if not H6_DATA:
        pytest.skip("WOOF_MPASJEDI_H6_DATA is not set")
    return Path(H6_DATA)


def read_traj(path: Path) -> dict[str, np.ndarray]:
    """A ``dump_traj.cc`` state (JEDI names, top-down) as a hex JEDI state (bottom-up)."""

    out = {}
    with open(path, "rb") as f:
        while header := f.readline():
            name, npt, nlev = header.split()
            a = np.fromfile(f, dtype="<f8", count=int(npt) * int(nlev)).reshape(int(npt), int(nlev))
            out[name.decode()] = a[:, 0].copy() if int(nlev) == 1 else a[:, ::-1].copy()
    out.pop("u")   # an edge field, garbage on the cell function space
    return out


def _spaces(kind: str, data: Path):
    import yaml

    from woof.hex.var import ioda

    cfg = yaml.safe_load((Path(__file__).resolve().parents[1] / f"tools/mpasjedi_oracle/h6/{kind}_h6.yaml").read_text())
    out = []
    for o in cfg["cost function"]["observations"]["observers"]:
        name = o["obs space"]["name"]
        space = ioda.read_obs_space(data / "obs" / FILES[name], "2018-04-14T21:00:00Z", "2018-04-15T03:00:00Z",
                                    name=name)
        op = {k: v for k, v in o["obs operator"].items() if k != "observation alias file"}
        lin = o.get("linear obs operator")
        lin = {k: v for k, v in lin.items() if k != "observation alias file"} if lin else None
        out.append(ObsSpaceConfig(space, o["obs space"]["simulated variables"], op, lin,
                                  filters=o.get("obs filters") or []))
    return out


def _trajectory(data: Path, kind: str, run: int) -> list[dict[str, np.ndarray]]:
    """A dumped trajectory.  MPAS re-diagnoses pressure_base in binary64 when the forecast starts
    (the background file holds it in binary32), so the base comes from each state's own p - p'."""

    files = sorted((data / "h6" / "traj" / kind).glob(f"traj{run}.*.f64"))
    assert len(files) == 9, files
    out = []
    for f in files:
        s = read_traj(f)
        s["mpas:pressure_base"] = s[vc.P] - s["pressure_p"]
        s["mpas:pressure_p"] = s["pressure_p"]
        out.append(s)
    return out


@pytest.fixture(scope="module")
def runs(oracle):
    from woof.hex.var import increment_io as io
    from woof.hex.var.geometry import HexVarGeometry
    from woof.hex.var.threedvar import BACKGROUND_FIELDS, state_from_background

    geom = HexVarGeometry.from_mpas_file(oracle / "x1.2562.invariant.nc")
    bg = io.read_fields(oracle / "mpasout.2018-04-14_21.00.00.nc", BACKGROUND_FIELDS, optional=("u10", "v10"))
    slots = fgat.Slots.make("2018-04-14T21:00:00Z", "2018-04-15T03:00:00Z", 2700)
    B = bm.MpasStaticB(mode="exact")
    out = {}
    sp3 = _spaces("3dfgat", oracle)
    traj3 = _trajectory(oracle, "3dfgat", 1)
    out["3dfgat"] = (sp3, fgat.HexFGAT(geom, traj3, B, sp3, slots=slots, kind="3dfgat", mode="exact").run(
        (10,), tolerance=1e-10))
    sp4 = _spaces("4dfgat", oracle)
    traj4 = _trajectory(oracle, "4dfgat", 1)

    def runner(_x0, k):
        return _trajectory(oracle, "4dfgat", k + 1)

    xb = state_from_background(bg)
    xb["mpas:pressure_base"] = traj4[0]["mpas:pressure_base"]
    var4 = fgat.HexFGAT(geom, traj4, B, sp4, slots=slots, kind="4dfgat", runner=runner, background=xb,
                        mode="exact")
    out["4dfgat"] = (sp4, var4.run((10, 10), tolerance=1e-10))
    return out


def _jo_log(path: Path, nspaces: int = 3) -> list[tuple[dict[str, tuple[float, int]], float]]:
    num = r"([-+0-9.eE]+)"
    text = path.read_text()
    rows = re.findall(r"Nonlinear Jo\((\w+)\) = " + num + r", nobs = (\d+)", text)
    jb = [float(v) for v in re.findall(r"Nonlinear Jb = " + num, text)]
    return [({n: (float(j), int(k)) for n, j, k in rows[i:i + nspaces]}, jb[i // nspaces])
            for i in range(0, len(rows), nspaces)]


@pytest.mark.parametrize("kind", ["3dfgat", "4dfgat"])
def test_oracle_costs(oracle, runs, kind):
    _spaces_, res = runs[kind]
    ref = _jo_log(oracle / "h6" / f"h6_{kind}.run.ref")
    ours = [lp.evaluation for lp in res.loops] + [res.final]
    assert len(ref) == len(ours) == (2 if kind == "3dfgat" else 3)
    for (r, jb), e in zip(ref, ours):
        for name, (jo, nobs) in r.items():
            assert e.nobs[name] == nobs, (kind, name)
            assert abs(e.jo[name] - jo) <= 1e-10 * max(1.0, abs(jo)), (kind, name, e.jo[name], jo)
        assert abs(e.jb - jb) <= 1e-10 * max(1e-6, abs(jb)), (kind, e.jb, jb)


@pytest.mark.parametrize("kind", ["3dfgat", "4dfgat"])
def test_oracle_qc_flags(oracle, runs, kind):
    from netCDF4 import Dataset

    spaces, res = runs[kind]
    last = len(res.loops)
    for sp, qc in zip(spaces, res.qc):
        with Dataset(oracle / "h6" / "os" / f"obsout_h6_{kind}_{TAGS[sp.obs.name]}.nc4") as ds:
            ds.set_auto_mask(False)
            for j, v in enumerate(sp.simulated):
                flags = np.asarray(ds[f"EffectiveQC{last}"][v][:])
                assert np.array_equal(qc.flags[:, j], flags), (kind, sp.obs.name, v)


@pytest.mark.parametrize("kind", ["3dfgat", "4dfgat"])
def test_oracle_increments_and_analysis(oracle, runs, kind):
    from netCDF4 import Dataset

    from woof.hex.var.increment_io import read_analysis_increment
    from woof.hex.var.threedvar import analysis_fields

    _spaces_, res = runs[kind]
    states = oracle / "h6" / "states"
    date = "2018-04-15_00.00.00" if kind == "3dfgat" else "2018-04-14_21.00.00"
    for k, lp in enumerate(res.loops):
        ref = read_analysis_increment(states / f"mpas.h6_{kind}.inc{k + 1}.{date}.nc")
        for n, v in lp.dx.items():
            assert _rel(v, ref[n]) <= 1e-10, (kind, k, n)
    with Dataset(states / f"mpas.h6_{kind}.{date}.nc") as ds:
        fields = analysis_fields(res.state)
        if kind == "4dfgat":
            assert "u" in fields
            # 4D-Var writes the analysis from the final forecast, after MPAS's start-up has
            # re-diagnosed pressure_base and pressure_p (2e-7 and 3e-6 from the add_incr words), so
            # pressure is compared through p itself, against that forecast's first state
            fields.pop("pressure_p")
            assert _rel(res.state[vc.P], _trajectory(oracle, kind, 3)[0][vc.P]) <= 1e-14
        for n, v in fields.items():
            if n in ds.variables:
                ref = np.asarray(ds.variables[n][0], np.float64)
                assert _rel(np.asarray(v).reshape(ref.shape), ref) <= 1e-10, (kind, n)
