"""``--ocean-mode mpas-ocean`` (X1): the hex atmosphere and MPAS-Ocean on one mesh, through the E3SM spine.

The gates run on an all-ocean aquaplanet (:mod:`woof.hex.coupled.aquaplanet_ocean`: the copy mapper is the
identity, the ocean a horizontally uniform column at rest) with a scripted atmosphere: the MPAS pools the OML
slot reads, made each step from the SST the ocean last published (so the coupling's feedback runs), fed to
:class:`woof.hex.coupled.hex_atmosphere.MpasOceanCoupled` as the slot feeds it.

- every window's books close (:mod:`woof.hex.coupled.x1_budgets`): the exchange word for word, heat, volume and
  salt to 1e-12 of the content, over six windows;
- the run's words (the ocean's state and export, the atmosphere's SST) are one digest on every backend (host,
  CUDA, Metal), pinned for the pinned mesh;
- a restart (the atmosphere's sums and the ocean's whole state) continues word for word, at a window's end and
  half-way through a window, restored before the run's start and into a started run, books and E3SM's tables too;
- refused by name: sea ice, frazil, a physics step that does not divide the window;
- nothing on the default path imports the mode.

The mesh is ``WOOF_X1_AQUA_MESH`` (any spherical MPAS mesh file; the pinned digest is for x1.2562's
``x1.2562.invariant.nc``); without it the run tests skip. The ocean on a sphere at real(8) needs
``WOOF_GLIBC239_LIBM64=1`` (word-exact; corrected mode runs without it, within rounding).
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

WINDOW_S = 1800.0
ATM_DT = 300.0
WINDOWS = 6
#: the pinned mesh's sha256 and the six-window run's digest on it (host, CUDA and Metal alike)
PINNED_MESH_SHA256 = "5396e543329aa14aae4528aa9ba649bf678c352d81327daca90b771172f902f8"
PINNED_DIGEST = "003d2176ddd3a7db61af006daa7b1f727a971604842b61b73572b99dc57038ff"


def _mesh() -> Path:
    raw = os.environ.get("WOOF_X1_AQUA_MESH")
    if not raw or not Path(raw).is_file():
        pytest.skip("WOOF_X1_AQUA_MESH names no mesh file")
    return Path(raw)


@pytest.fixture(scope="module")
def aqua(tmp_path_factory):
    from woof.hex.coupled import aquaplanet_ocean
    mesh = _mesh()
    out = tmp_path_factory.mktemp("x1") / "aqua.nc"
    aquaplanet_ocean.build(mesh, out)
    return mesh, out


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class ScriptedAtmosphere:
    """MPAS pools as the OML slot sees them, each step a deterministic function of the cell, the step and the
    SST the ocean last published (float64 throughout; products only, no transcendental of the SST)."""

    def __init__(self, ocean, xp):
        m = ocean.pools["mesh"]
        n = int(m["nCellsSolve"])
        self.n, self.xp = n, xp
        # the cell's fixed patterns from its position (square roots and quotients only: every backend's words)
        x, y, zc = (xp.asarray(m[k][:n], dtype=xp.float64) for k in ("xCell", "yCell", "zCell"))
        r = xp.sqrt(x * x + y * y + zc * zc)
        rxy = xp.sqrt(x * x + y * y)
        self.coslat = rxy / r
        self.sinlat2 = (zc / r) * (zc / r)
        self.coslon = x / rxy
        self.sinlon = y / rxy
        z = xp.zeros(n, dtype=xp.float64)
        self.pools = {
            "mesh": {"nCellsSolve": n, "areaCell": xp.array(m["areaCell"][:n], dtype=xp.float64)},
            "sfc_input": {"xland": z + 2.0, "xice": z.copy(), "sst": z + 300.0, "skintemp": z + 300.0},
            "diag_physics": {k: z.copy() for k in ("hfx", "lh", "qfx", "gsw", "glw", "ust", "t2m", "sfc_emiss",
                                                   "swdown", "raincv", "rainncv")},
            "diag": {"uReconstructZonal": xp.zeros((1, n)), "uReconstructMeridional": xp.zeros((1, n)),
                     "surface_pressure": z + 101325.0},
        }
        self.k = 0

    def physics(self, dt: float) -> None:
        """One step's surface layer over the published SST."""
        xp, p = self.xp, self.pools
        k = float(self.k)
        sst = p["sfc_input"]["sst"]
        d = p["diag_physics"]
        wave = (self.coslon * (1.0 - k / 97.0) + self.sinlon * (k / 97.0))
        t2m = 299.0 - 12.0 * self.sinlat2 + 0.5 * wave
        u = 6.0 + 3.0 * self.coslon + 0.01 * k
        v = 2.0 * self.sinlon - 0.005 * k
        speed2 = u * u + v * v
        dT = sst - t2m
        d["t2m"][...] = t2m
        d["hfx"][...] = 1.2 * 1004.0 * 1.1e-3 * 0.1 * speed2 * dT
        d["qfx"][...] = xp.maximum(1.2e-6 * speed2 * (1.0 + 0.1 * dT), 0.0) * 1.0e-1
        d["lh"][...] = 2.5e6 * d["qfx"]
        d["gsw"][...] = xp.maximum(900.0 * self.coslat * wave, 0.0)
        d["swdown"][...] = d["gsw"] / 0.94
        d["glw"][...] = 330.0 + 40.0 * self.coslat
        d["ust"][...] = 0.03 * xp.sqrt(u * u + v * v)
        d["sfc_emiss"][...] = 0.98
        d["raincv"][...] = xp.maximum(2.0e-4 * dt * (self.coslat * wave - 0.2), 0.0)
        d["rainncv"][...] = 1.0e-5 * dt * (1.0 + self.sinlat2)
        p["diag"]["uReconstructZonal"][0] = u
        p["diag"]["uReconstructMeridional"][0] = v
        p["diag"]["surface_pressure"][...] = 101325.0 - 500.0 * self.sinlat2
        self.k += 1


def _ocean(init):
    from woof.hex.coupled import hex_atmosphere as ha
    return ha.build_ocean(init, window_s=WINDOW_S, physics_mode="correct")


def _run(run, atm, steps: int) -> None:
    for _ in range(steps):
        atm.physics(ATM_DT)
        run.step(atm.pools, ATM_DT)


def _digest(run, atm) -> str:
    import cupy as cp
    h = hashlib.sha256()
    p = run.ocean.pools
    for pool, name in (("state", "layerThickness"), ("state", "normalVelocity"), ("state", "ssh"),
                       ("tracers", "activeTracers")):
        h.update(np.ascontiguousarray(cp.asnumpy(p[pool][name])).tobytes())
    h.update(np.ascontiguousarray(cp.asnumpy(run.interval.vector("o2x"))).tobytes())
    h.update(np.ascontiguousarray(cp.asnumpy(run.interval.vector("x2o"))).tobytes())
    h.update(np.ascontiguousarray(cp.asnumpy(atm.pools["sfc_input"]["sst"])).tobytes())
    return h.hexdigest()


def _coupled(init):
    import cupy as cp
    from woof.hex.coupled import hex_atmosphere as ha
    ocean = _ocean(init)
    run = ha.MpasOceanCoupled({"init": str(init), "coupling_seconds": WINDOW_S, "physics_mode": "correct"},
                              ocean=ocean)
    return run, ScriptedAtmosphere(ocean, cp)


def test_lists_are_e3sm_v320s():
    from woof.hex.coupled import hex_atmosphere as ha
    from woof.verify.e3sm_coupler_interval_oracle import LISTS
    from woof.verify.e3sm_hybrid_ocean_oracle import O2X_FIELDS, X2O_FIELDS
    for key, names in LISTS.items():
        assert ha.LISTS[key] == (tuple(O2X_FIELDS) if key == "o2x" else tuple(names)), key
    assert ha.LISTS["x2o"] == tuple(X2O_FIELDS)
    for name in ha.EXPORT_ORDER:
        for vector, field in ha.EXPORT_TARGETS[name]:
            assert field in ha.LISTS[vector]


def test_six_windows_conserve_and_match_the_pinned_words(aqua):
    from woof.hex.coupled import seq_diag_e3sm as sd
    from woof.hex.coupled import x1_budgets
    mesh, init = aqua
    run, atm = _coupled(init)
    _run(run, atm, WINDOWS * int(WINDOW_S / ATM_DT))
    assert run.windows == WINDOWS
    for book in run.books:
        assert book["exchange_exact"], (book["exchange_words_differ"], book["forcing_mismatches"])
        # heat to 1e-12 of the change, salt to 1e-12 of the content; volume to 1e-12 of the change or, where
        # the ocean's r8 thickness rounding puts that out of reach, to CONTENT_TOLERANCE of the content
        assert book["gate"] in ("change", "content"), book
        for key in ("heat_rel", "salt_rel_content"):
            assert abs(book[key]) <= 1.0e-12, (book["window"], key, book[key])
        assert abs(book["volume_rel"]) <= 1.0e-12 or abs(book["volume_rel_content"]) <= x1_budgets.CONTENT_TOLERANCE
        assert "NET HEAT BUDGET" in book["seq_diag"]
        assert book["dheat_j"] != 0.0 and book["dvolume_m3"] != 0.0
    # E3SM's net heat and water tables close: what the atmosphere sent and received the ocean received and sent
    _, g, _ = run._tables.diag.tables()
    net = g[sd.P_INF, : sd.C_INH_AS]   # the net table's component columns (atm ... glc), all windows
    for f in range(sd.F_SIZE):
        scale = max(float(np.abs(net[:, f]).max()), 1.0e-300)
        assert abs(net[:, f].sum()) <= 1.0e-12 * scale, (sd.FNAME[f], net[:, f])
    digest = _digest(run, atm)
    print(f"x1 aquaplanet digest {digest} (mesh sha256 {_sha256(mesh)})")
    print(json.dumps(run.books[-1], sort_keys=True))
    # the pinned digest is the glibc words' (WOOF_GLIBC239_LIBM64=1); corrected mode without the opt-in
    # runs the same case on the correctly rounded sin/cos and the platform's asin, within rounding of them
    if os.environ.get("WOOF_GLIBC239_LIBM64") == "1" and PINNED_DIGEST is not None \
            and _sha256(mesh) == PINNED_MESH_SHA256:
        assert digest == PINNED_DIGEST


def test_a_restart_continues_word_for_word(aqua):
    import pickle
    _, init = aqua
    per = int(WINDOW_S / ATM_DT)
    run, atm = _coupled(init)
    _run(run, atm, 3 * per)
    saved = pickle.loads(pickle.dumps(run.restart_state()))
    atm_saved = {k: {n: v.copy() if hasattr(v, "copy") else v for n, v in pool.items()}
                 for k, pool in atm.pools.items()}
    k_saved = atm.k
    _run(run, atm, 3 * per)
    straight = _digest(run, atm)

    again, atm2 = _coupled(init)
    atm2.pools, atm2.k = atm_saved, k_saved
    again.restore_state(saved)
    _run(again, atm2, 3 * per)
    assert again.windows == WINDOWS
    assert _digest(again, atm2) == straight
    assert again.books == run.books   # E3SM's table text included (a restore before the start restores them)


def _saved_atmosphere(atm):
    return ({k: {n: v.copy() if hasattr(v, "copy") else v for n, v in pool.items()} for k, pool in atm.pools.items()},
            atm.k)


@pytest.mark.parametrize("restore", ["before_start", "after_start"])
def test_a_mid_window_restart_continues_word_for_word(aqua, restore):
    """A checkpoint half-way through a coupling window (the atmosphere's sums part-filled) continues word for word,
    restored both into a run that has not stepped yet (the restore waits for the start) and into one that has
    (the restore replaces its started state): the ocean, the coupler's vectors, the SST and every book."""
    import pickle
    _, init = aqua
    per = int(WINDOW_S / ATM_DT)
    half = per // 2
    run, atm = _coupled(init)
    _run(run, atm, 3 * per + half)
    assert run.windows == 3 and run.atm.acc_s == half * ATM_DT
    saved = pickle.loads(pickle.dumps(run.restart_state()))
    pools, k = _saved_atmosphere(atm)
    _run(run, atm, 3 * per - half)
    assert run.windows == WINDOWS
    straight, straight_books = _digest(run, atm), list(run.books)
    straight_tables = [t.copy() for t in run._tables.diag.tables()]

    again, atm2 = _coupled(init)
    if restore == "after_start":
        # a started run (its own first steps taken, part of a window summed) takes the checkpoint over
        _run(again, atm2, half + 1)
        assert again._started and again.atm.acc_s > 0.0
    atm2.pools, atm2.k = pools, k
    again.restore_state(saved)
    assert (again._pending_restore is not None) == (restore == "before_start")
    _run(again, atm2, 3 * per - half)
    assert again.windows == WINDOWS
    assert _digest(again, atm2) == straight
    assert again.books == straight_books   # E3SM's table text included
    for live, want in zip(again._tables.diag.tables(), straight_tables):
        assert np.array_equal(live, want, equal_nan=True)


def test_sea_ice_is_refused_by_name(aqua):
    from woof.hex.coupled import hex_atmosphere as ha
    _, init = aqua
    run, atm = _coupled(init)
    atm.pools["sfc_input"]["xice"][3] = 0.5
    atm.physics(ATM_DT)
    with pytest.raises(ha.MpasOceanRefusal, match="sea ice"):
        run.step(atm.pools, ATM_DT)


def test_a_step_that_does_not_divide_the_window_is_refused(aqua):
    from woof.hex.coupled import hex_atmosphere as ha
    _, init = aqua
    run, atm = _coupled(init)
    atm.physics(700.0)
    with pytest.raises(ha.MpasOceanRefusal, match="does not divide"):
        run.step(atm.pools, 700.0)


def test_frazil_is_refused_as_sea_ice(tmp_path):
    from woof.hex.coupled import hex_atmosphere as ha
    nml = tmp_path / "namelist.ocean"
    nml.write_text("&frazil_ice\n config_use_frazil_ice_formation = .true.\n/\n")
    with pytest.raises(ha.MpasOceanRefusal, match="sea ice"):
        ha.ocean_config(namelist=nml)


def test_the_coupled_ocean_config():
    from woof.hex.coupled import hex_atmosphere as ha
    c = ha.ocean_config(physics_mode="exact")
    assert c["config_physics_mode"] == "exact"
    for key, value in ha.COUPLED_OCEAN_CONFIG.items():
        assert c[key] == value
    assert c["config_dt"] == "00:10:00"


def test_the_door_environment():
    import argparse
    from woof.hex import ocean_pwp
    from woof.hex.coupled import hex_atmosphere as ha
    base = dict(ocean_mode=None, pwp_options=None, pwp_profile=None, ice_owner=None, pwp_analysis=None,
                out=None, mpas_ocean_init=None, mpas_ocean_namelist=None, physics_mode="correct")
    base.update({"coupled_ocean_" + k: None for k in ("grid", "init", "seconds", "device", "sst_match", "subcells",
                                                      "cache_dir", "books", "sea_ice", "start_currents")})
    init = Path(__file__)
    args = argparse.Namespace(**{**base, "ocean_mode": "mpas-ocean", "mpas_ocean_init": init,
                                 "coupled_ocean_seconds": 3600.0})
    with ocean_pwp.forecast_environment(args):
        assert os.environ["WOOF_HEX_OCEAN_MODE"] == "mpas-ocean"
        value = ha.options()
        assert value["init"] == str(init.resolve()) and value["coupling_seconds"] == 3600.0
        assert value["physics_mode"] is None   # the route fills the resolved mode (configure)
        assert ha.window_seconds() == 3600.0
    assert ha.ENV not in os.environ
    with pytest.raises(ValueError, match="--mpas-ocean"):
        with ocean_pwp.forecast_environment(argparse.Namespace(**{**base, "mpas_ocean_init": init})):
            pass
    with pytest.raises(ValueError, match="sea ice"):
        with ocean_pwp.forecast_environment(argparse.Namespace(**{**base, "ocean_mode": "mpas-ocean",
                                                                  "mpas_ocean_init": init,
                                                                  "coupled_ocean_sea_ice": "held"})):
            pass
    with pytest.raises(ValueError, match="--mpas-ocean-init"):
        with ocean_pwp.forecast_environment(argparse.Namespace(**{**base, "ocean_mode": "mpas-ocean"})):
            pass


def test_nothing_on_the_default_path_imports_the_mode():
    code = ("import sys; import woof.hex.forecast_door, woof.hex.mpasphys.forecast_v842, "
            "woof.hex.mpasphys.device_pools_v842, woof.hex.mpasphys.driver_v842; "
            "bad = [m for m in sys.modules if m.startswith('woof.hex.coupled.') or m.startswith('woof.hex.mpas_ocean')]; "
            "print(bad); sys.exit(1 if bad else 0)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.returncode == 0, out.stdout + out.stderr
