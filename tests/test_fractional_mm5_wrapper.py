"""WRF's SFCLAY(REV)_SEAICE_WRAPPER for the land models that are not Noah.

RUC, Pleim-Xiu and SSiB keep the open-water component in ``*_sea`` carriers
and blend the "wait" fluxes after their own land call.  The wrapper itself
(module_surface_driver.F, SFCLAYREV_SEAICE_WRAPPER) is transcribed below as an
independent scalar reference over the public ``sfclay`` entry point: the ice
call sees get_local_ice_tsk's ice-component skin temperature, the open-water
call starts from the values held before the first call (ZNT_SEA included, and
USTM_SEA as WRF 4.8.1 assigns it), the immediately-averaged diagnostics are
blended at the end, REGIME keeps the held value at xice >= 0.5, and SSiB
restores its land-point values after the first call.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from conftest import requires_gpu

pytestmark = requires_gpu

F = np.float32
BLEND = ("br", "gz1oz0", "mol", "psih", "psim", "fh", "fm", "rmol", "ust",
         "wspd", "zol", "cd", "cda", "ck", "cka", "q2", "t2", "th2", "u10",
         "ustm", "v10")
HOLD = ("znt", "ust", "mol", "zol", "flhc", "flqc", "cpm", "cqs2", "chs2",
        "chs", "qsfc", "qgh", "hfx", "qfx", "lh")
SSIB_RESTORE = ("br", "th2", "t2", "q2", "hfx", "qfx", "lh", "gz1oz0", "wspd",
                "znt", "ust")
SHAPE = (3, 4)


def _atmosphere(seed):
    import cupy as cp
    rng = np.random.default_rng(seed)

    def layer(low, high, nz=2):
        return cp.asarray(rng.uniform(low, high, (nz, *SHAPE)).astype(F))
    p = layer(97000., 99000.)
    return {"u": layer(2., 9.), "v": layer(-3., 4.), "temperature": layer(272., 280.),
            "qv": layer(0.002, 0.006), "pressure": p, "dz": layer(30., 50.),
            "p_interface": layer(99500., 101000.)}


def _fields(seed):
    import cupy as cp
    from woof.core.sfclay import SFCLAY_OUTPUTS
    rng = np.random.default_rng(seed)
    f = {}

    def put(name, low, high):
        f[name] = cp.asarray(rng.uniform(low, high, SHAPE).astype(F))
    # a mix: no ice, thin ice, half ice, full ice
    f["xice"] = cp.asarray(np.array([[0.0, 0.03, 0.15, 0.3],
                                     [0.45, 0.5, 0.7, 0.99],
                                     [1.0, 0.0, 0.01, 0.6]], dtype=F))
    f["xland"] = cp.asarray(np.where(rng.uniform(size=SHAPE) < 0.2, 1.0, 2.0).astype(F))
    for name in SFCLAY_OUTPUTS:
        put(name, 0.05, 0.5)
    f["znt"] = cp.asarray(rng.uniform(1e-4, 1e-2, SHAPE).astype(F))
    f["ust"] = cp.asarray(rng.uniform(0.1, 0.4, SHAPE).astype(F))
    f["ustm"] = cp.asarray(rng.uniform(0.1, 0.4, SHAPE).astype(F))
    f["regime"] = cp.asarray(rng.integers(1, 5, SHAPE).astype(F))
    for name in ("tsk", "tsk_sea"):
        put(name, 268., 276.)
    put("mavail", 0.6, 1.0)
    put("pblh", 200., 900.)
    f["lakemask"] = cp.zeros(SHAPE, dtype=cp.float32)
    for name in HOLD:
        f[f"{name}_sea"] = cp.zeros(SHAPE, dtype=cp.float32)
    f["tsk_save"] = f["tsk"].copy()
    return f


def _driver(f, *, sf_surface_physics, column_params=None, itimestep=5):
    from woof.core.physics import PhysicsDriver
    from woof.core.sfclay import SFCLAY_OUTPUTS, SFClayResult
    result = SFClayResult(**{n: f[n] for n in SFCLAY_OUTPUTS})
    dt = 10.0
    return SimpleNamespace(
        fields=f, sfclay_result=result, column_surface_params=column_params,
        state=SimpleNamespace(elapsed_seconds=dt * (itimestep - 1)),
        _sfclay_form_drag=lambda cfg: {},
        _SEAICE_WRAPPER_BLEND=PhysicsDriver._SEAICE_WRAPPER_BLEND,
        _SEAICE_WRAPPER_HOLD=PhysicsDriver._SEAICE_WRAPPER_HOLD,
        _SEAICE_WRAPPER_SSIB_RESTORE=PhysicsDriver._SEAICE_WRAPPER_SSIB_RESTORE,
    ), SimpleNamespace(dt=dt, dx=3000.0, isfflx=1, isftcflx=0, iz0tlnd=0,
                       sf_surface_physics=sf_surface_physics)


def _host(f):
    import cupy as cp
    return {k: cp.asnumpy(v).copy() for k, v in f.items()}


def _reference(h, atmosphere, *, option, threshold, itimestep, ssib):
    """SFCLAYREV_SEAICE_WRAPPER over the public ``sfclay`` entry point."""
    import cupy as cp
    from woof.core.sfclay import SFCLAY_OUTPUTS, sfclay
    x = h["xice"]
    mask = (x >= F(threshold)) & (x <= F(1))
    out = {k: v.copy() for k, v in h.items()}
    # get_local_ice_tsk, tice2tsk_if2cold = .false.
    sst = np.maximum(h["tsk_sea"], F(271.4))
    if itimestep <= 3:
        warm = sst > F(273)
        sst = np.where(warm & (x >= F(.6)), F(271.4),
              np.where(warm & (x >= F(.4)), F(273),
              np.where(warm & (x >= F(.2)) & (sst > F(275)), F(275),
              np.where(warm & (sst > F(278)), F(278), sst)))).astype(F)
    tsk_sea = np.where(mask, sst, h["tsk_sea"]).astype(F)
    ice = np.maximum((h["tsk"] - (F(1) - x) * tsk_sea) / np.where(mask, x, F(1)), F(221.4))
    ice = np.where((x < F(.2)) & (h["tsk"] < F(253.15)), F(253.15), ice)
    ice = np.where((x < F(.1)) & (h["tsk"] < F(263.15)), F(263.15), ice).astype(F)
    local = np.where(mask, ice, h["tsk"]).astype(F)
    held = {k: v.copy() for k, v in h.items()}
    first = sfclay(*(a[0] for a in (atmosphere["u"], atmosphere["v"],
                                    atmosphere["temperature"], atmosphere["qv"],
                                    atmosphere["pressure"], atmosphere["dz"],
                                    atmosphere["p_interface"])),
                   local, h["znt"], h["pblh"], h["mavail"], h["xland"],
                   qsfc=h["qsfc"], zol=h["zol"], ust=h["ust"], ustm=h["ustm"],
                   mol=h["mol"], hfx=h["hfx"], qfx=h["qfx"], lakemask=h["lakemask"],
                   option=option, dx=3000.0)
    for name in SFCLAY_OUTPUTS:
        out[name] = cp.asnumpy(getattr(first, name)).copy()
    # the kernel leaves the held inouts it does not write; carry the real
    # driver's semantics: the first call writes into the grid arrays.
    if ssib and itimestep > 1:
        land = h["xland"] < F(1.5)
        for name in SSIB_RESTORE:
            out[name] = np.where(land, held[name], out[name]).astype(F)
    tsk_sea = np.where(mask, np.maximum(tsk_sea, F(271.4)), tsk_sea).astype(F)
    sea = sfclay(*(a[0] for a in (atmosphere["u"], atmosphere["v"],
                                  atmosphere["temperature"], atmosphere["qv"],
                                  atmosphere["pressure"], atmosphere["dz"],
                                  atmosphere["p_interface"])),
                 tsk_sea, held["znt"], h["pblh"],
                 np.where(mask, F(1), h["mavail"]).astype(F),
                 np.where(mask, F(2), h["xland"]).astype(F),
                 qsfc=held["qsfc"], zol=held["zol"], ust=held["ust"],
                 ustm=held["ustm"], mol=held["mol"], hfx=held["hfx"],
                 qfx=held["qfx"], lakemask=h["lakemask"], option=option, dx=3000.0)
    for name in HOLD:
        out[f"{name}_sea"] = np.where(mask, cp.asnumpy(getattr(sea, name)),
                                      held[name]).astype(F)
    for name in BLEND:
        sea_value = cp.asnumpy(getattr(sea, name))
        blended = ((out[name] * x) + ((F(1) - x) * sea_value)).astype(F)
        out[name] = np.where(mask, blended, out[name]).astype(F)
    out["regime"] = np.where(mask & (x >= F(.5)), held["regime"], out["regime"]).astype(F)
    out["tsk_sea"] = tsk_sea
    return out


@pytest.mark.parametrize("option", [1, 91])
@pytest.mark.parametrize("surface", [3, 7, 8])
@pytest.mark.parametrize("itimestep", [1, 5])
def test_the_wrapper_blends_holds_and_restores_like_wrf(option, surface, itimestep):
    from woof.core.physics import PhysicsDriver
    ice_params = SimpleNamespace(xice_threshold=0.02)
    atmosphere = _atmosphere(3)
    fields = _fields(11)
    h = _host(fields)
    driver, cfg = _driver(fields, sf_surface_physics=surface, itimestep=itimestep,
                          column_params=ice_params if surface == 8 else None)
    expected = _reference(h, atmosphere, option=option, threshold=0.02,
                          itimestep=itimestep, ssib=surface == 8)
    PhysicsDriver._fractional_mm5_wrapper(driver, atmosphere, cfg, option, ice_params)
    got = _host(fields)
    for name in sorted(set(BLEND) | {"regime", "tsk_sea"}
                       | {f"{n}_sea" for n in HOLD} | set(HOLD)):
        assert np.array_equal(got[name], expected[name], equal_nan=True), name
    # the "wait" fluxes stay the ice call's in the grid arrays
    for name in ("flhc", "flqc", "cpm", "cqs2", "chs2", "chs", "qsfc", "qgh",
                 "hfx", "qfx", "lh"):
        if surface == 8 and itimestep > 1 and name in SSIB_RESTORE:
            continue
        assert np.array_equal(got[name], expected[name], equal_nan=True), name


def test_the_open_water_call_starts_from_the_held_values_not_the_previous_sea_call():
    from woof.core.physics import PhysicsDriver
    ice_params = SimpleNamespace(xice_threshold=0.02)
    atmosphere = _atmosphere(5)
    fields = _fields(17)
    # Poison the previous step's open-water carriers: WRF ignores them (the
    # *_SEA arrays are overwritten from *_HOLD before the open-water call).
    import cupy as cp
    for name in HOLD:
        fields[f"{name}_sea"][...] = cp.float32(123.0)
    reference = _reference(_host(fields), atmosphere, option=1, threshold=0.02,
                           itimestep=5, ssib=False)
    driver, cfg = _driver(fields, sf_surface_physics=3)
    PhysicsDriver._fractional_mm5_wrapper(driver, atmosphere, cfg, 1, ice_params)
    got = _host(fields)
    assert np.array_equal(got["ust"], reference["ust"])
    assert np.array_equal(got["ust_sea"], reference["ust_sea"])
