"""Correction FQ36 (woof.hex.mpasphys.ice_regime): the surface-layer regime nudging reads over thick sea ice.

The reference is WRF v4.8.1's own code: its revised MM5 ice call, then its SFDDAGD with that regime and with the 0
stock WRF is left with (tools/ice_regime_wrf481_oracle/run.sh -> tests/data/ice_regime_wrf481.json).
"""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from woof.hex.mpasphys import ice_regime as ir

FIXTURE = Path(__file__).parent / "data" / "ice_regime_wrf481.json"


def _words(rows):
    return np.array([[int(w, 16) for w in row] for row in rows], np.uint32).view(np.float32)


def _config(mode="correct", skip=(), ice=True, layer="sf_mynn", backend="hex-cuda"):
    return SimpleNamespace(mode=mode, correct_skip=frozenset(skip), options={"config_frac_seaice": ice},
                           selectors={"surface_layer": layer}, backends={"surface_layer": backend},
                           active=lambda slot: layer != "off")


def test_only_correct_mode_nudging_over_fractional_ice_wants_it():
    use = dict(surface_analyses=True, observations=False)
    for layer in ir.LAYERS:
        assert ir.wanted(_config(layer=layer), **use)
    assert ir.wanted(_config(), surface_analyses=False, observations=True)
    assert not ir.wanted(_config(), surface_analyses=False, observations=False)
    for other in (_config(mode="exact"), _config(skip=("FQ36",)), _config(ice=False), _config(layer="off"),
                  _config(layer="sf_mynnsfclay"), _config(backend="native-cpu")):
        assert not ir.wanted(other, **use)


def test_the_finding_is_in_the_one_table_and_may_be_skipped():
    from woof.hex.correct_mode import known_findings
    from woof.hex.mpasphys.driver_v842 import CORRECTIONS_V842

    assert ir.FINDING in CORRECTIONS_V842 and ir.FINDING in known_findings()


def test_nudging_reads_the_ice_call_only_where_the_restore_overwrote_it():
    """Cells: open water, thin ice, cold-start thick ice, a cell that froze (kept 4 from open water), full ice."""
    xice = np.array([0.0, 0.3, 0.5, 0.8, 1.0], np.float32)
    ice_call = np.array([3.0, 1.0, 4.0, 1.0, 2.0], np.float32)
    field = np.array([[3.0, 1.0, 0.0, 4.0, 0.0]], np.float32)       # after the native restore
    before = field.copy()
    session = SimpleNamespace(field=lambda pool, name: field, ice_regime=None)
    assert ir.nudging_regime(session) is field                       # exact mode: the field itself
    session.ice_regime = ir.IceRegime(np)
    assert ir.nudging_regime(session).tolist() == field[0].tolist()  # before the first surface-layer call
    session.ice_regime.keep(ice_call, xice, np.float32(0.02))
    assert ir.nudging_regime(session).tolist() == [3.0, 1.0, 4.0, 1.0, 2.0]
    np.testing.assert_array_equal(field, before)
    resumed = SimpleNamespace(field=session.field, ice_regime=ir.IceRegime(np, session.ice_regime.snapshot()))
    assert ir.nudging_regime(resumed).tolist() == [3.0, 1.0, 4.0, 1.0, 2.0]
    session.ice_regime.keep(ice_call, np.zeros(5, np.float32), np.float32(0.02))     # the ice melted
    assert ir.nudging_regime(session).tolist() == field[0].tolist()


def test_the_wrf_reference_has_both_kinds_of_column():
    d = json.loads(FIXTURE.read_text())["columns"]
    regime = _words([[c["regime"]] for c in d])[:, 0]
    changed = np.array([c["ice_regime"] != c["regime_0"] for c in d])
    assert set(regime) == {1.0, 4.0} and np.array_equal(changed, regime == 4.0)


def _surface(cp, x, xice, holder, scheme="sf_monin_obukhov_rev"):
    """The hex MM5 layer's driver over the fixture's columns, cold start; its pools."""
    from woof.hex.mpasphys import sfclay_mm5_v842 as mm5

    n = x.shape[0]
    g = lambda j: cp.asarray(np.ascontiguousarray(x[:, j]))       # noqa: E731
    diag = {mm5._MPAS_NAMES.get(k, k): cp.zeros(n, cp.float32) for k in mm5.OUTPUTS}
    diag.update(znt=g(13), ust=g(14), ustm=g(15), qsfc=g(19), hpbl=g(8), mavail=g(9))
    r_d, r_v, cpd = np.float32(287.), np.float32(461.6), np.float32(7.) * np.float32(287.) / np.float32(2.)
    constants = cp.asarray(np.array([cpd, 9.81, r_d / cpd, r_d, 2.5e6, .6112, 17.67, 29.65, 273.15,
                                     r_v / r_d - np.float32(1), r_d / r_v, .4, 100000.], np.float32))
    mm5.run_surface_layer(
        dict(ux=g(0), vx=g(1), t1d=g(2), qv1d=g(3), p1d=g(4), dz8w1d=g(5), psfcpa=g(6)), diag,
        dict(skintemp=g(7), xland=g(10), sst=cp.full(n, 272., cp.float32), xice=cp.asarray(xice)),
        cp.ones(n, cp.float32), constants, scheme=scheme, config_len_disp=12000.0, config_frac_seaice=True,
        xice_threshold=np.float32(0.02), ice_regime=holder)
    return diag


def test_cuda_ice_call_and_nudging_words_are_wrfs():
    cp = pytest.importorskip("cupy")
    from woof.hex import sfdda
    from woof.spectral_nudging import surface_gpu

    d = json.loads(FIXTURE.read_text())["columns"]
    x = _words([c["inputs"] for c in d])
    n = len(d)
    xice = np.ones(n, np.float32)
    holder = ir.IceRegime(cp)
    plain, diag = _surface(cp, x, xice, None), _surface(cp, x, xice, holder)
    for name in plain:                                            # every output field, regime included, unchanged
        np.testing.assert_array_equal(cp.asnumpy(plain[name]).view(np.uint32), cp.asnumpy(diag[name]).view(np.uint32))
    assert not cp.asnumpy(diag["regime"]).any()                   # the defect: 0 from a cold start
    session = SimpleNamespace(field=lambda pool, name: diag[name], ice_regime=holder)
    corrected = ir.nudging_regime(session)
    np.testing.assert_array_equal(cp.asnumpy(corrected), _words([[c["regime"]] for c in d])[:, 0])

    source, options = sfdda.surface_source(surface_gpu._strict(None))
    module = cp.RawModule(code=sfdda.cell_source(source), options=options)
    nz, f = 3, np.float32
    level = lambda j, step=0.: cp.asarray(np.ascontiguousarray(                  # noqa: E731
        np.stack([x[:, j] - f(step * k) for k in range(nz)])))
    z = cp.asarray(np.ascontiguousarray(np.broadcast_to(f([30., 70., 110.])[:, None], (nz, n))))
    znt = cp.asarray(np.ascontiguousarray(_words([[c["znt"]] for c in d])[:, 0]))
    analysis = cp.asarray(np.ascontiguousarray(np.stack([np.full(n, f(6)), np.full(n, f(-3)), x[:, 2], x[:, 3]])))
    for regime, key in ((corrected, "ice_regime"), (diag["regime"], "regime_0")):
        out, spare = cp.zeros((4, nz, n), cp.float32), cp.zeros(n, cp.float32)
        module.get_function("sfc_tendencies")(((n + 127) // 128,), (128,), (
            level(0), level(1), level(2), level(2), level(3), level(4, 500.), z, cp.full(n, f(10), cp.float32),
            cp.ascontiguousarray(regime), znt, analysis, analysis, cp.ones((2, n), cp.float32),
            cp.zeros((4, nz, n), cp.float32), cp.ones((4, nz), cp.float32), out, spare, spare, np.int32(n),
            np.int32(1), np.int32(nz), np.int32(0), cp.asarray(f([0., 1.])), f(3e-4), f(0), f(0)))
        got = cp.asnumpy(out[:2, 0]).T.astype(np.float32).view(np.uint32)
        want = _words([c[key] for c in d]).view(np.uint32)
        np.testing.assert_array_equal(got, want, err_msg=key)


def test_cuda_thin_ice_and_open_water_keep_the_output_field():
    cp = pytest.importorskip("cupy")
    x = _words([c["inputs"] for c in json.loads(FIXTURE.read_text())["columns"]])
    xice = np.resize(np.float32([0., 0.3, 0.49, 0.5, 0.9]), x.shape[0])
    for scheme in ("sf_monin_obukhov_rev", "sf_monin_obukhov"):
        holder = ir.IceRegime(cp)
        regime = cp.asnumpy(_surface(cp, x, xice, holder, scheme)["regime"])
        merged = cp.asnumpy(holder.merge(cp.asarray(regime)))
        thin = xice < 0.5
        np.testing.assert_array_equal(merged[thin], regime[thin])
        assert not regime[~thin].any() and (merged[~thin] >= 1).all()


def test_cuda_observation_nudging_reads_it_too():
    cp = pytest.importorskip("cupy")
    from woof.hex import obs_nudging as obs

    n = 4
    words = {name: np.zeros(n, np.float32) for name in ("u10", "v10", "th2m", "regime")}
    words.update(hpbl=np.full(n, 300., np.float32), kpbl=np.ones(n, np.int32))
    words["regime"][0] = 2.0
    session = SimpleNamespace(field=lambda pool, name: words[name], ice_regime=None)
    read = obs.suite_surface(session, SimpleNamespace(active=lambda slot: True), n, dz1=cp.full(n, 60., cp.float32))
    assert cp.asnumpy(read()["regime"]).tolist() == [2., 4., 4., 4.]      # exact mode: the PBL-height fallback
    session.ice_regime = ir.IceRegime(cp)
    session.ice_regime.keep(cp.asarray(np.float32([3, 1, 2, 4])), cp.asarray(np.float32([0, .6, 1, .1])), 0.02)
    assert cp.asnumpy(read()["regime"]).tolist() == [2., 1., 2., 4.]      # correct mode: cells 1 and 2 are thick ice
