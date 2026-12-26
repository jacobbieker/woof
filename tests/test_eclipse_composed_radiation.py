"""Eclipse dimming reaches the shortwave exactly once, whatever longwave it is paired with.

WRF dims the incoming solar flux inside the shortwave call (SWRAD's SOLTOP,
RRTMG_SWRAD's SCON = SOLCON*(1-obscur), module_ra_rrtmg_sw.F) and nowhere
else: module_radiation_driver.F passes the same ``obscur`` to the shortwave
scheme whatever ``ra_lw_physics`` is and only copies it out afterwards.
WOOF's driver applies its post-hoc transmission (PhysicsDriver, after the
radiation call) only when the radiation callable does not declare
``native_eclipse``.

THE BREAKAGE THIS PREVENTS
--------------------------
* A composition that hides a natively dimming shortwave leaf: legacy RRTMG
  shortwave (ra_sw_physics=4) with any other longwave was dimmed
  in its own SCON and then again by the driver, so SWDOWN, GSW and the
  shortwave heating carried (1-obscur)**2 instead of WRF's (1-obscur).
* A leaf that reads ``ecobsc`` without declaring ``native_eclipse`` (the
  driver would dim it a second time), or a composition that drops a leaf's
  declaration.
"""
from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import requires_gpu

#: 2024-04-08 total eclipse: Dallas is under the umbra at about 18:42 UTC, so
#: the first radiation call (its geometry at xtime + radt) sees a partial sun.
START = datetime(2024, 4, 8, 18, 0)
LAT, LON = 32.8, -96.8


def test_composition_forwards_the_shortwave_leaf_declaration():
    from woof.core.dudhia import DudhiaShortwaveRadiation
    from woof.core.radiation_composition import ComposedRadiation
    from woof.core.rrtmg_legacy import RRTMGLegacyRadiation

    composed = ComposedRadiation.__new__(ComposedRadiation)
    for leaf, native in ((RRTMGLegacyRadiation, True), (DudhiaShortwaveRadiation, True)):
        composed.shortwave_adapter = leaf.__new__(leaf)
        assert composed.native_eclipse is native, leaf
    composed.shortwave_adapter = SimpleNamespace()          # post-hoc leaf
    assert composed.native_eclipse is False
    composed.shortwave_adapter = SimpleNamespace(native_eclipse=False)
    assert composed.native_eclipse is False
    composed.shortwave_adapter = None                       # longwave only
    assert composed.native_eclipse is False


def test_every_radiation_module_that_reads_ecobsc_declares_native_eclipse():
    """A leaf that dims from ``ecobsc`` itself must say so, or the driver dims it again."""
    core = Path(__file__).resolve().parents[1] / "woof" / "core"
    readers = []
    for path in sorted(core.glob("*.py")):
        text = path.read_text(encoding="utf-8")
        # A radiation call reading the published obscuration from its fields.
        if path.name != "physics.py" and re.search(
                r"""fields\[["']ecobsc["']\]|fields\.get\(["']ecobsc["']|["']ecobsc["'] in fields""", text):
            readers.append(path.name)
            assert re.search(r"^\s+native_eclipse\s*=\s*True", text, re.M), path.name
    assert {"dudhia.py", "rrtmg_legacy.py"} <= set(readers)


def _driver(lw, sw, eclipse=1, variant="rrtmg_legacy"):
    from test_physics_driver import _base_config
    from woof.core.grid import make_base_state, make_vertical_coord
    from woof.core.moist import init_moist_balanced
    from woof.core.physics import initialize_physics

    cfg = _base_config(ra_physics=0, ra_lw_physics=lw, ra_sw_physics=sw,
                       ra_sw_eclipse=eclipse, ra_rrtmg_variant=variant,
                       sf_surface_physics=2,
                       sf_sfclay_physics=91, bl_pbl_physics=1, run_seconds=600.0)
    coord = make_vertical_coord(cfg.nz)
    base = make_base_state(coord, lambda z: 298.0 + 0.004 * np.asarray(z),
                           p_surf=cfg.p_surf, ztop=cfg.ztop)
    state = init_moist_balanced(cfg, coord, base,
                                lambda z: 0.010 * np.exp(-np.asarray(z, np.float64) / 2400.0))
    driver = initialize_physics(
        state, cfg, radiation_start_time=START,
        radiation_latitude=np.full((cfg.ny, cfg.nx), LAT),
        radiation_longitude=np.full((cfg.ny, cfg.nx), LON))
    return driver, state, cfg


def _radiate(lw, sw, eclipse=1, variant="rrtmg_legacy"):
    import cupy as cp
    from woof.core.physics import _prepare_atmosphere

    driver, state, cfg = _driver(lw, sw, eclipse, variant)
    obscur = None
    if eclipse:
        assert driver.eclipse is not None, "the run window must contain the eclipse"
        driver.eclipse.update(state, cfg, driver.radiation_callable)
        obscur = cp.asnumpy(driver.eclipse.geometry.obscuration).copy()
    else:
        assert driver.eclipse is None
    driver._run_radiation(_prepare_atmosphere(state), state, cfg)
    # GSW is a driver field only where a consumer reads it; SWDOWN always is.
    # (SWDDIR/SWDDIF are not compared: a composition's driver fields take the
    # Ruiz-Arias split by design, PhysicsDriver._run_radiation.)
    out = {name: cp.asnumpy(driver.fields[name]).copy()
           for name in ("swdown", "gsw") if name in driver.fields}
    out["rthratensw"] = cp.asnumpy(driver.rthratensw).copy()
    out["rthratenlw"] = cp.asnumpy(driver.rthratenlw).copy()
    return driver, out, obscur


@pytest.mark.gpu
@requires_gpu
@pytest.mark.parametrize("variant,native", (("rrtmg_legacy", True), ("rte-rrtmgp", False)))
# ra_lw_physics=0 with a shortwave is refused (no GLW source for the land
# surface; WRF has no such case either), so RRTM longwave is the partner.
@pytest.mark.parametrize("lw", (1,))
def test_rrtmg_shortwave_is_dimmed_once_with_any_longwave(lw, variant, native):
    """ra_sw=4 with ra_lw=1 equals the paired 4/4 shortwave words, dimmed once.

    Legacy RRTMG (the WRF namelist door's 4/4) dims its own SCON; RTE+RRTMGP
    (RunConfig's default 4/4) is dimmed by the driver.  Either way, once.
    """
    from woof.config import radiation_scheme_ids
    from woof.physics_compat import rrtmg_variant

    paired, want, obscur = _radiate(4, 4, variant=variant)
    assert rrtmg_variant(_driver(4, 4, variant=variant)[2]) == variant
    assert bool(getattr(paired.radiation_callable, "native_eclipse", False)) is native
    assert 0.3 < float(obscur.min()) and float(obscur.max()) < 0.97, obscur
    composed, got, obscur_c = _radiate(lw, 4, variant=variant)
    assert radiation_scheme_ids(_driver(lw, 4)[2]) == (lw, 4)
    assert type(composed.radiation_callable).__name__ == "ComposedRadiation"
    assert composed.radiation_callable.native_eclipse is native
    assert obscur_c.tobytes() == obscur.tobytes()
    assert set(got) == set(want) and {"swdown", "rthratensw"} <= set(got)
    for name in set(want) - {"rthratenlw", "rthratensw"}:
        assert np.abs(want[name]).max() > 0.0, name
        assert got[name].tobytes() == want[name].tobytes(), name
    # The published RTHRATENSW is WRF's driver residual (LW + SW) - LW
    # (module_radiation_driver.F), so it carries the rounding of whichever
    # longwave the run uses: equal to the 4/4 pair's within that rounding,
    # never a (1-obscur) factor away.
    sw_got, sw_want = got["rthratensw"], want["rthratensw"]
    assert np.abs(sw_want).max() > 0.0
    total = np.maximum(np.abs(want["rthratenlw"]), np.abs(got["rthratenlw"])) + np.abs(sw_want)
    assert (np.abs(sw_got - sw_want) <= 2 * np.spacing(total.astype(np.float32))).all()

    # Once, as WRF: SCON*(1-obscur) is linear in every shortwave flux, so the
    # dimmed SWDOWN is the undimmed one times (1-obscur), not its square.
    _, clear, _ = _radiate(lw, 4, eclipse=0, variant=variant)
    day = clear["swdown"] > 0.0
    assert day.all(), "every column is sunlit at this time and place"
    ratio = got["swdown"][day] / clear["swdown"][day]
    np.testing.assert_allclose(ratio, 1.0 - obscur[day], rtol=2e-5)
    assert np.abs(ratio - (1.0 - obscur[day]) ** 2).min() > 0.05
