"""The standard operational wind-farm config (`woof windfarm standard`).

CPU: the overlay, the WRF turbine lists and the committed sample configs
(configs/windfarm/) load and validate.  GPU: the preset's physics (Thompson,
MYNN 2.5 with TKE advection and windfarm_tke_factor 0.25, MYNN surface
layer) with MAV on the synthetic 5 x 8 layout steps and makes power.
"""
from __future__ import annotations

import math
import shutil
import tomllib
from pathlib import Path

import pytest

from conftest import requires_gpu

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs" / "windfarm"


def _need_decoder():
    from woof.wind_inputs import table_binary
    try:
        table_binary()
    except ValueError as exc:
        pytest.skip(f"no rw-wind-table decoder: {exc}")


def _raw(n_domains=3, pbl=5):
    return {"shared": {"bl_pbl_physics": pbl},
            "domain": [{"grid_id": i + 1} for i in range(n_domains)]}


@pytest.mark.parametrize("scheme", ["mav", "fitch_wrf", "off"])
def test_overlay_puts_the_scheme_on_the_innermost_domain_only(scheme):
    from woof.windfarm.standard import (FARM_HISTORY_S, PARENT_HISTORY_S,
                                        apply_overlay)
    raw = apply_overlay(_raw(), scheme=scheme, tke_factor=0.5)
    assert raw["shared"]["bl_mynn_tkeadvect"] is True
    assert raw["shared"]["windfarm_tke_factor"] == 0.5
    assert raw["experiment"]["restart_interval_s"] == 0.0
    *parents, farm = raw["domain"]
    assert all(d["history_interval_s"] == PARENT_HISTORY_S for d in parents)
    assert farm["history_interval_s"] == FARM_HISTORY_S
    assert all("wind_farm_scheme" not in d for d in parents)
    if scheme == "off":
        assert "wind_farm_scheme" not in farm
    else:
        assert farm["wind_farm_scheme"] == scheme
    if scheme == "mav":
        assert farm["windfarm_ij"] == 2 and farm["wind_farms"].endswith("windturbines-mav.txt")
    assert raw["output"] == {"preset": "windfarm", "hub_wind": True,
                             "windfarm_turbines": "farm/turbines.csv"}


def test_overlay_refuses_non_mynn_and_unknown_schemes():
    from woof.windfarm.standard import apply_overlay
    with pytest.raises(ValueError, match="MYNN"):
        apply_overlay(_raw(pbl=1))
    with pytest.raises(ValueError, match="scheme"):
        apply_overlay(_raw(), scheme="fitch_legacy")
    with pytest.raises(ValueError, match="domain"):
        apply_overlay(_raw(n_domains=0))


def test_variants_resolve_the_rotor_layer():
    """standard and cheap: 10 layers below 250 m; heavy: more."""
    from woof.windfarm.standard import VARIANTS
    def below(v, top=250.0):
        z, dz, n = 0.0, v["dzbot"], 0
        while z + dz <= top:
            z, dz, n = z + dz, dz * v["dzstretch_s"], n + 1
        return n
    assert below(VARIANTS["standard"]) == below(VARIANTS["cheap"]) == 10
    assert below(VARIANTS["heavy"]) > 10
    assert [VARIANTS[v]["ladder"].count("-") for v in ("cheap", "standard", "heavy")] == [1, 2, 3]


def test_committed_farm_is_the_synthetic_generator_output(tmp_path):
    """configs/windfarm/farm/ regenerates from tools.windfarm_synthetic."""
    from tools.windfarm_synthetic import main
    main(["--center", "40.10,-104.80", "--out", str(tmp_path)])
    for name in ("turbines.csv", "windturbines.txt", "wind-turbine-1.tbl"):
        assert (tmp_path / name).read_text() == (CONFIGS / "farm" / name).read_text(), name


def test_wrf_turbine_table_rows():
    from woof.core.windfarm_power_diag import read_turbine_file
    from woof.windfarm.standard import STANDING_CT, write_wrf_lists
    turbines = read_turbine_file(CONFIGS / "farm" / "turbines.csv")
    assert len(turbines) == 40
    lines = (CONFIGS / "farm" / "wind-turbine-1.tbl").read_text().splitlines()
    n = int(lines[0])
    hub, rotor, ct0, mw = map(float, lines[1].split())
    assert (hub, rotor, ct0) == (110.0, 137.0, STANDING_CT) and math.isclose(mw, 3.4)
    rows = [list(map(float, r.split())) for r in lines[2:]]
    assert len(rows) == n and all(0.0 < r[1] < 1.0 for r in rows)
    assert max(r[2] for r in rows) == pytest.approx(3400.0)
    mav = (CONFIGS / "farm" / "windturbines-mav.txt").read_text().splitlines()
    assert len(mav) == 40 and all(r.split()[2:] == ["farm", "1"] for r in mav)


def test_write_wrf_lists_resolves_a_generic_row(tmp_path):
    from woof.core.windfarm_power_diag import GENERIC_TURBINE_TYPE, Turbine
    from woof.windfarm.standard import write_wrf_lists
    turbines = [Turbine("t1", 10.0, 20.0, 100.0, 120.0, GENERIC_TURBINE_TYPE, 3000.0),
                Turbine("t2", 10.01, 20.01, 100.0, 120.0, GENERIC_TURBINE_TYPE, 3000.0)]
    assert write_wrf_lists(turbines, tmp_path) == {"turbines": 2, "types": 1}
    lines = (tmp_path / "wind-turbine-1.tbl").read_text().splitlines()
    assert float(lines[1].split()[3]) == pytest.approx(3.0)


@pytest.mark.parametrize("variant", ["standard", "cheap", "heavy"])
def test_committed_config_loads_and_validates(variant):
    _need_decoder()
    from woof.experiment import load_experiment
    from woof.windfarm.standard import VARIANTS
    path = CONFIGS / f"{variant}.toml"
    raw = tomllib.loads(path.read_text())
    assert raw["shared"]["bl_pbl_physics"] == 5 and raw["shared"].get("cu_physics", 0) == 0
    exp = load_experiment(path)
    *parents, farm = exp.domains
    assert len(exp.domains) == VARIANTS[variant]["ladder"].count("-") + 1
    assert farm.run.wind_farm_scheme == "mav"
    assert all(d.run.wind_farm_scheme in ("", "off", None) for d in parents)
    assert farm.run.bl_mynn_tkeadvect and farm.run.windfarm_tke_factor == 0.25
    assert farm.run.nz == VARIANTS[variant]["nz"]
    assert Path(farm.run.wind_farm_table).is_file()


@requires_gpu
def test_standard_physics_mav_smoke(tmp_path):
    """A few steps of the preset physics with MAV on the synthetic layout."""
    _need_decoder()
    import cupy as cp
    from test_restart import _physics_state
    from woof.core.dycore import run_steps
    shutil.copyfile(CONFIGS / "farm" / "wind-turbine-1.tbl", tmp_path / "wind-turbine-1.tbl")
    # The synthetic 5 x 8 layout at 7D x 5D (GE137: 959 m x 685 m), in
    # windfarm_ij = 1 metres about the farm centroid.
    dx_t, dy_t = 7 * 137.0, 5 * 137.0
    rows = [f"{c * dx_t:.1f} {r * dy_t:.1f} 1 1\n" for r in range(5) for c in range(8)]
    table = tmp_path / "windturbines-xy.txt"
    table.write_text("".join(rows))
    state, cfg, driver = _physics_state(
        cp, nx=24, ny=18, nz=40, dx=1000.0, dy=1000.0, ztop=1500.0, dt=2.0,
        mp_physics=8, cu_physics=0, ra_physics=0, sf_sfclay_physics=5,
        bl_pbl_physics=5, bl_mynn_tkeadvect=True, windfarm_tke_factor=0.25,
        wind_farm_scheme="mav", wind_farm_table=str(table), windfarm_ij=1,
        windfarm_wake_model=2, windfarm_overlap_method=4)
    state.u[...] = cp.float32(9.0)
    run_steps(state, cfg, 4)
    farm = driver.wind_farm
    power = cp.asnumpy(farm.turbine_power)
    assert power.shape[-1] == 40 or power.size == 40
    assert bool((power >= 0).all()) and float(power.sum()) > 0.0
    assert bool(cp.all(cp.isfinite(farm.tke_increment)))
    assert bool(cp.any(farm.tke_increment > 0))
    for name in ("u", "v", "w", "theta", "qke_adv"):
        a = getattr(state, name, None)
        if a is not None:
            assert bool(cp.all(cp.isfinite(a))), name
