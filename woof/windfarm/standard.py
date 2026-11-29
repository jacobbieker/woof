"""The standard operational wind-farm configuration (WRF path).

``woof windfarm standard TURBINES.csv`` writes a forecast TOML for the farm
in TURBINES: it runs ``woof domain`` with the variant's ladder and
rotor-resolving column (:data:`VARIANTS`), then lays the wind-farm overlay
(:func:`apply_overlay`) on what it emitted, and writes the turbine lists
the wake scheme reads beside it.  The rationale and the measured cost and
accuracy of each knob are in docs/public/WIND-POWER-FORECASTING.md.

Nothing here changes a default: the overlay sets keys only in the TOML it
writes, and a run that does not use that TOML is untouched.

The turbine table is the ``[output] windfarm_turbines`` CSV (``name, lat,
lon, hub_height_m, rotor_diameter_m, turbine_type`` [, ``rated_kw``];
:func:`woof.core.windfarm_power_diag.read_turbine_file`), so one file
drives the power diagnostic and, through the derived WRF lists, the
turbine drag.
"""
from __future__ import annotations

import math
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

#: ``woof domain`` flags every variant shares: a ~1000 km root (synoptic
#: inflow without paying for a continent), Thompson + MYNN 2.5 + MYNN
#: surface layer + Noah-MP + RTE-RRTMGP (radt 10 min) with no cumulus,
#: and a 55 hPa (~20 km) model top above the wind-energy column.
COMMON_DOMAIN_FLAGS = (
    "--point-extent-km", "1000",
    "--physics-profile", "thompson-mp8-mynn-mynn-noahmp-rte-rrtmgp-v1",
    "--p-top-pa", "5500", "--dzstretch-u", "1.1", "--max-dz", "1000",
)

#: The three measured variants.  ``ladder`` is ``woof domain --ladder``;
#: the farm runs on the innermost domain.  The rotor layer comes from
#: ``dzbot``/``dzstretch_s``: standard and cheap share 10 layers below
#: 250 m (cheap drops levels aloft only), heavy has 14.
VARIANTS = {
    "standard": {"ladder": "12-3-1", "nz": 70, "dzbot": 12.0, "dzstretch_s": 1.15},
    "cheap": {"ladder": "12-3", "nz": 49, "dzbot": 12.0, "dzstretch_s": 1.15},
    "heavy": {"ladder": "12-3-1-0.5", "nz": 80, "dzbot": 10.0, "dzstretch_s": 1.08},
}

#: The wake schemes the overlay can select on the farm domain.
SCHEMES = ("mav", "fitch_wrf", "off")

#: History interval on the farm domain (s): a 15-minute market period;
#: the power diagnostic's interval means cover each period exactly.
FARM_HISTORY_S = 900.0
#: History interval on every parent domain (s).
PARENT_HISTORY_S = 3600.0

#: WRF's own example standing (parked) thrust coefficient
#: (README.windturbine), written to every derived turbine table.
STANDING_CT = 0.130

FARM_DIR = "farm"


def _curve(turbine):
    from woof.energy.turbine_library import generic_curve, load_turbine_library
    from woof.core.windfarm_power_diag import GENERIC_TURBINE_TYPE
    if turbine.turbine_type == GENERIC_TURBINE_TYPE:
        return generic_curve(turbine.rated_kw, rotor_m=turbine.rotor_diameter_m)
    return load_turbine_library().get(turbine.turbine_type)


def wrf_turbine_table(curve, hub_height_m: float, rotor_m: float) -> str:
    """A WRF ``wind-turbine-N.tbl``: row count; hub, rotor, standing CT and
    rated MW; then ``speed CT power_kW`` at every whole m/s the curve
    produces power, from :meth:`TurbineCurve.fraction` and
    :meth:`TurbineCurve.thrust_coefficient`."""
    import numpy as np
    grid = np.arange(1.0, math.floor(curve.cut_out_ms) + 1, 1.0)
    speeds = grid[curve.fraction(grid) > 0.0]
    if speeds.size < 2:
        raise ValueError(f"{curve.curve_id}: fewer than two producing curve speeds")
    power_kw = curve.fraction(speeds) * curve.rated_kw
    ct = curve.thrust_coefficient(speeds)
    rows = [f"{len(speeds)}",
            f"{hub_height_m:g} {rotor_m:g} {STANDING_CT:.3f} {curve.rated_kw / 1000.0:g}"]
    rows += [f"{s:g} {c:.4f} {p:.1f}" for s, c, p in zip(speeds, ct, power_kw)]
    return "\n".join(rows) + "\n"


def write_wrf_lists(turbines, directory: Path, *, farm_id: str = "farm") -> dict:
    """The WRF turbine lists for ``turbines`` in ``directory``.

    ``windturbines-mav.txt`` (MAV ``lat lon farm type``, windfarm_ij = 2),
    ``windturbines.txt`` (Fitch ``lat lon type``) and one
    ``wind-turbine-N.tbl`` per distinct (curve, hub, rotor), numbered in
    first-appearance order.
    """
    directory.mkdir(parents=True, exist_ok=True)
    kinds: dict[tuple, int] = {}
    mav, fitch = [], []
    for t in turbines:
        key = (t.turbine_type, t.rated_kw, t.hub_height_m, t.rotor_diameter_m)
        if key not in kinds:
            kinds[key] = len(kinds) + 1
            if kinds[key] > 100:
                raise ValueError("WRF turbine tables are numbered 1..100; this farm needs more types")
            (directory / f"wind-turbine-{kinds[key]}.tbl").write_text(
                wrf_turbine_table(_curve(t), t.hub_height_m, t.rotor_diameter_m))
        mav.append(f"{t.lat:.6f} {t.lon:.6f} {farm_id} {kinds[key]}\n")
        fitch.append(f"{t.lat:.6f} {t.lon:.6f} {kinds[key]}\n")
    (directory / "windturbines-mav.txt").write_text("".join(mav))
    (directory / "windturbines.txt").write_text("".join(fitch))
    return {"turbines": len(mav), "types": len(kinds)}


def domain_argv(variant: str, *, center, source: str, cycle: str, hours: int,
                out: Path, name: str, sizing=()) -> list[str]:
    """The ``woof domain`` argument list for ``variant`` at ``center``."""
    v = VARIANTS[variant]
    return ["domain", "--point", f"{center[0]:.5f},{center[1]:.5f}",
            "--ladder", v["ladder"], "--nz", str(v["nz"]),
            "--dzbot", f"{v['dzbot']:g}", "--dzstretch-s", f"{v['dzstretch_s']:g}",
            *COMMON_DOMAIN_FLAGS, "--source", source, "--cycle", cycle,
            "--hours", str(hours), "--name", name, "--out", str(out), *sizing]


def apply_overlay(raw: dict, *, scheme: str = "mav", tke_factor: float = 0.25,
                  farm_dir: str = FARM_DIR) -> dict:
    """The wind-farm overlay on an emitted experiment table, in place.

    * ``[shared]``: MYNN TKE advection (``bl_mynn_tkeadvect``; Archer et
      al. 2020's second correction) and ``windfarm_tke_factor``;
    * the innermost domain: the wake scheme on ``farm_dir``'s lists, and
      a 15-minute history; parents hourly;
    * ``[experiment] restart_interval_s = 0`` (an operational cycle
      restarts from fresh analyses, not checkpoints);
    * ``[output]``: the ``windfarm`` preset (hub planes, no volumes),
      ``hub_wind`` and the per-turbine power diagnostic.
    """
    if scheme not in SCHEMES:
        raise ValueError(f"scheme {scheme!r} is not one of {', '.join(SCHEMES)}")
    shared = raw.setdefault("shared", {})
    if shared.get("bl_pbl_physics") != 5:
        raise ValueError("the wind-farm overlay needs MYNN (bl_pbl_physics = 5)")
    shared["bl_mynn_tkeadvect"] = True
    shared["windfarm_tke_factor"] = float(tke_factor)
    raw.setdefault("experiment", {})["restart_interval_s"] = 0.0
    domains = raw.get("domain") or []
    if not domains:
        raise ValueError("the emitted experiment has no [[domain]]")
    # The innermost grid: woof domain emits the ladder coarse to fine, one
    # nest per level, so it is the last [[domain]].
    farm = domains[-1]
    for d in domains:
        d["history_interval_s"] = FARM_HISTORY_S if d is farm else PARENT_HISTORY_S
    if scheme == "mav":
        farm.update(wind_farm_scheme="mav", wind_farms=f"{farm_dir}/windturbines-mav.txt",
                    windfarm_ij=2, windfarm_wake_model=2, windfarm_overlap_method=4)
    elif scheme == "fitch_wrf":
        farm.update(wind_farm_scheme="fitch_wrf", wind_farms=f"{farm_dir}/turbines.csv")
    output = raw.setdefault("output", {})
    output.update(preset="windfarm", hub_wind=True,
                  windfarm_turbines=f"{farm_dir}/turbines.csv")
    return raw


def write_standard(turbines_csv: Path, out: Path, *, variant: str = "standard",
                   scheme: str = "mav", tke_factor: float = 0.25, source: str,
                   cycle: str, hours: int, sizing=(), python=sys.executable) -> Path:
    """Emit, overlay and write the forecast TOML ``out`` for a farm."""
    from woof.core.windfarm_power_diag import read_turbine_file
    from woof.toml_document import emit_experiment_toml
    turbines = read_turbine_file(turbines_csv)
    if variant not in VARIANTS:
        raise ValueError(f"variant {variant!r} is not one of {', '.join(VARIANTS)}")
    center = (sum(t.lat for t in turbines) / len(turbines),
              sum(t.lon for t in turbines) / len(turbines))
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    farm = out.parent / FARM_DIR
    farm.mkdir(exist_ok=True)
    if Path(turbines_csv).resolve() != (farm / "turbines.csv").resolve():
        shutil.copyfile(turbines_csv, farm / "turbines.csv")
    write_wrf_lists(turbines, farm)
    argv = domain_argv(variant, center=center, source=source, cycle=cycle, hours=hours,
                       out=out, name=out.stem, sizing=tuple(sizing))
    done = subprocess.run([python, "-m", "woof.cli", *argv], check=False)
    if done.returncode:
        raise RuntimeError(f"woof domain exited {done.returncode}")
    raw = tomllib.loads(out.read_text())
    apply_overlay(raw, scheme=scheme, tke_factor=tke_factor)
    header = (f"# woof windfarm standard: variant {variant}, scheme {scheme}, "
              f"windfarm_tke_factor {tke_factor:g}; {len(turbines)} turbines in {FARM_DIR}/.\n"
              "# Rationale and measurements: docs/public/WIND-POWER-FORECASTING.md\n")
    out.write_text(header + emit_experiment_toml(raw))
    return out
