"""Write a SYNTHETIC wind farm: a regular grid of one turbine model.

The standard wind-farm configuration (configs/windfarm/) is measured on a
farm that exists nowhere: ``--rows`` x ``--cols`` turbines of one
turbine-library curve, ``--dx-d`` rotor diameters apart along x (east,
before ``--rotate-deg``) and ``--dy-d`` apart along y (north), centred
on ``--center``.  Coordinates come from a local tangent plane (a 10 km
farm is off by well under a metre against a geodesic), so the layout is
reproducible from the command line and carries no real site.

It writes, into ``--out``:

``turbines.csv``
    ``name, lat, lon, hub_height_m, rotor_diameter_m, turbine_type``: the
    ``[output] windfarm_turbines`` power diagnostic's table, which is
    also a woof turbine table for ``wind_farm_scheme = "fitch_wrf"``
    (``turbine_type`` names the library curve, ``name`` the turbine).
``windturbines-mav.txt``
    WRF MAV rows ``lat lon farm type`` for ``wind_farm_scheme = "mav"``
    with ``windfarm_ij = 2``.
``windturbines.txt``
    WRF Fitch rows ``lat lon type`` for ``wind_farm_scheme = "fitch"``.
``wind-turbine-1.tbl``
    The WRF turbine table both lists read: row count, then hub height,
    rotor diameter, standing thrust coefficient and rated MW, then
    ``speed CT power_kW`` rows from cut-in to cut-out, sampled from the
    library curve (power from :meth:`TurbineCurve.fraction`, thrust from
    :meth:`TurbineCurve.thrust_coefficient`).

Usage::

    python -m tools.windfarm_synthetic --center 40.10,-104.80 --out farm/
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

#: WGS84 equatorial radius and flattening, for the local tangent plane.
_A = 6378137.0
_F = 1.0 / 298.257223563
#: The standing (parked) thrust coefficient written to the WRF table: the
#: value of WRF's own example table (README.windturbine).
STANDING_CT = 0.130


def _metres_per_degree(lat_deg: float) -> tuple[float, float]:
    """(m per degree latitude, m per degree longitude) on the ellipsoid."""
    lat = math.radians(lat_deg)
    e2 = _F * (2.0 - _F)
    w = math.sqrt(1.0 - e2 * math.sin(lat) ** 2)
    meridional = _A * (1.0 - e2) / w ** 3
    normal = _A / w
    return math.pi / 180.0 * meridional, math.pi / 180.0 * normal * math.cos(lat)


def layout(center: tuple[float, float], rows: int, cols: int, dx_m: float,
           dy_m: float, rotate_deg: float = 0.0) -> list[tuple[str, float, float]]:
    """``(name, lat, lon)`` of every turbine, row-major from the south-west."""
    if rows < 1 or cols < 1:
        raise ValueError("a farm needs at least one row and one column")
    lat0, lon0 = center
    my, mx = _metres_per_degree(lat0)
    theta = math.radians(rotate_deg)
    out = []
    for j in range(rows):
        for i in range(cols):
            x = (i - (cols - 1) / 2.0) * dx_m
            y = (j - (rows - 1) / 2.0) * dy_m
            xr = x * math.cos(theta) - y * math.sin(theta)
            yr = x * math.sin(theta) + y * math.cos(theta)
            out.append((f"S{j + 1:02d}{i + 1:02d}", lat0 + yr / my, lon0 + xr / mx))
    return out


def write_farm(out: Path, *, center, rows=5, cols=8, dx_d=7.0, dy_d=5.0,
               curve_id="GE137/3400", hub_height_m=110.0, rotate_deg=0.0,
               farm_id="synthetic") -> dict:
    from woof.energy.turbine_library import load_turbine_library
    import numpy as np

    curve = load_turbine_library().get(curve_id)
    rotor = float(curve.rotor_diameter_m)
    if hub_height_m <= rotor / 2.0:
        raise ValueError(f"hub {hub_height_m} m puts the {rotor} m rotor into the ground")
    turbines = layout(center, rows, cols, dx_d * rotor, dy_d * rotor, rotate_deg)
    out.mkdir(parents=True, exist_ok=True)
    lines = ["name,lat,lon,hub_height_m,rotor_diameter_m,turbine_type"]
    lines += [f"{n},{lat:.6f},{lon:.6f},{hub_height_m:g},{rotor:g},{curve_id}"
              for n, lat, lon in turbines]
    (out / "turbines.csv").write_text("\n".join(lines) + "\n")
    (out / "windturbines-mav.txt").write_text(
        "".join(f"{lat:.6f} {lon:.6f} {farm_id} 1\n" for _, lat, lon in turbines))
    (out / "windturbines.txt").write_text(
        "".join(f"{lat:.6f} {lon:.6f} 1\n" for _, lat, lon in turbines))
    grid = np.arange(1.0, math.floor(curve.cut_out_ms) + 1, 1.0)
    speeds = grid[curve.fraction(grid) > 0.0]
    if speeds.size < 2:
        raise ValueError(f"{curve_id}: fewer than two producing curve speeds")
    power_kw = curve.fraction(speeds) * curve.rated_kw
    ct = curve.thrust_coefficient(speeds)
    rows_txt = [f"{len(speeds)}",
                f"{hub_height_m:g} {rotor:g} {STANDING_CT:.3f} {curve.rated_kw / 1000.0:g}"]
    rows_txt += [f"{s:g} {c:.4f} {p:.1f}" for s, c, p in zip(speeds, ct, power_kw)]
    (out / "wind-turbine-1.tbl").write_text("\n".join(rows_txt) + "\n")
    return {"turbines": len(turbines), "rotor_diameter_m": rotor,
            "hub_height_m": hub_height_m, "rated_mw": len(turbines) * curve.rated_kw / 1000.0,
            "dx_m": dx_d * rotor, "dy_m": dy_d * rotor, "curve": curve_id}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--center", required=True, metavar="LAT,LON")
    parser.add_argument("--rows", type=int, default=5)
    parser.add_argument("--cols", type=int, default=8)
    parser.add_argument("--dx-d", type=float, default=7.0, help="spacing along x in rotor diameters")
    parser.add_argument("--dy-d", type=float, default=5.0, help="spacing along y in rotor diameters")
    parser.add_argument("--rotate-deg", type=float, default=0.0, help="counter-clockwise rotation of the grid")
    parser.add_argument("--curve", default="GE137/3400", help="turbine library curve id")
    parser.add_argument("--hub-height-m", type=float, default=110.0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    lat, lon = (float(v) for v in args.center.split(","))
    summary = write_farm(args.out, center=(lat, lon), rows=args.rows, cols=args.cols,
                         dx_d=args.dx_d, dy_d=args.dy_d, curve_id=args.curve,
                         hub_height_m=args.hub_height_m, rotate_deg=args.rotate_deg)
    print(" ".join(f"{k}={v}" for k, v in summary.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
