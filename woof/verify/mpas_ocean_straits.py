"""Strait tests for MPAS-Ocean (plan item S3): two-basin exchange through a narrow channel.

Two closed basins on a plane are joined by a straight channel ``rows`` cells wide; the water is at rest
and the lock (the channel's middle) parts cold water (west) from warm (east), the compass lock exchange's
5 and 30 degC under its linear equation of state.  Released, the dense water runs east under the light
water through the channel: two-layer exchange flow, controlled at the channel's ends.  Inviscid two-layer
hydraulics (Armi and Farmer 1986; the lock exchange's 1/2 sqrt(g' H) front in each layer of half the
depth) give the maximal exchange of each layer

    Q = 1/4 W sqrt(g' H^3),   g' = g (rho_cold - rho_warm) / rho0,

for a channel of width ``W`` and depth ``H``.  Two geometries:

- ``contraction``: the basins as deep as the channel (the lock exchange through a contraction);
- ``sill``: the basins :data:`SILL_BASIN_FACTOR` times deeper than the channel, which is then a sill
  of depth ``H`` between two deep basins.

The measured exchange is half the eastward minus the westward transport (each summed over the layers that
carry it that way, so the barotropic seiche the release starts cancels) through the channel's middle (the edges that join a cell west of the lock to one east of it), averaged over the
quasi-steady window :data:`WINDOW_HOURS` (after the fronts leave the channel and before the basins' walls
send them back).  ``W`` is the channel's width ``rows * dc * sqrt(3)/2`` (a row of hexagons is that wide);
for ``rows = 1`` the water passes only through the single east-west edge of each cell, ``dc / sqrt(3)``
wide, and both widths' ratios are reported.

The mesh is :func:`woof.verify.mpas_ocean_planar.planar_hex` culled by
:func:`woof.hex.mpas_ocean.cull_v842.cull_mesh` to the basins and channel; the forward settings are the
compass lock exchange's (the caller passes its namelist; ``config_dt`` / ``config_btr_dt`` scaled with
the spacing) with Coriolis zero and :data:`GATE_OPTIONS` over them.  These are model-skill checks
(woof-original; no oracle): the gate is in ``tests/test_mpas_ocean_straits.py``.  Nothing here changes a
default numeric result.

Why MPAS-Ocean falls short of the inviscid theory in a narrow channel (S3a investigation, 2026-12-20).
Over the whole 24 h run of the three-cell contraction, woof in exact mode and MPAS-Model v8.4.2's own
``ocean_model`` write the same words (every common output record), so the shortfall is v8.4.2's, not the
port's.  It has two parts:

- the walls.  MPAS-Ocean has no free-slip option: the relative vorticity at a boundary vertex is the
  circulation with the land edges' zero velocity, a discrete no-slip wall whose vorticity also enters the
  potential-vorticity flux.  About half a row of the channel's width is lost to it (the width sweep fits
  ``R(N) = R_inf (1 - delta / N)`` with ``delta`` about 0.5 row, three cells wide and wider), whatever
  the viscosity, the channel's length or the shape of its ends;
- the model's two-dimensional limit ``R_inf``: the same model's lock exchange with no contraction moves
  0.85-0.90 of the theory (interfacial dissipation and mixing, time truncation), as v8.4.2's compass lock
  exchange front runs at 0.92 of ``1/2 sqrt(g' H)``.

So the exchange reaches 0.85 of the theory only ten or more cells wide.  Measured on Metal with
:data:`GATE_OPTIONS` (contraction): 0.60, 0.76, 0.84, 0.88 and 0.89 one, three, six, ten and twenty
cells wide (fitted three cells and wider: R_inf 0.92, delta 0.5 row); the sill 0.61, 0.72 and 0.76
three, six and ten cells wide.  The sill's exchange is not steady (close to the contraction's
in the first eight hours, then eroded by convective mixing at its steps), and its inviscid value lies
between Farmer and Armi's (1986) 0.208 (a pure sill) and 0.25 (a sill at the contraction, as here).
"""
from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np

#: the compass lock exchange's water (degC, PSU)
COLD, WARM, SALINITY = 5.0, 30.0, 35.0
#: MPAS's gravity
GRAVITY = 9.80616
#: the sill geometry's basins are this many times the channel's depth
SILL_BASIN_FACTOR = 3.0
#: the default case: spacing (m), channel depth (m), layer thickness (m), basins and channel (km)
DC, DEPTH, DZ = 1000.0, 20.0, 1.0
BASIN_KM, CHANNEL_KM = (48.0, 48.0), 12.0
#: the run (hours), its output interval, and the averaging window (hours)
RUN_HOURS, OUTPUT_MINUTES = 24.0, 60
WINDOW_HOURS = (8.0, 20.0)
START = "0001-01-01_00:00:00"
#: the case's settings over the compass lock exchange's (namelist literals).  Biharmonic momentum
#: viscosity 3e6 m^4/s in place of compass's Laplacian 10 m^2/s: a scale-selective closure suits a
#: comparison with inviscid hydraulics (Laplacian 10 m^2/s takes a fifth of the exchange three cells
#: wide), and 3e6 is E3SM's biharmonic scaled as dx^3 to 1 km (1e7 is unstable here, in v8.4.2 too).
#: Convective mixing (CVMix, BVF-based): the dense water spilling over the sill's step or overturning at
#: a front's head is statically unstable, and without it both geometries blow up within a day.
GATE_OPTIONS = {"config_use_mom_del2": ".false.", "config_use_mom_del4": ".true.", "config_mom_del4": "3.0e6",
                "config_use_cvmix": ".true.", "config_use_cvmix_convection": ".true."}
_R3 = math.sqrt(3.0)


def layout(*, rows: int, dc: float = DC, basin_km=BASIN_KM, channel_km: float = CHANNEL_KM) -> dict:
    """The doubly periodic mesh's size and which of its cells the case keeps (basin, channel or land)."""
    bx, by = (round(k * 1e3 / dc) for k in basin_km)
    lc = round(channel_km * 1e3 / dc)
    by_rows = int(round(by / (_R3 / 2.0)))
    nx = 2 * bx + lc + 2
    ny = by_rows + 4
    ny += ny % 2
    j0 = (ny - by_rows) // 2
    centre = j0 + by_rows // 2
    c0 = centre - rows // 2
    return {"nx": nx, "ny": ny, "dc": dc, "rows": rows, "west": (1, 1 + bx), "channel": (1 + bx, 1 + bx + lc),
            "east": (1 + bx + lc, 1 + 2 * bx + lc), "basin_rows": (j0, j0 + by_rows),
            "channel_rows": (c0, c0 + rows), "lock_column": 1 + bx + lc // 2}


def keep_cells(lay: dict) -> tuple[np.ndarray, np.ndarray]:
    """Per cell of the full mesh: kept (bool), and in the channel (bool)."""
    n = lay["nx"] * lay["ny"]
    j, i = np.divmod(np.arange(n), lay["nx"])
    rows = (j >= lay["basin_rows"][0]) & (j < lay["basin_rows"][1])
    basin = rows & (((i >= lay["west"][0]) & (i < lay["west"][1])) | ((i >= lay["east"][0]) & (i < lay["east"][1])))
    channel = ((i >= lay["channel"][0]) & (i < lay["channel"][1]) & (j >= lay["channel_rows"][0])
               & (j < lay["channel_rows"][1]))
    return basin | channel, channel


def set_option(text: str, name: str, value: str) -> str:
    """``name = value`` in a namelist's text (the option must be there once)."""
    out, n = re.subn(rf"^(\s*{name}\s*=).*$", rf"\g<1> {value}", text, flags=re.M)
    if n != 1:
        raise KeyError(f"{name}: {n} matches in the namelist")
    return out


def _clock(seconds: float) -> str:
    s = int(round(seconds))
    return f"0000_{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def build_case(out_dir, *, rows: int, geometry: str, base_namelist, dc: float = DC, depth: float = DEPTH,
               dz: float = DZ, hours: float = RUN_HOURS, basin_km=BASIN_KM, channel_km: float = CHANNEL_KM,
               options: dict | None = None) -> dict:
    """The mesh, init file, namelist and streams of one case in ``out_dir``; returns the case's layout
    (with the paths).  ``options``: namelist options (name -> namelist literal) set over the base's."""
    from woof.hex.mpas_ocean import cull_v842, stream_io_v842
    from woof.verify.mpas_ocean_planar import planar_hex

    if geometry not in ("contraction", "sill"):
        raise ValueError(f"geometry {geometry!r}: 'contraction' or 'sill'")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    lay = layout(rows=rows, dc=dc, basin_km=basin_km, channel_km=channel_km)
    variables, attributes = planar_hex(lay["nx"], lay["ny"], dc)
    keep, channel = keep_cells(lay)
    culled = cull_v842.cull_mesh(variables, (~keep).astype(np.int32), attributes=attributes, file_id="woofstrait")
    mesh_path = out / "mesh.nc"
    cull_v842.write_culled_mesh(mesh_path, culled)

    basin_depth = depth * (SILL_BASIN_FACTOR if geometry == "sill" else 1.0)
    n_levels = int(round(basin_depth / dz))
    channel_levels = int(round(depth / dz))
    config = stream_io_v842.default_config()
    config["config_start_time"] = START
    pools, _ = stream_io_v842.read_input(mesh_path, config=config, precision="r8", n_vert_levels=n_levels)
    m = pools["mesh"]
    n, ne = int(m["nCells"]), int(m["nEdges"])
    old = culled.cell_to_old
    in_channel = channel[old]
    i_old = old % lay["nx"]
    west = i_old < lay["lock_column"]
    levels = np.where(in_channel, channel_levels, n_levels).astype(np.int64)
    m["refBottomDepth"][:] = dz * np.arange(1, n_levels + 1)
    m["bottomDepth"][:n] = dz * levels
    m["maxLevelCell"][:n] = levels
    active = np.arange(n_levels)[None, :] < levels[:, None]
    thickness = np.where(active, dz, 0.0)
    pools["verticalMesh"]["restingThickness"][:n] = thickness
    pools["state"]["layerThickness"][:n] = thickness
    pools["state"]["normalVelocity"][:ne] = 0.0
    if pools["state"].get("ssh") is not None:
        pools["state"]["ssh"][:n] = 0.0
    if m.get("vertCoordMovementWeights") is not None:
        m["vertCoordMovementWeights"][:] = 1.0
    tr = pools["tracers"]
    tr["activeTracers"][:n, :, int(tr["index_temperature"]) - 1] = np.where(west, COLD, WARM)[:, None]
    tr["activeTracers"][:n, :, int(tr["index_salinity"]) - 1] = SALINITY
    for name in ("fCell", "fEdge", "fVertex"):
        m[name][...] = 0.0
    attrs = {"on_a_sphere": "NO", "sphere_radius": 0.0, "is_periodic": "YES",
             "x_period": float(attributes["x_period"]), "y_period": float(attributes["y_period"]),
             "mesh_spec": "1.0", "model_name": "woof straits", "core_name": "ocean", "version": "8.4.2",
             "config_init_configuration": f"woof two-basin strait ({geometry}, {rows} rows)"}
    init = out / "init.nc"
    stream_io_v842.write_output(init, pools=pools, members=[("stream", "input")], attributes=attrs, config=config)

    # the compass lock exchange's forward settings, the steps scaled with the spacing (0.5 km: 2 min, 6 s)
    text = Path(base_namelist).read_text(encoding="utf-8")
    scale = dc / 500.0
    # the sill's deeper basins: a quarter of the step (the plunging water's vertical CFL)
    dt = 120.0 * scale / (SILL_BASIN_FACTOR + 1.0 if geometry == "sill" else 1.0)
    text = set_option(text, "config_dt", f"'{_clock(dt)}'")
    # the barotropic step: compass's 6 s at 0.5 km and 20 m, scaled with the spacing and 1/sqrt(depth), cut
    # to a whole number of seconds that divides the step
    target = 6.0 * scale * math.sqrt(20.0 / basin_depth)
    n_btr = next(n for n in range(1, int(dt) + 1) if int(dt) % n == 0 and dt / n <= target)
    text = set_option(text, "config_btr_dt", f"'{_clock(dt / n_btr)}'")
    text = set_option(text, "config_run_duration", f"'{_clock(hours * 3600.0)}'")
    text = set_option(text, "config_write_output_on_startup", ".true.")
    for name, value in {**GATE_OPTIONS, **(options or {})}.items():
        text = set_option(text, name, value)
    (out / "namelist.ocean").write_text(text, encoding="utf-8")
    every = _clock(OUTPUT_MINUTES * 60.0)
    (out / "streams.ocean").write_text(f"""<streams>
<immutable_stream name="mesh" type="input" filename_template="{init}" input_interval="initial_only" />
<immutable_stream name="input" type="input" filename_template="{init}" input_interval="initial_only" />
<immutable_stream name="restart" type="input;output" filename_template="restart.$Y-$M-$D_$h.$m.$s.nc" filename_interval="output_interval" reference_time="{START}" clobber_mode="truncate" input_interval="initial_only" output_interval="{_clock(hours * 3600.0)}" />
<stream name="output" type="output" filename_template="output.nc" filename_interval="none" reference_time="{START}" clobber_mode="truncate" output_interval="{every}" >
	<var name="xtime"/>
	<var name="ssh"/>
	<var name="normalVelocity"/>
	<var name="layerThickness"/>
	<var_struct name="tracers"/>
	<var name="density"/>
</stream>
</streams>
""", encoding="utf-8")
    return lay | {"geometry": geometry, "depth": depth, "basin_depth": basin_depth, "init": str(init),
                  "namelist": str(out / "namelist.ocean"), "streams": str(out / "streams.ocean")}


def run_case(out_dir, *, rows: int, geometry: str, base_namelist, hours: float = RUN_HOURS, **kw) -> dict:
    """:func:`build_case` and its forward run (``woof hex ocean run``); returns :func:`exchange`'s result."""
    from woof.hex.mpas_ocean import forward_v842, run_v842
    from woof.hex.mpas_ocean import stream_io_v842 as sio

    case = build_case(out_dir, rows=rows, geometry=geometry, base_namelist=base_namelist, hours=hours, **kw)
    dt = forward_v842.interval_seconds(str(sio.read_namelist(case["namelist"])["config_dt"]))
    run_v842.run(namelist=case["namelist"], input=case["init"], streams=case["streams"],
                 out=Path(out_dir) / "run", n_steps=int(round(hours * 3600.0 / dt)))
    return exchange(out_dir, case)


def _hours(xtime) -> float:
    """Hours since :data:`START` of an MPAS ``xtime`` (same month)."""
    text = xtime.decode() if isinstance(xtime, bytes) else str(xtime)
    day, clock = text.strip().split("_")
    h, m, sec = (float(v) for v in clock.split(":"))
    return (int(day.split("-")[2]) - 1) * 24.0 + h + m / 60.0 + sec / 3600.0


def theory(*, width: float, depth: float, reduced_gravity: float) -> float:
    """Inviscid two-layer maximal exchange of each layer (m^3/s): 1/4 W sqrt(g' H^3)."""
    return 0.25 * width * math.sqrt(reduced_gravity * depth ** 3)


def wall_loss(ratios: dict) -> tuple[float, float]:
    """The least-squares fit of ``R(N) = R_inf (1 - delta / N)`` (linear in ``1/N``) to ``{rows: ratio}``:
    returns ``(R_inf, delta)``, the wall-free exchange and the width the walls take, in rows."""
    n = np.array(sorted(ratios), dtype=np.float64)
    r = np.array([ratios[k] for k in sorted(ratios)], dtype=np.float64)
    slope, intercept = np.polyfit(1.0 / n, r, 1)
    return float(intercept), float(-slope / intercept)


def lock_edges(init: dict, west: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The edges joining a cell west of the lock to one east of it, and the sign that makes their
    normal velocity eastward."""
    coe = np.asarray(init["cellsOnEdge"], np.int64) - 1
    ok = (coe >= 0).all(axis=1)
    a, b = np.where(ok, coe[:, 0], 0), np.where(ok, coe[:, 1], 0)
    cut = ok & (west[a] != west[b])
    edges = np.flatnonzero(cut)
    sign = np.where(west[a[edges]], 1.0, -1.0)
    return edges, sign


def eastward_layer_transport(u: np.ndarray, h: np.ndarray, *, edges, sign, cells_on_edge, dv_edge) -> np.ndarray:
    """Per level, the eastward transport (m^3/s) through ``edges``: u times the edge's centred
    thickness times its length."""
    c = np.asarray(cells_on_edge, np.int64)[edges] - 1
    h_edge = 0.5 * (h[c[:, 0]] + h[c[:, 1]])
    return np.sum(sign[:, None] * u[edges] * h_edge * np.asarray(dv_edge)[edges][:, None], axis=0)


def exchange(out_dir, case: dict) -> dict:
    """The exchange through the lock section over time, its window mean and its ratio to :func:`theory`."""
    from woof.hex.mpas_ocean import stream_io_v842 as sio

    init, _, _ = sio.read_mesh_file(case["init"], ("cellsOnEdge", "dvEdge"))
    out = sio.read_output(Path(out_dir) / "run" / "output.nc")
    temperature0 = np.asarray(out["temperature"][0])
    west = temperature0[:, 0] < 0.5 * (COLD + WARM)
    edges, sign = lock_edges(init, west)
    density0 = np.asarray(out["density"][0])
    rho_cold, rho_warm = float(density0[west, 0].mean()), float(density0[~west, 0].mean())
    namelist = sio.read_namelist(case["namelist"])
    rho0 = float(namelist["config_density0"])
    g_prime = GRAVITY * (rho_cold - rho_warm) / rho0
    times = np.array([_hours(x) for x in out["xtime"]])
    series = []
    for r in range(len(times)):
        layers = eastward_layer_transport(np.asarray(out["normalVelocity"][r]), np.asarray(out["layerThickness"][r]),
                                          edges=edges, sign=sign, cells_on_edge=init["cellsOnEdge"],
                                          dv_edge=init["dvEdge"])
        series.append((float(np.sum(np.maximum(layers, 0.0))), float(np.sum(np.minimum(layers, 0.0)))))
    series = np.array(series)
    window = (times >= WINDOW_HOURS[0]) & (times <= WINDOW_HOURS[1])
    # each layer's exchange, the barotropic seiche (the net) taken out: half of east minus west
    q = float(0.5 * (series[window, 0] - series[window, 1]).mean())
    width_row = case["rows"] * case["dc"] * _R3 / 2.0
    width_edges = float(np.sum(np.asarray(init["dvEdge"])[edges]))
    q_theory = theory(width=width_row, depth=case["depth"], reduced_gravity=g_prime)
    q_edges = theory(width=width_edges, depth=case["depth"], reduced_gravity=g_prime)
    return {"geometry": case["geometry"], "rows": case["rows"], "hours": times.tolist(),
            "eastward": series[:, 0].tolist(), "westward": series[:, 1].tolist(), "q": q,
            "net_over_q": float(np.abs(series[window].sum(axis=1)).max() / q) if q > 0 else float("nan"),
            "g_prime": g_prime, "width": width_row, "edge_width": width_edges, "theory": q_theory,
            "ratio": q / q_theory, "ratio_edges": q / q_edges, "n_section_edges": int(edges.size)}


__all__ = ["BASIN_KM", "CHANNEL_KM", "DC", "DEPTH", "SILL_BASIN_FACTOR", "WINDOW_HOURS", "GATE_OPTIONS", "build_case", "exchange",
           "keep_cells", "layout", "lock_edges", "run_case", "theory", "wall_loss"]
