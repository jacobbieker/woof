"""Four features no other test compares between backends, on fixed synthetic inputs.

NextGen CFE runoff, SNICAR snow albedo with impurities, the tropical-storm
vortex initialiser and the hex tropical-cyclone potential intensity.  Each case
runs the feature's own Python entry point on inputs stored with the answer, so
every backend starts from the same words::

    python -m tools.metal_reference_cases OUT.npz [case ...]            # inputs and answers of this backend
    python -m tools.metal_reference_cases OUT.npz --inputs IN.npz       # the same inputs, this backend's answers

tests/test_metal_reference_cases_gpu.py compares a backend with CUDA's answers
in tests/data/metal_reference.
"""
from __future__ import annotations

import argparse
import sys

import numpy as np

import woof  # noqa: F401  (chooses the backend before anything imports cupy)


def cfe_inputs() -> dict:
    """64 catchments, 240 hours: both partitionings, GIUH and Nash surface routing."""
    from woof.hydro.cfe import FIELD_INDEX, OPTION_NAMES
    rng, n, steps = np.random.default_rng(11), 64, 240
    f, o = np.zeros((len(FIELD_INDEX), n)), np.zeros((len(OPTION_NAMES), n), np.int32)

    def put(name, value):
        f[FIELD_INDEX[name]] = value

    def pick(name, value):
        o[OPTION_NAMES.index(name)] = value
    smcmax, wltsmc = rng.uniform(.38, .47, n), rng.uniform(.04, .12, n)
    satdk, satpsi, bb = 10. ** rng.uniform(-6.5, -5., n), rng.uniform(.1, .6, n), rng.uniform(3., 9., n)
    depth, slop, mult, refkdt = 2., rng.uniform(.01, .6, n), rng.uniform(100., 2000., n), rng.uniform(.6, 3.5, n)
    for name, value in dict(smcmax=smcmax, wltsmc=wltsmc, satdk=satdk, satpsi=satpsi, bb=bb, mult=mult, slop=slop,
                            D=depth, wilting_point_m=wltsmc * depth, alpha_fc=.33, refkdt=refkdt).items():
        put("NWM_soil_params." + name, value)
    top = smcmax * depth
    field = np.clip(smcmax * (satpsi / (.33 * 10.35)) ** (1. / bb), wltsmc * 1.3, smcmax * .9) * depth
    start = rng.uniform(.3, .95, n) * top
    put("timestep_h", 1.), put("time_step_size", 3600.), put("K_nash_subsurface", rng.uniform(.01, .1, n))
    for name, value in dict(storage_max_m=top, storage_m=start, coeff_primary=satdk * slop * 3600., exponent_primary=1.,
                            storage_threshold_primary_m=field, storage_threshold_secondary_m=field,
                            coeff_secondary=rng.uniform(.005, .05, n), exponent_secondary=1.,
                            soil_water_content_field_capacity=field / depth).items():
        put("soil_reservoir." + name, value)
    for name, value in dict(storage_max_m=rng.uniform(.01, .25, n), storage_m=.005,
                            coeff_primary=10. ** rng.uniform(-6, -3, n),
                            exponent_primary=rng.uniform(1., 7., n)).items():
        put("gw_reservoir." + name, value)
    pick("gw_reservoir.is_exponential", 1)
    put("infiltration_excess_params_struct.Schaake_adjusted_magic_constant_by_soil_type", refkdt * satdk / 2.e-6)
    put("infiltration_excess_params_struct.a_Xinanjiang_inflection_point_parameter", rng.uniform(-.4, .4, n))
    put("infiltration_excess_params_struct.b_Xinanjiang_shape_parameter", rng.uniform(.2, 1.5, n))
    put("infiltration_excess_params_struct.x_Xinanjiang_shape_parameter", rng.uniform(.05, .4, n))
    put("infiltration_excess_params_struct.urban_decimal_fraction", rng.uniform(0., .2, n))
    put("infiltration_excess_params_struct.ice_content_threshold", .15)
    put("nash_surface_params.K_nash", rng.uniform(.1, .6, n))
    put("nash_surface_params.retention_depth", .001), put("nash_surface_params.K_infiltration", rng.uniform(0., .05, n))
    column = np.arange(n)
    pick("num_giuh_ordinates", 5), pick("N_nash_subsurface", 2)
    pick("surface_runoff_scheme", 1 + column % 2)
    pick("infiltration_excess_params_struct.surface_water_partitioning_scheme", 1 + column // 2 % 2)
    pick("nash_surface_params.N_nash", 2), pick("nash_surface_params.nsubsteps", 10)
    pick("nash_surface_params.has_storage", 1)
    offsets = np.stack([column * 5, column * 6, column * 2, column * 2, column * 0]).astype(np.int32)
    wet = rng.random((steps, n)) < .25
    hour = np.arange(steps)[:, None]
    return dict(fields=f, options=o, offsets=offsets, giuh=np.tile([.06, .51, .28, .12, .03], n),
                rain=(wet * rng.gamma(1., 3., (steps, n)) / 3600.).astype(np.float32),
                pet=np.clip(np.sin((hour % 24 - 6) * np.pi / 12), 0, None) * rng.uniform(2e-8, 1e-7, n))


def cfe(inputs: dict) -> dict:
    import cupy as cp
    from woof.hydro.cfe import CFEGPU
    n = inputs["options"].shape[1]
    rain, pet = cp.zeros(n, cp.float32), cp.zeros(n, cp.float64)
    model = CFEGPU(*(cp.asarray(inputs[k]) for k in ("fields", "options", "offsets", "giuh")), cp.zeros(6 * n),
                   cp.zeros(2 * n), cp.zeros(2 * n), cp.zeros(0), cp.zeros(0), cp.zeros(0), period_seconds=3600.,
                   rainrate=rain, potential_et=pet)
    flow, soil, water = [], [], []
    for rate, demand in zip(inputs["rain"], inputs["pet"]):
        rain[...] = cp.asarray(rate)
        pet[...] = cp.asarray(demand)
        model.step()
        flow.append(model.outputs["flux_Qout_m"].copy())
        soil.append(model.outputs["soil_reservoir.storage_m"].copy())
        water.append(model.outputs["gw_reservoir.storage_m"].copy())
    return {"status": cp.asnumpy(model.status), "outflow_m": cp.asnumpy(cp.stack(flow)),
            "soil_storage_m": cp.asnumpy(cp.stack(soil)), "groundwater_m": cp.asnumpy(cp.stack(water))}


def snicar_inputs() -> dict:
    """96 snow columns, clean to dirty, sun high to low, over six steps of melt and snowfall."""
    rng, n = np.random.default_rng(12), 96
    x = np.zeros((n, 56), np.float32)
    x[:, 24], x[:, 25], x[:, 28], x[:, 30], x[:, 31] = 60, rng.uniform(.05, 1., n), 263.15, .4, 1
    x[:, 34], x[:, 42], x[:, 5:9], x[:, 52:56] = 100, rng.uniform(-80, -40, n), .1, 100
    layers = np.zeros((n, 3, 4), np.float32)
    layers[:, :, 0], layers[:, :, 2] = [20., 30., 50.], [.08, .12, .2]
    layers[:, :, 3] = rng.uniform(250., 273., (n, 3))
    state = np.zeros((n, 21), np.float32)
    state[:, ::7], state[:, 1::7] = layers[:, :, 0], rng.uniform(55., 800., (n, 3))
    deposition = np.zeros((n, 27), np.float32)
    deposition[:, :9] = 10. ** rng.uniform(-13, -9, (n, 9))
    deposition[:, 9:18] = 10. ** rng.uniform(-13, -9, (n, 9))
    deposition[:, 18:] = 10. ** rng.uniform(-9, -3.5, (n, 9))
    return dict(x=x, layers=layers, state=state, deposition=deposition,
                masses=np.array([(20, 30, 50), (15, 30, 50), (0, 25, 50), (5, 25, 48), (12, 25, 48), (0, 0, 30)],
                                np.float32))


def snicar(inputs: dict) -> dict:
    import cupy as cp
    from woof.core.snow_papers import LAP_WORDS, evaluate, lap_outflow
    x, layers, state, deposition = (cp.asarray(inputs[k]) for k in ("x", "layers", "state", "deposition"))
    n = len(x)
    lap, ist = cp.zeros((n, LAP_WORDS), cp.float32), cp.ones(n, cp.int32)
    albedo, grains, particles = [], [], []
    for mass in inputs["masses"]:
        layers[:, :, 0] = cp.asarray(mass)
        x[:, 34] = float(mass.sum())
        out, state, _, lap = evaluate(x, ist, layers=layers, state=state, return_fluxes=True, lap=lap,
                                      deposition=deposition)
        lap_outflow(lap, cp.full(n, .02, cp.float32), 60.)
        for row, value in ((albedo, out), (grains, state), (particles, lap)):
            row.append(cp.asnumpy(value))
    return {"albedo": np.stack(albedo), "snow_state": np.stack(grains), "impurities": np.stack(particles)}


def vortex_inputs() -> dict:
    """A warm-core storm on six pressure levels, across the date line."""
    ny = nx = 101
    grid = np.array([5., 170., .2, .2, nx, ny])
    lat, lon = np.meshgrid(grid[0] + .2 * np.arange(ny), grid[1] + .2 * np.arange(nx), indexing="ij")
    centre = (15.07, 180.11)
    r = 111195. * np.hypot(lat - centre[0], (lon - centre[1]) * np.cos(np.radians(centre[0])))
    p = np.array([30000., 50000., 70000., 85000., 92500., 100000.])
    shape = np.exp(-(r / 180000.) ** 2)
    warm = np.array([7., 6., 4., 2., 1., .5])[:, None, None] * shape
    rng = np.random.default_rng(13)
    t = 300. * (p[:, None, None] / 1e5) ** .19 + warm + .1 * rng.standard_normal((6, ny, nx))
    q = .018 * (p[:, None, None] / 1e5) ** 3 * (1. + .2 * shape)
    z = 44330. * (1. - (p[:, None, None] / 101325.) ** .19) - 60. * shape
    radii = np.linspace(0., 600000., 61)
    speed = 45. * (radii / 50000.) * np.exp(.5 * (1. - (radii / 50000.) ** 2) * .25)
    profiles = np.stack([speed, -.2 * speed])
    return dict(grid=grid, centre=np.array(centre), pressure=p, temperature=t, vapor=q, height=z, radii=radii,
                profiles=profiles, gamma=1. + .4 * shape,
                axisymmetric=np.ascontiguousarray(warm * (1. + 0. * t)), mask=(r < 500000.).astype(np.uint8))


def vortex(inputs: dict) -> dict:
    import cupy as cp
    from woof.tc import vortex as v
    g = inputs["grid"]
    grid = v.Patch(*(float(a) for a in g[:4]), int(g[4]), int(g[5]))
    d = {k: cp.ascontiguousarray(cp.asarray(a)) for k, a in inputs.items()}
    centre = tuple(float(a) for a in inputs["centre"])
    wind = v.profile_field(d["radii"], d["profiles"], grid, centre=centre, target_radius_m=600000., vector=True)
    t, q = v.thermal_balance(d["temperature"], d["vapor"], d["axisymmetric"], d["gamma"])
    height = v.hydrostatic_increment(d["pressure"], d["temperature"], d["vapor"], t, q, d["height"])
    low = 300. + 0. * t[0]
    anchored, surface = v.pressure_anchor(
        d["pressure"], d["temperature"], d["vapor"], t, q, d["height"], old_mslp=100900. + 0. * low,
        new_mslp=100900. - 4000. * (d["gamma"] - 1.), old_surface_pressure=100500. + 0. * low,
        terrain_height=35. + 0. * low, old_surface_virtual_temperature=low,
        new_surface_virtual_temperature=low + 2. * (d["gamma"] - 1.))[:2]
    gain = v.intensity_gain(wind + 3., wind, d["mask"], target_maximum_m_s=50.)
    return {"wind": cp.asnumpy(wind), "temperature": cp.asnumpy(t), "vapor": cp.asnumpy(q),
            "height_increment": cp.asnumpy(height),
            "anchored_height": cp.asnumpy(anchored), "surface_pressure": cp.asnumpy(surface), "gain": np.atleast_1d(cp.asnumpy(gain))}


def intensity_inputs() -> dict:
    """512 tropical soundings of 40 levels and a ring graph that crosses the date line."""
    rng, n, nz, degree = np.random.default_rng(14), 512, 40, 6
    ps = rng.uniform(100000., 102000., n)
    eta = np.linspace(1., .03, nz)[:, None]
    p = 1000. + (ps - 1000.) * eta
    ts = rng.uniform(296., 304., n)
    t = np.maximum((ts - rng.uniform(.5, 2.5, n)) * (p / ps) ** .185, 200.)
    es = 611.2 * np.exp(17.67 * (t - 273.15) / (t - 29.65))
    q = np.maximum(.622 * es / np.maximum(p - es, 1.) * rng.uniform(.4, .85, n) * eta, 2.e-6)
    lat = np.radians(rng.uniform(-35., 35., n))
    lon = np.radians(np.where(np.arange(n) % 2, 179.6, -179.6) + rng.uniform(-.3, .3, n))
    order = np.argsort(lat)
    graph = np.empty((n, degree), np.int32)
    for k, step in enumerate((-3, -2, -1, 1, 2, 3)):
        graph[order, k] = order[(np.arange(n) + step) % n]
    counts = np.full(n, degree, np.int32)
    ocean = (rng.random(n) < .9).astype(np.int32)
    f = np.float32
    return dict(p=p.astype(f), t=t.astype(f), q=q.astype(f), sst=ts.astype(f), slp=(ps * 1.0005).astype(f), ocean=ocean,
                lat=lat.astype(f), lon=lon.astype(f), graph=graph, counts=counts,
                u=rng.normal(0, 12, n).astype(f), v=rng.normal(0, 12, n).astype(f))


def intensity(inputs: dict) -> dict:
    import cupy as cp
    from woof.hex.tc_climate.session import pi_level_tier, pi_source
    d = {k: cp.ascontiguousarray(cp.asarray(a)) for k, a in inputs.items()}
    nz, n = inputs["p"].shape
    module = cp.RawModule(code=pi_source(pi_level_tier(nz)), options=("--std=c++17",))
    pi, status, eta = cp.empty(n, cp.float32), cp.empty(n, cp.int32), cp.empty(n, cp.float32)
    module.get_function("potential_intensity")(((n + 127) // 128,), (128,), (
        n, nz, d["p"], d["t"], d["q"], d["sst"], d["slp"], d["ocean"], cp.float32(.9), cp.float32(.8), cp.float32(50.),
        pi, status))
    module.get_function("vorticity850")(((n + 127) // 128,), (128,), (
        n, inputs["graph"].shape[1], d["graph"], d["counts"], d["lat"], d["lon"], d["u"], d["v"], eta))
    return {"status": cp.asnumpy(status), "potential_intensity": cp.asnumpy(pi), "vorticity": cp.asnumpy(eta)}


CASES = {"cfe": (cfe_inputs, cfe), "snicar": (snicar_inputs, snicar), "vortex": (vortex_inputs, vortex),
         "intensity": (intensity_inputs, intensity)}


def split(stored, case: str, part: str) -> dict:
    head = f"{case}/{part}/"
    return {key[len(head):]: stored[key] for key in stored.files if key.startswith(head)}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("out")
    parser.add_argument("cases", nargs="*", default=[])
    parser.add_argument("--inputs")
    args = parser.parse_args(argv)
    stored = np.load(args.inputs) if args.inputs else None
    rows = {}
    for case in args.cases or CASES:
        make, run = CASES[case]
        inputs = split(stored, case, "in") if stored is not None else make()
        answers = run(inputs)
        rows |= {f"{case}/in/{k}": v for k, v in inputs.items()} | {f"{case}/out/{k}": v for k, v in answers.items()}
        for key, value in answers.items():
            good = np.isfinite(value)
            print(case, key, value.shape, value.dtype, "finite", f"{good.mean():.3f}",
                  "range", value[good].min(), value[good].max(), flush=True)
    np.savez_compressed(args.out, **rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
