"""Train a CRTM forward + K-matrix emulator (woof.rtm.emulator) from woof states.

Three steps, each a subcommand::

    # 1. columns from woof states, labelled by the real CRTM (host, OpenMP); --grid fixes the level grid
    python tools/crtm_emulator.py generate OUT --grid FG --sensor abi_g16 --channels 8,9,10,14 \\
        --var-first-guess FG --wrf WRFOUT ... --hex HISTORY ... [--holdout-tag TAG]
    # 2. an mlp-npz artefact (NumPy, or CuPy with --device gpu)
    python tools/crtm_emulator.py train OUT ARTEFACT [--hidden 256,256,256] [--epochs 60]
    # 3. held-out scores (Tb RMSE, K error on the dominant levels; direct K and the model's own autodiff K)
    python tools/crtm_emulator.py score OUT ARTEFACT
    # 4. operator cost on N columns of a first guess: CRTM forward, K-matrix, and the emulator
    python tools/crtm_emulator.py bench ARTEFACT --grid FG --columns 50000

``--grid`` is a WRF first guess: the emulator's level grid is its eta grid
(the layers woof.da.var's radiance columns have), recorded in the artefact as
``ptop_hpa`` and the mean ``sigma_half``/``sigma_full`` of its columns.
Sources:

* ``--var-first-guess``: woof.da.var's own CRTM columns
  (:func:`woof.da.var.radiance.background_columns`) at random positions on
  that grid, plus ``--perturb`` perturbed copies (smooth temperature and
  log-humidity profiles, skin temperature);
* ``--wrf``: WRF-route states (wrfinput/wrfout) through
  :func:`woof.rtm.profiles.profiles_from_wrf_state`, regridded onto the grid
  (:func:`woof.rtm.emulator.regrid_profiles`);
* ``--hex``: hex (MPAS-named) states or histories through
  :func:`woof.rtm.profiles.profiles_from_hex_state`, regridded likewise.

Half of the regridded columns get WRFDA's 0.001 g/kg above 75 hPa (what
woof.da.var hands CRTM), half keep their own humidity (what the LETKF
adapters hand it).  The sensor zenith is uniform in [0, 65] degrees.  Each
file's columns are one chunk ``<tag>-NNNN.npz`` (``x`` ``[n_in, n]``, ``y``
``[n_out, n]``); a chunk whose tag matches ``--holdout-tag`` (substring) is
held out by ``train`` and scored by ``score``.  Nothing written here belongs
in the repository: keep the chunks and large artefacts on scratch storage.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from woof.rtm import emulator as em  # noqa: E402
from woof.rtm.profiles import Profiles  # noqa: E402

GEO_RATIO = 6371.0 / 42164.0
CHUNK = 20000


# --------------------------------------------------------------------------- generate

def _grid(fg_path):
    from woof.da.var import radiance as rad
    from woof.da.var.analysis import read_first_guess, wrftoxb

    fg = read_first_guess(fg_path)
    xb, _ = wrftoxb(fg)
    return fg, xb, rad.read_surface(fg.path)


def _var_columns(xb, surface, n, rng):
    from woof.da.var import radiance as rad

    nx, ny, _ = xb["t"].shape
    i0 = rng.integers(0, nx - 1, n)
    j0 = rng.integers(0, ny - 1, n)
    dx, dy = rng.uniform(0, 1, n), rng.uniform(0, 1, n)
    cols = rad.background_columns(xb, surface, (i0, j0, dx, dy, 1.0 - dx, 1.0 - dy))
    good = np.flatnonzero(cols.ok)
    return cols.profiles(good)


def grid_of(xb, surface) -> dict:
    """The level grid of a first guess: ptop and the mean sigma of its columns' layers and interfaces."""
    p = _var_columns(xb, surface, 2000, np.random.default_rng(0))
    ptop = float(xb["ptop"]) * 0.01
    ps = p.level_pressure_hpa[:, -1:]
    return {"ptop_hpa": ptop, "sigma_half": ((p.pressure_hpa - ptop) / (ps - ptop)).mean(axis=0).tolist(),
            "sigma_full": ((p.level_pressure_hpa - ptop) / (ps - ptop)).mean(axis=0).tolist()}


def _smooth_noise(rng, n, nlay, scale, length=4.0):
    z = rng.standard_normal((n, nlay + 4 * int(length)))
    k = np.exp(-0.5 * (np.arange(-2 * int(length), 2 * int(length) + 1) / length) ** 2)
    k /= np.sqrt((k ** 2).sum())
    out = np.stack([np.convolve(r, k, mode="valid")[:nlay] for r in z])
    return scale * out


def perturb(p: Profiles, rng, *, t_k=2.0, lnw=0.3, tskin_k=3.0) -> Profiles:
    n, nlay = p.count, p.layers
    w = np.maximum(p.water_vapour_gkg, em.W_FLOOR_GKG)
    top = p.pressure_hpa < 75.0
    w = np.where(top, w, w * np.exp(_smooth_noise(rng, n, nlay, lnw)))
    t = p.temperature_k + _smooth_noise(rng, n, nlay, t_k)
    return Profiles(level_pressure_hpa=p.level_pressure_hpa, pressure_hpa=p.pressure_hpa, temperature_k=t,
                    water_vapour_gkg=w, ozone_ppmv=p.ozone_ppmv, land_fraction=p.land_fraction,
                    water_fraction=p.water_fraction, snow_fraction=p.snow_fraction, ice_fraction=p.ice_fraction,
                    skin_temperature_k=p.skin_temperature_k + tskin_k * rng.standard_normal(n),
                    wind_speed_ms=p.wind_speed_ms, wind_direction_deg=p.wind_direction_deg,
                    surface_altitude_m=p.surface_altitude_m)


def _wrfda_top(p: Profiles, rng, fraction=0.5) -> Profiles:
    pick = rng.uniform(size=p.count) < fraction
    w = np.where(pick[:, None] & (p.pressure_hpa < 75.0), 0.001, p.water_vapour_gkg)
    return Profiles(**{**{f: getattr(p, f) for f in p.__dataclass_fields__}, "water_vapour_gkg": w})


def _read_wrf(path, n, rng):
    import netCDF4

    from woof.rtm.profiles import profiles_from_wrf_state

    with netCDF4.Dataset(path) as nc:
        nc.set_auto_mask(False)

        def v(name, alt=None):
            var = name if name in nc.variables else alt
            return np.asarray(nc.variables[var][0], dtype=np.float64)
        t = v("T")
        nz, ny, nx = t.shape
        idx = rng.choice(ny * nx, size=min(n, ny * nx), replace=False)

        def col3(a):
            return a.reshape(a.shape[0], -1)[:, idx].T

        def col2(a):
            return a.reshape(-1)[idx]
        state = {"T": col3(t), "P": col3(v("P")), "PB": col3(v("PB")), "QVAPOR": col3(v("QVAPOR")),
                 "PSFC": col2(v("PSFC")), "P_TOP": float(np.ravel(nc.variables["P_TOP"][:])[0]),
                 "TSK": col2(v("TSK")), "U10": col2(v("U10")), "V10": col2(v("V10")),
                 "LANDMASK": col2(v("LANDMASK")), "XICE": col2(v("XICE", "SEAICE")), "SNOWC": col2(v("SNOWC")),
                 "HGT": col2(v("HGT"))}
    ok = state["PSFC"] > state["P"][:, 0] + state["PB"][:, 0]   # a spun-up first record can violate it
    keep = {k: (v[ok] if isinstance(v, np.ndarray) else v) for k, v in state.items()}
    return profiles_from_wrf_state(keep)


def _read_hex(path, n, rng):
    import netCDF4

    from woof.rtm.profiles import profiles_from_hex_state

    with netCDF4.Dataset(path) as nc:
        nc.set_auto_mask(False)
        ncell = nc.dimensions["nCells"].size
        idx = np.sort(rng.choice(ncell, size=min(n, ncell), replace=False))

        def v(name):
            var = nc.variables[name]
            a = np.asarray(var[0] if var.dimensions[0] == "Time" else var[:], dtype=np.float64)
            return a[idx]
        state = {k: v(k) for k in ("theta", "pressure", "qv", "surface_pressure", "skintemp", "u10", "v10",
                                   "xland", "xice", "snowc")}
        state["ter"] = v("zgrid")[:, 0]
    ok = state["surface_pressure"] > state["pressure"][:, 0]
    return profiles_from_hex_state({k: v[ok] for k, v in state.items()})


def _label(op, sensor, channels, p: Profiles, rng, when):
    n = p.count
    zen = rng.uniform(0.0, 65.0, n)
    geometry = dict(sensor_zenith=zen, sensor_scan=np.degrees(np.arcsin(np.sin(np.radians(zen)) * GEO_RATIO)),
                    sensor_azimuth=np.zeros(n), solar_zenith=np.full(n, 100.0), solar_azimuth=np.zeros(n),
                    latitude=np.zeros(n), longitude=np.zeros(n))
    xs, ys = [], []
    for s in range(0, n, CHUNK):
        sub = p.subset(np.arange(s, min(n, s + CHUNK)))
        g = {k: v[s:s + CHUNK] for k, v in geometry.items()}
        sim = op.simulate(sensor, sub, g, when, channels=channels, jacobian=True)
        xs.append(em.features(sub, g["sensor_zenith"]))
        ys.append(em.targets(sim, sub))
    return np.concatenate(xs, axis=1), np.concatenate(ys, axis=1)


def _source(kind, path, args, grid, rng):
    """One source file's columns on the grid: the base sample and its perturbed copies."""
    if kind == "var":
        _, xbv, sfc = _grid(path)
        base = _var_columns(xbv, sfc, args.per_file, rng)
        return [base] + [perturb(base, rng) for _ in range(args.perturb)]
    raw = (_read_wrf if kind == "wrf" else _read_hex)(path, args.per_file, rng)
    base = _wrfda_top(em.regrid_profiles(raw, ptop_hpa=grid["ptop_hpa"], sigma_half=grid["sigma_half"],
                                         sigma_full=grid["sigma_full"]), rng)
    return [base] + [perturb(base, rng) for _ in range(args.perturb_other)]


def generate(args) -> int:
    from woof.rtm.crtm import ClearSkyOperator

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    channels = [int(c) for c in args.channels.split(",")]
    rng = np.random.default_rng(args.seed)
    _, xb, surface = _grid(args.grid)
    grid = grid_of(xb, surface)
    nlay = len(grid["sigma_half"])
    meta = {"schema": em.SCHEMA, "sensor": args.sensor, "channels": channels, "layers": nlay, **grid,
            "grid_from": Path(args.grid).name, "jacobian": "direct"}
    (out / "grid.json").write_text(json.dumps(meta, indent=1) + "\n")
    when = datetime(2026, 1, 1, tzinfo=timezone.utc)
    jobs = []
    for k, f in enumerate(args.var_first_guess):
        jobs.append((f"{args.prefix}var{k}", "var", f))
    for k, f in enumerate(args.wrf):
        jobs.append((f"{args.prefix}wrf{k}", "wrf", f))
    for k, f in enumerate(args.hex):
        jobs.append((f"{args.prefix}hex{k}", "hex", f))
    holdout = {args.prefix + h for h in (args.holdout or [])}
    log = []
    with ClearSkyOperator([args.sensor]) as op:
        for tag, kind, path in jobs:
            t0 = time.perf_counter()
            try:
                parts = _source(kind, path, args, grid, rng)
            except (ValueError, KeyError, OSError) as exc:   # one bad file does not end the run
                log.append({"tag": tag, "kind": kind, "file": Path(path).name, "skipped": str(exc)[:200]})
                print(json.dumps(log[-1]), flush=True)
                continue
            for c, p in enumerate(parts):
                x, y = _label(op, args.sensor, channels, p, rng, when)
                name = f"{tag}{'h' if tag in holdout else ''}-{c:04d}.npz"
                np.savez(out / name, x=x, y=y)
            dt = time.perf_counter() - t0
            log.append({"tag": tag, "kind": kind, "file": Path(path).name, "columns": int(sum(q.count for q in parts)),
                        "seconds": round(dt, 1), "held_out": tag in holdout})
            print(json.dumps(log[-1]), flush=True)
    (out / f"sources{args.prefix}.json").write_text(json.dumps(log, indent=1) + "\n")
    return 0


# --------------------------------------------------------------------------- train

def _chunks(data: Path, held_out: bool):
    files = sorted(data.glob("*.npz"))
    pick = [f for f in files if (f.name.split("-")[0].endswith("h")) == held_out]
    return pick


def _load(files, limit=None):
    xs, ys = [], []
    for f in files:
        with np.load(f) as z:
            xs.append(z["x"])
            ys.append(z["y"])
    x, y = np.concatenate(xs, axis=1), np.concatenate(ys, axis=1)
    if limit is not None and x.shape[1] > limit:
        idx = np.random.default_rng(0).choice(x.shape[1], size=limit, replace=False)
        x, y = x[:, idx], y[:, idx]
    return x, y


def _act(xp, name):
    if name == "silu":
        def f(z):
            s = 1.0 / (1.0 + xp.exp(-z))
            return z * s, s + z * s * (1.0 - s)
    elif name == "tanh":
        def f(z):
            h = xp.tanh(z)
            return h, 1.0 - h * h
    else:
        raise SystemExit(f"activation {name} not supported by this trainer")
    return f


def train(args) -> int:
    from woof.nn.manifest import write_mlp_artefact

    data = Path(args.data)
    meta = json.loads((data / "grid.json").read_text())
    nchan, nlay = len(meta["channels"]), meta["layers"]
    x, y = _load(_chunks(data, False), args.limit)
    xv, yv = _load(_chunks(data, True), args.val_limit) if _chunks(data, True) else (None, None)
    n_in, n = x.shape
    n_out = y.shape[0]
    inputs, outputs = em.field_specs(nlay, nchan)
    in_mean = x.mean(axis=1, dtype=np.float64)
    in_std = x.std(axis=1, dtype=np.float64)
    in_std = np.where(in_std > 1e-6 * np.maximum(np.abs(in_mean), 1.0), in_std, 1.0)
    out_mean = y.mean(axis=1, dtype=np.float64)
    out_std = y.std(axis=1, dtype=np.float64)
    # floor each output field's levels at 1e-3 of the field's largest scale
    start = 0
    for spec in outputs:
        sl = slice(start, start + spec.levels)
        out_std[sl] = np.maximum(out_std[sl], 1e-3 * out_std[sl].max())
        start += spec.levels
    out_std = np.where(out_std > 0, out_std, 1.0)
    weight = np.ones(n_out, np.float32)
    weight[:nchan] = args.bt_weight
    if args.device == "gpu":
        import cupy as xp
    else:
        xp = np
    f32 = xp.float32
    X = xp.asarray(((x - in_mean[:, None]) / in_std[:, None]).T, dtype=f32)
    Y = xp.asarray(((y - out_mean[:, None]) / out_std[:, None]).T, dtype=f32)
    del x, y
    W = xp.asarray(weight / weight.sum() * n_out, dtype=f32)
    hidden = [int(h) for h in args.hidden.split(",")]
    widths = [n_in, *hidden, n_out]
    rng = np.random.default_rng(args.seed)
    params = []
    for a, b in zip(widths[:-1], widths[1:]):
        params.append([xp.asarray(rng.standard_normal((b, a)) * np.sqrt(1.0 / a), dtype=f32),
                       xp.zeros(b, dtype=f32)])
    m = [[xp.zeros_like(w), xp.zeros_like(b)] for w, b in params]
    v = [[xp.zeros_like(w), xp.zeros_like(b)] for w, b in params]
    act = _act(xp, args.activation)
    step = 0
    steps_total = args.epochs * max(1, n // args.batch)
    best = (np.inf, None)
    history = []
    t0 = time.perf_counter()
    for epoch in range(args.epochs):
        perm = xp.asarray(rng.permutation(n))
        total = 0.0
        for s in range(0, n - args.batch + 1, args.batch):
            idx = perm[s:s + args.batch]
            hs, ds = [X[idx]], []
            for li, (w, b) in enumerate(params):
                z = hs[-1] @ w.T + b
                if li < len(params) - 1:
                    h, d = act(z)
                    hs.append(h)
                    ds.append(d)
                else:
                    out = z
            err = out - Y[idx]
            total += float((err * err * W).mean())
            g = (2.0 / (args.batch * n_out)) * err * W
            lr = args.lr * 0.5 * (1.0 + np.cos(np.pi * step / steps_total))
            step += 1
            for li in range(len(params) - 1, -1, -1):
                w, b = params[li]
                gw = g.T @ hs[li]
                gb = g.sum(axis=0)
                if li > 0:
                    g = (g @ w) * ds[li - 1]
                for k, gr in enumerate((gw, gb)):
                    m[li][k] = 0.9 * m[li][k] + 0.1 * gr
                    v[li][k] = 0.999 * v[li][k] + 0.001 * gr * gr
                    mh = m[li][k] / (1 - 0.9 ** step)
                    vh = v[li][k] / (1 - 0.999 ** step)
                    params[li][k] = params[li][k] - f32(lr) * mh / (xp.sqrt(vh) + f32(1e-8))
        rec = {"epoch": epoch, "train_loss": total / max(1, n // args.batch),
               "seconds": round(time.perf_counter() - t0, 1)}
        if xv is not None and (epoch % args.eval_every == 0 or epoch == args.epochs - 1):
            layers = [(_host(w), _host(b)) for w, b in params]
            pred = _forward(layers, args.activation, xv, in_mean, in_std, out_mean, out_std)
            bt = np.sqrt(((pred[:nchan] - yv[:nchan]) ** 2).mean(axis=1))
            rec["val_bt_rmse_k"] = bt.round(4).tolist()
            score = float(bt.max())
            if score < best[0]:
                best = (score, layers)
        history.append(rec)
        print(json.dumps(rec), flush=True)
    layers = best[1] if (args.keep_best and best[1] is not None) else [(_host(w), _host(b)) for w, b in params]
    sources = [s for f in sorted(data.glob("sources*.json")) for s in json.loads(f.read_text())
               if "skipped" not in s]
    training = {"crtm_emulator": meta, "trainer": "tools/crtm_emulator.py train",
                "samples": int(n), "held_out_samples": int(0 if xv is None else xv.shape[1]),
                "hyper": {"hidden": hidden, "activation": args.activation, "epochs": args.epochs,
                          "batch": args.batch, "lr": args.lr, "bt_weight": args.bt_weight, "seed": args.seed,
                          "keep_best": bool(args.keep_best)},
                "sources": [{k: s[k] for k in ("tag", "kind", "columns", "held_out")} for s in sources],
                "history_tail": history[-3:]}
    lo, hi = _bounds(data)
    write_mlp_artefact(args.artefact, name=args.name or f"crtm-emulator-{meta['sensor']}-l{nlay}",
                       inputs=inputs, outputs=outputs, layers=layers, activation=args.activation,
                       input_mean=in_mean, input_std=in_std, output_mean=out_mean, output_std=out_std,
                       input_min=lo, input_max=hi, training=training)
    print(f"wrote {args.artefact}")
    return 0


def _bounds(data: Path):
    lo = hi = None
    for f in _chunks(data, False):
        with np.load(f) as z:
            x = z["x"]
        a, b = x.min(axis=1), x.max(axis=1)
        lo = a if lo is None else np.minimum(lo, a)
        hi = b if hi is None else np.maximum(hi, b)
    return lo, hi


def _host(a):
    return a.get() if hasattr(a, "get") else np.asarray(a)


def _forward(layers, activation, x, in_mean, in_std, out_mean, out_std, *, jacobian_rows=None):
    """Physical outputs ``[n_out, n]``; with ``jacobian_rows``, also d(those outputs)/d(inputs)
    ``(n, rows, n_in)`` (reverse mode: one pass back per row set, the model's own autodiff)."""
    h = ((x - in_mean[:, None]) / in_std[:, None]).astype(np.float64)
    ds = []
    for li, (w, b) in enumerate(layers):
        z = w.astype(np.float64) @ h + b[:, None]
        if li < len(layers) - 1:
            if activation == "silu":
                s = 1.0 / (1.0 + np.exp(-z))
                h, d = z * s, s + z * s * (1 - s)
            else:
                h = np.tanh(z)
                d = 1 - h * h
            ds.append(d.T)
        else:
            h = z
    y = h * out_std[:, None] + out_mean[:, None]
    if jacobian_rows is None:
        return y
    rows = list(jacobian_rows)
    g = np.broadcast_to(layers[-1][0].astype(np.float64)[rows] * out_std[rows][:, None],
                        (x.shape[1], len(rows), layers[-1][0].shape[1]))
    for li in range(len(layers) - 2, -1, -1):
        g = (g * ds[li][:, None, :]) @ layers[li][0].astype(np.float64)
    return y, g / in_std[None, None, :]


# --------------------------------------------------------------------------- score

def score(args) -> int:
    from woof.nn.manifest import load_manifest, mlp_layers

    data = Path(args.data)
    man = load_manifest(args.artefact)
    spec = em.EmulatorSpec.from_manifest(man)
    nchan, nlay = len(spec.channels), spec.layers
    layers = mlp_layers(man)
    act = man.architecture["activation"]
    report = {"artefact": man.identity(), "channels": list(spec.channels), "sets": {}}
    groups = {}
    for f in _chunks(data, True):   # by family: var (woof.da.var's columns), wrf, hex
        groups.setdefault(re.search("var|wrf|hex", f.name.split("-")[0]).group(0), []).append(f)
    groups["all_held_out"] = _chunks(data, True)
    for tag, files in groups.items():
        x, y = _load(files, args.limit)
        n = x.shape[1]
        rows = list(range(nchan))
        y_hat, jac = _forward(layers, act, x, man.input_mean.astype(np.float64), man.input_std.astype(np.float64),
                              man.output_mean.astype(np.float64), man.output_std.astype(np.float64),
                              jacobian_rows=rows)
        a, b, c = nchan, nchan + nchan * nlay, nchan + 2 * nchan * nlay
        true_kt = y[a:b].T.reshape(n, nchan, nlay)
        true_kq = y[b:c].T.reshape(n, nchan, nlay)
        true_kts = y[c:].T
        sl = man.input_slices()
        auto_kt = jac[:, :, sl["t"]]
        auto_kq = jac[:, :, sl["log_w"]]
        auto_kts = jac[:, :, sl["tskin"]][..., 0]
        top = np.exp(x[sl["log_p"]].T) < 75.0   # TL ignores the humidity above 75 hPa
        tq = np.where(top[:, None, :], 0.0, true_kq)

        def kq_err(k):
            return em.k_errors(np.where(top[:, None, :], 0.0, k), tq)
        rec = {"columns": n, "tb": em.tb_errors(y_hat[:nchan].T, y[:nchan].T),
               "direct": {"k_temperature": em.k_errors(y_hat[a:b].T.reshape(n, nchan, nlay), true_kt),
                          "k_water_vapour_lnw": kq_err(y_hat[b:c].T.reshape(n, nchan, nlay)),
                          "k_skin_rel_rms": _rel(y_hat[c:].T, true_kts)},
               "autodiff": {"k_temperature": em.k_errors(auto_kt, true_kt),
                            "k_water_vapour_lnw": kq_err(auto_kq),
                            "k_skin_rel_rms": _rel(auto_kts, true_kts)}}
        lo, hi = man.input_min[:, None], man.input_max[:, None]
        rec["out_of_range_fraction"] = float(((x < lo) | (x > hi)).any(axis=0).mean())
        report["sets"][tag] = rec
        print(json.dumps({tag: rec}), flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=1) + "\n")
    return 0


def _rel(a, b):
    return np.sqrt(((a - b) ** 2).sum(axis=0) / np.maximum((b ** 2).sum(axis=0), 1e-300)).tolist()


def bench(args) -> int:
    """Operator cost on ``--columns`` columns of a first guess: CRTM forward and K-matrix, then the emulator."""
    from woof.rtm.crtm import ClearSkyOperator

    _, xb, surface = _grid(args.grid)
    rng = np.random.default_rng(0)
    p = _var_columns(xb, surface, args.columns, rng)
    n = p.count
    zen = rng.uniform(0.0, 65.0, n)
    geometry = dict(sensor_zenith=zen, sensor_scan=np.degrees(np.arcsin(np.sin(np.radians(zen)) * GEO_RATIO)),
                    sensor_azimuth=np.zeros(n), solar_zenith=np.full(n, 100.0), solar_azimuth=np.zeros(n),
                    latitude=np.zeros(n), longitude=np.zeros(n))
    when = datetime(2026, 1, 1, tzinfo=timezone.utc)
    out = {"columns": n}
    with ClearSkyOperator([args.sensor]) as real:
        op = em.EmulatedOperator(args.artefact, crtm=real, backend=args.backend, spot_fraction=0.0)
        channels = list(op.spec.channels)
        if not args.skip_crtm:
            for jac in (False, True):
                t = time.perf_counter()
                real.simulate(args.sensor, p, geometry, when, channels=channels, jacobian=jac)
                out["crtm_k_s" if jac else "crtm_forward_s"] = round(time.perf_counter() - t, 4)
        times = []
        for _ in range(args.repeat + 1):
            t = time.perf_counter()
            op.simulate(args.sensor, p, geometry, when, channels=channels, jacobian=True)
            times.append(time.perf_counter() - t)
        out["emulator_backend"] = op.backend
        out["emulator_first_s"] = round(times[0], 4)
        out["emulator_median_s"] = round(float(np.median(times[1:])), 4)
        # the model alone, the features already built (inference on the device incl. transfers)
        x = em.features(p, zen)
        mt = []
        for _ in range(args.repeat):
            t = time.perf_counter()
            op.model(x)
            mt.append(time.perf_counter() - t)
        out["model_median_s"] = round(float(np.median(mt)), 5)
        out["receipt_counts"] = op.emulator_receipt()["counts"]
    print(json.dumps(out))
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("out")
    g.add_argument("--grid", required=True, help="a WRF first guess whose eta grid the emulator is for")
    g.add_argument("--sensor", default="abi_g16")
    g.add_argument("--channels", default="8,9,10,14")
    g.add_argument("--var-first-guess", action="append", default=[])
    g.add_argument("--wrf", action="append", default=[])
    g.add_argument("--hex", action="append", default=[])
    g.add_argument("--holdout", action="append", default=[], help="a source tag (var0, wrf3, hex12...) to hold out")
    g.add_argument("--per-file", type=int, default=4000)
    g.add_argument("--perturb", type=int, default=4, help="perturbed copies of each --var-first-guess sample")
    g.add_argument("--perturb-other", type=int, default=0, help="perturbed copies of each --wrf/--hex sample")
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--prefix", default="", help="prepended to every source tag (a second run into the same OUT)")
    t = sub.add_parser("train")
    t.add_argument("data")
    t.add_argument("artefact")
    t.add_argument("--name", default=None)
    t.add_argument("--hidden", default="256,256,256")
    t.add_argument("--activation", default="silu", choices=("silu", "tanh"))
    t.add_argument("--epochs", type=int, default=60)
    t.add_argument("--batch", type=int, default=2048)
    t.add_argument("--lr", type=float, default=2e-3)
    t.add_argument("--bt-weight", type=float, default=20.0, help="loss weight of each Tb output vs one K output")
    t.add_argument("--limit", type=int, default=None)
    t.add_argument("--val-limit", type=int, default=20000)
    t.add_argument("--eval-every", type=int, default=5)
    t.add_argument("--keep-best", action="store_true")
    t.add_argument("--device", default="cpu", choices=("cpu", "gpu"))
    t.add_argument("--seed", type=int, default=0)
    s = sub.add_parser("score")
    s.add_argument("data")
    s.add_argument("artefact")
    s.add_argument("--limit", type=int, default=20000)
    s.add_argument("--out", default=None)
    b = sub.add_parser("bench")
    b.add_argument("artefact")
    b.add_argument("--grid", required=True)
    b.add_argument("--sensor", default="abi_g16")
    b.add_argument("--columns", type=int, default=50000)
    b.add_argument("--repeat", type=int, default=5)
    b.add_argument("--backend", default="auto")
    b.add_argument("--skip-crtm", action="store_true")
    args = p.parse_args(argv)
    return {"generate": generate, "train": train, "score": score, "bench": bench}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
