"""Train and gate a radiation stand-in (``--nn`` ``mode = "substitute"``) from radiation call taps.

The data are radiation call taps (``mode = "tap"``, ``tap_target = "call"``, ``scheme = "radiation"``;
docs/nn-physics.md): each tap directory holds ``sw`` and ``lw`` tendency-tap stores of the scheme call's
own inputs and outputs at the substitute seats, on the run's own layers.  One artefact serves one side and
one layer count (a WRF eta set, or a hex mesh's levels).

Subcommands::

    # an mlp-npz artefact for one side (CuPy on a CUDA host with --device gpu, else NumPy)
    python tools/rad_emulator.py train --side sw --tap TAP [TAP ...] --artefact ART [--hidden 512,512,512]
    # held-out scores against the gates below (JSON; --markdown for the PR table)
    python tools/rad_emulator.py score --side sw --tap HELD [HELD ...] --artefact ART [--json OUT]
    # the same artefact on every runner available here, against the NumPy reference
    python tools/rad_emulator.py backends --side sw --tap HELD --artefact ART

Shortwave artefacts are trained on day columns (``coszen > 0``) and predict every output per unit of
the column's incident top-of-atmosphere shortwave, ``solcon * coszen`` (``training.sw_scale =
"incident"``): radiative transfer is linear in the incident flux at a given zenith angle, so the
stand-in multiplies by it (woof.nn.substitute.ColumnEmulator) and night columns are zero.  ``solcon`` is
then not a network input.

Heating rates are scored in K/day of potential temperature (``rthraten* x 86400``).  The energy closure
compares the column's heating, ``sum cp rho dz (rthraten * exner)``, with the boundary fluxes' net
divergence; the gate is on the emulator's closure residual minus the scheme's own.

Nothing written here belongs in the repository: taps and artefacts stay on scratch storage.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from woof.nn.manifest import FieldSpec  # noqa: E402

DAY = 86400.0
CP, RD, P0 = 1004.5, 287.0, 1.0e5
KAPPA = RD / CP
#: Hydrometeor-like inputs: their trained range starts at zero, and the upper bound is widened.
NONNEGATIVE = ("qv", "qc", "qi", "qs", "cldfra", "re_cloud", "re_ice", "re_snow")

#: Gate thresholds, fixed before training (ML-SPEEDUP item 4).  Heating in K/day, fluxes in W m-2.
#: Shortwave statistics are over day columns.  ``level_bias`` is the largest per-level |bias|.
GATES = {
    "sw": {
        "rthratensw": {"rmse": 0.50, "bias": 0.05, "level_bias": 0.15},
        "swdnb": {"rmse": 25.0, "bias": 4.0}, "swupb": {"rmse": 8.0, "bias": 2.0},
        "swupt": {"rmse": 15.0, "bias": 3.0}, "swdnt": {"rmse": 2.0, "bias": 0.5},
        "swdnbc": {"rmse": 8.0, "bias": 2.0}, "swupbc": {"rmse": 8.0, "bias": 2.0},
        "swuptc": {"rmse": 8.0, "bias": 2.0}, "swdntc": {"rmse": 2.0, "bias": 0.5},
        "swddir": {"rmse": 30.0, "bias": 5.0}, "swddif": {"rmse": 20.0, "bias": 4.0},
        "swddirc": {"rmse": 30.0, "bias": 5.0},
        "closure": {"rmse": 10.0, "bias": 2.0},
    },
    "lw": {
        "rthratenlw": {"rmse": 0.50, "bias": 0.05, "level_bias": 0.15},
        "lwdnb": {"rmse": 6.0, "bias": 1.5}, "lwupt": {"rmse": 4.0, "bias": 1.0},
        "lwupb": {"rmse": 2.0, "bias": 0.5}, "lwdnt": {"rmse": 2.0, "bias": 0.5},
        "lwdnbc": {"rmse": 4.0, "bias": 1.0}, "lwuptc": {"rmse": 4.0, "bias": 1.0},
        "lwupbc": {"rmse": 2.0, "bias": 0.5}, "lwdntc": {"rmse": 2.0, "bias": 0.5},
        "closure": {"rmse": 10.0, "bias": 2.0},
    },
}


# --------------------------------------------------------------------------- data
def _offsets(specs):
    out, start = {}, 0
    for f in specs:
        out[f.name] = slice(start, start + f.levels)
        start += f.levels
    return out


def load(taps, side: str, limit: int | None = None, seed: int = 0) -> dict:
    """The taps' ``side`` stores as ``x [n_in, n]``, ``y [n_out, n]`` and their specs; every store must
    record the same fields on the same layers."""
    from woof.nn.tap import read_tap

    xs, ys, specs, tags = [], [], None, []
    for tap in taps:
        data = read_tap(Path(tap) / side)
        here = (data["inputs_spec"], data["outputs_spec"])
        if specs is None:
            specs = here
        elif here != specs:
            raise SystemExit(f"{tap}/{side} records other fields or layers than {taps[0]}/{side}")
        x = np.moveaxis(data["inputs"], 1, 0).reshape(data["inputs"].shape[1], -1)
        y = np.moveaxis(data["targets"], 1, 0).reshape(data["targets"].shape[1], -1)
        xs.append(x)
        ys.append(y)
        tags += [Path(tap).name] * x.shape[1]
        print(f"{tap}/{side}: {x.shape[1]} columns ({data['attrs'].get('route')}, {data['inputs'].shape[0]} calls)",
              flush=True)
    x, y, tags = np.concatenate(xs, axis=1), np.concatenate(ys, axis=1), np.asarray(tags)
    if limit is not None and x.shape[1] > limit:
        keep = np.sort(np.random.default_rng(seed).choice(x.shape[1], size=limit, replace=False))
        x, y, tags = x[:, keep], y[:, keep], tags[keep]
    return {"x": x, "y": y, "inputs": specs[0], "outputs": specs[1], "tags": tags}


def incident(data) -> np.ndarray:
    xi = _offsets(data["inputs"])
    return data["x"][xi["solcon"]][0] * np.maximum(data["x"][xi["coszen"]][0], 0.0)


def prepare(data, side: str):
    """Network inputs and targets: shortwave on day columns, per unit incident flux, without solcon."""
    x, y, inputs = data["x"], data["y"], list(data["inputs"])
    if side == "sw":
        inc = incident(data)
        day = inc > 1e-3
        x, y = x[:, day], y[:, day] / inc[day][None, :]
        keep = [f for f in inputs if f.name != "solcon"]
        xi = _offsets(inputs)
        x = np.concatenate([x[xi[f.name]] for f in keep], axis=0)
        inputs = keep
        return x, y, inputs, day
    return x, y, inputs, np.ones(x.shape[1], bool)


# --------------------------------------------------------------------------- model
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


def forward(layers, activation, x, in_mean, in_std, out_mean, out_std):
    """The artefact's own arithmetic (NumPy, float32): ``x [n_in, n]`` -> ``[n_out, n]``."""
    h = ((x - in_mean[:, None]) / in_std[:, None]).astype(np.float32)
    act = _act(np, activation)
    for i, (w, b) in enumerate(layers):
        h = w.astype(np.float32) @ h + b.astype(np.float32)[:, None]
        if i < len(layers) - 1:
            h = act(h)[0]
    return h * out_std[:, None] + out_mean[:, None]


def _host(a):
    return a.get() if hasattr(a, "get") else np.asarray(a)


def _scales(x, y, inputs, outputs):
    in_mean = x.mean(axis=1, dtype=np.float64)
    in_std = x.std(axis=1, dtype=np.float64)
    in_std = np.where(in_std > 1e-6 * np.maximum(np.abs(in_mean), 1e-12) + 1e-30, in_std, 1.0)
    out_mean = y.mean(axis=1, dtype=np.float64)
    out_std = np.empty(y.shape[0])
    for f, sl in _offsets(outputs).items():
        block = y[sl]
        if block.shape[0] > 1:
            # One scale per heating profile, so the loss weighs every layer's K/day alike.
            out_std[sl] = max(float(block.std()), 1e-30)
        else:
            out_std[sl] = max(float(block.std()), 1e-30)
    return in_mean, in_std, out_mean, out_std


def _bounds(x, inputs, widen: float):
    lo, hi = x.min(axis=1).astype(np.float64), x.max(axis=1).astype(np.float64)
    span = np.maximum(hi - lo, 1e-12)
    lo, hi = lo - widen * span, hi + widen * span
    for name, sl in _offsets(inputs).items():
        if name in NONNEGATIVE:
            # Condensate and radii: zero is in range, and the largest values seen in training are not a
            # physical ceiling (the upper bound is doubled).
            lo[sl] = 0.0
            hi[sl] = x[sl].max(axis=1) * 2.0
        if name == "cldfra":
            hi[sl] = 1.0
        if name == "coszen":
            lo[sl], hi[sl] = -1.0, 1.0
        if name in ("xland",):
            lo[sl], hi[sl] = 0.0, 2.0
    return lo, hi


def train(args) -> int:
    from woof.nn.manifest import write_mlp_artefact

    side = args.side
    data = load(args.tap, side, args.limit, args.seed)
    x, y, inputs, _ = prepare(data, side)
    outputs = list(data["outputs"])
    tags = data["tags"] if side == "lw" else data["tags"][incident(data) > 1e-3]
    n_in, n = x.shape
    n_out = y.shape[0]
    rng = np.random.default_rng(args.seed)
    val = rng.random(n) < args.val_fraction
    in_mean, in_std, out_mean, out_std = _scales(x[:, ~val], y[:, ~val], inputs, outputs)
    lo, hi = _bounds(x, inputs, args.widen)
    weight = np.ones(n_out, np.float64)
    for f, sl in _offsets(outputs).items():
        if f.startswith("rthraten"):
            weight[sl] = 1.0
        else:
            weight[sl] = args.flux_weight
    if args.device == "gpu":
        import cupy as xp
    else:
        xp = np
    f32 = xp.float32
    X = xp.asarray(((x - in_mean[:, None]) / in_std[:, None]).T, dtype=f32)
    Y = xp.asarray(((y - out_mean[:, None]) / out_std[:, None]).T, dtype=f32)
    xv, yv = x[:, val], y[:, val]
    train_idx = np.flatnonzero(~val)
    W = xp.asarray(weight / weight.mean(), dtype=f32)
    hidden = [int(h) for h in args.hidden.split(",")]
    widths = [n_in, *hidden, n_out]
    params = []
    for a, b in zip(widths[:-1], widths[1:]):
        params.append([xp.asarray(rng.standard_normal((b, a)) * np.sqrt(1.0 / a), dtype=f32),
                       xp.zeros(b, dtype=f32)])
    m = [[xp.zeros_like(w), xp.zeros_like(b)] for w, b in params]
    v = [[xp.zeros_like(w), xp.zeros_like(b)] for w, b in params]
    act = _act(xp, args.activation)
    steps_total = args.epochs * max(1, len(train_idx) // args.batch)
    step, best, history = 0, (np.inf, None), []
    t0 = time.perf_counter()
    for epoch in range(args.epochs):
        perm = xp.asarray(rng.permutation(train_idx))
        total = 0.0
        for s in range(0, len(train_idx) - args.batch + 1, args.batch):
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
            total += float((err * err * W).mean()) if s % (50 * args.batch) == 0 else 0.0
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
        layers = [(_host(w), _host(b)) for w, b in params]
        pred = forward(layers, args.activation, xv, in_mean, in_std, out_mean, out_std)
        val_loss = float((((pred - yv) / out_std[:, None]) ** 2 * (weight / weight.mean())[:, None]).mean())
        rec = {"epoch": epoch, "val_loss": round(val_loss, 6), "seconds": round(time.perf_counter() - t0, 1)}
        if val_loss < best[0]:
            best = (val_loss, layers)
        history.append(rec)
        print(json.dumps(rec), flush=True)
    layers = best[1]
    training = {
        "intended_mode": "substitute", "trainer": "tools/rad_emulator.py train", "side": side,
        "target": f"the radiation call's {side.upper()} outputs (radiation call tap)",
        **({"sw_scale": "incident"} if side == "sw" else {}),
        "samples": int((~val).sum()), "validation_samples": int(val.sum()),
        "sources": sorted({str(t) for t in tags}),
        "hyper": {"hidden": hidden, "activation": args.activation, "epochs": args.epochs, "batch": args.batch,
                  "lr": args.lr, "flux_weight": args.flux_weight, "seed": args.seed, "widen": args.widen},
        "history_tail": history[-3:],
        "licence": "trained on woof's own RRTMG output from GFS-initialised forecasts (GFS: public domain)",
    }
    levels = next(f.levels for f in inputs if f.levels > 1)
    name = args.name or f"rrtmg-{side}-l{levels}"
    write_mlp_artefact(args.artefact, name=name, inputs=inputs, outputs=outputs, layers=layers,
                       activation=args.activation, input_mean=in_mean, input_std=in_std, output_mean=out_mean,
                       output_std=out_std, input_min=lo, input_max=hi, training=training)
    print(f"wrote {args.artefact} ({name}: {n_in} -> {hidden} -> {n_out}, {int((~val).sum())} columns)")
    return 0


# --------------------------------------------------------------------------- score
def _stats(pred, true):
    d = pred - true
    return {"rmse": float(np.sqrt(np.mean(d * d))), "bias": float(np.mean(d)), "n": int(d.size)}


def closure(data_x, inputs, heating, fluxes, side):
    """Column heating ``sum cp rho dz (rthraten * exner)`` minus the boundary fluxes' net divergence,
    W m-2 per column."""
    xi = _offsets(inputs)
    p, t, dz, qv = (data_x[xi[k]] for k in ("p", "t", "dz", "qv"))
    rho = p / (RD * t * (1.0 + 0.608 * qv))
    column = (CP * rho * dz * heating * (p / P0) ** KAPPA).sum(axis=0)
    if side == "sw":
        need = ("swdnt", "swupt", "swdnb", "swupb")
    else:
        need = ("lwdnt", "lwupt", "lwdnb", "lwupb")
    if any(k not in fluxes for k in need):
        return None
    a, b, c, d = (fluxes[k] for k in need)
    if side == "sw":
        absorbed = (a - b) - (c - d)
    else:
        absorbed = (a - b) - (c - d)
    return column - absorbed


def score(args) -> int:
    from woof.nn.manifest import load_manifest, mlp_layers

    side = args.side
    art = Path(args.artefact)
    man = load_manifest(art)
    layers = mlp_layers(man)
    data = load(args.tap, side, args.limit, args.seed)
    x_net, y_true, inputs, mask = prepare(data, side)
    pred = forward(layers, man.architecture["activation"], x_net, man.input_mean, man.input_std, man.output_mean,
                   man.output_std)
    if side == "sw":
        inc = incident(data)[mask]
        pred, y_true = pred * inc[None, :], y_true * inc[None, :]
    x_all = data["x"][:, mask]
    xi = _offsets(data["inputs"])
    yo = _offsets(data["outputs"])
    lo, hi = man.input_min, man.input_max
    out_of_range = ((x_net < lo[:, None]) | (x_net > hi[:, None])).any(axis=0)
    cld = x_all[xi["cldfra"]].max(axis=0) if "cldfra" in xi else np.zeros(x_all.shape[1])
    regimes = {"all": np.ones(x_all.shape[1], bool), "clear": cld < 0.01, "cloudy": cld >= 0.01}
    if "albedo" in xi:
        regimes["snow"] = (x_all[xi["albedo"]][0] > 0.4) & (x_all[xi["tsk"]][0] < 275.0)
    if side == "sw":
        regimes["twilight"] = x_all[xi["coszen"]][0] < 0.1
    tags = data["tags"][mask]
    for tag in np.unique(tags):
        regimes[f"case:{tag}"] = tags == tag
    report = {"artefact": man.name, "identity": man.identity(), "side": side, "columns": int(x_all.shape[1]),
              "columns_out_of_range": int(out_of_range.sum()), "taps": [str(t) for t in args.tap],
              "regimes": {}, "gates": {}}
    gates = GATES[side]
    passed = True
    for regime, sel in regimes.items():
        if not sel.any():
            continue
        row = {"columns": int(sel.sum())}
        for name, sl in yo.items():
            p, tr = pred[sl][:, sel], y_true[sl][:, sel]
            if sl.stop - sl.start > 1:
                p, tr = p * DAY, tr * DAY
                st = _stats(p, tr)
                level = (p - tr).mean(axis=1)
                st["level_bias"] = float(np.abs(level).max())
                st["level_bias_profile"] = [round(float(v), 4) for v in level]
                st["level_rmse_profile"] = [round(float(v), 4) for v in np.sqrt(((p - tr) ** 2).mean(axis=1))]
            else:
                st = _stats(p[0], tr[0])
            row[name] = st
        heat = f"rthraten{side}"
        fluxes_p = {k: pred[sl][0, sel] for k, sl in yo.items() if sl.stop - sl.start == 1}
        fluxes_t = {k: y_true[sl][0, sel] for k, sl in yo.items() if sl.stop - sl.start == 1}
        cp_ = closure(x_all[:, sel], data["inputs"], pred[yo[heat]][:, sel], fluxes_p, side)
        ct_ = closure(x_all[:, sel], data["inputs"], y_true[yo[heat]][:, sel], fluxes_t, side)
        if cp_ is not None:
            row["closure"] = {**_stats(cp_, ct_), "scheme_residual_rms": float(np.sqrt(np.mean(ct_ ** 2)))}
        report["regimes"][regime] = row
    overall = report["regimes"]["all"]
    for name, limit in gates.items():
        if name not in overall:
            report["gates"][name] = {"limit": limit, "result": "not recorded"}
            continue
        st = overall[name]
        ok = all(abs(st[k]) <= v for k, v in limit.items())
        passed &= ok
        report["gates"][name] = {"limit": limit, **{k: round(st[k], 4) for k in limit}, "pass": bool(ok)}
    report["pass"] = bool(passed)
    text = json.dumps(report, indent=1)
    if args.json:
        Path(args.json).write_text(text)
    if args.markdown:
        print(markdown(report))
    else:
        print(json.dumps({k: report[k] for k in ("artefact", "side", "columns", "columns_out_of_range", "gates",
                                                  "pass")}, indent=1))
    return 0


def markdown(report) -> str:
    lines = [f"**{report['artefact']}** ({report['side'].upper()}, {report['columns']} held-out columns, "
             f"{report['columns_out_of_range']} outside the trained range)", "",
             "| quantity | RMSE | bias | max level bias | gate | result |", "|---|---|---|---|---|---|"]
    for name, g in report["gates"].items():
        if "pass" not in g:
            lines.append(f"| {name} | | | | {g['limit']} | not recorded |")
            continue
        lim = g["limit"]
        gate = ", ".join(f"{k} <= {v}" for k, v in lim.items())
        lines.append(f"| {name} | {g.get('rmse', ''):.3g} | {g.get('bias', ''):.3g} | "
                     f"{g['level_bias'] if 'level_bias' in g else ''} | {gate} | "
                     f"{'pass' if g['pass'] else 'FAIL'} |")
    heat = f"rthraten{report['side']}"
    lines += ["", "| regime | columns | heating RMSE (K/day) | heating bias | " + " | ".join(
        k for k in report["regimes"]["all"] if k not in ("columns", heat, "closure")) + " (RMSE) |"]
    keys = [k for k in report["regimes"]["all"] if k not in ("columns", heat, "closure")]
    lines.append("|" + "---|" * (4 + len(keys)))
    for regime, row in report["regimes"].items():
        h = row.get(heat, {})
        lines.append(f"| {regime} | {row['columns']} | {h.get('rmse', float('nan')):.3f} | "
                     f"{h.get('bias', float('nan')):.3f} | "
                     + " | ".join(f"{row[k]['rmse']:.2f}" if k in row else "" for k in keys) + " |")
    return "\n".join(lines)


# --------------------------------------------------------------------------- backends
def backends(args) -> int:
    from woof.nn.models import ModelUnavailable, load_column_model

    data = load(args.tap, args.side, args.limit or 4096, args.seed)
    x, _, _, _ = prepare(data, args.side)
    x = np.ascontiguousarray(x.astype(np.float32))
    ref = load_column_model(args.artefact, backend="numpy")(x)
    rows = {}
    for backend in ("numpy", "cupy", "torch", "mlx"):
        try:
            model = load_column_model(args.artefact, backend=backend)
        except (ModelUnavailable, Exception) as error:  # noqa: BLE001 - report every runner that cannot load
            rows[backend] = {"available": False, "why": f"{type(error).__name__}: {str(error)[:120]}"}
            continue
        try:
            if backend == "cupy":
                import cupy
                arr = cupy.asarray(x)
            elif backend == "mlx":
                import cupy  # the MLX facade under WOOF_BACKEND=metal
                arr = cupy.asarray(x)
            elif backend == "torch":
                try:
                    import cupy
                    arr = cupy.asarray(x)
                except Exception:  # noqa: BLE001
                    arr = x
            else:
                arr = x
            out = model(arr)
            t0 = time.perf_counter()
            for _ in range(args.repeat):
                out = model(arr)
            host = np.asarray(out.get() if hasattr(out, "get") else __import__("cupy").asnumpy(out)
                              if not isinstance(out, np.ndarray) else out)
            dt = (time.perf_counter() - t0) / args.repeat
            scale = np.abs(ref).max(axis=1, keepdims=True) + 1e-30
            rows[backend] = {"available": True, "runner": model.backend,
                             "max_rel_diff": float((np.abs(host - ref) / scale).max()),
                             "ms_per_call": round(dt * 1e3, 3), "columns": int(x.shape[1])}
        except Exception as error:  # noqa: BLE001
            rows[backend] = {"available": False, "why": f"{type(error).__name__}: {str(error)[:160]}"}
    print(json.dumps(rows, indent=1))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    for name in ("train", "score", "backends"):
        p = sub.add_parser(name)
        p.add_argument("--side", choices=("sw", "lw"), required=True)
        p.add_argument("--tap", nargs="+", required=True, help="radiation call tap directories")
        p.add_argument("--artefact", required=True)
        p.add_argument("--limit", type=int, default=None, help="at most this many columns (random)")
        p.add_argument("--seed", type=int, default=0)
        if name == "train":
            p.add_argument("--hidden", default="512,512,512")
            p.add_argument("--activation", default="silu")
            p.add_argument("--epochs", type=int, default=40)
            p.add_argument("--batch", type=int, default=2048)
            p.add_argument("--lr", type=float, default=1e-3)
            p.add_argument("--flux-weight", type=float, default=4.0)
            p.add_argument("--val-fraction", type=float, default=0.02)
            p.add_argument("--widen", type=float, default=0.1,
                           help="trained range widened by this fraction of its span on each side")
            p.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
            p.add_argument("--name", default=None)
        if name == "score":
            p.add_argument("--json", default=None)
            p.add_argument("--markdown", action="store_true")
        if name == "backends":
            p.add_argument("--repeat", type=int, default=20)
    args = ap.parse_args(argv)
    return {"train": train, "score": score, "backends": backends}[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
