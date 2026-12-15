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

#: Forecast drift gates, fixed before any substitute run: the substitute run against the plain run of the same
#: case.  ``t2_hour`` is the largest hourly |domain-mean 2 m T difference| (K) and ``t2_rmse`` the largest hourly
#: RMSE; ``precip`` is the |relative difference| of the domain-mean total precipitation at the end; ``olr`` and
#: ``swdown`` are the |difference| of the run-mean domain-mean field (W m-2); ``condensate`` is the |relative
#: difference| of the run-mean domain-mean condensate path.  Return code, NaN and fallback share (D5) come
#: from the run's receipt.
#: The share of held-out calls the stand-in would hand back to the scheme (out_of_range = "fallback"); the
#: online counterpart is drift gate D5.
FALLBACK_CALLS = 0.10

DRIFT_GATES = {"t2_hour": 0.3, "t2_rmse": 1.5, "precip": 0.15, "olr": 4.0, "swdown": 15.0, "condensate": 0.15}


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

    xs, ys, specs, tags, calls = [], [], None, [], []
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
        n_calls, n_cols = data["inputs"].shape[0], data["inputs"].shape[2]
        calls.append(np.repeat(np.arange(n_calls), n_cols) + 1_000_000 * len(calls))
        print(f"{tap}/{side}: {x.shape[1]} columns ({data['attrs'].get('route')}, {data['inputs'].shape[0]} calls)",
              flush=True)
    x, y, tags = np.concatenate(xs, axis=1), np.concatenate(ys, axis=1), np.asarray(tags)
    calls = np.concatenate(calls)
    if limit is not None and x.shape[1] > limit:
        keep = np.sort(np.random.default_rng(seed).choice(x.shape[1], size=limit, replace=False))
        x, y, tags, calls = x[:, keep], y[:, keep], tags[keep], calls[keep]
    return {"x": x, "y": y, "inputs": specs[0], "outputs": specs[1], "tags": tags, "calls": calls}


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
    in_std = np.empty(x.shape[0])
    for f, sl in _offsets(inputs).items():
        # One scale per field, pooled over its layers (the spread about each layer's own mean): a layer that
        # was nearly constant in training (cloud water at the model top) must not get a tiny scale, or a
        # held-out column with cloud there is standardised to thousands and the network extrapolates wildly.
        var = x[sl].var(axis=1, dtype=np.float64).mean()
        std = float(np.sqrt(var))
        in_std[sl] = std if std > 1e-6 * max(float(np.abs(in_mean[sl]).max()), 1e-12) + 1e-30 else 1.0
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
    """The trained range, one interval per field (pooled over its layers) widened by ``widen`` of its span.

    Per-layer intervals were tried first (2026-12-14): 42 % of the held-out WRF columns had some layer
    outside them (cloud at a layer that never had cloud in training, a high-terrain surface pressure), and a
    stand-in that falls back on such a call never runs.  The network sees each field on one scale, so a
    value inside the field's range at another layer is not an extrapolation in its standardised input."""
    lo, hi = np.empty(x.shape[0]), np.empty(x.shape[0])
    for name, sl in _offsets(inputs).items():
        a, b = float(x[sl].min()), float(x[sl].max())
        span = max(b - a, 1e-12)
        lo[sl], hi[sl] = a - widen * span, b + widen * span
        if name in NONNEGATIVE:
            # Condensate and radii: zero is in range, and the largest values seen in training are not a
            # physical ceiling (the upper bound is doubled).
            lo[sl] = 0.0
            hi[sl] = b * 2.0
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
    # Scored as the stand-in runs with out_of_range = "fallback": a column outside the trained range takes
    # the scheme's own outputs.  How often that happens is gated separately (fallback_calls: the share of
    # tapped calls with any such column; a full call has more columns than the tap, so this is a lower bound).
    pred = np.where(out_of_range[None, :], y_true, pred)
    calls = data["calls"][mask]
    fallback_calls = float(np.isin(np.unique(calls), np.unique(calls[out_of_range])).mean()) if calls.size else 0.0
    cld = x_all[xi["cldfra"]].max(axis=0) if "cldfra" in xi else np.zeros(x_all.shape[1])
    regimes = {"all": np.ones(x_all.shape[1], bool), "in_range": ~out_of_range, "clear": cld < 0.01,
               "cloudy": cld >= 0.01}
    if "albedo" in xi:
        regimes["snow"] = (x_all[xi["albedo"]][0] > 0.4) & (x_all[xi["tsk"]][0] < 275.0)
    if side == "sw":
        regimes["twilight"] = x_all[xi["coszen"]][0] < 0.1
    tags = data["tags"][mask]
    for tag in np.unique(tags):
        regimes[f"case:{tag}"] = tags == tag
    report = {"artefact": man.name, "identity": man.identity(), "side": side, "columns": int(x_all.shape[1]),
              "columns_out_of_range": int(out_of_range.sum()), "fallback_calls": round(fallback_calls, 4),
              "taps": [str(t) for t in args.tap],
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
    ok = fallback_calls <= FALLBACK_CALLS
    report["gates"]["fallback_calls"] = {"limit": {"share": FALLBACK_CALLS}, "share": round(fallback_calls, 4),
                                         "pass": bool(ok)}
    passed &= ok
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
        if name == "fallback_calls":
            lines.append(f"| {name} | {g['share']:.3g} (share) | | | share <= {lim['share']} | "
                         f"{'pass' if g['pass'] else 'FAIL'} |")
            continue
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
def _device_array(backend, x):
    """``x`` where that runner reads it on this host, and a function that waits for a result."""
    if backend == "cupy":
        import cupy
        return cupy.asarray(x), lambda out: cupy.cuda.get_current_stream().synchronize()
    if backend == "mlx":
        # The MLX runner reads woof's array facade (WOOF_BACKEND=metal), as the stand-in does in a run.
        import mlx.core as mx

        import woof.backend
        woof.backend.install()
        import cupy
        from woof.nn import bridge
        return cupy.asarray(x), lambda out: mx.eval(bridge.to_mlx(out))
    if backend == "torch":
        # The torch runner takes woof's arrays (NumPy here, or the CuPy/facade array on a GPU host) and
        # moves them itself; wait for its device.
        import torch
        if torch.cuda.is_available():
            import cupy
            return cupy.asarray(x), lambda out: torch.cuda.synchronize()
        sync = torch.mps.synchronize if torch.backends.mps.is_available() else (lambda: None)
        return x, lambda out: sync()
    return x, lambda out: None


def _to_host(out):
    if isinstance(out, np.ndarray):
        return out
    if hasattr(out, "get"):
        return out.get()
    if hasattr(out, "detach"):
        return out.detach().cpu().numpy()
    return np.asarray(out)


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
            arr, sync = _device_array(backend, x)
            out = model(arr)
            sync(out)
            t0 = time.perf_counter()
            for _ in range(args.repeat):
                out = model(arr)
                sync(out)
            dt = (time.perf_counter() - t0) / args.repeat
            host = _to_host(out)
            scale = np.abs(ref).max(axis=1, keepdims=True) + 1e-30
            rows[backend] = {"available": True, "runner": model.backend,
                             "max_rel_diff": float((np.abs(host - ref) / scale).max()),
                             "ms_per_call": round(dt * 1e3, 3), "columns": int(x.shape[1])}
        except Exception as error:  # noqa: BLE001
            rows[backend] = {"available": False, "why": f"{type(error).__name__}: {str(error)[:160]}"}
    print(json.dumps(rows, indent=1))
    return 0


# --------------------------------------------------------------------------- forecast drift
def _wrf_history(run: Path):
    """Hourly fields of a WRF run's wrfout directory: T2, total precipitation, OLR, SWDOWN, TOA net, condensate."""
    import netCDF4
    files = sorted(Path(run).glob("wrfout_d01_*"))
    if not files:
        raise SystemExit(f"no wrfout_d01_* under {run}")
    rows = []
    for f in files:
        with netCDF4.Dataset(f) as d:
            g = lambda k: np.asarray(d.variables[k][0], dtype=np.float64)  # noqa: E731
            mass = -g("DNW")[:, None, None] * (g("C1H")[:, None, None] * (g("MU") + g("MUB"))[None]
                                               + g("C2H")[:, None, None])
            cond = sum(g(k) for k in ("QCLOUD", "QICE", "QSNOW", "QRAIN", "QGRAUP") if k in d.variables)
            rows.append({"t2": g("T2"), "precip": g("RAINNC") + g("RAINC"), "olr": g("OLR"),
                         "swdown": g("SWDOWN"),
                         "toa_net": g("SWDNT") - g("SWUPT") - g("OLR"),
                         "condensate": (cond * mass).sum(axis=0) / 9.81})
    return [f.name for f in files], rows


def _hex_history(run: Path):
    """History times of a hex run's forecast directory (MPAS names): ``history.*.nc`` with OLR from the
    matching ``diag.*.nc``.  No TOA shortwave is written there, so ``toa_net`` is not reported."""
    import netCDF4
    files = sorted(Path(run).glob("history.*.nc"))
    if not files:
        raise SystemExit(f"no history.*.nc under {run}")
    rows = []
    for f in files:
        diag = f.with_name(f.name.replace("history.", "diag.", 1))
        with netCDF4.Dataset(f) as d, netCDF4.Dataset(diag) as dg:
            g = lambda k, ds=d: np.asarray(ds.variables[k][0], dtype=np.float64)  # noqa: E731
            dz = np.diff(np.asarray(d.variables["zgrid"][:], dtype=np.float64), axis=-1)
            cond = sum(g(k) for k in ("qc", "qi", "qs", "qr", "qg") if k in d.variables)
            rows.append({"t2": g("t2m"), "precip": g("rainnc") + g("rainc"), "olr": g("olrtoa", dg),
                         "swdown": g("swdnb"), "toa_net": np.zeros_like(g("t2m")),
                         "condensate": (cond * g("rho") * dz).sum(axis=-1),
                         "area": np.asarray(d.variables["areaCell"][:], dtype=np.float64)})
    return [f.name for f in files], rows


def _mean(field, area):
    return float(field.mean()) if area is None else float((field * area).sum() / area.sum())


def drift(args) -> int:
    reader = _wrf_history if args.family == "wrf" else _hex_history
    names_p, plain = reader(Path(args.plain))
    names_s, sub = reader(Path(args.substitute))
    n = min(len(plain), len(sub))
    if names_p[:n] != names_s[:n]:
        raise SystemExit("the two runs' history times differ")
    area = plain[0].get("area")
    if area is None and args.family == "hex":
        raise SystemExit("hex history carries no areaCell")
    hours = []
    for k in range(n):
        p, s = plain[k], sub[k]
        d = s["t2"] - p["t2"]
        hours.append({"time": names_p[k], "t2_mean": _mean(d, area),
                      "t2_rmse": float(np.sqrt(_mean(d * d, area))),
                      "olr": _mean(s["olr"] - p["olr"], area), "swdown": _mean(s["swdown"] - p["swdown"], area),
                      "toa_net": _mean(s["toa_net"] - p["toa_net"], area),
                      "condensate_plain": _mean(p["condensate"], area),
                      "condensate_sub": _mean(s["condensate"], area)})
    pr_p, pr_s = _mean(plain[n - 1]["precip"], area), _mean(sub[n - 1]["precip"], area)
    cp_, cs_ = np.mean([h["condensate_plain"] for h in hours[1:]]), np.mean([h["condensate_sub"] for h in hours[1:]])
    nan = any(not np.isfinite(s[k]).all() for s in sub[:n] for k in ("t2", "olr", "swdown"))
    metrics = {"t2_hour": max(abs(h["t2_mean"]) for h in hours), "t2_rmse": max(h["t2_rmse"] for h in hours),
               "precip": abs(pr_s - pr_p) / max(abs(pr_p), 1e-6),
               "olr": abs(np.mean([h["olr"] for h in hours[1:]])),
               "swdown": abs(np.mean([h["swdown"] for h in hours[1:]])),
               "condensate": abs(cs_ - cp_) / max(abs(cp_), 1e-9)}
    result = {"case": args.name, "family": args.family, "times": n, "nan": nan,
              "precip_plain_mm": pr_p, "precip_sub_mm": pr_s,
              "t2_mean_end": hours[n - 1]["t2_mean"],
              "toa_net_mean": float(np.mean([h["toa_net"] for h in hours[1:]])),
              "condensate_plain": float(cp_), "condensate_sub": float(cs_),
              "metrics": metrics,
              "gates": {k: {"value": metrics[k], "limit": v, "pass": bool(metrics[k] <= v)}
                        for k, v in DRIFT_GATES.items()},
              "hourly": hours}
    result["pass"] = (not nan) and all(g["pass"] for g in result["gates"].values())
    if args.json:
        Path(args.json).write_text(json.dumps(result, indent=1))
    print(f"| {args.name} | {n} history times | " + " | ".join(
        f"{metrics[k]:.3g} {'pass' if result['gates'][k]['pass'] else 'FAIL'}" for k in DRIFT_GATES)
        + f" | {result['toa_net_mean']:+.2f} | {'pass' if result['pass'] else 'FAIL'} |")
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
    p = sub.add_parser("drift", help="substitute run against the plain run of the same case (DRIFT_GATES)")
    p.add_argument("--family", choices=("wrf", "hex"), required=True)
    p.add_argument("--plain", required=True, help="the plain run's wrfout directory, or hex history directory")
    p.add_argument("--substitute", required=True)
    p.add_argument("--name", default="case")
    p.add_argument("--json", default=None)
    args = ap.parse_args(argv)
    return {"train": train, "score": score, "backends": backends, "drift": drift}[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
