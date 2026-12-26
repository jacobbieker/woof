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
    # a WRF-route tap's o3 input (CAM climatology at each recorded call), beside the tap; train with --extra o3
    python tools/rad_emulator.py ozone --tap TAP --case CASE.toml
    # several trained artefacts of one side as one MLP whose output is their mean
    python tools/rad_emulator.py merge --artefact OUT --members ART [ART ...]

Shortwave artefacts are trained on day columns (``coszen > 0``) and predict every output per unit of
the column's incident top-of-atmosphere shortwave, ``solcon * coszen`` (``training.sw_scale =
"incident"``): radiative transfer is linear in the incident flux at a given zenith angle, so the
stand-in multiplies by it (woof.nn.substitute.ColumnEmulator) and night columns are zero.  ``solcon`` is
then not a network input.

Heating rates are scored in K/day of potential temperature (``rthraten* x 86400``).  The energy closure
compares the column's heating, ``sum cp rho dz (rthraten * exner)``, with the boundary fluxes' net
divergence; the gate is on the emulator's closure residual minus the scheme's own.

Taps stay on scratch storage.  An artefact enters the repository (woof/nn/artefacts, not the wheel) only after
passing every held-out and drift gate.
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


def strata(x, inputs, side: str) -> np.ndarray:
    """A stratum id per column ``x [n_in, n]``: snow/high surface albedo, cloud and (shortwave) the sun's
    height -- the regimes the held-out errors concentrated in (2026-12-15)."""
    xi = _offsets(inputs)
    n = x.shape[1]
    sid = np.zeros(n, np.int64)
    if "albedo" in xi:
        sid += (x[xi["albedo"]][0] > 0.4).astype(np.int64)
    elif "emiss" in xi and "tsk" in xi:
        sid += (x[xi["tsk"]][0] < 273.0).astype(np.int64)
    if "cldfra" in xi:
        sid += 2 * (x[xi["cldfra"]].max(axis=0) >= 0.01)
    if side == "sw" and "coszen" in xi:
        sid += 4 * np.digitize(x[xi["coszen"]][0], (0.1, 0.25, 0.5))
    return sid


def _sample(x, inputs, side: str, n_keep: int, stratify: float, rng) -> np.ndarray:
    """``n_keep`` column indices (sorted, without replacement): a share ``stratify`` of them spread evenly
    over the strata (:func:`strata`), the rest uniform.  Shortwave keeps day columns only."""
    n = x.shape[1]
    ok = np.ones(n, bool)
    if side == "sw":
        xi = _offsets(inputs)
        ok = x[xi["solcon"]][0] * np.maximum(x[xi["coszen"]][0], 0.0) > 1e-3
    cand = np.flatnonzero(ok)
    if n_keep >= cand.size:
        return cand
    sid = strata(x[:, cand], inputs, side)
    labels, counts = np.unique(sid, return_counts=True)
    size = counts[np.searchsorted(labels, sid)]
    p = (1.0 - stratify) / cand.size + stratify / (labels.size * size)
    # Weighted sampling without replacement (Efraimidis-Spirakis): the n_keep largest log(u) / p.
    key = np.log(rng.random(cand.size)) / p
    return np.sort(cand[np.argpartition(key, cand.size - n_keep)[cand.size - n_keep:]])


#: Inputs a tap may carry beside its store, as ``<side>_<name>.npy`` ``[calls, levels, columns]``, made from
#: the tap's own columns, times and layer pressures after the run (``ozone``): ``o3``, the CAM ozone
#: (o3input = 2) the call read, which the WRF seat makes the same way at run time.
SIDECARS = {"o3": "1"}


def load(taps, side: str, limit: int | None = None, seed: int = 0, per_case: int | None = None,
         stratify: float = 0.0, extra: tuple = ()) -> dict:
    """The taps' ``side`` stores as ``x [n_in, n]``, ``y [n_out, n]`` and their specs; every store must
    record the same fields on the same layers.  ``per_case`` keeps at most that many columns of each tap
    as it is read (see :func:`_sample`), so many taps fit in memory."""
    from woof.nn.tap import read_tap

    rng = np.random.default_rng(seed)
    xs, ys, specs, tags, calls = [], [], None, [], []
    for tap in taps:
        data = read_tap(Path(tap) / side)
        here = (data["inputs_spec"], data["outputs_spec"])
        inputs = data["inputs"]
        if extra:
            from woof.nn.manifest import FieldSpec
            more = [np.load(Path(tap) / f"{side}_{name}.npy") for name in extra]
            inputs = np.concatenate([inputs, *more], axis=1)
            here = (here[0] + tuple(FieldSpec(name, SIDECARS[name], m.shape[1]) for name, m in zip(extra, more)),
                    here[1])
        if specs is None:
            specs = here
        elif here != specs:
            raise SystemExit(f"{tap}/{side} records other fields or layers than {taps[0]}/{side}")
        x = np.moveaxis(inputs, 1, 0).reshape(inputs.shape[1], -1)
        y = np.moveaxis(data["targets"], 1, 0).reshape(data["targets"].shape[1], -1)
        n_calls, n_cols = data["inputs"].shape[0], data["inputs"].shape[2]
        call = np.repeat(np.arange(n_calls), n_cols) + 1_000_000 * len(calls)
        if per_case is not None:
            keep = _sample(x, specs[0], side, per_case, stratify, rng)
            x, y, call = np.ascontiguousarray(x[:, keep]), np.ascontiguousarray(y[:, keep]), call[keep]
        del data
        xs.append(x)
        ys.append(y)
        tags += [Path(tap).name] * x.shape[1]
        calls.append(call)
        print(f"{tap}/{side}: {x.shape[1]} columns ({n_calls} calls)", flush=True)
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
        # One scale per heating profile, so the loss weighs every layer's K/day alike.  A near-constant output
        # (the shortwave TOA downward flux per unit incident is 1) keeps a floor of 1e-3 of its mean, so its
        # rounding noise does not dominate the loss.
        block = y[sl]
        out_std[sl] = max(float(block.std()), 1e-3 * float(np.abs(block).mean()), 1e-30)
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


SURFACE = ("swdnb", "swupb", "swdnbc", "swupbc", "lwdnb", "lwupb", "lwdnbc", "lwupbc")


def _loss_weights(outputs, args) -> np.ndarray:
    """Per-output loss weights: the heating profile 1 (its lowest ``low_layers`` layers ``low_weight``), the
    fluxes ``flux_weight`` (the surface fluxes a further ``surface_weight``)."""
    n_out = sum(f.levels for f in outputs)
    weight = np.ones(n_out, np.float64)
    for f, sl in _offsets(outputs).items():
        if f.startswith("rthraten"):
            weight[sl] = 1.0
            weight[sl.start:sl.start + args.low_layers] = args.low_weight
        else:
            weight[sl] = args.flux_weight * (args.surface_weight if f in SURFACE else 1.0)
    return weight / weight.mean()


CLOUD_INPUTS = ("qc", "qi", "qs", "cldfra", "re_cloud", "re_ice", "re_snow")
SURFACE_LONGWAVE = ("lwdnb", "lwupb")


def block_masks(inputs, outputs, spec: str, depth: int, surface_layers: int):
    """Connection masks of a block-structured MLP stored as one dense ``mlp-npz`` network.

    ``spec`` is ``name:width,...`` over three blocks, each a sub-network of ``depth`` hidden layers that only
    sees some inputs and alone makes some outputs:

    * ``clear`` -- the clear-sky fluxes (names ending in ``c``), without the cloud inputs: a clear-sky flux
      cannot depend on cloud, and a network that can see cloud learns spurious dependences that do not
      carry to other cases (2026-12-15: held-out clear-sky errors were four times larger in cloudy columns);
    * ``surface`` -- the all-sky surface longwave (lwdnb, lwupb) from the surface fields and the lowest
      ``surface_layers`` layers;
    * ``all`` -- every other output, from every input.

    Returns the per-layer masks (``[out, in]``, 0/1) and the hidden widths."""
    widths = {}
    for item in spec.split(","):
        name, width = item.split(":")
        if name not in ("all", "clear", "surface"):
            raise SystemExit(f"--blocks: unknown block {name!r} (all, clear, surface)")
        widths[name] = int(width)
    if "all" not in widths:
        raise SystemExit("--blocks needs an 'all' block")
    xi, yo = _offsets(inputs), _offsets(outputs)
    n_in, n_out = sum(f.levels for f in inputs), sum(f.levels for f in outputs)
    sees = {name: np.zeros(n_in, bool) for name in widths}
    for f in inputs:
        sl = xi[f.name]
        sees["all"][sl] = True
        if "clear" in widths and f.name not in CLOUD_INPUTS:
            sees["clear"][sl] = True
        if "surface" in widths:
            sees["surface"][sl.start:sl.start + (f.levels if f.levels == 1 else surface_layers)] = True
    owner = np.zeros(n_out, object)
    owner[:] = "all"
    for f in outputs:
        if f.levels == 1 and f.name.endswith("c") and "clear" in widths:
            owner[yo[f.name]] = "clear"
        elif f.name in SURFACE_LONGWAVE and "surface" in widths:
            owner[yo[f.name]] = "surface"
    names = list(widths)
    total = sum(widths.values())
    unit = np.concatenate([[k] * widths[name] for k, name in enumerate(names)])
    first = np.stack([sees[names[k]] for k in unit]).astype(np.float32)
    hidden_mask = (unit[:, None] == unit[None, :]).astype(np.float32)
    last = (np.asarray([names.index(o) for o in owner])[:, None] == unit[None, :]).astype(np.float32)
    masks = [first] + [hidden_mask] * (depth - 1) + [last]
    return masks, [total] * depth


def train(args) -> int:
    from woof.nn.manifest import write_mlp_artefact

    side = args.side
    extra = tuple(args.extra.split(",")) if args.extra else ()
    data = load(args.tap, side, args.limit, args.seed, args.per_case, args.stratify, extra)
    x, y, inputs, day = prepare(data, side)
    outputs = list(data["outputs"])
    tags = data["tags"][day]
    del data
    n_in, n = x.shape
    n_out = y.shape[0]
    rng = np.random.default_rng(args.seed)
    if args.val_tap:
        # Model selection on whole cases the training never sees (columns of one case are correlated).
        vdata = load(args.val_tap, side, None, args.seed + 1, args.val_per_case, 0.0, extra)
        xv, yv, _, _ = prepare(vdata, side)
        del vdata
        val = np.zeros(n, bool)
    else:
        val = rng.random(n) < args.val_fraction
        xv, yv = x[:, val], y[:, val]
    in_mean, in_std, out_mean, out_std = _scales(x[:, ~val], y[:, ~val], inputs, outputs)
    lo, hi = _bounds(np.concatenate([x, xv], axis=1) if args.val_tap else x, inputs, args.widen)
    weight = _loss_weights(outputs, args)
    if args.device == "gpu":
        import cupy as xp
    else:
        xp = np
    f32 = xp.float32
    train_idx = np.flatnonzero(~val)
    # Standardised, column-major on the host; chunks of columns go to the device in turn.
    X = ((x[:, train_idx] - in_mean[:, None]) / in_std[:, None]).astype(np.float32).T.copy()
    Y = ((y[:, train_idx] - out_mean[:, None]) / out_std[:, None]).astype(np.float32).T.copy()
    del x, y
    nt = X.shape[0]
    Xv = xp.asarray(((xv - in_mean[:, None]) / in_std[:, None]).astype(np.float32).T)
    Yv = xp.asarray(((yv - out_mean[:, None]) / out_std[:, None]).astype(np.float32).T)
    W = xp.asarray(weight, dtype=f32)
    if args.blocks:
        masks, hidden = block_masks(inputs, outputs, args.blocks, args.depth, args.surface_layers)
    else:
        hidden = [int(h) for h in args.hidden.split(",")]
        masks = None
    widths = [n_in, *hidden, n_out]
    params = []
    for li, (a, b) in enumerate(zip(widths[:-1], widths[1:])):
        fan = a if masks is None else np.maximum(masks[li].sum(axis=1, keepdims=True), 1)
        w = rng.standard_normal((b, a)) * np.sqrt(1.0 / fan)
        if masks is not None:
            w = w * masks[li]
        params.append([xp.asarray(w, dtype=f32), xp.zeros(b, dtype=f32)])
    dmask = None if masks is None else [xp.asarray(mk, dtype=f32) for mk in masks]
    m = [[xp.zeros_like(w), xp.zeros_like(b)] for w, b in params]
    v = [[xp.zeros_like(w), xp.zeros_like(b)] for w, b in params]
    act = _act(xp, args.activation)
    steps_total = args.epochs * max(1, nt // args.batch)
    warm = min(1000, steps_total // 20)
    step, best, history = 0, (np.inf, None), []
    lam = float(args.bias_penalty)

    def net(h):
        for li, (w, b) in enumerate(params):
            h = h @ w.T + b
            if li < len(params) - 1:
                h = act(h)[0]
        return h

    def val_score():
        se, s1 = xp.zeros(n_out, dtype=xp.float64), xp.zeros(n_out, dtype=xp.float64)
        for s in range(0, Xv.shape[0], 65536):
            e = (net(Xv[s:s + 65536]) - Yv[s:s + 65536]).astype(xp.float64)
            se += (e * e).sum(axis=0)
            s1 += e.sum(axis=0)
        nv = Xv.shape[0]
        mse = float((se / nv * W).mean())
        bias = float(((s1 / nv) ** 2 * W).mean())
        return mse, bias

    t0 = time.perf_counter()
    chunk = max(args.batch, (args.chunk // args.batch) * args.batch)
    for epoch in range(args.epochs):
        perm = rng.permutation(nt)
        total = 0.0
        for c0 in range(0, nt - args.batch + 1, chunk):
            sel = np.sort(perm[c0:c0 + chunk])
            Xc, Yc = xp.asarray(X[sel]), xp.asarray(Y[sel])
            order = xp.asarray(rng.permutation(len(sel)))
            for s in range(0, len(sel) - args.batch + 1, args.batch):
                idx = order[s:s + args.batch]
                xb = Xc[idx]
                if args.input_noise:
                    noise = (rng.standard_normal(xb.shape, dtype=np.float32) if xp is np
                             else xp.random.standard_normal(xb.shape, dtype=f32))
                    xb = xb + f32(args.input_noise) * noise
                hs, ds = [xb], []
                for li, (w, b) in enumerate(params):
                    z = hs[-1] @ w.T + b
                    if li < len(params) - 1:
                        h, d = act(z)
                        hs.append(h)
                        ds.append(d)
                    else:
                        out = z
                err = out - Yc[idx]
                if s % (50 * args.batch) == 0:
                    total += float((err * err * W).mean())
                g = (2.0 / (args.batch * n_out)) * err * W
                if lam:
                    # The batch-mean error per output, squared: a per-layer (and per-flux) bias penalty.
                    g = g + (2.0 * lam / (args.batch * n_out)) * err.mean(axis=0) * W
                lr = args.lr * min(1.0, (step + 1) / max(warm, 1)) * 0.5 * (1.0 + np.cos(np.pi * step / steps_total))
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
                        upd = mh / (xp.sqrt(vh) + f32(1e-8))
                        if k == 0 and args.weight_decay:
                            upd = upd + f32(args.weight_decay) * params[li][k]
                        params[li][k] = params[li][k] - f32(lr) * upd
                        if k == 0 and dmask is not None:
                            params[li][k] = params[li][k] * dmask[li]
            del Xc, Yc
        mse, bias = val_score()
        score_ = mse + lam * bias
        rec = {"epoch": epoch, "val_loss": round(mse, 6), "val_bias": round(bias, 7), "val_score": round(score_, 6),
               "seconds": round(time.perf_counter() - t0, 1)}
        if score_ < best[0]:
            best = (score_, [(_host(w).copy(), _host(b).copy()) for w, b in params])
        history.append(rec)
        print(json.dumps(rec), flush=True)
    layers = best[1]
    training = {
        "intended_mode": "substitute", "trainer": "tools/rad_emulator.py train", "side": side,
        "target": f"the radiation call's {side.upper()} outputs (radiation call tap)",
        **({"sw_scale": "incident"} if side == "sw" else {}),
        "samples": int(nt), "validation_samples": int(Xv.shape[0]),
        "sources": sorted({str(t) for t in tags}),
        "validation_sources": sorted({Path(t).name for t in (args.val_tap or [])}),
        "hyper": {"hidden": hidden, "activation": args.activation, "epochs": args.epochs, "batch": args.batch,
                  "lr": args.lr, "flux_weight": args.flux_weight, "surface_weight": args.surface_weight,
                  "low_layers": args.low_layers, "low_weight": args.low_weight, "bias_penalty": lam,
                  "weight_decay": args.weight_decay, "input_noise": args.input_noise,
                  "blocks": args.blocks, "depth": args.depth, "surface_layers": args.surface_layers,
                  "per_case": args.per_case, "stratify": args.stratify, "seed": args.seed, "widen": args.widen},
        "history_tail": history[-3:],
        "licence": "trained on woof's own RRTMG output from GFS-initialised forecasts (GFS: public domain)",
    }
    levels = next(f.levels for f in inputs if f.levels > 1)
    name = args.name or f"rrtmg-{side}-l{levels}"
    write_mlp_artefact(args.artefact, name=name, inputs=inputs, outputs=outputs, layers=layers,
                       activation=args.activation, input_mean=in_mean, input_std=in_std, output_mean=out_mean,
                       output_std=out_std, input_min=lo, input_max=hi, training=training)
    print(f"wrote {args.artefact} ({name}: {n_in} -> {hidden} -> {n_out}, {int(nt)} columns)")
    return 0


# --------------------------------------------------------------------------- ozone
def ozone(args) -> int:
    """Write a WRF-route tap's ``o3`` sidecar per side: the CAM climatology chain of the run's root domain
    (:class:`woof.core.cam_ozone.CamOzoneState`) at each call's time on the tapped columns' layer pressures."""
    from woof.core.cam_ozone import ROUTING_ROOT_CLIMATOLOGY, CamOzoneState
    from woof.experiment import load_experiment
    from woof.nn.tap import read_tap
    from woof.static.projection import grids_from_projection_config

    exp = load_experiment(Path(args.case))
    lat, lon = grids_from_projection_config(exp)[0].latlon_mass()
    lat, lon = np.asarray(lat, np.float32), np.asarray(lon, np.float32)
    ny, nx = lat.shape
    chain = CamOzoneState(exp.start_time, lat, lon, ROUTING_ROOT_CLIMATOLOGY)
    for side in ("sw", "lw"):
        data = read_tap(Path(args.tap) / side)
        sl = _offsets(data["inputs_spec"])["p"]
        n_calls, _, _k = data["inputs"].shape
        nz = sl.stop - sl.start
        out = np.empty((n_calls, nz, data["inputs"].shape[2]), np.float32)
        for c in range(n_calls):
            idx = np.asarray(data["column_index"][c])
            full = np.empty((nz, ny * nx), np.float32)
            full[:] = data["inputs"][c, sl].mean(axis=1, keepdims=True)   # untapped columns: any pressure
            full[:, idx] = data["inputs"][c, sl]
            out[c] = chain.evaluate(full.reshape(nz, ny, nx), float(data["time_seconds"][c])).reshape(nz, -1)[:, idx]
        np.save(Path(args.tap) / f"{side}_o3.npy", out)
        print(f"{args.tap}/{side}_o3.npy: {out.shape}")
    return 0


# --------------------------------------------------------------------------- merge
def merge(args) -> int:
    """Average several trained artefacts of one side into one dense MLP (members side by side, block-diagonal
    hidden layers, the last layer averaging their outputs): the same ``mlp-npz`` arithmetic at run time."""
    from woof.nn.manifest import load_manifest, mlp_layers, write_mlp_artefact

    mans = [load_manifest(Path(a)) for a in args.members]
    first = mans[0]
    for m in mans[1:]:
        if (m.inputs, m.outputs) != (first.inputs, first.outputs):
            raise SystemExit(f"{m.path}: inputs or outputs differ from {first.path}")
        if m.architecture["activation"] != first.architecture["activation"]:
            raise SystemExit(f"{m.path}: activation differs from {first.path}")
        if len(m.architecture["hidden"]) != len(first.architecture["hidden"]):
            raise SystemExit(f"{m.path}: depth differs from {first.path}")
    k = len(mans)
    in_mean = np.mean([m.input_mean for m in mans], axis=0)
    in_std = np.mean([m.input_std for m in mans], axis=0)
    out_mean = np.mean([m.output_mean for m in mans], axis=0)
    out_std = np.mean([m.output_std for m in mans], axis=0)
    members = [mlp_layers(m) for m in mans]
    depth = len(members[0])
    layers = []
    for li in range(depth):
        ws, bs = [], []
        for m, ml in zip(mans, members):
            w, b = ml[li][0].astype(np.float64), ml[li][1].astype(np.float64)
            if li == 0:
                # the member's own standardisation, re-expressed in the merged one
                b = b + w @ ((in_mean - m.input_mean) / m.input_std)
                w = w * (in_std / m.input_std)[None, :]
            if li == depth - 1:
                w = w * (m.output_std / (k * out_std))[:, None]
                b = (b * m.output_std + m.output_mean - out_mean) / (k * out_std)
            ws.append(w)
            bs.append(b)
        if li == 0:
            w = np.concatenate(ws, axis=0)
            b = np.concatenate(bs)
        elif li == depth - 1:
            w = np.concatenate(ws, axis=1)
            b = np.sum(bs, axis=0)
        else:
            w = np.zeros((sum(a.shape[0] for a in ws), sum(a.shape[1] for a in ws)))
            r = c = 0
            for a in ws:
                w[r:r + a.shape[0], c:c + a.shape[1]] = a
                r, c = r + a.shape[0], c + a.shape[1]
            b = np.concatenate(bs)
        layers.append((w.astype(np.float32), b.astype(np.float32)))
    training = dict(first.training)
    training["trainer"] = "tools/rad_emulator.py merge"
    # Each member's own record; the merged network's shape is the manifest's architecture.
    training["members"] = [{"artefact": Path(m.path).parent.name, "weights_sha256": m.weights_sha256,
                            "samples": m.training.get("samples"), "hyper": m.training.get("hyper", {})}
                           for m in mans]
    for key in ("hyper", "samples", "validation_samples", "history_tail"):
        training.pop(key, None)
    write_mlp_artefact(args.artefact, name=args.name or first.name, inputs=first.inputs, outputs=first.outputs,
                       layers=layers, activation=first.architecture["activation"], input_mean=in_mean,
                       input_std=in_std, output_mean=out_mean, output_std=out_std,
                       input_min=np.min([m.input_min for m in mans], axis=0),
                       input_max=np.max([m.input_max for m in mans], axis=0), training=training)
    print(f"wrote {args.artefact} ({k} members, hidden {[int(w.shape[0]) for w, _ in layers[:-1]]})")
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
    from woof.nn.safety import out_of_range_columns

    side = args.side
    art = Path(args.artefact)
    man = load_manifest(art)
    layers = mlp_layers(man)
    data = load(args.tap, side, args.limit, args.seed, extra=tuple(f.name for f in man.inputs if f.name in SIDECARS))
    x_net, y_true, inputs, mask = prepare(data, side)
    pred = forward(layers, man.architecture["activation"], x_net, man.input_mean, man.input_std, man.output_mean,
                   man.output_std)
    if side == "sw":
        inc = incident(data)[mask]
        pred, y_true = pred * inc[None, :], y_true * inc[None, :]
    x_all = data["x"][:, mask]
    xi = _offsets(data["inputs"])
    yo = _offsets(data["outputs"])
    # The run's own test (woof.nn.safety): the trained range widened by the run-time margin.
    out_of_range = np.asarray(out_of_range_columns(x_net, man.input_min, man.input_max, args.margin))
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
              "margin": float(args.margin),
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
    from woof.nn.manifest import load_manifest
    from woof.nn.models import ModelUnavailable, load_column_model

    sidecars = tuple(f.name for f in load_manifest(Path(args.artefact)).inputs if f.name in SIDECARS)
    data = load(args.tap, args.side, args.limit or 4096, args.seed, extra=sidecars)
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
            p.add_argument("--surface-weight", type=float, default=1.0,
                           help="the surface fluxes' loss weight, a further factor on --flux-weight")
            p.add_argument("--low-layers", type=int, default=0, help="lowest heating layers weighted by --low-weight")
            p.add_argument("--low-weight", type=float, default=1.0)
            p.add_argument("--bias-penalty", type=float, default=0.0,
                           help="weight of the squared batch-mean error per output (a per-layer bias penalty)")
            p.add_argument("--weight-decay", type=float, default=0.0, help="decoupled (AdamW) weight decay")
            p.add_argument("--input-noise", type=float, default=0.0,
                           help="Gaussian noise on the standardised inputs, in standard deviations")
            p.add_argument("--blocks", default=None,
                           help="block-structured network, e.g. all:512,clear:256,surface:128 (see block_masks)")
            p.add_argument("--depth", type=int, default=3, help="hidden layers of each --blocks block")
            p.add_argument("--surface-layers", type=int, default=16,
                           help="lowest layers the 'surface' block sees")
            p.add_argument("--extra", default=None, help="sidecar inputs to add, e.g. o3 (see SIDECARS)")
            p.add_argument("--per-case", type=int, default=None, help="at most this many columns of each tap")
            p.add_argument("--stratify", type=float, default=0.0,
                           help="share of --per-case spread evenly over the albedo/cloud/sun strata")
            p.add_argument("--val-tap", nargs="+", default=None,
                           help="whole validation cases for model selection (else --val-fraction of the columns)")
            p.add_argument("--val-per-case", type=int, default=60000)
            p.add_argument("--chunk", type=int, default=524288, help="columns moved to the device at a time")
            p.add_argument("--val-fraction", type=float, default=0.02)
            p.add_argument("--widen", type=float, default=0.1,
                           help="trained range widened by this fraction of its span on each side")
            p.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
            p.add_argument("--name", default=None)
        if name == "score":
            p.add_argument("--json", default=None)
            p.add_argument("--markdown", action="store_true")
            p.add_argument("--margin", type=float, default=0.0,
                           help="the run's --nn margin: the trained range widened by this fraction of its span")
        if name == "backends":
            p.add_argument("--repeat", type=int, default=20)
    p = sub.add_parser("drift", help="substitute run against the plain run of the same case (DRIFT_GATES)")
    p.add_argument("--family", choices=("wrf", "hex"), required=True)
    p.add_argument("--plain", required=True, help="the plain run's wrfout directory, or hex history directory")
    p.add_argument("--substitute", required=True)
    p.add_argument("--name", default="case")
    p.add_argument("--json", default=None)
    p = sub.add_parser("ozone", help="write a WRF-route tap's o3 sidecar (CAM climatology, o3input = 2)")
    p.add_argument("--tap", required=True)
    p.add_argument("--case", required=True, help="the experiment TOML the tap ran")
    p = sub.add_parser("merge", help="average trained artefacts of one side into one dense MLP")
    p.add_argument("--artefact", required=True)
    p.add_argument("--members", nargs="+", required=True)
    p.add_argument("--name", default=None)
    args = ap.parse_args(argv)
    return {"train": train, "score": score, "backends": backends, "drift": drift, "merge": merge, "ozone": ozone}[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
