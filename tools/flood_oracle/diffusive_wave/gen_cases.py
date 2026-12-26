"""Synthetic networks for the diffusive-wave oracle, and the fixture writer.

``python -m tools.flood_oracle.diffusive_wave.gen_cases --oracle BUILD/run_diffusive_wave --out FIXTURE_DIR``
runs every case through the gfortran build of the pinned t-route diffusive.f90 (build.sh) and writes
``cases.npz`` (keys ``<case>/<name>``) with each case's network (woof.hex.flood.diffusive_wave schema, keys
``net_*``), per-step inputs and the oracle's record per node.  Every network here is made up: no site,
gauge or event data.
"""
from __future__ import annotations

import argparse
import hashlib
import subprocess
import tempfile
from pathlib import Path

import numpy as np

DT = 300.0
DEFAULTS = {"cfl": 0.95, "c_llm": 0.5, "d_llm": 10.0, "d_ulm": 10000.0, "q_llm": 0.02831, "so_llm": 0.0001,
            "theta": 1.0, "dtini_divisor": 10.0}


def network(counts, downstream, *, seed, slope=(0.0005, 0.002), bottom_width=(6.0, 14.0), side_slope=(1.0, 2.5),
            bankfull=(1.2, 2.5), floodplain=(3.0, 6.0), dx=(300.0, 900.0), base_flow=4.0):
    """A synthetic network: ``counts[r]`` nodes per reach (0 = boundary reach), ``downstream[r]`` (-1 outlet)."""
    rng = np.random.default_rng(seed)
    counts = np.asarray(counts, dtype=np.int64)
    downstream = np.asarray(downstream, dtype=np.int64)
    offsets = np.concatenate([[0], np.cumsum(counts)])
    n = int(offsets[-1])

    def draw(bounds):
        return rng.uniform(bounds[0], bounds[1], n)

    bw = draw(bottom_width)
    ss = draw(side_slope)
    tw = bw + 2.0 * ss * draw(bankfull)
    twcc = tw * draw(floodplain)
    length = draw(dx)
    z = np.zeros(n)
    for r in reversed(range(counts.size)):
        if counts[r] == 0:
            continue
        a, b = offsets[r], offsets[r + 1]
        d = downstream[r]
        z[b - 1] = 100.0 if d < 0 else z[offsets[d]] + 0.05
        s = rng.uniform(slope[0], slope[1])
        for i in range(b - 2, a - 1, -1):
            z[i] = z[i + 1] + s * length[i]
    # initial discharge: the base flow accumulated down the network
    reach_flow = np.zeros(counts.size)
    for r in range(counts.size):
        reach_flow[r] += base_flow
        if downstream[r] >= 0:
            reach_flow[downstream[r]] += reach_flow[r]
    q0 = np.repeat(reach_flow, counts)
    return {"reach_node_offsets": offsets, "reach_downstream": downstream, "bed_elevation": z,
            "bottom_width": bw, "side_slope": ss, "top_width": tw, "top_width_cc": twcc,
            "manning_n": rng.uniform(0.03, 0.045, n), "manning_n_cc": rng.uniform(0.06, 0.1, n),
            "dx": length, "initial_discharge": q0}


def hydrograph(steps, base, peak, at, width):
    t = np.arange(steps + 1, dtype=np.float64)
    return base + (peak - base) * np.exp(-0.5 * ((t - at) / width) ** 2)


def forcing(net, steps, *, peaks, lateral=2e-4, seed, depth=None):
    """Per-step lateral (m2 s-1), boundary inflow (start, end) and outlet depth (start, end)."""
    rng = np.random.default_rng(seed + 1000)
    n = net["bed_elevation"].size
    counts = np.diff(net["reach_node_offsets"])
    r = counts.size
    lat = lateral * (1.0 + 0.5 * np.sin(np.arange(steps)[:, None] / 3.0 + rng.uniform(0, 6, n)[None, :]))
    up = np.zeros((steps, 2, r))
    for k, (reach, (base, peak, at, width)) in enumerate(sorted(peaks.items())):
        h = hydrograph(steps, base, peak, at, width)
        up[:, 0, reach] = h[:-1]
        up[:, 1, reach] = h[1:]
    db = np.zeros((steps, 2))
    if depth is not None:
        h = hydrograph(steps, *depth)
        db[:, 0] = h[:-1]
        db[:, 1] = h[1:]
    return lat, up, db


def cases():
    """name -> (network, dsbc, lateral, upstream, downstream_depth); all run in exact mode."""
    out = {}
    single = network([0, 7], [1, -1], seed=1)
    out["single"] = (single, 2, *forcing(single, 16, peaks={0: (8.0, 60.0, 6.0, 2.5)}, seed=1))
    flood = network([0, 6], [1, -1], seed=2, bankfull=(0.6, 0.9), floodplain=(6.0, 10.0))
    out["floodplain"] = (flood, 2, *forcing(flood, 18, peaks={0: (10.0, 400.0, 7.0, 2.5)}, seed=2))
    y = network([0, 0, 5, 6, 8], [2, 3, 4, 4, -1], seed=3)
    y_forcing = forcing(y, 14, peaks={0: (5.0, 45.0, 5.0, 2.0), 1: (6.0, 25.0, 8.0, 3.0)}, seed=3)
    out["y_junction"] = (y, 2, *y_forcing)
    y1 = forcing(y, 14, peaks={0: (5.0, 45.0, 5.0, 2.0), 1: (6.0, 25.0, 8.0, 3.0)}, seed=3,
                 depth=(1.4, 2.6, 9.0, 3.0))
    out["y_junction_given_depth"] = (y, 1, *y1)
    #          0  1  2  3  4  5  6  7  8  9  10
    counts = [0, 0, 0, 5, 4, 6, 5, 4, 3, 6, 8]
    down = [3, 4, 7, 5, 5, 9, 7, 9, 10, 10, -1]
    tree = network(counts, down, seed=4)
    out["tree"] = (tree, 2, *forcing(tree, 20, peaks={0: (4.0, 40.0, 6.0, 2.0), 1: (3.0, 20.0, 9.0, 3.0),
                                                      2: (5.0, 30.0, 12.0, 2.5)}, seed=4))
    return out


def _fortran_input(net, dsbc, lateral, upstream, downstream_depth, dt=DT):
    offsets = np.asarray(net["reach_node_offsets"])
    down = np.asarray(net["reach_downstream"])
    counts = np.diff(offsets)
    nrch = counts.size
    mxncomp = int(counts.max())
    ups = [[u for u in range(nrch) if down[u] == r] for r in range(nrch)]
    frnw_col = 4 + max(len(u) for u in ups)
    frnw = np.zeros((nrch, frnw_col), dtype=np.int32)
    for r in range(nrch):
        frnw[r, 0] = max(counts[r], 1)
        frnw[r, 1] = down[r] + 1 if down[r] >= 0 else -1
        frnw[r, 2] = len(ups[r])
        for k, u in enumerate(sorted(ups[r])):
            frnw[r, 3 + k] = u + 1
        frnw[r, 3 + len(ups[r])] = 555 if counts[r] > 0 else 0

    def grid(values):
        a = np.zeros((mxncomp, nrch))
        for r in range(nrch):
            a[:counts[r], r] = values[offsets[r]:offsets[r + 1]]
        return a

    timestep = np.array([dt, 0.0, dt / 60.0 / 60.0, dt, dt, dt, dt, dt, dt, DEFAULTS["dtini_divisor"]])
    para = np.array([DEFAULTS["cfl"], DEFAULTS["c_llm"], DEFAULTS["d_llm"], DEFAULTS["d_ulm"], -15.0, -10.0, 0.0,
                     DEFAULTS["q_llm"], DEFAULTS["so_llm"], DEFAULTS["theta"], float(dsbc)])
    dx = grid(net["dx"])
    for r in range(nrch):
        if counts[r]:
            dx[counts[r] - 1, r] = 0.0
    chunks = [np.array([nrch, mxncomp, lateral.shape[0], frnw_col], dtype=np.int32).tobytes(),
              frnw.tobytes(order="F"), timestep.tobytes(), para.tobytes()]
    for key in ("bed_elevation", "bottom_width", "side_slope", "top_width", "top_width_cc", "manning_n",
                "manning_n_cc"):
        chunks.append(grid(net[key]).tobytes(order="F"))
    chunks += [dx.tobytes(order="F"), grid(net["initial_discharge"]).tobytes(order="F")]
    for s in range(lateral.shape[0]):
        chunks += [grid(lateral[s]).tobytes(order="F"), np.asfortranarray(upstream[s]).tobytes(order="F"),
                   downstream_depth[s].tobytes()]
    return b"".join(chunks), (mxncomp, nrch)


def run_oracle(oracle, net, dsbc, lateral, upstream, downstream_depth):
    """The oracle's step records per node: discharge, elevation, depth and the initial elevation."""
    payload, (mxncomp, nrch) = _fortran_input(net, dsbc, lateral, upstream, downstream_depth)
    offsets = np.asarray(net["reach_node_offsets"])
    counts = np.diff(offsets)
    steps = lateral.shape[0]
    with tempfile.TemporaryDirectory() as tmp:
        src, dst = Path(tmp) / "in.bin", Path(tmp) / "out.bin"
        src.write_bytes(payload)
        run = subprocess.run([str(oracle), str(src), str(dst)], capture_output=True, text=True, check=True)
        for bad in ("not possible", "negative", "Fortran runtime"):
            if bad in run.stdout or bad in run.stderr:
                raise RuntimeError(f"oracle reported {bad!r}:\n{run.stdout}\n{run.stderr}")
        raw = np.frombuffer(dst.read_bytes(), dtype=np.float64).reshape(steps, 3, nrch, mxncomp, 2)
    # raw[s, field, j, i, record]: Fortran (record, i, j) order read back as C
    out = {key: np.zeros((steps, offsets[-1])) for key in ("discharge", "elevation", "depth", "initial_elevation")}
    for r in range(nrch):
        a, b = offsets[r], offsets[r + 1]
        if not counts[r]:
            continue
        out["discharge"][:, a:b] = raw[:, 0, r, :counts[r], 1]
        out["elevation"][:, a:b] = raw[:, 1, r, :counts[r], 1]
        out["depth"][:, a:b] = raw[:, 2, r, :counts[r], 1]
        out["initial_elevation"][:, a:b] = raw[:, 1, r, :counts[r], 0]
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--oracle", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    arrays = {}
    for name, (net, dsbc, lateral, upstream, depth) in cases().items():
        result = run_oracle(args.oracle, net, dsbc, lateral, upstream, depth)
        for key, value in net.items():
            arrays[f"{name}/net_{key}"] = value
        arrays[f"{name}/dt"] = np.float64(DT)
        arrays[f"{name}/dsbc"] = np.int64(dsbc)
        arrays[f"{name}/lateral"] = lateral
        arrays[f"{name}/upstream"] = upstream
        arrays[f"{name}/downstream_depth"] = depth
        for key, value in result.items():
            arrays[f"{name}/{key}"] = value
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "cases.npz"
    np.savez_compressed(path, **arrays)
    print(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  cases.npz")


if __name__ == "__main__":
    main()
