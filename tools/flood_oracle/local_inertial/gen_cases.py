"""Synthetic rasters for the local-inertial scheme, and the fixture writer.

``python -m tools.flood_oracle.local_inertial.gen_cases --out FIXTURE_DIR``

Local inertial has no upstream code (LISFLOOD-FP is GPL and is not used): the reference is woof's NumPy
:class:`woof.hex.flood.local_inertial.HostReference`, written from the papers in the kernel's operation order.
This writes ``cases.npz`` (keys ``<case>/<name>``): each case's inputs and, for both modes and both precisions,
the reference's final depth, fluxes, running maximum and last-step substep count.  The words pin the reference
across hosts (NumPy on x86-64 and arm64 must agree: every operation is one IEEE rounding and the cube root is
correctly rounded) and are what the device kernels must give.  Every raster here is made up: no site, gauge or
event data.
"""
from __future__ import annotations

import argparse
import hashlib
import platform
from pathlib import Path

import numpy as np

EDGE_ORDER = ("west", "east", "south", "north")
MODES = ("exact", "correct")
DTYPES = ("float32", "float64")


def _case(dem, *, dx, dy, manning_n, dt, steps, source, mask=None, initial_depth=None, slopes=(0, 0, 0, 0),
          alpha=0.7, h_dry=1e-3):
    ny, nx = dem.shape
    return {"dem": np.asarray(dem, np.float64),
            "mask": np.ones((ny, nx), bool) if mask is None else np.asarray(mask, bool),
            "manning_n": np.broadcast_to(np.asarray(manning_n, np.float64), (ny, nx)).copy(),
            "initial_depth": np.zeros((ny, nx)) if initial_depth is None else np.asarray(initial_depth, np.float64),
            "source": np.broadcast_to(np.asarray(source, np.float64), (ny, nx)).copy(),
            "slopes": np.asarray(slopes, np.float64), "dx": np.float64(dx), "dy": np.float64(dy),
            "dt": np.float64(dt), "steps": np.int64(steps), "alpha": np.float64(alpha), "h_dry": np.float64(h_dry)}


def cases():
    """The synthetic cases, by name."""
    out = {}
    nx = 120
    x = (np.arange(nx) + 0.5) * 0.5 - 30.0
    out["dam_break"] = _case(np.zeros((1, nx)), dx=0.5, dy=0.5, manning_n=0.005, dt=2.5, steps=4, source=0.0,
                             initial_depth=np.where(x < 0, 1.0, 0.0)[None])
    ny, nx = 6, 16
    yy, xx = np.mgrid[0:ny, 0:nx]
    out["tilted_rain"] = _case((nx - xx) * 10.0 * 0.001 + 0.0 * yy, dx=10.0, dy=10.0, manning_n=0.03, dt=300.0,
                               steps=6, source=5e-5, slopes=(0, 0.001, 0, 0))
    ny = nx = 12
    yy, xx = np.mgrid[0:ny, 0:nx]
    r2 = (xx - 5.5) ** 2 + (yy - 5.5) ** 2
    rng = np.random.default_rng(20261225)
    out["closed_basin"] = _case(0.02 * r2, dx=5.0, dy=5.0, manning_n=0.04, dt=120.0, steps=5,
                                source=rng.random((ny, nx)) * 2e-5, mask=r2 < 30.0)
    ny, nx = 5, 30
    yy, xx = np.mgrid[0:ny, 0:nx]
    inflow = np.zeros((ny, nx))
    inflow[1:4, 0] = 1.0 / 25.0
    out["channel"] = _case((nx - xx) * 5.0 * 0.002, dx=5.0, dy=5.0, manning_n=0.03 + 0.01 * (xx % 3) / 2.0,
                           dt=120.0, steps=5, source=inflow, mask=(yy > 0) & (yy < ny - 1), slopes=(0, 0.002, 0, 0))
    ny, nx = 10, 9
    yy, xx = np.mgrid[0:ny, 0:nx]
    mound = 0.8 * np.exp(-((xx - 4.0) ** 2 + (yy - 4.5) ** 2) / 6.0)
    out["draining_mound"] = _case(0.05 * ((xx - 4.0) ** 2 + (yy - 4.5) ** 2) ** 0.5 * -1.0, dx=4.0, dy=6.0,
                                  manning_n=0.025, dt=20.0, steps=4, source=0.0, initial_depth=mound,
                                  slopes=(0.002, 0.003, 0.004, 0.005), alpha=0.5)
    return out


def kwargs(case, mode, dtype):
    """The constructor arguments of a case."""
    boundaries = {edge: float(s) for edge, s in zip(EDGE_ORDER, case["slopes"]) if s > 0}
    return dict(dx=float(case["dx"]), dy=float(case["dy"]), manning_n=case["manning_n"], mask=case["mask"],
                mode=mode, alpha=float(case["alpha"]), h_dry=float(case["h_dry"]), boundaries=boundaries or None,
                dtype=dtype, initial_depth=case["initial_depth"])


def run_reference(case, mode, dtype):
    """The reference's final ``(depth, qx, qy, max_depth, substeps)``."""
    from woof.hex.flood.local_inertial import HostReference
    ref = HostReference(case["dem"], **kwargs(case, mode, dtype))
    source = case["source"].astype(dtype)
    for _ in range(int(case["steps"])):
        ref.step(source, float(case["dt"]))
    return ref.h, ref.qx, ref.qy, ref.h_max, np.int64(ref.substeps)


OUTPUTS = ("depth", "qx", "qy", "max_depth", "substeps")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    data = {}
    for name, case in cases().items():
        for key, value in case.items():
            data[f"{name}/{key}"] = value
        for mode in MODES:
            for dtype in DTYPES:
                for key, value in zip(OUTPUTS, run_reference(case, mode, dtype)):
                    data[f"{name}/{mode}/{dtype}/{key}"] = value
    path = args.out / "cases.npz"
    np.savez_compressed(path, **data)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    (args.out / "SHA256SUMS").write_text(f"{digest}  cases.npz\n")
    here = Path(__file__)
    (args.out / "reference-build.txt").write_text(
        f"reference: woof.hex.flood.local_inertial.HostReference (NumPy {np.__version__}, "
        f"{platform.machine()}, Python {platform.python_version()})\n"
        f"cube root: woof.core.cr_cbrt (CORE-MATH binary64 cbrt, correctly rounded)\n"
        f"{hashlib.sha256(here.read_bytes()).hexdigest()}  tools/flood_oracle/local_inertial/gen_cases.py\n")
    print(digest)


if __name__ == "__main__":
    main()
