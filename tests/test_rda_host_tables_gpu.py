"""``RdaB(reference=True)`` against the CuPy covariance on an NVIDIA card, and the writer of
``data/rdab_l2_cuda.npz`` (``python tests/test_rda_host_tables_gpu.py``)."""
from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("woof_rda")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_rda_host_tables import (ARRAYS, DATA, DEGREE, SCALES, _inputs, _points, _set_cell_km,  # noqa: E402
                                   _write_init)


def _device_words(init: Path, x: np.ndarray):
    import cupy as cp

    from woof_rda.engines.fast.mpas_4dvar_dyn_gpu import MpasGpuGeometry, MultiScaleMpasB

    geometry = MpasGpuGeometry.from_mpas_nc(str(init))
    out = cp.asnumpy(MultiScaleMpasB(geometry, scales=SCALES).apply_sqrt(cp.asarray(x)))
    tables = {f.name: cp.asnumpy(getattr(geometry, f.name)) for f in dataclasses.fields(geometry)
              if f.name in ARRAYS}
    return tables, out


@pytest.mark.gpu
@pytest.mark.parametrize("regional", (False, True))
@pytest.mark.parametrize("cell_km", (None, 1.5))
def test_rdab_reference_equals_the_card(tmp_path, regional, cell_km):
    """The whole covariance, probes and all, word for word.  CUDA only: the reference is
    written to the NVIDIA compiler's fusing."""
    pytest.importorskip("cupy")
    from woof import backend

    if backend.active() != "cuda":
        pytest.skip("the reference holds the words of the CUDA kernels")
    from woof.hex.var.bmatrix import RdaB

    init = tmp_path / "init.nc"
    _write_init(init, regional=regional)
    if cell_km is not None:
        _set_cell_km(init, cell_km)
    kwargs = dict(variables=("t",), stddev={"t": 1.5}, normalise={"samples": 8, "seed": 2}, scales=SCALES)
    device, reference = RdaB(init, **kwargs), RdaB(init, reference=True, **kwargs)
    cells = device.geom.nCells
    for x in _inputs(cells).values():
        for field in (x.astype(np.float64), x[:, 0].astype(np.float64)):
            got, want = reference.multiply({"t": field})["t"], device.multiply({"t": field})["t"]
            assert got.tobytes() == want.tobytes()


def _write_card_words() -> None:
    import tempfile

    import cupy as cp

    from woof.hex.stochastic import PointHarmonics

    stored = {}
    with tempfile.TemporaryDirectory() as tmp:
        for case, regional in (("global", False), ("regional", True)):
            init = Path(tmp) / f"{case}.nc"
            _write_init(init, regional=regional)
            import netCDF4 as nc

            with nc.Dataset(str(init)) as ds:
                cells = len(ds.dimensions["nCells"])
            for kind, x in _inputs(cells).items():
                tables, out = _device_words(init, x)
                stored.update({f"{case}|{k}": v for k, v in tables.items()})
                stored[f"{case}|{kind}|in"], stored[f"{case}|{kind}|out"] = x, out
    lat, lon = _points()
    stored["basis"] = cp.asnumpy(PointHarmonics(lat, lon, DEGREE).basis)
    DATA.parent.mkdir(exist_ok=True)
    np.savez_compressed(DATA, **stored)
    print(DATA, DATA.stat().st_size, "bytes on", cp.cuda.Device().attributes.get("ComputeCapability"),
          "CuPy", cp.__version__)


if __name__ == "__main__":
    _write_card_words()
