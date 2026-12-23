"""A forward route that batches, fuses or face-stores launches must not be taken while a derivative records them.

The recorders know a kernel only by name: one launched with no handler stops the adjoint (``RefusedKernel``).
That is how ``wrf_smag_vd_s_multi`` and ``wrf_tke_defor_faces`` refused every large-eddy adjoint.  Every such
kernel the dynamics, physics glue and boundary code name must have a handler in ``woof.ad`` or be listed here with
the function that keeps it out of a recorded window.
"""
import inspect
import re
from pathlib import Path

import numpy as np
import pytest

from woof.core import ad_seams, dycore, state
from woof.ingest import lateral_bc

ROOT = Path(__file__).resolve().parents[1] / "woof"
BATCHED = re.compile(r"multi|fused|batch|faces|uvhat|w_deformation")

#: kernel -> the function that asks whether a window is being recorded before it is launched
GUARDED = {
    "diff6_multi": dycore._diff6_multi_rows,
    "stage_mass_faces": state.stage_mass_faces_device,
    "stage_mass_faces_wrf": state.stage_mass_faces_device,
    "state_relaxation_multi": lateral_bc._run_relaxation_rows,
    "finalize_state_multi": lateral_bc.apply_state_boundary_values,
    "wrf_smag_flux_s_multi": dycore._smag_multi_rows,
    "wrf_smag_hd_s_multi": dycore._smag_multi_rows,
    "wrf_smag_uv_coef_faces": dycore._smag_uv_faces_enabled,
    "wrf_smag_hd_u_faces": dycore._smag_uv_faces_enabled,
    "wrf_smag_hd_v_faces": dycore._smag_uv_faces_enabled,
    "wrf_smag_w_deformation": dycore._smag_w_stress_cache_selected,
    "wrf_smag_hd_w_faces": dycore._smag_w_stress_cache_selected,
    "wrf_smag_uvhat": dycore._smag_deform_hat_enabled,
    "wrf_smag_vd_s_multi": dycore._smag_vd_s_multi_rows,
    "wrf_tke_defor_faces": dycore.launch_wrf_tke_km,
    "wrf_tke_rhs_faces": dycore.launch_wrf_tke_km,
}
#: kernels of routes the regional adjoint does not admit, so no recorded window reaches them
NOT_ADMITTED = {
    "gfs_merra2_gocart_fused_v2": "the GFS radiation aerosols",
    "nest_top_stage_forcing_fused": "a partial nest's top forcing",
    "rlw_rtrn_march_accum_fused": "RRTMG's fused long-wave sweep (the adjoint's radiation is RRTMGP)",
    "rsw_spcvmc_fused_b": "RRTMG's fused short-wave sweep (the same)",
}


def _entry_names():
    """Every batched-looking ``__global__`` entry of the forward's CUDA sources."""
    names = set()
    for path in (ROOT / "core" / "kernels").glob("*.cu"):
        names |= set(re.findall(r"__global__\s+(?:__launch_bounds__\s*\([^)]*\)\s*)?void\s+(\w+)", path.read_text(encoding="utf-8")))
    return {n for n in names if BATCHED.search(n)}


def _named_in(paths):
    text = "\n".join(p.read_text(encoding="utf-8") for p in paths)
    return {n for n in _entry_names() if re.search(rf"[\"']{n}[\"']", text)}


def test_every_batched_launch_has_a_handler_or_a_recording_guard():
    forward = _named_in([*sorted((ROOT / "core").glob("*.py")), ROOT / "ingest" / "lateral_bc.py"])
    handled = _named_in([p for p in (ROOT / "ad").rglob("*") if p.suffix in (".py", ".json")])
    unaccounted = sorted(forward - handled - set(GUARDED) - set(NOT_ADMITTED))
    assert not unaccounted, (f"{unaccounted}: give each a woof.ad handler, or keep its route out of recorded "
                             "windows and name the function that does in GUARDED")
    for kernel, guard in GUARDED.items():
        source = inspect.getsource(guard)
        assert "_launch_stream_recorded()" in source or "ad_seams.HANDLER" in source or "_ad_seams.HANDLER" in source, (
            f"{kernel}: {guard.__name__} does not ask whether a window is being recorded")


class _Array:
    """What the row checks read of a float32 device array."""

    dtype = np.dtype(np.float32)

    class flags:
        c_contiguous = True

    def __init__(self, shape, address):
        self.shape, self.nbytes = shape, 4 * int(np.prod(shape))
        self.data = type("Data", (), {"ptr": address})()


def test_every_guarded_route_stands_down_while_a_window_is_recorded(monkeypatch):
    shape = (4, 5, 6)
    monkeypatch.setattr(dycore, "cp", type("Cupy", (), {"ndarray": _Array}))
    for name in ("WOOF_SMAG_UV_FACES", "GPUWM_SMAG_W_STRESS_CACHE"):
        monkeypatch.setenv(name, "1")
    # the hats' own switch forces them on even while observed (test_smag_deform_hat), so ask the default
    monkeypatch.delenv("WOOF_SMAG_DEFORM_HAT", raising=False)
    monkeypatch.setattr("woof.backend.active", lambda: "mlx")
    f, xk, tend, khv = (_Array(shape, 10_000 * i) for i in range(1, 5))
    asks = {
        "smag rows": lambda: dycore._smag_multi_rows([(f, xk, tend, False)], *shape),
        "smag vertical rows": lambda: dycore._smag_vd_s_multi_rows([(f, tend, False)], khv, *shape),
        "diff6 rows": lambda: dycore._diff6_multi_rows([(f, tend, 1.0, 1.0)], xk, xk, khv, []),
        "uv faces": dycore._smag_uv_faces_enabled,
        "w faces": dycore._smag_w_stress_cache_selected,
        "deformation hats": dycore._smag_deform_hat_enabled,
    }
    monkeypatch.setattr(ad_seams, "HANDLER", None)
    assert all(ask() for ask in asks.values()), {name: ask() for name, ask in asks.items()}
    monkeypatch.setattr(ad_seams, "HANDLER", object())
    assert not any(ask() for ask in asks.values()), {name: ask() for name, ask in asks.items()}
    assert state.stage_mass_faces_device(None, False, False) is None
