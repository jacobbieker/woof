"""Every recorded reach launch covers its kernel's whole flat index space.

woof.ad.reach.check repeats the launch the REACH.json record used.  A kernel
guarded by ``if (index >= ncol * (nlay + 1)) return;`` has that many indices at
the synthetic scalars; a launch of fewer threads left the rest unchecked
(rrtmgp_append_profile: 32 of 136).  The per-architecture records (checks.synthetic_sm_NN) are the ones that
count; the older arch-less 'synthetic' records predate the full-index launch and
are ignored by woof.ad.reach.check when too small.  No card needed.
"""
from __future__ import annotations

import pytest

from woof.ad import reach
from woof.ad.kernels import DerivativeKernels, forward_options


def _offered_with_grid():
    out = []
    for e in reach.table()["kernels"]:
        if e["status"] != "offered":
            continue
        for key, rec in (e.get("checks") or {}).items():
            if key.startswith("synthetic_sm_") and rec.get("grid") and rec.get("block"):
                out.append((e["module"], e["kernel"], key, tuple(rec["grid"]), tuple(rec["block"])))
    return out


def _scalars(dk, kernel):
    return {a["name"]: (reach._float_scalar(a["name"]) if a["type"] in ("float", "double", "real")
                        else reach._int_scalar(a["name"]))
            for a in dk.args(kernel) if a["role"].endswith("scalar")}


def test_append_profile_launch_covers_136_indices():
    dk = DerivativeKernels("rrtmgp_cloud", options=forward_options("rrtmgp_cloud"), precision="float64",
                           generated_dir=reach.REACH_DIR)
    for kernel in ("rrtmgp_append_profile_fp32", "rrtmgp_append_profile_fp64", "rrtmgp_append_lw_profile"):
        grid, block = reach.launch_shape(dk, kernel, _scalars(dk, kernel))
        assert grid[0] * block[0] >= 8 * (8 + 8 + 1)


def test_flat_extent_reads_a_local_bound():
    body = ("const int nlay = model_nlay + upper_nlay;\n"
            "const int index = blockDim.x * blockIdx.x + threadIdx.x;\n"
            "if (index >= ncol * (nlay + 1)) return;")
    assert reach._flat_extent(body, {"ncol": 8, "model_nlay": 8, "upper_nlay": 8}) == 136
    assert reach._flat_extent(body, {"ncol": 8}) == 0
    assert reach._flat_extent("int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) {", {"n": 40}) == 40


@pytest.mark.parametrize("module,kernel,key,grid,block", _offered_with_grid())
def test_recorded_launch_covers_the_index_space(module, kernel, key, grid, block):
    dk = DerivativeKernels(module, options=forward_options(module), precision="float64",
                           generated_dir=reach.REACH_DIR)
    need_grid, need_block = reach.launch_shape(dk, kernel, _scalars(dk, kernel))
    assert grid[0] * block[0] >= need_grid[0] * need_block[0], (
        f"{module}:{kernel} {key} launched {grid[0] * block[0]} threads in x, its index space needs "
        f"{need_grid[0] * need_block[0]}: re-sweep it (tools/ad/reach_sweep.py)")
