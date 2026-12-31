"""Binary32 words of the GFS v17 physics kernels hex runs (components/hex/tests/binary32_words).

CPU: every fixture is there, small, holds binary32 outputs and says which card, arch, driver and woof commit
made it.  CUDA: capture.py, in a child process with fast numerics (as a forecast runs these routes), replays the
committed inputs and reproduces every word; a kernel change that moves one must regenerate the fixture
(capture.py --write) on purpose.  The words are fast-numerics words of one architecture, so another
architecture skips the CUDA check.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from conftest import requires_gpu

D = Path(__file__).resolve().parents[1] / "components/hex/tests/binary32_words"
NAMES = ("nsst", "nsst_exact", "samf", "satmedmf")
ROOT = Path(__file__).resolve().parents[1]


def _meta(name):
    with np.load(D / f"{name}.npz") as z:
        return json.loads(str(z["meta"])), {k: z[k].dtype for k in z.files if k != "meta"}


@pytest.mark.parametrize("name", NAMES)
def test_fixture_is_small_and_names_its_source(name):
    assert (D / f"{name}.npz").stat().st_size < 1_000_000
    meta, dtypes = _meta(name)
    if "inputs" in meta:  # the inputs are a fixture woof already commits
        import hashlib
        assert hashlib.sha256((ROOT / meta["inputs"]["path"]).read_bytes()).hexdigest() == meta["inputs"]["sha256"]
    else:
        assert any(k.startswith(("init/", "in/")) or "/in/" in k for k in dtypes)
    assert any("/out/" in k for k in dtypes)
    for key in ("card", "arch", "driver", "nvrtc", "woof_commit", "woof_main", "routes"):
        assert meta[key], key
    assert meta["numerics"] == "fast" and meta["woof_dirty"] is False


@pytest.mark.parametrize("name", ("nsst", "nsst_exact"))
def test_nsst_fixture_reaches_the_warm_layer_and_the_other_paths(name):
    with np.load(D / f"{name}.npz") as z:
        wet, lake = z["init/mask/wet"], z["init/mask/lake"]
        assert (~wet).any() and lake.any()
        assert (z["init/state/xt"][wet & ~lake] > 0).sum() >= 5, "warm layer"
        assert (z["init/state/dt_cool"][wet & ~lake] > 0).sum() >= 10, "cool skin"
        assert z["call00/in/flags/flag_guess"].any() and not z["call01/in/flags/flag_iter"].all()
        last = sorted({k.split("/")[0] for k in z.files if k.startswith("call")})[-1]
        for route in ("f32", "pool_f32"):
            got = z[f"{last}/out/{route}/tsfc_wat"]
            assert np.isfinite(got).all() and not np.array_equal(got, z["init/state/tsfc_wat"].astype(got.dtype))
        assert z[f"{last}/out/pool_f32/xt"].dtype == np.float32
        assert z[f"{last}/out/f32/xt"].dtype == np.float64  # binary32 arithmetic on the binary64 state


def test_exact_mode_takes_no_nsst_repair(monkeypatch):
    from woof import physics_repairs
    from woof.core import gfs_surface_f32
    from woof.ocean import nsst

    repaired = {f: gfs_surface_f32._build_nsst_f32_source(f) for f in (False, True)} | {"f64": nsst.module_source(True)}
    monkeypatch.setattr(physics_repairs, "process_mode", lambda: "exact")
    plain = {f: gfs_surface_f32._build_nsst_f32_source(f) for f in (False, True)} | {"f64": nsst.module_source(True)}
    for k, text in plain.items():
        assert text != repaired[k] and text.replace("#if 0\n", "#if NSST_FAST\n") == repaired[k]
        assert text.count("#if 0\n") == 3 and "#define NSST_FAST 1" in text


def test_samf_fixture_convects_deep_and_shallow():
    with np.load(D / "samf.npz") as z:
        for tag in ("ps0", "ps1"):
            k = z[f"{tag}/out/single/kcnv"]
            assert (k == 1).sum() >= 30 and (k == 2).sum() >= 20, tag
            assert np.abs(z[f"{tag}/out/single/deep/rn"]).max() > 0
            assert np.abs(z[f"{tag}/out/single/shallow/rn"]).max() > 0


def test_satmedmf_fixture_has_both_options_and_precisions():
    with np.load(D / "satmedmf.npz") as z:
        for options in ("hr4", "gfs_v17"):
            single, double = z[f"{options}/out/single/du"], z[f"{options}/out/double/du"]
            assert single.dtype == np.float32 and np.isfinite(single).all() and np.abs(single).max() > 0
            assert not np.array_equal(single, double), "the binary32 column must not be the binary64 one"
            assert z[f"{options}/out/single/kpbl"].max() > 1
            for precision in ("single", "double"):
                status = z[f"{options}/out/{precision}/status"]  # high-water mark, non-finite, unit humidity, errors
                nz, nt = z["in/columns/u"].shape[0], z["in/columns/q"].shape[0]
                assert 0 < status[0] <= (160 + 10 * nt) * nz + 2048 and not status[1:].any(), (options, precision)


@requires_gpu
@pytest.mark.parametrize("name", NAMES)
def test_words_are_the_captured_words(name):
    import cupy as cp

    from woof import backend

    if backend.active() != "cuda":
        pytest.skip("the fixtures are CUDA words")
    arch = "sm_" + cp.cuda.Device().compute_capability
    if arch != _meta(name)[0]["arch"]:
        pytest.skip(f"the fixture holds {_meta(name)[0]['arch']} fast-numerics words; this card is {arch}")
    done = subprocess.run((sys.executable, str(D / "capture.py"), name), capture_output=True, text=True)
    try:
        from importlib.metadata import version
        nvrtc = version("nvidia-cuda-nvrtc")
    except Exception:  # noqa: BLE001 -- system toolkit
        nvrtc = "unknown"
    # NVRTC can move fast-numerics words on the same architecture: name both builds when they differ.
    assert done.returncode == 0, (f"NVRTC {nvrtc}, fixture {_meta(name)[0]['nvrtc']}\n" + done.stdout + done.stderr)
