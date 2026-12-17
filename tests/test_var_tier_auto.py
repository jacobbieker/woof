"""``woof var --tier auto`` (the default): which tier it picks, and that the pick changes no word.

``auto`` is the oracle tier on a CUDA device or Metal and the reference tier
otherwise (4D-Var, the host backend, no device), with a one-line notice naming
the reason.  The gate runs the GR-V3 case (``WOOF_GRV3_DIR``, see
``tests/test_var_radiance_case.py``: conventional observations plus ABI
radiances with VarBC from a cold start) on the reference tier and on the
oracle tier and asserts the two are the same words: every minimiser log line,
the control vector, the increment, the WRF fields and VarBC's coefficients.
On CUDA and Metal it also asserts that ``auto`` picks the oracle tier there
(on Metal since the serial sum moved to the host, the oracle tier's GR-V3
minimisation takes 3.0 s against the reference's 6.1 s).
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from woof.var_cli import TIER_CHOICES, TIERS, resolve_tier


@pytest.mark.parametrize("tier", TIERS)
def test_an_explicit_tier_is_kept(tier):
    assert resolve_tier(tier, var4d=True, backend="cuda") == (tier, None)
    assert resolve_tier(tier, backend="mlx") == (tier, None)


def test_auto_is_the_default_choice():
    import argparse

    from woof.var_cli import register_cli

    parser = argparse.ArgumentParser()
    register_cli(parser.add_subparsers())
    args = parser.parse_args(["var", "--first-guess", "fg"])
    assert args.tier == "auto"
    assert "auto" in TIER_CHOICES


@pytest.mark.parametrize("backend, reason", [
    ("host", "backend host"), ("cpu", "backend cpu")])
def test_auto_falls_back_to_reference_with_a_reason(backend, reason):
    tier, why = resolve_tier("auto", backend=backend)
    assert tier == "reference" and reason in why


def test_auto_on_metal_is_oracle():
    tier, why = resolve_tier("auto", backend="mlx")
    assert tier == "oracle" and "Metal" in why
    assert resolve_tier("auto", var4d=True, backend="mlx")[0] == "reference"
    # with an ensemble too (hybrid and 4DEnVar: the oracle tier is the reference
    # tier's words, tests/test_var_4denvar_oracle.py, and ~5x faster on Metal)
    assert resolve_tier("auto", backend="mlx", ensemble=True)[0] == "oracle"


def test_auto_with_4dvar_is_reference():
    tier, why = resolve_tier("auto", var4d=True, backend="cuda")
    assert tier == "reference" and "4D-Var" in why


def test_auto_without_a_cuda_device_is_reference(monkeypatch):
    import types

    fake = types.SimpleNamespace(cuda=types.SimpleNamespace(runtime=types.SimpleNamespace(getDeviceCount=lambda: 0)))
    monkeypatch.setitem(sys.modules, "cupy", fake)
    assert resolve_tier("auto", backend="cuda") == ("reference", "no CUDA device")


def _case() -> Path:
    d = os.environ.get("WOOF_GRV3_DIR")
    need = ("be.dat", "fg", "ob.ascii", "scene")
    if not d or not all((Path(d) / n).exists() for n in need):
        pytest.skip(f"WOOF_GRV3_DIR with {', '.join(need)} is not set")
    from woof.backend import requested

    if requested() not in ("cuda", "mlx"):
        pytest.skip("the oracle tier needs CUDA or Metal")
    from woof.rtm.crtm import is_available

    if not is_available(["abi_g16"]):
        pytest.skip("no CRTM: run `python -m woof.rtm.crtm_build --install`")
    return Path(d)


def _run(d: Path, tier: str):
    from woof.da.var import radiance as rad
    from woof.da.var import varbc as vbc
    from woof.da.var.analysis import analyse
    from woof.obs.imager_scene import read_scene_netcdf

    records = rad.from_imager_scene(read_scene_netcdf(d / "scene"))
    vb = vbc.VarBC({r.sensor: vbc.template(r.sensor, list(r.channels)) for r in records})
    t0 = time.perf_counter()
    res = analyse(d / "be.dat", d / "ob.ascii", d / "fg", tier=tier, radiances=records, varbc=vb,
                  ntmax=int(os.environ.get("WOOF_GRV3_NTMAX", "20")), eps=0.01)
    params = {(s, c.channel): np.asarray(c.param, dtype=np.float64)
              for s in sorted(vb.instruments) for c in vb.instruments[s].channels}
    return res, params, time.perf_counter() - t0


def _words(a) -> bytes:
    return np.ascontiguousarray(np.asarray(a)).tobytes()


def test_auto_tier_is_the_reference_words_on_a_radiance_varbc_case():
    d = _case()
    from woof.backend import requested

    backend = requested()
    auto, why = resolve_tier("auto", backend=backend)
    assert auto == "oracle", why
    ref, ref_params, ref_s = _run(d, "reference")
    ora, ora_params, ora_s = _run(d, "oracle")
    print(f"GRV3-TIER backend={backend} auto={auto} reference={ref_s:.1f}s oracle={ora_s:.1f}s "
          f"minimise reference={ref.timings['minimise_s']:.1f}s oracle={ora.timings['minimise_s']:.1f}s")
    assert ref.radiance and ref.radiance.get("varbc_controls"), "the case assimilated no radiances with VarBC"
    assert ora.log == ref.log
    assert _words(ora.cvt) == _words(ref.cvt)
    assert sorted(ora.xa) == sorted(ref.xa)
    for k in ref.xa:
        assert _words(ora.xa[k]) == _words(ref.xa[k]), k
    assert sorted(ora.wrf) == sorted(ref.wrf)
    for k in ref.wrf:
        assert _words(ora.wrf[k]) == _words(ref.wrf[k]), k
    assert sorted(ora_params) == sorted(ref_params)
    for k in ref_params:
        assert _words(ora_params[k]) == _words(ref_params[k]), k
