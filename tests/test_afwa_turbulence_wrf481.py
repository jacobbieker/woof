"""AFWA turbulence (afwa_turb_opt) against WRF v4.8.1's Fortran, word for word.

The oracle is tools/afwa_turb_wrf481_oracle (byte-unmodified turbulence_diagnostics and module_diag_functions.F
on the synthetic columns of make_columns.py, gfortran -O0 -ffp-contract=off -finit-local-zero; glibc sinf).  The
fixture words are committed; the kernel runs on the active backend (CUDA, Metal or host).
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "tools" / "afwa_turb_wrf481_oracle"


def _tool():
    spec = importlib.util.spec_from_file_location("afwa_turb_columns", TOOL / "make_columns.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_fixture_columns_are_make_columns_columns():
    """The committed words are make_columns.py's columns (to numpy's cross-host exp/power round-off)."""
    tool = _tool()
    made, fixture = tool.columns(), tool.read_columns(TOOL / "fixture" / "columns.bin")
    assert set(made) == set(fixture)
    for name, value in made.items():
        scale = float(np.max(np.abs(value))) or 1.0
        np.testing.assert_allclose(fixture[name], value, rtol=2e-6, atol=1e-6 * scale, err_msg=name)


def _columns():
    return _tool().read_columns(TOOL / "fixture" / "columns.bin")


def _run(cp, cols, deformation=True):
    from woof.core.kernels import get_kernel
    nl, nc = cols["u"].shape
    dev = {name: cp.asarray(np.ascontiguousarray(value, np.float32)) for name, value in cols.items()}
    turb = cp.zeros((7, nc), dtype=cp.float32)
    planes = [cp.zeros(nc, dtype=cp.float32) for _ in range(4)]
    get_kernel("afwa_turbulence", "afwa_turbulence")(
        ((nc + 127) // 128,), (128,),
        (dev["u"], dev["v"], dev["t"], dev["p"], dev["z"], dev["ht"], dev["d11"], dev["d22"], dev["d12"],
         turb, *planes, np.int32(deformation), np.int32(nl), np.int32(nc)))
    return dict(turb=cp.asnumpy(turb), **{k: cp.asnumpy(x) for k, x in zip(
        ("llturb", "llturblgt", "llturbmdt", "llturbsvr"), planes)})


@pytest.mark.gpu
def test_turbulence_matches_wrf481_word_for_word():
    import cupy as cp
    tool = _tool()
    cols = _columns()
    nc = cols["u"].shape[1]
    oracle = tool.read_oracle(TOOL / "fixture" / "oracle.bin", nc)
    got = _run(cp, cols)
    for name, want in oracle.items():
        differ = np.flatnonzero(got[name].view("u4").ravel() != want.view("u4").ravel())
        assert differ.size == 0, (name, differ[:8], got[name].ravel()[differ[:4]], want.ravel()[differ[:4]])
    # the branches the columns are meant to reach
    assert np.count_nonzero(oracle["turb"]) > 100 and np.all(oracle["turb"][:, 8:12] == 0)
    assert np.any(oracle["llturblgt"] == 90) and np.any((oracle["llturblgt"] > 0) & (oracle["llturblgt"] < 90))
    assert np.any(oracle["llturbsvr"] == 0) and np.any(oracle["llturbmdt"] == 70)


@pytest.mark.gpu
def test_zero_deformation_flag_is_wrfs_zero_tensors():
    import cupy as cp
    cols = _columns()
    zero = dict(cols, d11=np.zeros_like(cols["d11"]), d22=np.zeros_like(cols["d22"]), d12=np.zeros_like(cols["d12"]))
    flagged = _run(cp, cols, deformation=False)
    read = _run(cp, zero, deformation=True)
    for name in flagged:
        assert np.array_equal(flagged[name].view("u4"), read[name].view("u4")), name
    assert not np.any(flagged["turb"])


def _wrf_route(cp, cols, monkeypatch, diff_opt):
    """woof.core.afwa_diagnostics on the fixture columns as a (nz, 1, nc) grid, on an output step.  The deformation
    launcher is replaced by one that writes the fixture tensors (the launch is the same kernel diff_opt 1 and 2
    mixing runs); everything after it is the route's own."""
    from types import SimpleNamespace
    from woof.core import afwa_diagnostics as afwa
    from woof.core import dycore
    nl, nc = cols["u"].shape
    launched = []

    def deform(common, d11, d22, d12, dims):
        launched.append([int(x) for x in dims[:4]])
        for name, out in (("d11", d11), ("d22", d22), ("d12", d12)):
            out[...] = cp.asarray(cols[name].reshape(nl, 1, nc))

    monkeypatch.setattr(dycore, "launch_wrf_smag_deform", deform)
    monkeypatch.setattr(dycore, "_wrf_smag_grid_args", lambda state, cfg, time_t: ["grid"])
    monkeypatch.setattr(dycore, "smag_boundary_flags", lambda cfg: (np.int32(1), np.int32(1)))
    cfg = SimpleNamespace(nz=nl, ny=1, nx=nc, mp_physics=0, moist=True, dt=12.0, output_interval_s=3600.0,
                          afwa_bad_data_check=0, afwa_diag_opt=1, afwa_turb_opt=1, diff_opt=diff_opt,
                          **{k: 0 for k in afwa.PACKAGES if k not in ("afwa_diag_opt", "afwa_turb_opt")})
    scratch = {name: cp.zeros(shape, dtype=cp.float32) for name, shape in afwa.scratch_shapes(cfg).items()}
    cube = lambda a: cp.asarray(np.ascontiguousarray(a, np.float32).reshape(nl, 1, nc))
    plane = lambda a: cp.asarray(np.ascontiguousarray(a, np.float32).reshape(1, nc))
    zero = np.zeros(nc, np.float32)
    state = SimpleNamespace(elapsed_seconds=3588.0, domain_start_offset=0.0, qv=cube(np.zeros((nl, nc))),
                            p=cube(cols["p"]), ht=plane(cols["ht"]), phb=cube(np.zeros((nl, nc))),
                            physics=SimpleNamespace(fields={k: plane(zero) for k in ("psfc", "t2", "q2", "u10", "v10")}),
                            existing_scratch=lambda name: scratch[name])
    zi = np.concatenate([cols["z"][:1], cols["z"]])
    atmosphere = dict(temperature=cube(cols["t"]), u=cube(cols["u"]), v=cube(cols["v"]),
                      z_interface=cp.asarray(zi.reshape(nl + 1, 1, nc)), rho=cube(np.ones((nl, nc))),
                      dz=cube(np.ones((nl, nc))), theta=cube(cols["t"]))
    afwa.capture_atmosphere(state, cfg, atmosphere)
    scratch["afwa_z"][...] = cube(cols["z"])     # the route's mid-level heights, as the oracle's
    afwa.update(state, cfg)
    return {name: cp.asnumpy(scratch[name]).reshape(-1 if name != "afwa_turb" else 7, nc) for name in
            ("afwa_turb", "afwa_llturb", "afwa_llturblgt", "afwa_llturbmdt", "afwa_llturbsvr")}, scratch, launched


@pytest.mark.gpu
@pytest.mark.parametrize("diff_opt", [0, 2])
def test_the_wrf_route_writes_the_oracle_words(monkeypatch, diff_opt):
    import cupy as cp
    tool = _tool()
    cols = _columns()
    nl, nc = cols["u"].shape
    got, scratch, launched = _wrf_route(cp, cols, monkeypatch, diff_opt)
    if diff_opt:
        want = tool.read_oracle(TOOL / "fixture" / "oracle.bin", nc)
        assert launched == [[nl, 1, nc, 1]]
    else:
        # WRF's diff_opt = 0: cal_deform_and_div never runs, the tensors are zero
        want = _run(cp, cols, deformation=False)
        assert launched == [] and not any(k in scratch for k in ("afwa_d11", "afwa_d22", "afwa_d12"))
    for name, key in (("afwa_turb", "turb"), ("afwa_llturb", "llturb"), ("afwa_llturblgt", "llturblgt"),
                      ("afwa_llturbmdt", "llturbmdt"), ("afwa_llturbsvr", "llturbsvr")):
        assert np.array_equal(got[name].view("u4").ravel(), want[key].view("u4").ravel()), name
    assert cp.asnumpy(scratch["afwa_tlyrbot"]).tolist() == [1500., 3000., 4600., 6100., 7600., 9100., 10700.]
    assert cp.asnumpy(scratch["afwa_tlyrtop"]).tolist() == [3000., 4600., 6100., 7600., 9100., 10700., 12700.]


def test_turb_is_opt_in_and_off_allocates_nothing():
    from types import SimpleNamespace
    from woof.afwa_config import DEFAULTS, drop_inert, validate
    from woof.core import afwa_diagnostics as afwa
    from woof.config import RunConfig
    assert RunConfig.__dataclass_fields__["afwa_turb_opt"].default == 0
    base = SimpleNamespace(nz=4, ny=2, nx=3, mp_physics=0, afwa_bad_data_check=0, diff_opt=2,
                           **{k: 0 for k in afwa.PACKAGES})
    base.afwa_diag_opt = 1
    off = afwa.scratch_shapes(base)
    assert not {"afwa_turb", "afwa_d11", "afwa_tlyrbot"} & set(off)
    base.afwa_turb_opt = 1
    on = afwa.scratch_shapes(base)
    assert on["afwa_turb"] == (7, 2, 3) and on["afwa_tlyrbot"] == (7,) and on["afwa_d12"] == (4, 2, 3)
    assert set(on) - set(off) == {*afwa.TURB_HISTORY, *afwa.TURB_WORK, "afwa_temperature", "afwa_z",
                                  "afwa_u", "afwa_v"}
    base.diff_opt = 0
    assert "afwa_d11" not in afwa.scratch_shapes(base)
    values = {"kept": 1, **DEFAULTS}
    drop_inert(values)
    assert values == {"kept": 1}
    values = {"afwa_diag_opt": 1, "afwa_turb_opt": 0}
    drop_inert(values)
    assert values == {"afwa_diag_opt": 1}
    with pytest.raises(ValueError, match="require afwa_diag_opt"):
        validate(SimpleNamespace(afwa_bad_data_check=0, output_interval_s=3600.0, moist=True, chem_sets="",
                                 mp_physics=8, **{**{k: 0 for k in DEFAULTS}, "afwa_turb_opt": 1}))


def test_the_namelist_option_is_imported_not_refused():
    from types import SimpleNamespace
    from woof.afwa_config import import_controls, UNPORTED
    assert UNPORTED == ("cloud",)

    class Section:
        def __init__(self, values):
            self.values = values

        def registry_col(self, key, max_dom, default):
            return self.values.get(key, [default] * max_dom)

        def scalar(self, key, default):
            return default

        def finish(self):
            pass

    error = lambda *args: ValueError(args)
    values = import_controls(Section({"afwa_turb_opt": [0, 1]}), 2, error)
    assert values["afwa_turb_opt"] == values["afwa_diag_opt"] == 1
    with pytest.raises(ValueError, match="ceil_min"):
        import_controls(Section({"afwa_cloud_opt": [1]}), 1, error)
