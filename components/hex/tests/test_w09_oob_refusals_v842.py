"""W09: reads upstream takes outside an allocation or before any write, refused or zeroed.

Refused (no default word changes): YSU get_pblh past the column top (bl_ysu.F90:1625,1655,1673), GF shallow
closure > 9 (module_cu_gf.mpas.F:5008-5010), RRTMG-SW aer_opt outside 0-3 (module_ra_rrtmg_sw.F:9331-9335),
sf_mynn / MYNN-SFC psi lookups at a negative index (sf_mynn.F90:2135-2228). Zeroed scratch (YSU tke_ysu(kte),
bl_ysu.F90:1279) is proven unconsumed: WOOF_SCRATCH_POISON=ff and =00 give the same words.
"""
import hashlib
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]


def _cp():
    import woof.backend  # noqa: F401  (installs the facade)
    import cupy as cp
    return cp


def _ysu(cp, shallow=False):
    sys.path.insert(0, str(Path(__file__).with_name("mpas_ysu_v842")))
    from oracle import fixtures, constants
    from woof.hex.mpasphys import ysu_v842 as ysu
    from woof.hex.mpasphys.mmm_version import PINNED
    cases = list(fixtures(ROOT / "woof/data/ysu/oracle"))
    cols, flags = [c[1] for c in cases], cases[0][2]
    nz, nmix = flags["kte"], flags["nmix"]
    state = {}
    for name in ysu.ARRAY_ARGUMENTS:
        if cols[0][name] is None:
            state[name] = None
            continue
        if shallow and name == "dz8w2d":
            for c in cols:
                c[name] = np.full_like(c[name], 1.0)
        if name in ("qmix", "qmixtnp"):
            data = np.stack([c[name].reshape(nmix, nz) for c in cols], axis=-1)
        elif name in ysu._REQUIRED_LEVEL + ysu._OUTPUT_LEVEL + ysu._OPTIONAL_LEVEL + ("p2di",):
            data = np.stack([c[name] for c in cols], axis=-1)
        else:
            data = np.concatenate([c[name] for c in cols])
        state[name] = cp.asarray(np.ascontiguousarray(data))
    v = constants()
    out = ysu.bl_ysu_run(state, v, dt=v["dt"], f_qc=bool(flags["f_qc"]), f_qi=bool(flags["f_qi"]),
                         flag_bep=False, ysu_topdown_pblmix=bool(flags["ysu_topdown_pblmix"]),
                         workspace_columns=5, device_math_header=ysu.shared_device_math_header(),
                         mmm_version=PINNED)
    return {k: hashlib.sha256(np.ascontiguousarray(cp.asnumpy(a)).tobytes()).hexdigest()
            for k, a in sorted(out.items()) if a is not None}


def _poisoned(monkeypatch, byte, run):
    from woof.backend import scratch
    monkeypatch.setenv("WOOF_SCRATCH_POISON", byte)
    scratch._reset_caches()
    try:
        return run()
    finally:
        monkeypatch.delenv("WOOF_SCRATCH_POISON")
        scratch._reset_caches()


def test_ysu_tke_top_word_is_unconsumed_scratch(monkeypatch):
    if not (ROOT / "woof/data/ysu/oracle").is_dir():
        pytest.skip("YSU oracle deck absent")
    cp = _cp()
    ff = _poisoned(monkeypatch, "ff", lambda: _ysu(cp))
    zero = _poisoned(monkeypatch, "00", lambda: _ysu(cp))
    assert ff == zero


def test_ysu_column_below_500m_is_refused():
    if not (ROOT / "woof/data/ysu/oracle").is_dir():
        pytest.skip("YSU oracle deck absent")
    from woof.hex.errors import UndefinedReadRefusal
    with pytest.raises(UndefinedReadRefusal, match=r"bl_ysu.F90:1625"):
        _ysu(_cp(), shallow=True)


def test_gf_shallow_closure_past_xff_shal_is_refused():
    cp = _cp()
    from woof.hex.errors import ConfigurationRefusal
    from woof.hex.mpasphys.gf_mpas_v842 import launch_columns
    levels = cp.zeros((1, 15, 4), cp.float32)
    surface = cp.zeros((1, 8), cp.float32)
    kpbl = cp.ones(1, cp.int32)
    with pytest.raises(ConfigurationRefusal, match="xff_shal"):
        launch_columns(levels, surface, kpbl, control=(1, 0, 10, 1), constants=(2.5e6, 1004.5, 9.81, 461.6))


def test_rrtmg_sw_unknown_aer_opt_is_refused():
    from woof.hex.errors import ConfigurationRefusal
    from woof.hex.mpasphys.rrtmg_sw_v842 import MPASShortwave
    import inspect
    method = MPASShortwave.rrtmg_sw_batched_device
    names = [n for n, p in inspect.signature(method).parameters.items()
             if p.default is inspect.Parameter.empty][1:]
    args = dict.fromkeys(names, 1)
    args["dyofyr"] = 0
    with pytest.raises(ConfigurationRefusal, match="aer_opt"):
        method(SimpleNamespace(cp=np), **args, aer_opt=4)


@pytest.mark.parametrize("z, flagged", [(-1.0, 1), (-0.005, 0), (0.5, 0)])
def test_sf_mynn_negative_psi_index_sets_the_refusal_word(z, flagged):
    cp = _cp()
    from cupy.cuda import function
    from woof.backend import compilation_target
    from woof.hex import numerics
    from woof.hex.cuda_backend.aot import direct_image
    from woof.hex.mpasphys import sf_mynn_v842 as sf
    source = sf._cuda_source() + (
        '\nextern "C" __global__ void w09_probe(float z, float* out) '
        '{ out[0] = m_psim_stable(z, 0); out[1] = m_psih_stable(z, 0); }\n')
    module = function.Module()
    module.load(direct_image(source, numerics.options(sf.CUDA_OPTIONS), compilation_target(0, xp=cp)))
    module.get_function("sf_mynn_tables")((1,), (1,), ())
    from woof.hex.mpasphys.deferred_checks_v842 import device_global
    status = device_global(module, "w09_nzol_status", cp.int32)
    status.fill(0)
    out = cp.zeros(2, cp.float32)
    module.get_function("w09_probe")((1,), (1,), (np.float32(z), out))
    assert int(status.get()[0]) == flagged


def test_mynn_sfc_v610_guard_replaces_the_unstable_refusal():
    from woof.hex.mpasphys.rrfs import sf_mynnsfc_v600 as v600, sf_mynnsfc_v610 as v610
    assert v600.SOURCE.count("if (nzol < 0) w09_nzol_status = 1;") == 12
    assert v610.SOURCE.count("if (nzol < 0) w09_nzol_status = 1;") == 6
    assert v610.SOURCE.count("(nzol>=0)&&") == 6
