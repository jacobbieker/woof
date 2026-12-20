# SPDX-License-Identifier: Apache-2.0
"""RRFS RUC reads the SPP-LSM pattern in correct mode only (&spp config_spp_lsm, WRF V3.9.1's hydraulic operator).

RUC 8c9f1a8 copies pattern_spp_lsm into rstoch and never reads it.  THE BREAKAGE THESE TESTS PREVENT: the operator
leaking into exact mode or the spp-off source (exact is the pinned fork word for word), an operator that is not the
WRF route's (woof.core.ruc_spp: field_sf = hydro*p, hydro*(1+p), FP32 round-to-nearest), or a soil-moisture solve
that does not take the perturbed conductivity."""
import hashlib

import numpy as np
import pytest

from woof.core import ruc_spp as core_spp
from woof.hex.mpasphys import spp_v842 as mpspp
from woof.hex.mpasphys.rrfs import ruc_lsm_8c9f1a8 as ruc
from woof.hex.mpasphys.rrfs.driver_rrfs import route_namelist as resolve_namelist

#: sha256 of CUDA_SOURCE on main before the extension (exact mode's source must not move).
EXACT_SOURCE_SHA256 = "cd18d3e4c0e7d6564c034c54dfa95bb96b5136aef940ffbb7bad4ae928376700"
NZS = 9


def deck(spp=None):
    text = "&physics\n config_physics_suite='hrrrv5'\n/\n"
    if spp is not None:
        text += "&spp\n" + "".join(f" {k}={'.true.' if v else '.false.'}\n" for k, v in spp.items()) + "/\n"
    return text


def test_exact_source_unchanged_and_operator_is_one_insert():
    assert hashlib.sha256(ruc.CUDA_SOURCE.encode()).hexdigest() == EXACT_SOURCE_SHA256
    src = ruc.spp_lsm_source()
    assert src.replace(ruc._SPP_LSM_TEXT, ruc._SPP_LSM_ANCHOR) == ruc.CUDA_SOURCE
    assert src.count("fieldcol_sf(k) = __fmul_rn(hydro(k), rstochcol(k));") == 1
    assert src.count("hydro(k) = __fmul_rn(hydro(k), __fadd_rn(1.f, rstochcol(k)));") == 1
    assert "rstochcol(k)" not in ruc.CUDA_SOURCE
    assert ruc.SPP_LSM_OPERATOR_ID == core_spp.OPERATOR_ID == mpspp.RUC_SPP_OPERATOR
    fast = ruc.fast_cuda_source(True)
    assert fast.count("hydro(k) = ruc_fmul(hydro(k), ruc_fadd(1.f, rstochcol(k)));") == 1
    assert "rstochcol(k)" not in ruc.fast_cuda_source()


def test_correct_mode_takes_config_spp_lsm_exact_mode_refuses_it():
    config = resolve_namelist(deck(dict(config_spp_lsm=True)), physics_mode="correct")
    assert config.spp.schemes == ("lsm",)
    assert config.receipt()["spp"] == {"schemes": ["lsm"]}
    with pytest.raises(ValueError, match="correct-mode extension"):
        resolve_namelist(deck(dict(config_spp_lsm=True)), physics_mode="exact")
    for text in (deck(), deck(dict(config_spp_lsm=False))):
        for mode in ("correct", "exact"):
            assert resolve_namelist(text, physics_mode=mode).spp is None
    assert "spp" not in resolve_namelist(deck(), physics_mode="correct").receipt()
    with pytest.raises(ValueError, match="not available on the RRFS fork route"):
        resolve_namelist(deck(dict(config_spp_pbl=True)), physics_mode="correct")
    with pytest.raises(ValueError, match="land_surface slot on hex-cuda"):
        resolve_namelist(deck(dict(config_spp_lsm=True)) + "&hex_mpasphys\n config_lsm_backend='native-cpu'\n/\n",
                         physics_mode="correct")


def test_door_override_lands_in_the_group():
    from types import SimpleNamespace
    from woof.hex.mpasphys.forecast_v842 import native_route
    arguments = SimpleNamespace(physics_namelist=None, physics_suite="hrrrv5", physics=["config_spp_lsm=true"])
    config, text = native_route(arguments, default_mode="correct")
    assert config.spp.schemes == ("lsm",) and "&spp" in text
    with pytest.raises(ValueError, match="correct-mode extension"):
        native_route(arguments, default_mode="exact")


def test_native_library_route_refuses_the_pattern():
    from types import SimpleNamespace
    from woof.hex.mpasphys.rrfs import resident_ruc_rrfs as slot
    provider = SimpleNamespace(session=SimpleNamespace(spp=SimpleNamespace(options=mpspp.SppOptions(("lsm",)))))
    assert slot.spp_lsm(provider) is provider.session.spp
    assert slot.spp_lsm(SimpleNamespace(session=SimpleNamespace(spp=None))) is None
    with pytest.raises(ValueError, match="resident RUC land slot"):
        slot._require_resident_spp(provider)


# ---------------------------------------------------------------- device: land_soilprop + land_soilmoist
PROBE = r'''
RUCDEV FArray<float> probe_col(float *p, int n) { FArray<float> a{p,1,1,1,1,0,0,n,1,1}; return a; }
extern "C" __global__ void ruc_spp_lsm_probe(float *tables, float *work, int *err, float *in, float *out,
                                             int spp, int override_hydro) {
 if (blockIdx.x || threadIdx.x) return;
 const int nzs = 9, nddzs = 2 * (nzs - 2);
 Tables tb(tables);
 Arena arena{work, 0, 1, err};
 float *q = in;
 FArray<float> fwsat = probe_col(q, nzs); q += nzs;
 FArray<float> lwsat = probe_col(q, nzs); q += nzs;
 FArray<float> tav = probe_col(q, nzs); q += nzs;
 FArray<float> keepfr = probe_col(q, nzs); q += nzs;
 FArray<float> soilmois = probe_col(q, nzs); q += nzs;
 FArray<float> soiliqw = probe_col(q, nzs); q += nzs;
 FArray<float> soilice = probe_col(q, nzs); q += nzs;
 FArray<float> soilmoism = probe_col(q, nzs); q += nzs;
 FArray<float> soiliqwm = probe_col(q, nzs); q += nzs;
 FArray<float> soilicem = probe_col(q, nzs); q += nzs;
 FArray<float> rstoch = probe_col(q, nzs); q += nzs;
 FArray<float> transp = probe_col(q, nzs); q += nzs;
 FArray<float> zsmain = probe_col(q, nzs); q += nzs;
 FArray<float> zshalf = probe_col(q, nzs); q += nzs;
 FArray<float> dtdzs2 = probe_col(q, nzs); q += nzs;
 FArray<float> hydro_in = probe_col(q, nzs); q += nzs;
 FArray<float> dtdzs = probe_col(q, nddzs);
 float *o = out;
 FArray<float> hydro = probe_col(o, nzs); o += nzs;
 FArray<float> field_sf = probe_col(o, nzs); o += nzs;
 FArray<float> diffu = probe_col(o, nzs); o += nzs;
 FArray<float> thdif = probe_col(o, nzs); o += nzs;
 FArray<float> cap = probe_col(o, nzs); o += nzs;
 float ci = 2.106e6f;
 const float qmin = 0.066f, dqm = 0.373f, psis = 0.355f, bclh = 5.25f, ksat = 3.38e-5f, riw = 0.9f;
 land_soilprop(tb, arena, spp, rstoch, field_sf, nzs, fwsat, lwsat, tav, keepfr, soilmois, soiliqw, soilice,
               soilmoism, soiliqwm, soilicem, 1, 0.4f, 2.0e6f, dqm, qmin, psis, bclh, ksat, riw, 3.335e5f,
               1004.5f, 9.81f, 4.183e6f, ci, 7.7f, 2.2f, 0.57f, thdif, diffu, hydro, cap);
 if (override_hydro) for (int k = 1; k <= nzs; ++k) hydro(k) = hydro_in(k);
 float infmax = 0.f, mavail = 0.f, runoff = 0.f, runoff2 = 0.f, infiltrp = 0.f;
 land_soilmoist(tb, arena, 60.f, nzs, nddzs, dtdzs, dtdzs2, riw, zsmain, zshalf, diffu, hydro, 0.012f, 0.012f,
                0.f, 0.f, 0.009f, 2.e-4f, 0.02f, transp, 0.f, 0.f, 0.f, soilice, 0.5f, 0.f, 0.5f, 1, dqm, qmin,
                0.3f, ksat, 1.2e-3f, infmax, soilmois, soiliqw, mavail, runoff, runoff2, infiltrp);
 for (int k = 1; k <= nzs; ++k) { o[k - 1] = soilmois(k); o[nzs + k - 1] = soiliqw(k); }
 o[2 * nzs] = runoff; o[2 * nzs + 1] = runoff2; o[2 * nzs + 2] = infiltrp; o[2 * nzs + 3] = mavail;
}
'''
OUT_WORDS = 5 * NZS + 2 * NZS + 4


def _column():
    f = np.float32
    zs = np.asarray([0, .01, .04, .1, .3, .6, 1., 1.6, 3.], f)
    zshalf = np.zeros(NZS, f)
    zshalf[1:] = f(.5) * (zs[:-1] + zs[1:])
    dtdzs, dtdzs2 = np.zeros(2 * (NZS - 2), f), np.zeros(NZS, f)
    for k in range(2, NZS):
        x = f(f(60.) / f(2.)) / (zshalf[k] - zshalf[k - 1])
        dtdzs[2 * k - 4] = x / (zs[k - 1] - zs[k - 2])
        dtdzs2[k - 2] = x
        dtdzs[2 * k - 3] = x / (zs[k] - zs[k - 1])
    sm = np.linspace(.22, .32, NZS).astype(f)
    zero = np.zeros(NZS, f)
    parts = dict(fwsat=zero, lwsat=sm + f(.066), tav=np.full(NZS, 285., f), keepfr=zero, soilmois=sm, soiliqw=sm,
                 soilice=zero, soilmoism=sm, soiliqwm=sm, soilicem=zero, rstoch=zero,
                 transp=np.full(NZS, 1e-8, f), zsmain=zs, zshalf=zshalf, dtdzs2=dtdzs2, hydro_in=zero)
    return parts, dtdzs


def _pack(parts, dtdzs):
    return np.concatenate([*parts.values(), dtdzs]).astype(np.float32)


@pytest.fixture(scope="module")
def probe():
    cp = pytest.importorskip("cupy")
    try:
        cp.cuda.runtime.getDeviceCount()
    except Exception:
        pytest.skip("no GPU device")
    from cupy.cuda import compiler
    from woof.backend import compilation_target
    from woof.hex import numerics

    def build(source):
        binary, _ = compiler.compile_using_nvrtc(
            ruc.shared_math_source() + source + PROBE,
            options=numerics.options(ruc.CUDA_OPTIONS, keep_ftz=True),
            arch=compilation_target(cp.cuda.Device().id, xp=cp), cache_in_memory=True)
        module = cp.cuda.function.Module()
        module.load(binary)
        return module.get_function("ruc_spp_lsm_probe")

    kernels = {"exact": build(ruc.CUDA_SOURCE), "correct": build(ruc.spp_lsm_source())}

    def run(source, spp, pattern, hydro=None):
        parts, dtdzs = _column()
        parts["rstoch"] = np.asarray(pattern, np.float32)
        if hydro is not None:
            parts["hydro_in"] = np.asarray(hydro, np.float32)
        inp = cp.asarray(_pack(parts, dtdzs))
        out = cp.zeros(OUT_WORDS, cp.float32)
        tables = cp.zeros(ruc.TABLE_WORDS, cp.float32)
        work = cp.zeros(4096, cp.float32)
        err = cp.zeros(1, cp.int32)
        kernels[source]((1,), (1,), (tables, work, err, inp, out, np.int32(spp), np.int32(hydro is not None)))
        o = cp.asnumpy(out)
        assert int(cp.asnumpy(err)[0]) == 0
        return dict(hydro=o[:NZS], field_sf=o[NZS:2 * NZS], soilmois=o[5 * NZS:6 * NZS],
                    soiliqw=o[6 * NZS:7 * NZS], tail=o[7 * NZS:])
    return run


def _words(a):
    return np.asarray(a, np.float32).view(np.uint32)


PATTERN = np.linspace(-.6, .8, NZS).astype(np.float32)
ZERO = np.zeros(NZS, np.float32)


@pytest.mark.gpu
def test_correct_mode_applies_the_wrf_operator_and_soil_moisture_takes_it(probe):
    plain = probe("exact", 0, ZERO)
    assert np.all(plain["hydro"] > 0) and np.all(np.isfinite(plain["soilmois"]))
    on = probe("correct", 1, PATTERN)
    hydro, field_sf = plain["hydro"].copy(), np.zeros(NZS, np.float32)
    core_spp.hydraulic_spp(hydro, PATTERN.copy(), field_sf)
    np.testing.assert_array_equal(_words(on["hydro"]), _words(hydro))
    np.testing.assert_array_equal(_words(on["field_sf"]), _words(field_sf))
    assert not np.array_equal(_words(on["soilmois"]), _words(plain["soilmois"]))
    # The exact solve handed the WRF-perturbed conductivity by hand gives the same words.
    by_hand = probe("exact", 0, ZERO, hydro=hydro)
    for key in ("soilmois", "soiliqw", "tail"):
        np.testing.assert_array_equal(_words(on[key]), _words(by_hand[key]))


@pytest.mark.gpu
def test_spp_off_and_exact_mode_keep_the_pinned_words(probe):
    plain = probe("exact", 0, ZERO)
    for result in (probe("correct", 0, PATTERN), probe("exact", 1, PATTERN), probe("correct", 1, ZERO)):
        for key in ("hydro", "soilmois", "soiliqw", "tail"):
            np.testing.assert_array_equal(_words(result[key]), _words(plain[key]))
