"""E3SM v3.2.0's atmosphere-ocean flux: cases, stream, GPU run.

``tools/e3sm_coupler_oracle/run_flux_atmocn.F90`` drives E3SM v3.2.0's
``seq_flux_init_mct`` (the mask) and ``seq_flux_atmocn_mct`` (cut verbatim
out of ``driver-mct/main/seq_flux_mct.F90``) over ``shr_flux_mod`` (compiled
verbatim) and the pinned MCT on one task, built with gfortran -O0
-ffp-contract=off. Each case is one process and one call: the switches, the
flux grid's domain and fractions, a2x, o2x and xao. The oracle writes xao
after the call.

The cases reach: the explicit and implicit stress, gustiness and the
cold-air outbreak scaling, each alone and together; the iteration's count
(E3SM's -1, 1, a convergence tolerance that stops points early); the
minimum wind; dead models; the mask (the domain's, at 0.5; no ocean or ice,
+0 and -0), ``emask`` (a density of 0, one between the single-precision
``1.0e-12`` E3SM compares with and a double 1e-12, an ocean below 1 K and
at 1 K); calm points (the 0.01 floor), stable, unstable and neutral air,
|z/L| clamped at 10, ``zbot`` at the reference height; and E3SM and MCT
stopping (no iteration, with a tolerance of 1 or none allowed; the sizes; a
missing field; an unknown scheme; the diurnal cycle with the UA scheme).
"""
from __future__ import annotations

import hashlib
import re
import struct
from pathlib import Path

import numpy as np

from woof.verify.e3sm_ocean_merge_oracle import word_mismatches  # noqa: F401

FIXTURE_DIR = Path(__file__).resolve().parents[2] / "tests" / "data" / "oracles" / "e3sm_flux_atmocn"

DOM_COORDS = ("lat", "lon", "hgt")
DOM_OTHER = ("area", "aream", "mask", "frac")
FR_FIELDS = ("afrac", "ifrac", "ofrac", "ifrad", "ofrad")
A2X_FIELDS = ("Sa_topo", "Sa_z", "Sa_u", "Sa_v", "Sa_tbot", "Sa_ptem", "Sa_shum", "Sa_pbot", "Sa_dens", "Sa_pslv",
              "Sa_wsresp", "Sa_tau_est", "Sa_ugust", "Faxa_lwdn", "Faxa_rainc", "Faxa_rainl", "Faxa_snowc",
              "Faxa_snowl")
O2X_FIELDS = ("So_t", "So_s", "So_u", "So_v", "So_dhdx", "So_fswpen", "So_bldepth")
XAO_FIELDS = ("So_tref", "So_qref", "So_ssq", "So_re", "So_u10", "So_u10withgusts", "So_duu10n", "So_ustar",
              "Faox_taux", "Faox_tauy", "Faox_lat", "Faox_sen", "Faox_evap", "Faox_lwup", "Faox_swup", "Faox_swdn",
              "So_fswpen", "So_warm_diurn", "So_salt_diurn", "So_speed_diurn", "So_regime_diurn", "So_tskin_diurn",
              "So_tskin_day_diurn", "So_tskin_night_diurn", "So_cskin_diurn", "So_cskin_night_diurn",
              "So_tbulk_diurn", "So_warmmax_diurn", "So_windmax_diurn", "So_qsolavg_diurn", "So_windavg_diurn",
              "So_warmmaxinc_diurn", "So_windmaxinc_diurn", "So_qsolinc_diurn", "So_windinc_diurn", "So_ninc_diurn")
#: float32(1.0e-12) widened, the density E3SM's emask compares with, and a value just above it
DENS_LIMIT = float(np.float32(1.0e-12))
DENS_BETWEEN = 9.999999999e-13


def _spec(name, *, seed, n=96, dead=False, implicit=False, gust=False, coldair=False, maxit=-1, tol=0.0,
          minwind=0.5, scheme=0, diurnal=False, aborts=False, n_a2x=None, drop=(), cycle=None, dense=False,
          nan=None):
    """``cycle``: the diurnal cycle's call, ``(tod, dt, read_restart, ocn_prognostic)``,
    with its state in xao and longitudes over the day (``diurnal`` without it: E3SM's
    first call at tod 0, dt 1800, inputs as the other cases'). ``dense``: point 51's
    density 1.2, and point 41 (calm, its tbot 30 K over its potential temperature)
    moving 0.5 m/s over the ocean with tbot 1 K under it: COARE's u* is NaN at both, and a
    NaN's bits are the machine's. ``nan``: an a2x or o2x field NaN at point 10."""
    spec = dict(name=name, seed=seed, n=n, dead=dead, implicit=implicit, gust=gust, coldair=coldair, maxit=maxit,
                tol=tol, minwind=minwind, scheme=scheme, diurnal=diurnal or cycle is not None, aborts=aborts,
                n_a2x=n if n_a2x is None else n_a2x, drop=tuple(drop))
    if cycle is not None:
        spec["cycle"] = tuple(int(v) for v in cycle)
    if dense:
        spec["dense"] = True
    if nan:
        spec["nan"] = nan
    return spec


SPECS = (
    _spec("explicit_default", seed=1),
    _spec("implicit_stress", seed=2, implicit=True, tol=0.01),
    _spec("gustiness", seed=3, gust=True),
    _spec("coldair_outbreak", seed=4, coldair=True),
    _spec("implicit_gust_coldair", seed=5, implicit=True, gust=True, coldair=True, tol=0.01),
    _spec("converges_early", seed=6, tol=1.0e-3, maxit=10),
    _spec("dead_models", seed=7, dead=True),
    _spec("dead_implicit_gust", seed=8, dead=True, implicit=True, gust=True),
    _spec("high_minwind", seed=9, minwind=4.0, maxit=3),
    _spec("one_iteration", seed=10, maxit=1),
    _spec("abort_no_iteration", seed=11, maxit=0, aborts=True),
    _spec("abort_tolerance_one", seed=12, tol=1.0, aborts=True),
    _spec("abort_sizes", seed=13, n_a2x=95, aborts=True),
    _spec("abort_a2x_without_pslv", seed=14, drop=("a2x:Sa_pslv",), aborts=True),
    _spec("abort_gust_without_ugust", seed=15, gust=True, drop=("a2x:Sa_ugust",), aborts=True),
    _spec("abort_xao_without_ninc", seed=16, drop=("xao:So_ninc_diurn",), aborts=True),
    _spec("abort_scheme_3", seed=17, scheme=3, aborts=True),
    _spec("abort_diurnal_ua", seed=18, scheme=2, diurnal=True, aborts=True),
    # COARE (ocn_surface_flux_scheme 1); E3SM segfaults with the explicit stress (refused)
    _spec("coare_implicit", seed=19, scheme=1, implicit=True, tol=0.01, dense=True),
    _spec("coare_implicit_coldair_gust", seed=20, scheme=1, implicit=True, coldair=True, gust=True, dense=True),
    _spec("coare_dead_implicit", seed=21, scheme=1, dead=True, implicit=True),
    # UA (2); with the implicit stress its vscl is read unset (refused)
    _spec("ua_explicit", seed=24, scheme=2),
    _spec("ua_coldair_gust", seed=25, scheme=2, coldair=True, gust=True),
    _spec("ua_dead", seed=26, scheme=2, dead=True),
    # the diurnal cycle (flux_diurnal); scheme 0 with the implicit stress reads vscl unset (refused)
    _spec("diurnal_cold_start", seed=28, cycle=(0, 1800, 0, 1)),
    _spec("diurnal_restart", seed=29, cycle=(43200, 1800, 1, 1)),
    _spec("diurnal_restart_coldair", seed=30, coldair=True, minwind=2.0, cycle=(48600, 1800, 1, 1)),
    _spec("diurnal_daily", seed=31, cycle=(3600, 86400, 1, 1)),
    _spec("diurnal_not_prognostic", seed=32, cycle=(5400, 1800, 1, 0)),
    _spec("diurnal_converges", seed=33, tol=1.0e-3, maxit=10, cycle=(600, 1800, 1, 1)),
    _spec("diurnal_one_iteration", seed=34, maxit=0, cycle=(84000, 1800, 1, 1)),
    _spec("diurnal_dead", seed=35, dead=True, cycle=(0, 1800, 0, 1)),
    _spec("diurnal_coare_implicit", seed=36, scheme=1, implicit=True, dense=True, cycle=(30000, 1800, 1, 1)),
    _spec("diurnal_coare_cold_start", seed=37, scheme=1, implicit=True, coldair=True, dense=True,
          cycle=(0, 1800, 0, 1)),
    _spec("abort_diurnal_coare_nan", seed=38, scheme=1, implicit=True, aborts=True, cycle=(30000, 1800, 1, 1)),
    _spec("abort_diurnal_tolerance_one", seed=39, tol=1.0, aborts=True, cycle=(0, 1800, 1, 1)),
    _spec("abort_diurnal_scheme_3", seed=40, scheme=3, aborts=True, cycle=(0, 1800, 1, 1)),
    # scheme 0's MAX and MIN on a NaN, where the compiled Fortran gives another operand than the port's
    # earlier order (exact mode only): MAX(minwind, vmag) keeps vmag (a NaN minimum wind: finite words; a
    # NaN wind: E3SM stops), MIN(abs(hol), 10.0) gives 10.0 (a NaN humidity or height) and
    # MAX(1.0 + ..., 1.e-3) gives 1.e-3 (a NaN height)
    _spec("tie_nan_minwind", seed=41, minwind=float("nan")),
    _spec("tie_nan_minwind_implicit_gust", seed=42, minwind=float("nan"), implicit=True, gust=True, tol=0.01),
    _spec("abort_tie_nan_wind", seed=43, nan="Sa_u", aborts=True),
    _spec("tie_nan_humidity", seed=44, nan="Sa_shum"),
    _spec("tie_nan_height", seed=45, nan="Sa_z"),
    _spec("tie_nan_sst", seed=46, nan="So_t"),
)
#: the cases that tell the two MAX/MIN orders apart: exact mode's words alone
TIE_CASES = ("tie_nan_minwind", "tie_nan_minwind_implicit_gust", "abort_tie_nan_wind", "tie_nan_humidity",
             "tie_nan_height", "tie_nan_sst")


def _uniform(rng, low: float, high: float, n) -> np.ndarray:
    return (rng.random(n) * (high - low)) + low


def _fields(spec, key, base):
    drop = {d.split(":", 1)[1] for d in spec["drop"] if d.startswith(key + ":")}
    return tuple(f for f in base if f not in drop)


def _build(spec) -> dict:
    rng = np.random.default_rng(2000 + spec["seed"])
    n, na = spec["n"], spec["n_a2x"]
    dom_fields = DOM_COORDS + DOM_OTHER
    dom = _uniform(rng, -1.0, 1.0, (n, len(dom_fields)))
    dom[:, dom_fields.index("mask")] = 1.0
    dom[[3, 17], dom_fields.index("mask")] = 0.0
    dom[21, dom_fields.index("mask")] = 0.5        # kept: the mask is 0 below 0.5
    dom[22, dom_fields.index("mask")] = 0.4999     # dropped
    fr = np.column_stack([_uniform(rng, 0.0, 1.0, n), _uniform(rng, 0.0, 0.5, n), _uniform(rng, 0.0, 0.5, n),
                          _uniform(rng, 0.0, 1.0, n), _uniform(rng, 0.0, 1.0, n)])
    fr[[5, 30], 1] = 0.0
    fr[[5, 30], 2] = 0.0                           # land: no ocean, no ice
    fr[31, 1], fr[31, 2] = -0.0, 0.0               # +0 + -0: dropped
    fr[32, 1], fr[32, 2] = 0.0, 1.0e-300           # kept
    a = {f: np.zeros(na) for f in A2X_FIELDS}
    a["Sa_topo"] = _uniform(rng, 0.0, 10.0, na)
    a["Sa_z"] = _uniform(rng, 5.0, 60.0, na)
    a["Sa_u"] = _uniform(rng, -15.0, 15.0, na)
    a["Sa_v"] = _uniform(rng, -15.0, 15.0, na)
    a["Sa_ptem"] = _uniform(rng, 255.0, 310.0, na)
    a["Sa_shum"] = _uniform(rng, 1.0e-4, 2.0e-2, na)
    a["Sa_pbot"] = _uniform(rng, 9.5e4, 1.03e5, na)
    a["Sa_dens"] = _uniform(rng, 1.0, 1.35, na)
    a["Sa_pslv"] = _uniform(rng, 9.6e4, 1.04e5, na)
    a["Sa_wsresp"] = _uniform(rng, 0.0, 3.0, na)
    a["Sa_tau_est"] = _uniform(rng, 0.0, 0.6, na)
    a["Sa_ugust"] = _uniform(rng, 0.0, 4.0, na)
    for f in ("Faxa_lwdn", "Faxa_rainc", "Faxa_rainl", "Faxa_snowc", "Faxa_snowl"):
        a[f] = _uniform(rng, 0.0, 1.0, na)
    o = {f: np.zeros(n) for f in O2X_FIELDS}
    o["So_t"] = _uniform(rng, 271.0, 305.0, n)
    o["So_s"] = _uniform(rng, 30.0, 37.0, n)
    o["So_u"] = _uniform(rng, -1.0, 1.0, n)
    o["So_v"] = _uniform(rng, -1.0, 1.0, n)
    o["So_dhdx"] = _uniform(rng, -1.0, 1.0, n)
    o["So_fswpen"] = _uniform(rng, 0.0, 1.0, n)
    o["So_bldepth"] = _uniform(rng, 5.0, 50.0, n)
    m = min(n, na)
    # the atmosphere's temperature: a few kelvin under its potential temperature,
    # and cold air over warm water (tbot - ts below -10) at every fifth point
    a["Sa_tbot"][:m] = a["Sa_ptem"][:m] - _uniform(rng, 0.0, 3.0, m)
    cold = np.arange(0, m, 5)
    a["Sa_tbot"][cold] = o["So_t"][cold] - _uniform(rng, 10.5, 25.0, cold.size)
    # calm: the atmosphere moves with the ocean (wind0 is the 0.01 floor), with strong stability
    for k, d in ((40, 12.0), (41, -12.0), (42, 0.0)):
        a["Sa_u"][k], a["Sa_v"][k] = o["So_u"][k], o["So_v"][k]
        a["Sa_ptem"][k] = o["So_t"][k] + d          # 42: neutral, delt exactly 0
    a["Sa_u"][43], a["Sa_v"][43] = o["So_u"][43] + 1.0e-3, o["So_v"][43]
    a["Sa_ptem"][44] = o["So_t"][44]
    a["Sa_z"][45] = 10.0                            # zbot at the reference height: alz = 0
    a["Sa_dens"][50] = 0.0                          # emask drops it
    a["Sa_dens"][51] = DENS_BETWEEN                 # kept: above float32(1e-12), below 1e-12
    o["So_t"][52] = 0.5                             # emask drops it
    o["So_t"][53] = 1.0                             # kept
    a["Sa_wsresp"][[60, 61]] = (0.0, 40.0)          # no response; the 0.99 * wind0 cap
    a["Sa_tau_est"][61] = 0.0
    a["Sa_ugust"][62] = 0.0
    xao = _uniform(rng, -5.0, 5.0, (n, len(XAO_FIELDS)))
    if "cycle" in spec:
        _cycle_state(rng, spec, dom, dom_fields, xao)
    if spec.get("dense"):
        a["Sa_dens"][51] = 1.2
        a["Sa_u"][41] = a["Sa_u"][41] + 0.5
        a["Sa_tbot"][41] = a["Sa_ptem"][41] - 1.0
    if spec.get("nan"):
        (a if spec["nan"] in a else o)[spec["nan"]][10] = np.nan
    a2x_fields = _fields(spec, "a2x", A2X_FIELDS)
    xao_fields = _fields(spec, "xao", XAO_FIELDS)
    a2x = np.column_stack([a[f] for f in a2x_fields])
    o2x = np.column_stack([o[f] for f in O2X_FIELDS])
    xao = np.ascontiguousarray(xao[:, [XAO_FIELDS.index(f) for f in xao_fields]])
    return dict(name=spec["name"], spec=spec, aborts=spec["aborts"], dom_fields=dom_fields, dom=dom, fractions=fr,
                a2x_fields=a2x_fields, a2x=a2x, o2x_fields=O2X_FIELDS, o2x=o2x, xao_fields=xao_fields, xao=xao)


#: the diurnal state's ranges in xao (a restart's), each field's (low, high)
_DIURNAL_RANGES = {"So_warm_diurn": (0.0, 2.0), "So_salt_diurn": (-0.05, 0.05), "So_speed_diurn": (0.0, 0.05),
                   "So_tskin_diurn": (271.0, 305.0), "So_tskin_day_diurn": (271.0, 305.0),
                   "So_tskin_night_diurn": (271.0, 305.0), "So_cskin_diurn": (-0.5, 0.0),
                   "So_cskin_night_diurn": (-0.5, 0.0), "So_tbulk_diurn": (271.0, 305.0),
                   "So_warmmax_diurn": (0.0, 2.0), "So_windmax_diurn": (0.0, 20.0),
                   "So_qsolavg_diurn": (0.0, 400.0), "So_windavg_diurn": (0.0, 15.0),
                   "So_warmmaxinc_diurn": (0.0, 2.0), "So_windmaxinc_diurn": (0.0, 20.0),
                   "So_qsolinc_diurn": (0.0, 9000.0), "So_windinc_diurn": (0.0, 300.0),
                   "Faox_swdn": (0.0, 1000.0), "Faox_swup": (-80.0, 0.0)}


def _cycle_state(rng, spec, dom, dom_fields, xao) -> None:
    """The diurnal cycle's inputs: longitudes over the day, with points 70-79 in
    the call's windows (midnight, 1:30 pm, 1:30 am; a negative local second;
    the day's last step), and a restart's state in xao."""
    n = spec["n"]
    tod, dt = spec["cycle"][:2]
    lon = dom_fields.index("lon")
    dom[:, lon] = _uniform(rng, -180.0, 360.0, n)
    for k, local in zip(range(70, 76), (0, 48600, 5400, 86400 - dt // 2, 900, 47000)):
        # local second = mod(tod + ceiling(lon / 360 * 86400), 86400) a little into the window
        dom[k, lon] = ((local + 300 - tod) % 86400) / 86400.0 * 360.0
    dom[76, lon] = -((tod + 600) / 86400.0 * 360.0)      # a negative local second: no window
    for f, (low, high) in _DIURNAL_RANGES.items():
        xao[:, XAO_FIELDS.index(f)] = _uniform(rng, low, high, n)
    xao[:, XAO_FIELDS.index("So_regime_diurn")] = rng.integers(0, 5, n).astype(np.float64)
    xao[:, XAO_FIELDS.index("So_ninc_diurn")] = rng.integers(0, 48, n).astype(np.float64)
    xao[[77, 78], XAO_FIELDS.index("Faox_swdn")] = 0.0   # night: no sun
    xao[[77, 78], XAO_FIELDS.index("Faox_swup")] = 0.0


def cases() -> list[dict]:
    return [_build(s) for s in SPECS]


def input_bytes(case: dict) -> bytes:
    s = case["spec"]
    diurnal = 2 if "cycle" in s else int(s["diurnal"])
    out = [struct.pack("<11i", int(s["dead"]), int(s["implicit"]), int(s["gust"]), int(s["coldair"]), s["maxit"],
                       s["scheme"], diurnal, 0, s["n"], s["n_a2x"], s["n"]),
           struct.pack("<2d", s["tol"], s["minwind"])]
    lists = (DOM_OTHER, FR_FIELDS, case["a2x_fields"], case["o2x_fields"], case["xao_fields"])
    arrays = (case["dom"], case["fractions"], case["a2x"], case["o2x"], case["xao"])
    for names, a in zip(lists, arrays):
        text = ":".join(names).encode()
        out.append(struct.pack("<i", len(text)) + text)
        out.append(np.ascontiguousarray(a, dtype="<f8").tobytes())
    if "cycle" in s:
        out.append(struct.pack("<4i", *s["cycle"]))
    return b"".join(out)


def input_digest(case: dict) -> str:
    return hashlib.sha256(input_bytes(case)).hexdigest()


def read_outputs(raw: bytes, case: dict) -> dict[str, np.ndarray]:
    n, nf = case["spec"]["n"], len(case["xao_fields"])
    if len(raw) != 8 * n * nf:
        raise ValueError(f"{case['name']}: {len(raw)} output bytes, expected {8 * n * nf}")
    return {"xao": np.frombuffer(raw, dtype="<f8").reshape(n, nf).astype(np.float64)}


_PATH = re.compile(r"ERROR in \S*/(\S+) at line")


def abort_line(stderr: str) -> str:
    """E3SM's or MCT's line as it stops, without the stand-in's prefix and
    with the source file's directory (the build's) left out."""
    for line in stderr.splitlines():
        if "shr_sys_abort" in line or "FATAL" in line:
            line = line.strip()
            if line.startswith("shr_sys_abort: "):
                line = line[len("shr_sys_abort: "):]
            return _PATH.sub(r"ERROR in \1 at line", line).strip()
    raise RuntimeError(f"no abort line in {stderr!r}")


def load_fixture() -> tuple[dict[str, dict[str, np.ndarray]], dict]:
    import json
    with np.load(FIXTURE_DIR / "oracle-r8.npz") as z:
        arrays = {k: z[k] for k in z.files}
    outputs: dict[str, dict[str, np.ndarray]] = {}
    for key, value in arrays.items():
        case, _, name = key.partition("/")
        outputs.setdefault(case, {})[name] = value
    aborts = json.loads((FIXTURE_DIR / "aborts.json").read_text(encoding="utf-8"))
    return outputs, aborts


def options_for(case: dict, physics_mode: str = "correct"):
    from woof.hex.coupled import flux_atmocn_e3sm as fx
    s = case["spec"]
    _, _, restart, prognostic = s.get("cycle", (0, 1800, 0, 1))
    return fx.FluxOptions(dead_comps=s["dead"], ocn_surface_flux_scheme=s["scheme"], flux_diurnal=s["diurnal"],
                          coldair_outbreak_mod=s["coldair"], flux_convergence=s["tol"],
                          flux_max_iteration=s["maxit"],
                          atm_flux_method="implicit_stress" if s["implicit"] else "explicit",
                          atm_gustiness=s["gust"], seq_flux_atmocn_minwind=s["minwind"],
                          read_restart=bool(restart), ocn_prognostic=bool(prognostic), physics_mode=physics_mode)


def cycle_for(case: dict, dom) -> dict:
    """The diurnal cycle's arguments: the oracle's tod and dt, its one (first) call, the domain's lon."""
    s = case["spec"]
    if "cycle" not in s:
        return {}
    tod, dt, _, _ = s["cycle"]
    k = list(case["dom_fields"]).index("lon")
    return {"tod": int(tod), "dt": int(dt), "first_call": True, "lons": dom[:, k].copy()}


def run_gpu(case: dict, physics_mode: str = "correct") -> dict[str, np.ndarray]:
    """The port, xao as the oracle writes it."""
    import cupy as cp
    from woof.hex.coupled import flux_atmocn_e3sm as fx
    dev = {k: cp.asarray(np.ascontiguousarray(case[k], dtype=np.float64))
           for k in ("dom", "fractions", "a2x", "o2x", "xao")}
    mask = fx.flux_mask(dom=dev["dom"], dom_fields=case["dom_fields"], fractions=dev["fractions"],
                        fractions_fields=FR_FIELDS)
    fx.seq_flux_atmocn(a2x=dev["a2x"], a2x_fields=case["a2x_fields"], o2x=dev["o2x"],
                       o2x_fields=case["o2x_fields"], xao=dev["xao"], xao_fields=case["xao_fields"], mask=mask,
                       options=options_for(case, physics_mode), **cycle_for(case, dev["dom"]))
    return {"xao": cp.asnumpy(dev["xao"])}


def _one_nan(words):
    """``words`` with every NaN as the quiet NaN 0x7ff8000000000000."""
    words = np.asarray(words)
    return np.where(np.isnan(words), np.nan, words) if words.dtype.kind == "f" else words


def measure(physics_mode: str = "exact") -> dict[str, dict[str, int]]:
    """case -> xao -> words that differ from the oracle. Outside exact mode the
    cases that tell the MAX rules apart (:data:`TIE_CASES`) are left out."""
    outputs, _ = load_fixture()
    report = {}
    for case in cases():
        if case["aborts"] or (physics_mode != "exact" and case["name"] in TIE_CASES):
            continue
        got, want = run_gpu(case, physics_mode), outputs[case["name"]]
        if case["name"] == "tie_nan_sst":
            # The NaN here is one the arithmetic makes, and its sign is the
            # hardware's: gfortran on x86 wrote 0xfff8..., CUDA 0x7ff8... .
            got = {k: _one_nan(got[k]) for k in want}
            want = {k: _one_nan(v) for k, v in want.items()}
        report[case["name"]] = {k: word_mismatches(got[k], want[k]) for k in want}
    return report


def measure_ulps(physics_mode: str = "correct") -> dict[str, tuple[int, float]]:
    """case -> (xao words that differ from the oracle, their largest ulp distance): the correctly rounded
    atan's distance from E3SM's glibc words (corrected mode without the opt-in)."""
    from woof.verify.trig64_ulp import summary
    outputs, _ = load_fixture()
    return {case["name"]: summary(run_gpu(case, physics_mode)["xao"], outputs[case["name"]]["xao"])
            for case in cases()
            if not case["aborts"] and (physics_mode == "exact" or case["name"] not in TIE_CASES)}
