"""E3SM v3.2.0's ocean albedos: cases, stream, GPU run.

``tools/e3sm_coupler_oracle/run_flux_ocnalb.F90`` drives E3SM v3.2.0's
``seq_flux_ocnalb_mct`` (cut verbatim out of
``driver-mct/main/seq_flux_mct.F90``) over the pinned MCT on one task, built
with gfortran -O0 -ffp-contract=off. Each case is one process and one or more
calls (the first does the checks and the lookups): the namelist's albedos
and ``flux_albav``, then per call ``nextsw_cday``, a2x, the fractions and
xao. The oracle writes xao and the fractions after each call.

The cases reach: ``flux_albav`` (the namelist's albedos, ``ifrad`` and
``ofrad``); the net shortwave from xao's albedos with the dark side
(``So_anidr`` exactly 1, and the values beside it), signed zeros and
``nextsw_cday`` just below -0.5; albedos of +0 and -0 (neither below 0); a
missing fraction the computed branch never looks up; and E3SM and MCT
stopping (each albedo below 0, ahead of a missing field; a missing xao,
a2x or fractions field).
"""
from __future__ import annotations

import hashlib
import struct
from pathlib import Path

import numpy as np

from woof.verify.e3sm_flux_atmocn_oracle import abort_line  # noqa: F401
from woof.verify.e3sm_ocean_merge_oracle import word_mismatches  # noqa: F401

FIXTURE_DIR = Path(__file__).resolve().parents[2] / "tests" / "data" / "oracles" / "e3sm_ocnalb"

DOM_COORDS = ("lat", "lon", "hgt")
DOM_OTHER = ("area", "aream", "mask", "frac")
FR_FIELDS = ("afrac", "ifrac", "ofrac", "ifrad", "ofrad")
#: the shortwave bands among other fields, out of the lookups' order
A2X_FIELDS = ("Sa_z", "Faxa_swvdf", "Faxa_swndr", "Faxa_lwdn", "Faxa_swvdr", "Faxa_swndf")
XAO_FIELDS = ("So_tref", "Faox_swup", "So_avsdf", "So_anidr", "Faox_swdn", "So_u10", "So_anidf", "So_avsdr")
CDAY_BELOW = float(np.nextafter(-0.5, -1.0))


#: (eccen, mvelpp, lambm0, obliqr): E3SM's present-day orbit (shr_orb_params, 1990), and another
ORBIT_PRESENT = (0.016715, 4.938, -0.0327, 0.409093)
ORBIT_OTHER = (0.0527, 2.0, 0.5, 0.4323)
ORBIT_CIRCULAR = (0.0, 0.0, 0.0, 0.0)
#: (lat, lon) degrees where cosz crosses 0 at cday 100.25 in ORBIT_PRESENT (+/- 1e-9 and 1e-5 rad), the poles
TERMINATOR = (
    (-60.0, 13.424812138064), (-60.0, 13.42481219536), (-60.0, 13.424812080769), (-60.0, 13.42538509586),
    (-60.0, 13.424239180269), (-60.0, 166.575187861936), (-60.0, 166.575187919231), (-60.0, 166.57518780464),
    (-60.0, 166.575760819731), (-60.0, 166.57461490414), (-30.0, 4.438542132238), (-30.0, 4.438542189534),
    (-30.0, 4.438542074942), (-30.0, 4.439115090033), (-30.0, 4.437969174443), (-30.0, 175.561457867762),
    (-30.0, 175.561457925058), (-30.0, 175.561457810466), (-30.0, 175.562030825557), (-30.0, 175.560884909967),
    (0.0, 0.0), (0.0, 5.7296e-08), (0.0, 359.999999942704), (0.0, 0.000572957795), (0.0, 359.999427042205),
    (0.0, 180.0), (0.0, 180.000000057296), (0.0, 179.999999942704), (0.0, 180.000572957795),
    (0.0, 179.999427042205), (20.0, 357.203564451597), (20.0, 357.203564508893), (20.0, 357.203564394301),
    (20.0, 357.204137409392), (20.0, 357.202991493802), (20.0, 182.796435548403), (20.0, 182.796435605699),
    (20.0, 182.796435491107), (20.0, 182.797008506198), (20.0, 182.795862590608), (45.0, 352.296719827545),
    (45.0, 352.296719884841), (45.0, 352.29671977025), (45.0, 352.297292785341), (45.0, 352.29614686975),
    (45.0, 187.703280172454), (45.0, 187.70328022975), (45.0, 187.703280115159), (45.0, 187.70385313025),
    (45.0, 187.702707214659), (70.0, 338.390427142307), (70.0, 338.390427199602), (70.0, 338.390427085011),
    (70.0, 338.391000100102), (70.0, 338.389854184511), (70.0, 201.609572857693), (70.0, 201.609572914989),
    (70.0, 201.609572800398), (70.0, 201.610145815489), (70.0, 201.608999899898),
    (90.0, 0.0), (-90.0, 123.4), (89.999999999, 10.0), (-89.999999999, 350.0))
#: the domain's (lat, lon) the orbital cases use: uniform over the globe, or the lists above
EDGES = tuple((la, lo) for la in (-90.0, -45.0, -0.0, 0.0, 45.0, 90.0) for lo in (0.0, 90.0, 180.0, 270.0, 360.0))


def _spec(name, *, seed, n=64, albav=False, albdif=0.06, albdir=0.07, cdays=(-1.0,), aborts=False, drop=(),
          orbit=None, grid="random"):
    return dict(name=name, seed=seed, n=n, albav=albav, albdif=albdif, albdir=albdir, cdays=tuple(cdays),
                aborts=aborts, drop=tuple(drop), orbit=orbit, grid=grid)


SPECS = (
    _spec("albav", seed=1, albav=True, cdays=(-1.0, 120.25)),
    _spec("albav_zero_albedos", seed=2, albav=True, albdif=0.0, albdir=-0.0),
    _spec("computed", seed=3, cdays=(-1.0, -1.0, -3.0)),
    _spec("computed_cday_below_half", seed=4, cdays=(CDAY_BELOW,)),
    _spec("computed_negative_zero_albedos", seed=5, albdif=-0.0, albdir=-0.0),
    _spec("computed_without_ifrad", seed=6, drop=("fractions:ifrad",)),
    _spec("abort_albdif_negative", seed=7, albdif=-1.0e-300, aborts=True),
    _spec("abort_albdir_negative", seed=8, albdir=-0.07, drop=("xao:So_anidr",), aborts=True),
    _spec("abort_xao_without_anidr", seed=9, drop=("xao:So_anidr",), aborts=True),
    _spec("abort_xao_without_swup", seed=10, drop=("xao:Faox_swup",), aborts=True),
    _spec("abort_a2x_without_swvdf", seed=11, drop=("a2x:Faxa_swvdf",), aborts=True),
    _spec("abort_albav_without_ofrad", seed=12, albav=True, drop=("fractions:ofrad",), aborts=True),
    # the orbital branch
    _spec("orbital_present", seed=13, n=256, cdays=(-0.5, 0.0, 79.5, 80.5, 172.375, 266.0833333333333, 355.99999999),
          orbit=ORBIT_PRESENT),
    _spec("orbital_other_orbit", seed=14, n=256, cdays=(1.0, 45.7, 100.25, 200.125, 300.9, 364.99), orbit=ORBIT_OTHER),
    _spec("orbital_cday_edges", seed=15, n=256, cdays=(-0.5, float(np.nextafter(-0.5, 0.0)), 365.25, 1.0e-300,
                                                      730.5), orbit=ORBIT_PRESENT),
    _spec("orbital_terminator", seed=16, n=64, cdays=(100.25, 100.25), orbit=ORBIT_PRESENT, grid="terminator"),
    _spec("orbital_edge_points", seed=17, n=len(EDGES), cdays=(0.0, 100.25, 200.5), orbit=ORBIT_OTHER, grid="edges"),
    _spec("orbital_circular_untilted", seed=18, n=128, cdays=(10.5, 200.75), orbit=ORBIT_CIRCULAR),
    _spec("orbital_albdif_zero", seed=19, n=128, albdif=0.0, albdir=0.0, cdays=(150.3,), orbit=ORBIT_PRESENT),
    _spec("orbital_without_ifrad", seed=20, n=32, cdays=(50.5,), orbit=ORBIT_PRESENT, drop=("fractions:ifrad",),
          aborts=True),
)


def _uniform(rng, low: float, high: float, n) -> np.ndarray:
    return (rng.random(n) * (high - low)) + low


def _fields(spec, key, base):
    drop = {d.split(":", 1)[1] for d in spec["drop"] if d.startswith(key + ":")}
    return tuple(f for f in base if f not in drop)


def _call(rng, n, a2x_fields, xao_fields) -> dict:
    a2x = _uniform(rng, 0.0, 400.0, (n, len(A2X_FIELDS)))
    a2x[[2, 3], :] = -0.0                                   # no sunlight: -0 sums
    a2x[4, :] = 0.0
    xao = _uniform(rng, 0.0, 1.0, (n, len(XAO_FIELDS)))
    k = XAO_FIELDS.index("So_anidr")
    xao[[5, 9], k] = 1.0                                    # the dark side: both 0
    xao[6, k] = float(np.nextafter(1.0, 0.0))               # beside it: computed
    xao[7, k] = float(np.nextafter(1.0, 2.0))
    xao[8, [k, XAO_FIELDS.index("So_anidf")]] = 0.0          # -0 products
    fr = _uniform(rng, 0.0, 1.0, (n, len(FR_FIELDS)))
    fr[10, 1:3] = (-0.0, 0.0)
    a2x = np.ascontiguousarray(a2x[:, [A2X_FIELDS.index(f) for f in a2x_fields]])
    xao = np.ascontiguousarray(xao[:, [XAO_FIELDS.index(f) for f in xao_fields]])
    return dict(a2x=a2x, xao=xao, fr=fr)


def _build(spec) -> dict:
    rng = np.random.default_rng(3000 + spec["seed"])
    n = spec["n"]
    dom_fields = DOM_COORDS + DOM_OTHER
    dom = _uniform(rng, -90.0, 90.0, (n, len(dom_fields)))
    if spec["orbit"] is not None:
        klat, klon = DOM_COORDS.index("lat"), DOM_COORDS.index("lon")
        pts = {"terminator": TERMINATOR, "edges": EDGES}.get(spec["grid"])
        if pts is None:
            dom[:, klon] = _uniform(rng, 0.0, 360.0, n)
        else:
            dom[:, [klat, klon]] = np.array(pts, dtype=np.float64)
    a2x_fields = _fields(spec, "a2x", A2X_FIELDS)
    xao_fields = _fields(spec, "xao", XAO_FIELDS)
    fr_fields = _fields(spec, "fractions", FR_FIELDS)
    calls = []
    for cday in spec["cdays"]:
        c = _call(rng, n, a2x_fields, xao_fields)
        c["fr"] = np.ascontiguousarray(c["fr"][:, [FR_FIELDS.index(f) for f in fr_fields]])
        c["cday"] = cday
        calls.append(c)
    return dict(name=spec["name"], spec=spec, aborts=spec["aborts"], dom_fields=dom_fields, dom=dom,
                a2x_fields=a2x_fields, xao_fields=xao_fields, fr_fields=fr_fields, calls=calls)


def cases() -> list[dict]:
    return [_build(s) for s in SPECS]


def input_bytes(case: dict) -> bytes:
    s = case["spec"]
    out = [struct.pack("<3i", int(s["albav"]) | (2 if s["orbit"] is not None else 0), s["n"], len(case["calls"])),
           struct.pack("<2d", s["albdif"], s["albdir"])]
    if s["orbit"] is not None:
        out.append(struct.pack("<4d", *s["orbit"]))
    for names in (DOM_OTHER, case["a2x_fields"], case["fr_fields"], case["xao_fields"]):
        text = ":".join(names).encode()
        out.append(struct.pack("<i", len(text)) + text)
    for i, c in enumerate(case["calls"]):
        out.append(struct.pack("<d", c["cday"]))
        if i == 0:
            out.append(np.ascontiguousarray(case["dom"], dtype="<f8").tobytes())
        for k in ("a2x", "fr", "xao"):
            out.append(np.ascontiguousarray(c[k], dtype="<f8").tobytes())
    return b"".join(out)


def input_digest(case: dict) -> str:
    return hashlib.sha256(input_bytes(case)).hexdigest()


def read_outputs(raw: bytes, case: dict) -> dict[str, np.ndarray]:
    n, nx, nf = case["spec"]["n"], len(case["xao_fields"]), len(case["fr_fields"])
    per = 8 * n * (nx + nf)
    if len(raw) != per * len(case["calls"]):
        raise ValueError(f"{case['name']}: {len(raw)} output bytes, expected {per * len(case['calls'])}")
    words = np.frombuffer(raw, dtype="<f8").astype(np.float64)
    out = {}
    for i in range(len(case["calls"])):
        w = words[i * (per // 8):(i + 1) * (per // 8)]
        out[f"call{i}/xao"] = w[:n * nx].reshape(n, nx)
        out[f"call{i}/fractions"] = w[n * nx:].reshape(n, nf)
    return out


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


def run_gpu(case: dict, physics_mode: str = "exact") -> dict[str, np.ndarray]:
    """The port, call by call, as the oracle writes it. ``physics_mode`` picks the orbital branch's
    trig (:func:`woof.hex.coupled.ocnalb_e3sm.trig_route`); the word-exact gate runs 'exact' under
    ``WOOF_GLIBC239_LIBM64=1``."""
    import cupy as cp
    from woof.hex.coupled import ocnalb_e3sm as oa
    s = case["spec"]
    out = {}
    orbit = {}
    if s["orbit"] is not None:
        klat, klon = DOM_COORDS.index("lat"), DOM_COORDS.index("lon")
        orbit = dict(zip(("eccen", "mvelpp", "lambm0", "obliqr"), s["orbit"]),
                     lats=cp.asarray(np.ascontiguousarray(case["dom"][:, klat])),
                     lons=cp.asarray(np.ascontiguousarray(case["dom"][:, klon])))
    for i, c in enumerate(case["calls"]):
        dev = {k: cp.asarray(np.ascontiguousarray(c[k], dtype=np.float64)) for k in ("a2x", "fr", "xao")}
        oa.seq_flux_ocnalb(a2x=dev["a2x"], a2x_fields=case["a2x_fields"], fractions=dev["fr"],
                           fractions_fields=case["fr_fields"], xao=dev["xao"], xao_fields=case["xao_fields"],
                           flux_albav=s["albav"], albdif=s["albdif"], albdir=s["albdir"], nextsw_cday=c["cday"],
                           physics_mode=physics_mode, **orbit)
        out[f"call{i}/xao"] = cp.asnumpy(dev["xao"])
        out[f"call{i}/fractions"] = cp.asnumpy(dev["fr"])
    return out


def measure(physics_mode: str = "exact") -> dict[str, dict[str, int]]:
    """case -> output -> words that differ from the oracle."""
    outputs, _ = load_fixture()
    report = {}
    for case in cases():
        if case["aborts"]:
            continue
        got, want = run_gpu(case, physics_mode), outputs[case["name"]]
        report[case["name"]] = {k: word_mismatches(got[k], want[k]) for k in want}
    return report
