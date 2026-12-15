"""E3SM v3.2.0's coupler budget diagnostics (seq_diag_mct): cases, stream, GPU run.

``tools/e3sm_coupler_oracle/run_seq_diag.F90`` drives E3SM v3.2.0's
``seq_diag_zero_mct``, ``seq_diag_accum_mct``, ``seq_diag_sum0_mct``,
``seq_diag_atm_mct``, ``seq_diag_ocn_mct``, ``seq_diag_ice_mct`` and
``seq_diag_print_mct`` (cut verbatim out of ``driver-mct/main/seq_diag_mct.F90``
with the module's head) over the pinned MCT on one task, built with gfortran
-O0 -ffp-contract=off. Each case is one process: the three grids' domains,
fractions and bundles, then a script of calls, as the driver makes them
(``cime_run_calc_budgets3``, ``1`` and ``2``) or not. The oracle writes the
three tables (``budg_dataL``, ``budg_dataG``, ``budg_ns``) after every call
and the coupler log's tables of every print.

The cases reach:

- ``x1_atm_ocean``: the X1 shape (an atmosphere on its own grid with land and
  coastal points, an ocean on a smaller grid, no sea ice): three coupler
  steps across a day, month and year boundary and the stop alarm, every print
  level and period, the bundles changing between steps;
- ``ice_hemispheres_fractions``: every component bundle, fractional sea ice
  in both hemispheres (latitudes of 0, -0 and NaN go south), the atmosphere's
  ``lfrin`` (different grid names), the polar o2x fields, x2o's turbulent
  fluxes counted as the ocean's receive (no xao), frazil and ice heat of both
  signs and NaN through ``max(0, x)``, areas over four decades;
- ``zero_modes_and_unaccumulated_print``: zeroing by each mode and by clock,
  ``sum0`` by hand, a print before any accumulation (0/0 and x/0 in the
  table: NaN and Infinity printed), the atmosphere's x2a alone after a first
  call with both (the positions kept from the first call), the ocean's o2x
  and xao without x2o;
- three stops: an x2o without ``PFioi_bergh`` (MCT), an ocean call with no
  bundle and a zero with an unknown mode (``shr_sys_abort``).
"""
from __future__ import annotations

import hashlib
import json
import struct
import subprocess
import tempfile
from pathlib import Path

import numpy as np

FIXTURE_DIR = Path(__file__).resolve().parents[2] / "tests" / "data" / "oracles" / "e3sm_seq_diag"
#: make_fixture.py writes this fixture compressed (its tables are mostly zeros)
COMPRESS = True

F_SIZE, C_SIZE, P_SIZE = 44, 22, 5
TABLE_WORDS = F_SIZE * C_SIZE * P_SIZE

DOM_COORDS = ("lat", "lon", "hgt")
DOM_OTHER = ("area", "aream", "mask", "frac")
FA_FIELDS = ("afrac", "ifrac", "ofrac", "lfrac", "lfrin")
FO_FIELDS = ("afrac", "ifrac", "ofrac", "ifrad", "ofrad")
FI_FIELDS = ("afrac", "ifrac", "ofrac")
A2X_FIELDS = ("Sa_z", "Faxa_rainc", "Faxa_rainl", "Faxa_snowc", "Faxa_snowl", "Faxa_lwdn", "Faxa_swndr",
              "Faxa_swnet", "Sa_tbot")
X2A_FIELDS = ("Sx_t", "Faxx_taux", "Faxx_lat", "Faxx_sen", "Faxx_lwup", "Faxx_evap", "Faoo_h2otemp")
O2X_FIELDS = ("So_t", "So_s", "So_u", "Faoo_h2otemp", "Fioo_q", "Fioo_frazil")
O2X_POLAR = ("Foxo_ismw", "Foxo_ismh", "Foxo_rrofl", "Foxo_rrofi", "Foxo_rrofih", "Foxo_q_li", "Foxo_frazil_li")
X2O_FIELDS = ("Foxx_taux", "Foxx_tauy", "Foxx_swnet", "Foxx_lat", "Foxx_sen", "Foxx_lwup", "Faxa_lwdn",
              "Fioi_melth", "Fioi_meltw", "PFioi_bergh", "PFioi_bergw", "Fioi_salt", "Faxa_prec", "Faxa_snow",
              "Faxa_rain", "Foxx_evap", "Foxx_rofl", "Foxx_rofi")
XAO_FIELDS = ("So_tref", "Faox_taux", "Faox_lat", "Faox_sen", "Faox_evap", "Faox_lwup")
I2X_FIELDS = ("Si_ifrac", "Faii_swnet", "Fioi_swpen", "Faii_lwup", "Faii_lat", "Faii_sen", "Faii_evap",
              "Fioi_melth", "Fioi_meltw", "Fioi_salt")
X2I_FIELDS = ("Faxa_lwdn", "Faxa_rain", "Faxa_snow", "Fioo_q", "Fioo_frazil", "Fixx_rofi", "So_t")

#: the stream's vectors, in its order, and each one's grid (0 atm, 1 ocn, 2 ice)
VECS = ("dom_a", "fractions_a", "a2x", "x2a", "dom_o", "fractions_o", "o2x", "x2o", "xao",
        "dom_i", "fractions_i", "i2x", "x2i")
VGRID = (0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2)
NAN = struct.unpack("<d", struct.pack("<Q", 0x7FF8000000000000))[0]

# the magnitudes of each kind of field (libm-free: products of the generator's words)
_SCALE = {"F": 300.0, "W": 1.0e-4, "S": 10.0}


def _uniform(rng, low, high, n):
    return (rng.random(n) * (high - low)) + low


def _bundle(rng, fields, n):
    out = np.empty((n, len(fields)), dtype=np.float64)
    for k, name in enumerate(fields):
        water = any(t in name for t in ("rain", "snow", "evap", "rof", "meltw", "bergw", "frazil", "salt",
                                        "prec", "ismw"))
        lo, hi = (-0.3, 1.0) if not water else (-0.4, 1.0)
        scale = _SCALE["W"] if water else (_SCALE["S"] if name.startswith("S") else _SCALE["F"])
        out[:, k] = _uniform(rng, lo, hi, n) * scale
    return out


def _dom(rng, n, *, area_decades=1, lat_special=False):
    d = np.empty((n, len(DOM_COORDS) + len(DOM_OTHER)), dtype=np.float64)
    fields = DOM_COORDS + DOM_OTHER
    d[:, 0] = _uniform(rng, -90.0, 90.0, n)
    d[:, 1] = _uniform(rng, 0.0, 360.0, n)
    d[:, 2] = 0.0
    base = 4.0 * 3.14159265358979323846 / n
    # powers of 10 from a table, not pow (libm-free)
    decade = np.array([1.0, 10.0, 100.0, 1000.0])[rng.integers(0, area_decades, n)] if area_decades > 1 \
        else np.ones(n)
    aream = base * _uniform(rng, 0.5, 1.5, n) * decade
    d[:, fields.index("aream")] = aream
    d[:, fields.index("area")] = aream * 1.0000001
    d[:, fields.index("mask")] = 1.0
    d[:, fields.index("frac")] = 1.0
    if lat_special:
        d[0, 0], d[1, 0], d[2, 0], d[3, 0] = 0.0, -0.0, NAN, 1.0e-300
    return d


def _fractions(rng, fields, n, *, ocean=None, ice=0.0, land=None):
    """afrac 1; ifrac and ofrac (ofrac + ifrac the ocean); lfrac the rest, lfrin ``land``."""
    f = np.zeros((n, len(fields)), dtype=np.float64)
    o = np.ones(n) if ocean is None else np.asarray(ocean, dtype=np.float64)
    i = o * ice if np.isscalar(ice) else o * np.asarray(ice)
    for k, name in enumerate(fields):
        if name == "afrac":
            f[:, k] = 1.0
        elif name == "ifrac":
            f[:, k] = i
        elif name == "ofrac":
            f[:, k] = o - i
        elif name == "lfrac":
            f[:, k] = 1.0 - o
        elif name == "lfrin":
            f[:, k] = (1.0 - o) if land is None else land
        elif name in ("ifrad", "ofrad"):
            f[:, k] = f[:, fields.index(name[0] + "frac")]
    return f


def _atm_ocean_fraction(rng, n):
    o = (rng.random(n) < 0.6).astype(np.float64)
    coast = rng.random(n) < 0.2
    o[coast] = _uniform(rng, 0.05, 0.95, int(coast.sum()))
    return o


def _vectors(rng, spec):
    na, no, ni = spec["na"], spec["no"], spec["ni"]
    o2x_fields = O2X_FIELDS + (O2X_POLAR if spec["polar"] else ())
    x2o_fields = tuple(f for f in X2O_FIELDS if f not in spec["x2o_drop"])
    ice_a = spec["ice"] * _uniform(rng, 0.0, 1.0, na)
    ice_o = spec["ice"] * _uniform(rng, 0.0, 1.0, no)
    ice_i = spec["ice"] * _uniform(rng, 0.0, 1.0, ni)
    ocean_a = _atm_ocean_fraction(rng, na)
    # the land model's own fraction (lfrin) differs from the merged one (lfrac) on every grid
    land_a = 1.0 - ocean_a * _uniform(rng, 0.9, 1.0, na)
    lists = {"dom_a": DOM_OTHER, "fractions_a": FA_FIELDS, "a2x": A2X_FIELDS, "x2a": X2A_FIELDS,
             "dom_o": DOM_OTHER, "fractions_o": FO_FIELDS, "o2x": o2x_fields, "x2o": x2o_fields,
             "xao": XAO_FIELDS, "dom_i": DOM_OTHER, "fractions_i": FI_FIELDS, "i2x": I2X_FIELDS,
             "x2i": X2I_FIELDS}
    words = {
        "dom_a": _dom(rng, na, area_decades=spec["area_decades"], lat_special=spec["lat_special"]),
        "fractions_a": _fractions(rng, FA_FIELDS, na, ocean=ocean_a, ice=ice_a, land=land_a),
        "dom_o": _dom(rng, no, area_decades=spec["area_decades"], lat_special=spec["lat_special"]),
        "fractions_o": _fractions(rng, FO_FIELDS, no, ice=ice_o),
        "dom_i": _dom(rng, ni, area_decades=spec["area_decades"], lat_special=spec["lat_special"]),
        "fractions_i": _fractions(rng, FI_FIELDS, ni, ice=ice_i),
    }
    sizes = {"a2x": na, "x2a": na, "o2x": no, "x2o": no, "xao": no, "i2x": ni, "x2i": ni}
    for name, size in sizes.items():
        words[name] = _bundle(rng, lists[name], size)
    if spec["special"]:
        for name, field in (("o2x", "Fioo_frazil"), ("o2x", "Fioo_q"), ("x2i", "Fioo_frazil"), ("x2i", "Fioo_q")):
            k = lists[name].index(field)
            words[name][0, k] = NAN
            words[name][1, k] = -0.0
            words[name][2, k] = -words[name][2, k] if words[name][2, k] > 0 else words[name][2, k]
    return lists, words


def _spec(name, *, seed, script, na=31, no=23, ni=23, samegrid=True, polar=False, ice=0.0, area_decades=1,
          lat_special=False, special=False, x2o_drop=(), aborts=False):
    return dict(name=name, seed=seed, script=tuple(script), na=na, no=no, ni=ni, samegrid=samegrid, polar=polar,
                ice=ice, area_decades=area_decades, lat_special=lat_special, special=special,
                x2o_drop=tuple(x2o_drop), aborts=aborts)


_LEVELS_ALL = (3, 2, 1, 1, 1, 3)    # inst, daily, month, ann, ltann, ltend


def _x1_step(date, *, stop=False, levels=_LEVELS_ALL, change=True):
    out = [("set", v) for v in ("a2x", "x2a", "o2x", "x2o", "xao")] if change else []
    out += [("ocn", 1, 1, 1), ("atm", 1, 1), ("accum",), ("print", date, stop, levels), ("zclock", date)]
    return out


SPECS = (
    _spec("x1_atm_ocean", seed=1, ni=5, script=(
        _x1_step((1999, 12, 31, 82800), change=False) + _x1_step((2000, 1, 1, 0))
        + _x1_step((2000, 1, 1, 3600), stop=True))),
    _spec("ice_hemispheres_fractions", seed=2, na=37, no=29, ni=29, samegrid=False, polar=True, ice=0.7,
          area_decades=4, lat_special=True, special=True, script=(
              ("ocn", 1, 1, 0), ("ice", 0, 1), ("atm", 1, 1), ("ice", 1, 0), ("accum",),
              ("print", (2001, 3, 1, 0), False, (3, 3, 3, 0, 0, 0)), ("zclock", (2001, 3, 1, 0)),
              ("set", "o2x"), ("set", "x2o"), ("set", "i2x"), ("set", "x2i"), ("set", "fractions_o"),
              ("ocn", 1, 1, 0), ("ice", 0, 1), ("atm", 1, 1), ("ice", 1, 0), ("accum",),
              ("print", (2001, 3, 1, 1800), True, (2, 0, 0, 0, 0, 2)), ("zclock", (2001, 3, 1, 1800)))),
    _spec("zero_modes_and_unaccumulated_print", seed=3, na=17, no=41, ni=3, ice=0.2, area_decades=2, script=(
        ("ocn", 1, 0, 1), ("print", (2002, 6, 15, 600), False, (1, 0, 0, 0, 0, 0)),
        ("atm", 1, 1), ("accum",), ("set", "x2a"), ("atm", 0, 1), ("accum",), ("sum0",),
        ("zmode", "inst"), ("ocn", 1, 0, 1), ("accum",), ("zmode", "day"),
        ("print", (2002, 6, 16, 0), False, (1, 1, 1, 1, 1, 1)), ("zclock", (2002, 6, 16, 0)),
        ("atm", 0, 1), ("accum",), ("zmode", "all"), ("ocn", 0, 0, 1), ("accum",),
        ("print", (2002, 7, 1, 0), True, (0, 1, 2, 0, 0, 3)), ("zmode", "mon"), ("zmode", "ann"),
        ("zmode", "inf"))),
    _spec("abort_x2o_without_bergh", seed=4, x2o_drop=("PFioi_bergh",), aborts=True,
          script=(("ocn", 1, 1, 1),)),
    _spec("abort_ocn_without_a_bundle", seed=5, aborts=True, script=(("ocn", 0, 0, 0),)),
    _spec("abort_zero_unknown_mode", seed=6, aborts=True, script=(("zmode", "week"),)),
)


def _build(spec) -> dict:
    rng = np.random.default_rng(6100 + spec["seed"])
    lists, words = _vectors(rng, spec)
    calls = []
    for step in spec["script"]:
        if step[0] == "set":
            v = step[1]
            fresh = (_bundle(rng, lists[v], words[v].shape[0]) if not v.startswith("fractions")
                     else _fractions(rng, lists[v], words[v].shape[0],
                                     ice=spec["ice"] * _uniform(rng, 0.0, 1.0, words[v].shape[0])))
            calls.append(("set", v, fresh))
        else:
            calls.append(step)
    return dict(name=spec["name"], spec=spec, aborts=spec["aborts"], lists=lists, words=words, calls=calls)


def cases() -> list[dict]:
    return [_build(s) for s in SPECS]


def input_bytes(case: dict) -> bytes:
    s = case["spec"]
    out = [struct.pack("<5i", s["na"], s["no"], s["ni"], int(s["samegrid"]), len(case["calls"]))]
    for v in VECS:
        text = ":".join(case["lists"][v]).encode()
        out += [struct.pack("<i", len(text)), text, np.ascontiguousarray(case["words"][v], dtype="<f8").tobytes()]
    for call in case["calls"]:
        op = call[0]
        if op == "set":
            out += [struct.pack("<2i", 1, VECS.index(call[1]) + 1),
                    np.ascontiguousarray(call[2], dtype="<f8").tobytes()]
        elif op == "ocn":
            out.append(struct.pack("<4i", 2, *call[1:4]))
        elif op == "atm":
            out.append(struct.pack("<3i", 3, *call[1:3]))
        elif op == "ice":
            out.append(struct.pack("<3i", 4, *call[1:3]))
        elif op == "accum":
            out.append(struct.pack("<i", 5))
        elif op == "sum0":
            out.append(struct.pack("<i", 6))
        elif op == "print":
            date, stop, levels = call[1:4]
            out.append(struct.pack("<12i", 7, *date, int(stop), *levels))
        elif op == "zclock":
            out.append(struct.pack("<5i", 8, *call[1]))
        elif op == "zmode":
            out += [struct.pack("<2i", 9, len(call[1])), call[1].encode()]
        else:
            raise ValueError(op)
    return b"".join(out)


def input_digest(case: dict) -> str:
    return hashlib.sha256(input_bytes(case)).hexdigest()


def read_outputs(raw: bytes, case: dict) -> dict[str, np.ndarray]:
    per = 3 * TABLE_WORDS * 8
    n = len(case["calls"])
    if len(raw) != per * n:
        raise ValueError(f"{case['name']}: {len(raw)} output bytes, expected {per * n}")
    words = np.frombuffer(raw, dtype="<f8").astype(np.float64).reshape(n, 3, P_SIZE, C_SIZE, F_SIZE)
    return {f"call{i}": words[i] for i in range(n)}


def read_log(text: str) -> dict[str, np.ndarray]:
    """``#call <i>`` (1-based) heads each print's lines."""
    out, current, lines = {}, None, []
    for line in text.splitlines(keepends=True):
        if line.startswith("#call "):
            if current is not None:
                out[f"print{current}"] = np.frombuffer("".join(lines).encode(), dtype=np.uint8).copy()
            current, lines = int(line.split()[1]) - 1, []
        else:
            lines.append(line)
    if current is not None:
        out[f"print{current}"] = np.frombuffer("".join(lines).encode(), dtype=np.uint8).copy()
    return out


def abort_line(stderr: str) -> str:
    for line in stderr.splitlines():
        if "shr_sys_abort" in line or "FATAL" in line:
            return line.strip()
    raise RuntimeError(f"no abort line in {stderr!r}")


def run_binary(build_dir: Path, case: dict):
    """Run ``run_seq_diag`` on the case: (status, outputs, stderr)."""
    with tempfile.TemporaryDirectory() as tmp:
        src, dst = Path(tmp) / "in.bin", Path(tmp) / "out.bin"
        src.write_bytes(input_bytes(case))
        done = subprocess.run([str(Path(build_dir) / "run_seq_diag"), str(src), str(dst)], capture_output=True,
                              text=True)
        # MCT's die ends through mpi-serial's MPI_Abort, which exits with status 0
        n = len(case["calls"])
        full = dst.exists() and dst.stat().st_size == 3 * TABLE_WORDS * 8 * n
        if done.returncode != 0 or ("FATAL" in done.stderr and not full):
            return done.returncode or -1, None, done.stderr
        outputs = read_outputs(dst.read_bytes(), case)
        outputs.update(read_log(Path(str(dst) + ".log").read_text(encoding="utf-8")))
        return 0, outputs, done.stderr


def load_fixture() -> tuple[dict[str, dict[str, np.ndarray]], dict]:
    with np.load(FIXTURE_DIR / "oracle-r8.npz") as z:
        arrays = {k: z[k] for k in z.files}
    outputs: dict[str, dict[str, np.ndarray]] = {}
    for key, value in arrays.items():
        case, _, name = key.partition("/")
        outputs.setdefault(case, {})[name] = value
    aborts = json.loads((FIXTURE_DIR / "aborts.json").read_text(encoding="utf-8"))
    return outputs, aborts


def _vec_args(case, words, grid):
    """The port's arguments for a grid's domain and fractions."""
    lists = case["lists"]
    dom, frac = ("dom_a", "fractions_a") if grid == 0 else (("dom_o", "fractions_o") if grid == 1
                                                             else ("dom_i", "fractions_i"))
    return dict(dom=words[dom], dom_fields=DOM_COORDS + tuple(lists[dom]), frac=words[frac],
                frac_fields=tuple(lists[frac]))


def run_gpu(case: dict, sd=None) -> dict[str, np.ndarray]:
    """The port, call by call, as the oracle writes it (raises where E3SM stops)."""
    from woof.hex.coupled import seq_diag_e3sm as _sd
    sd = sd or _sd
    s = case["spec"]
    diag = sd.SeqDiag(samegrid_al=s["samegrid"])
    words = {k: np.array(v, dtype=np.float64) for k, v in case["words"].items()}
    lists = case["lists"]
    out = {}
    for i, call in enumerate(case["calls"]):
        op = call[0]
        if op == "set":
            words[call[1]] = np.array(call[2], dtype=np.float64)
        elif op == "ocn":
            kw = {}
            for flag, v in zip(call[1:4], ("o2x", "x2o", "xao")):
                if flag:
                    kw[v], kw[v + "_fields"] = words[v], lists[v]
            diag.ocn(**_vec_args(case, words, 1), **kw)
        elif op == "atm":
            kw = {}
            for flag, v in zip(call[1:3], ("a2x", "x2a")):
                if flag:
                    kw[v], kw[v + "_fields"] = words[v], lists[v]
            diag.atm(**_vec_args(case, words, 0), **kw)
        elif op == "ice":
            kw = {}
            for flag, v in zip(call[1:3], ("i2x", "x2i")):
                if flag:
                    kw[v], kw[v + "_fields"] = words[v], lists[v]
            diag.ice(**_vec_args(case, words, 2), **kw)
        elif op == "accum":
            diag.accum()
        elif op == "sum0":
            diag.sum0()
        elif op == "print":
            date, stop, lv = call[1:4]
            text = diag.print(date, stop_alarm=bool(stop), inst=lv[0], daily=lv[1], month=lv[2], ann=lv[3],
                              ltann=lv[4], ltend=lv[5])
            out[f"print{i}"] = np.frombuffer(text.encode(), dtype=np.uint8).copy()
        elif op == "zclock":
            diag.zero(clock=call[1])
        elif op == "zmode":
            diag.zero(mode=call[1])
        out[f"call{i}"] = np.stack(diag.tables())
    return out


def word_mismatches(a, b) -> int:
    a = np.ascontiguousarray(a, dtype=np.float64)
    b = np.ascontiguousarray(b, dtype=np.float64)
    if a.shape != b.shape:
        return max(a.size, b.size)
    return int((a.view(np.int64) != b.view(np.int64)).sum())


def measure() -> dict[str, dict[str, int]]:
    """case -> output -> words (bytes, for a print) that differ from the oracle."""
    outputs, _ = load_fixture()
    report = {}
    for case in cases():
        if case["aborts"]:
            continue
        got, want = run_gpu(case), outputs[case["name"]]
        rep = {}
        for k in sorted(set(want) | set(got)):
            if k not in got or k not in want:
                rep[k] = -1
            elif k.startswith("print"):
                rep[k] = int(got[k].tobytes() != want[k].tobytes())
            else:
                rep[k] = word_mismatches(got[k], want[k])
        report[case["name"]] = rep
    return report
