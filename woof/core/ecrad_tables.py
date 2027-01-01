"""ecRad's RRTMG-IFS gas-optics tables, built from ecRad 1.8.0's own sources on first use.

ecRad sets its RRTMG tables up in Fortran (``SURRTPK``, ``SURRTRF``, ``RRTM_INIT_140GP``, ``SRTM_INIT`` and the
``rrtm_kgb*``/``srtm_kgb*`` and ``*_cmbgb*`` routines they call): literal assignments in the ``ifsrrtm``
sources, the binary ``RADRRTM``/``RADSRTM`` files, and a reduction of 16 g-points per band to the IFS's
140 (longwave) and 112 (shortwave).  WOOF does not ship those tables.  This module fetches the pinned
sources (:mod:`woof.core.ecrad_data`), reads their literal assignments and the binary files, and runs the
reduction in ecRad's order in binary64.  Every array it returns must then match the sha256 that ecRad's own
setup gives it (``ecrad_tables.json``, recorded by ``tools/ecrad_oracle/dump_rrtm_tables.F90``); any
difference stops the build.  The result is cached beside the sources.

Licences: ecRad is Apache-2.0 (C) ECMWF; the ``ifsrrtm`` code and its data are AER's RRTMG, 3-clause BSD
(licenses/LICENSE-ecRad-Apache-2.0.txt, licenses/LICENSE-AER-RRTMG-BSD-3-Clause-ecRad.txt).
"""
from __future__ import annotations

import hashlib
import json
import re
from functools import lru_cache
from pathlib import Path

import numpy as np

MANIFEST = Path(__file__).resolve().parent / "ecrad_tables.json"

LW_BANDS = range(1, 17)
SW_BANDS = range(16, 30)
#: The module files whose declarations the builder needs (shapes, parameters, equivalences).
MODULES = (["parrrtm", "parsrtm", "yoerrtm", "yoesrtm", "yoerrtwn", "yoerrtrf", "yoerrtftr", "yoerrtrwt",
            "yoesrtwn"] + [f"yoerrto{b}" for b in LW_BANDS] + [f"yoerrta{b}" for b in LW_BANDS]
           + [f"yoesrta{b}" for b in SW_BANDS])
ROUTINES = (["surrtpk", "surrtrf", "surrtftr", "susrtm"] + [f"rrtm_kgb{b}" for b in LW_BANDS]
            + [f"srtm_kgb{b}" for b in SW_BANDS])
COMBINERS = [f"rrtm_cmbgb{b}" for b in LW_BANDS] + [f"srtm_cmbgb{b}" for b in SW_BANDS]
SOURCES = tuple(f"ifsrrtm/{n}.F90" for n in MODULES + ROUTINES + COMBINERS)


def _statements(text: str) -> list[str]:
    """Fortran free-form statements: comments and preprocessor lines dropped, continuations joined."""
    out, cur = [], ""
    for raw in text.splitlines():
        line = raw.split("!", 1)[0].rstrip()
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        s = line.strip()
        if cur and s.startswith("&"):
            s = s[1:].strip()
        if s.endswith("&"):
            cur += s[:-1] + " "
            continue
        out.append(cur + s)
        cur = ""
    return out


class _Var:
    def __init__(self, shape, lower, kind, buf=None):
        self.shape, self.lower, self.kind = tuple(shape), tuple(lower), kind
        n = int(np.prod(shape)) if shape else 1
        self.buf = buf if buf is not None else np.zeros(n, np.float64 if kind == "r" else np.int64)

    @property
    def arr(self):
        return self.buf.reshape(self.shape or (1,), order="F")


def _eval_int(expr: str, params: dict) -> int:
    e = expr.strip().upper()
    for k in sorted(params, key=len, reverse=True):
        e = re.sub(rf"\b{k}\b", str(params[k]), e)
    if not re.fullmatch(r"[0-9+\-*/() ]+", e):
        raise ValueError(f"cannot evaluate {expr!r}")
    return int(eval(e))  # noqa: S307 -- digits and + - * / only, checked above


def _dims(spec: str, params: dict):
    shape, lower = [], []
    for d in _split(spec):
        if ":" in d:
            lo, hi = d.split(":")
            lo, hi = _eval_int(lo, params), _eval_int(hi, params)
        else:
            lo, hi = 1, _eval_int(d, params)
        shape.append(hi - lo + 1)
        lower.append(lo)
    return shape, lower


def _split(s: str) -> list[str]:
    parts, depth, cur = [], 0, ""
    for ch in s:
        if ch == "," and depth == 0:
            parts.append(cur)
            cur = ""
            continue
        depth += ch == "("
        depth -= ch == ")"
        cur += ch
    parts.append(cur)
    return [p.strip() for p in parts if p.strip()]


def _parse_module(text: str, params: dict) -> dict:
    """Declarations of one module: {NAME: _Var}; PARAMETERs go into ``params`` (shared namespace)."""
    variables = {}
    for st in _statements(text):
        u = st.upper()
        m = re.match(r"(REAL|INTEGER)\s*(\([^)]*\))?\s*(,.*?)?::\s*(.*)$", u)
        if m:
            kind = "r" if m.group(1) == "REAL" else "i"
            attrs = m.group(3) or ""
            body = m.group(4)
            if "PARAMETER" in attrs:
                for item in _split(body):
                    k, v = item.split("=")
                    params[k.strip()] = _eval_int(v, params)
                continue
            if "ALLOCATABLE" in attrs:
                continue
            dm = re.search(r"DIMENSION\s*\((.*)\)", attrs)
            for item in _split(body):
                im = re.match(r"(\w+)\s*(?:\((.*)\))?$", item)
                name, spec = im.group(1), im.group(2) or (dm.group(1) if dm else None)
                shape, lower = _dims(spec, params) if spec else ([], [])
                variables[name] = _Var(shape, lower, kind)
            continue
        m = re.match(r"EQUIVALENCE\s*(.*)$", u)
        if m:
            for pair in re.findall(r"\(\s*(\w+)\s*\([^)]*\)\s*,\s*(\w+)\s*\([^)]*\)\s*\)", m.group(1)):
                a, b = pair
                vb = variables[b]
                variables[b] = _Var(vb.shape, vb.lower, vb.kind, variables[a].buf)
    return variables


_NUM = re.compile(r"^[+-]?(\d+\.?\d*|\.\d+)([ED][+-]?\d+)?(_\w+)?$")


def _value(tok: str):
    t = tok.strip().upper()
    m = _NUM.match(t)
    if not m:
        raise ValueError(f"not a literal: {tok!r}")
    if m.group(3) not in (None, "_JPRB", "_JPRD", "_JPIM"):
        raise ValueError(f"unexpected kind in {tok!r}")
    core = t.split("_")[0]
    if "." in core or "E" in core or "D" in core:
        if m.group(3) is None:
            raise ValueError(f"default-kind real literal {tok!r} (would be binary32)")
        return float(core.replace("D", "E"))
    return int(core)


def _index(var: _Var, subs: list[str], params: dict):
    idx = []
    for d, s in enumerate(subs):
        lo = var.lower[d]
        if s == ":":
            idx.append(slice(None))
        elif ":" in s:
            a, b = s.split(":")
            a = _eval_int(a, params) if a.strip() else lo
            b = _eval_int(b, params) if b.strip() else lo + var.shape[d] - 1
            idx.append(slice(a - lo, b - lo + 1))
        else:
            idx.append(_eval_int(s, params) - lo)
    return tuple(idx)


def _assign(var: _Var, subs, values, params):
    arr = var.arr
    if subs is None:
        if len(values) == 1 and arr.size == 1:
            arr.flat[0] = values[0]
            return
        target = arr
    else:
        target = arr[_index(var, subs, params)]
    tv = np.asarray(target)
    if np.ndim(tv) == 0:
        if len(values) != 1:
            raise ValueError("scalar element given a list")
        arr[_index(var, subs, params)] = values[0]
        return
    if tv.size != len(values):
        raise ValueError(f"{tv.size} elements given {len(values)} values")
    # Fortran array constructors fill in column-major order
    if subs is None:
        arr[...] = np.asarray(values).reshape(arr.shape, order="F")
    else:
        arr[_index(var, subs, params)] = np.asarray(values).reshape(tv.shape, order="F")


class _Reader:
    """Fortran unformatted sequential records, big-endian (ecRad opens RADRRTM/RADSRTM with CONVERT)."""

    def __init__(self, data: bytes):
        self.data, self.pos = data, 0

    def record(self) -> bytes:
        n = int.from_bytes(self.data[self.pos:self.pos + 4], "big")
        rec = self.data[self.pos + 4:self.pos + 4 + n]
        if int.from_bytes(self.data[self.pos + 4 + n:self.pos + 8 + n], "big") != n:
            raise ValueError("bad record marker")
        self.pos += 8 + n
        return rec


def _run_routine(text: str, modules: dict, params: dict, reader):
    sts = _statements(text)
    scope, local = {}, {}
    for st in sts:
        u = st.upper()
        m = re.match(r"USE\s+(\w+)\s*,\s*ONLY\s*:\s*(.*)$", u)
        if m and m.group(1).lower() in modules:
            for item in _split(m.group(2)):
                parts = [p.strip() for p in item.split("=>")]
                scope[parts[0]] = (m.group(1).lower(), parts[-1])
            continue
        m = re.match(r"REAL\s*\(KIND=JPRD\)\s*::\s*(.*)$", u)
        if m:
            for item in _split(m.group(1)):
                im = re.match(r"(\w+)\s*\((.*)\)$", item)
                local[im.group(1)] = _dims(im.group(2), params)
            continue
        m = re.match(r"READ\s*\(NULRAD[^)]*\)\s*(.*)$", u)
        if m:
            rec = reader.record()
            names = _split(m.group(1))
            words = np.frombuffer(rec, dtype=">f8")
            pos = 0
            for name in names:
                shape, lower = local[name]
                n = int(np.prod(shape))
                tmp = words[pos:pos + n].reshape(shape, order="F")
                pos += n
                target = name[len("ZTMP_"):-len("_D")]
                mod, real = scope[target]
                var = modules[mod][real]
                var.arr[...] = np.moveaxis(tmp, -1, 0)
            if pos != words.size:
                raise ValueError(f"record of {words.size} words, read {pos}")
            continue
        m = re.match(r"(\w+)\s*(\((.*?)\))?\s*=\s*\(/(.*)/\)\s*$", u)
        if not m:
            m2 = re.match(r"(\w+)\s*(\((.*?)\))?\s*=\s*([-+0-9.ED_A-Z]+)\s*(?:([*/])\s*([-+0-9.ED_A-Z]+))?\s*$", u)
            if m2 and m2.group(1) in scope and _NUM.match(m2.group(4)):
                m = m2
                v = _value(m2.group(4))
                if m2.group(5):   # one literal operation, e.g. SCALEKUR = 50.15_JPRB/48.37_JPRB
                    w = _value(m2.group(6))
                    v = v / w if m2.group(5) == "/" else v * w
                values = [v]
            else:
                continue
        else:
            values = [_value(v) for v in _split(m.group(4))]
        name = m.group(1)
        if name not in scope:
            continue
        mod, real = scope[name]
        subs = _split(m.group(3)) if m.group(3) else None
        _assign(modules[mod][real], subs, values, params)
    return scope


def _weights(ngc, ngn, ng_band, wt, ng_full=16):
    """RRTM_INIT_140GP / SRTM_INIT's RWGT (binary64, in their order)."""
    rwgt = np.zeros(len(ngc) * ng_full)
    igcsm = 0
    ngm = _weights.ngm
    for ibnd in range(len(ngc)):
        iprsm = 0
        if ngc[ibnd] < ng_full:
            wtsm = []
            for _ in range(ngc[ibnd]):
                igcsm += 1
                s = 0.0
                for _ in range(ngn[igcsm - 1]):
                    iprsm += 1
                    s = s + wt[iprsm - 1]
                wtsm.append(s)
            for ig in range(1, ng_band[ibnd] + 1):
                ind = ibnd * ng_full + ig
                rwgt[ind - 1] = wt[ig - 1] / wtsm[ngm[ind - 1] - 1]
        else:
            for ig in range(1, ng_band[ibnd] + 1):
                igcsm += 1
                rwgt[ibnd * ng_full + ig - 1] = 1.0
    return rwgt


def _combine(text: str, modules: dict, params: dict, groups: list[int], rwgt):
    """Run one *_cmbgb routine: out(IGC, ...) = sum over the group's source g-points of in(IPRSM, ...),
    times RWGT(IPRSM + offset) when the Fortran weights it, summed in order from zero."""
    sts = _statements(text)
    scope = {}
    current = {}
    for st in sts:
        u = st.upper()
        m = re.match(r"USE\s+(\w+)\s*,\s*ONLY\s*:\s*(.*)$", u)
        if m and m.group(1).lower() in modules:
            for item in _split(m.group(2)):
                parts = [p.strip() for p in item.split("=>")]
                scope[parts[0]] = (m.group(1).lower(), parts[-1])
            continue
        m = re.match(r"(\w+)\s*=\s*\1\s*\+\s*(\w+)\s*\(\s*IPRSM\s*((?:,\s*\w+\s*)*)\)\s*(\*\s*RWGT\s*\(\s*IPRSM\s*(\+\s*\d+)?\s*\))?$", u)
        if m:
            off = int(m.group(5).replace("+", "")) if m.group(5) else 0
            current[m.group(1)] = (m.group(2), bool(m.group(4)), off, m.group(3).count(","))
            continue
        m = re.match(r"(\w+)\s*\(\s*IGC\s*((?:,\s*\w+\s*)*)\)\s*=\s*(\w+)\s*$", u)
        if m and m.group(3) in current:
            src, weighted, off, nrest = current[m.group(3)]
            smod, sname = scope[src]
            dmod, dname = scope[m.group(1)]
            sv = modules[smod][sname].arr
            dv = modules[dmod][dname].arr
            if sv.ndim != dv.ndim:
                raise ValueError(f"{src} -> {m.group(1)}: ranks differ")
            iprsm = 0
            for igc, n in enumerate(groups):
                acc = np.zeros(sv.shape[1:])
                for _ in range(n):
                    iprsm += 1
                    term = sv[iprsm - 1]
                    if weighted:
                        term = term * rwgt[iprsm + off - 1]
                    acc = acc + term
                dv[igc] = acc
            continue


def build(read) -> dict:
    """Build every table from the sources; ``read(repo_path) -> bytes``.  Returns {"MODULE%NAME": array}
    in Fortran layout (numpy, order F) for the arrays listed in the manifest."""
    params: dict = {}
    modules = {}
    for name in MODULES:
        modules[name] = _parse_module(read(f"ifsrrtm/{name}.F90").decode(), params)
    lw = _Reader(read("data/RADRRTM"))
    sw = _Reader(read("data/RADSRTM"))
    for name in ROUTINES:
        reader = lw if name.startswith("rrtm_kgb") else sw
        _run_routine(read(f"ifsrrtm/{name}.F90").decode(), modules, params, reader)
    # SURRTFTR / SUSRTM select the 140 and 112 g-point sets from their local IGC/IGN/IGM arrays
    lw_sel = _select(read("ifsrrtm/surrtftr.F90").decode(), params, "140")
    sw_sel = _select(read("ifsrrtm/susrtm.F90").decode(), params, "112")
    wt_lw = modules["yoerrtftr"]["WT"].arr
    wt_sw = modules["yoesrtwn"]["WT"].arr
    # SUSRTM's NGC(:) = IGC112(:) (and SURRTFTR's for the longwave)
    modules["yoesrtwn"]["NGC"].arr[...] = sw_sel["IGC"]
    modules["yoerrtftr"]["NGC"].arr[...] = lw_sel["IGC"]
    _weights.ngm = lw_sel["IGM"]
    rwgt_lw = _weights(lw_sel["IGC"], lw_sel["IGN"], modules["yoerrtwn"]["NG"].arr, wt_lw)
    _weights.ngm = sw_sel["IGM"]
    rwgt_sw = _weights(sw_sel["IGC"], sw_sel["IGN"], modules["yoesrtwn"]["NG"].arr, wt_sw)
    for i, b in enumerate(LW_BANDS):
        groups = _groups(lw_sel, i)
        _combine(read(f"ifsrrtm/rrtm_cmbgb{b}.F90").decode(), modules, params, groups, rwgt_lw)
    for i, b in enumerate(SW_BANDS):
        groups = _groups(sw_sel, i)
        _combine(read(f"ifsrrtm/srtm_cmbgb{b}.F90").decode(), modules, params, groups, rwgt_sw)
    out = {}
    for key in json.loads(MANIFEST.read_text())["arrays"]:
        mod, name = key.split("%")
        var = modules[mod.lower()][name]
        out[key] = var.arr.reshape(()).copy() if not var.shape else var.arr.copy(order="F")
    return out


def _select(text: str, params: dict, n: str) -> dict:
    """The IGC<n>, IGN<n>, IGM<n> literal arrays of SURRTFTR/SUSRTM."""
    out = {}
    for st in _statements(text):
        u = st.upper()
        m = re.match(rf"(IGC|IGN|IGM){n}\s*\(\s*:?\s*\)\s*=\s*\(/(.*)/\)\s*$", u)
        if m:
            out[m.group(1)] = [int(_value(v)) for v in _split(m.group(2))]
    return out


def _groups(sel: dict, band_index: int) -> list[int]:
    start = sum(sel["IGC"][:band_index])
    return sel["IGN"][start:start + sel["IGC"][band_index]]


def _digest(a: np.ndarray) -> str:
    kind = np.float64 if a.dtype.kind == "f" else np.int32
    return hashlib.sha256(np.asarray(a, kind).tobytes(order="F")).hexdigest()


def check(tables: dict) -> dict:
    """{name: (expected, got)} for every array whose words differ from ecRad's own setup."""
    pins = json.loads(MANIFEST.read_text())["arrays"]
    bad = {}
    for key, entry in pins.items():
        got = _digest(tables[key])
        if got != entry["sha256"] or list(tables[key].shape) != entry["shape"]:
            bad[key] = (entry["sha256"], got)
    return bad


@lru_cache(maxsize=None)
def tables() -> dict:
    """The verified tables (built once and cached as an .npz beside the fetched sources)."""
    from woof.core import ecrad_data
    cache = ecrad_data.data_dir() / "rrtmg-ifs-tables.npz"
    if cache.is_file():
        with np.load(cache, allow_pickle=False) as d:
            built = {k.replace("__", "%"): np.asfortranarray(d[k]) for k in d.files}
        if not check(built):
            return built
    built = build(lambda p: ecrad_data.path(p).read_bytes())
    bad = check(built)
    if bad:
        raise ValueError(f"ecRad tables built from the sources differ from ecRad's own setup in {sorted(bad)}")
    np.savez(cache, **{k.replace("%", "__"): v for k, v in built.items()})
    return built
