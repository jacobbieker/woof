"""UFO quality control for hex observations: a subset of UFO's filters, and Huber VarQC (opt-in).

Ported from UFO (the ``ufo`` commit MPAS-JEDI 4.0.1 builds with, 28e9c14) and OOPS 1.13.0, both
Apache-2.0; see ``licenses/LICENSE-JCSDA-OOPS-UFO-IODA-Apache-2.0.txt``.

How OOPS runs filters in a variational analysis (``oops::Observer``, ``ufo::ObsFilters``,
``ufo::QCmanager``, ``ufo::ObsProcessorBase``), which :class:`ObsFilters` follows:

* every obs space keeps one set of QC flags and one "effective" obs error (binary32, from the
  file's ``ObsError``) for the whole analysis (:class:`QCState`); a rejected observation stays
  rejected;
* at each evaluation of the nonlinear cost (outer loop ``k`` = iteration ``k``, then the final
  evaluation as iteration ``len(outer loops)``) the filters whose ``apply at iterations`` holds
  the iteration run.  Without the key a filter runs at iteration 0 only;
* filters run by stage, each stage in YAML order: *pre* (needs neither GeoVaLs nor H(x)), then
  *prior* (needs GeoVaLs), then *post* (needs H(x), or ``defer to post: true``).  Before the pre
  stage, observations with a missing value are flagged ``missing``; before the post stage, those
  still passing with a missing H(x) are flagged ``Hfailed``; after it, those passing with a missing
  error are flagged ``missing``.  The error of every observation not passing is then missing;
* a filter flags locations, and its action (``reject`` by default) sets the filter's QC flag on
  flagged observations that still pass (``inflate error`` and ``assign error`` change the error).

Filters (UFO's names): ``PreQC``, ``Domain Check``, ``BlackList``, ``Bounds Check``,
``Difference Check``, ``Background Check`` (``threshold``, ``absolute threshold``, ``function
absolute threshold``), ``Perform Action`` and ``ROobserror`` (refractivity, NCEP error model).
Obs functions: ``Velocity``, ``WindDirAngleDiff``, ``SatWindsLNVDCheck`` and ``WindsSPDBCheck``,
which with ``Bounds Check`` and ``Background Check`` make GFS's AMV (satwind) checks.  The data a
filter reads is UFO's ``ObsFilterData``: ``ObsValue``, ``ObsError``, ``MetaData``, ``PreQC``,
``ObsType`` and other file groups, ``HofX``, ``GeoVaLs`` (surface fields only, UFO's reduced
form), ``ObsErrorData`` and ``QCflagsData`` (the current state) and ``ObsFunction``.  Filters
compute in binary32, as UFO does (``ObsDataVector<float>``), in both modes.  Anything else is
refused by name.

**Huber VarQC** (``varqc: {huber: delta}`` on an obs space; woof's, not UFO's; opt-in) makes Jo
the Huber norm of the normalised departure z = (y - H(x)) / sigma: z^2 / 2 for |z| <= delta and
delta |z| - delta^2 / 2 beyond.  Each outer loop keeps the inner loop quadratic by iteratively
reweighted least squares: an observation with |z| > delta about the loop's state gets the error
sigma sqrt(|z| / delta), whose quadratic term has the Huber gradient there.  The outer loops
converge to the Huber minimum.  The nonlinear Jo printed and recorded is the Huber value.

Two more VarQC families use the same reweighting (exactly one family per obs space).
``varqc: {andersson_jarvinen: {gross_error_probability: A, half_width: D}}`` (Andersson and Jarvinen
1999, QJRMS 125:697) is the Gaussian plus flat mixture: with gamma = A / (1 - A) sqrt(2 pi) / (2 D),
rho(z) = -ln((exp(-z^2 / 2) + gamma) / (1 + gamma)) and the posterior good-observation probability
w = exp(-z^2 / 2) / (exp(-z^2 / 2) + gamma) gives the error sigma / sqrt(w), w floored at
:data:`VARQC_WEIGHT_FLOOR` so the error stays finite; A = 0 is the Gaussian Jo.
``varqc: {student_t: {nu: nu}}`` is rho(z) = (nu + 1) / 2 ln(1 + z^2 / nu) with w = (nu + 1) / (nu + z^2).
Student-t's curvature at the core is (nu + 1) / nu, so w exceeds 1 near z = 0 (the error is below sigma
there) and the norm is Gaussian only as nu -> infinity.
In both the quadratic term (z / sqrt(w))^2 / 2 has the gradient d rho / dz = w z at the loop's state.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

from .interp import MISSING, MISSING_F32
from .ioda import ObsSpace

#: ``ufo::QCflags``
PASS, PASSIVE, MISSING_FLAG, PREQC, BOUNDS, DOMAIN, BLACK, HFAILED = 0, 1, 10, 11, 12, 13, 14, 15
DIFFREF, FGUESS = 17, 19
#: ``ROobserror::qcFlag``
ROOBSERROR_FLAG = 76
#: ``util::missingValue<int32_t>()``
MISSING_INT = np.int32(np.iinfo(np.int32).min + 5)
#: ``std::numeric_limits<float>::max()`` (BackgroundCheck's "no threshold")
FLT_MAX = np.float32(np.finfo(np.float32).max)


class FilterRefusal(ValueError):
    """A filter, option, action or data source this port does not run."""


# ---------------------------------------------------------------------------------------------
# the QC state an obs space carries across outer loops
# ---------------------------------------------------------------------------------------------
@dataclass
class QCState:
    """``Observer::qcflags_`` and ``Observer::obserrfilter_`` of one obs space, (nlocs, nvars)."""

    flags: np.ndarray
    obserr: np.ndarray

    @classmethod
    def initial(cls, obs: ObsSpace, simulated: Sequence[str]) -> QCState:
        n = obs.n_locs
        err = np.stack([_f32(obs.get("ObsError", v)) if obs.has("ObsError", v)
                        else np.full(n, MISSING_F32) for v in simulated], axis=1).reshape(n, len(simulated))
        return cls(np.zeros((n, len(simulated)), dtype=np.int32), err.copy())

    def error_f64(self) -> np.ndarray:
        return np.where(self.obserr == MISSING_F32, MISSING, self.obserr.astype(np.float64))


def _f32(a) -> np.ndarray:
    """binary64 -> binary32 the way ``ObsDataVector``/``GeoVaLs::get`` convert (missing -> missing)."""

    a = np.asarray(a)
    if a.dtype == np.float32:
        return a
    if a.dtype.kind == "f":
        return np.where(a == MISSING, MISSING_F32, a).astype(np.float32)
    return a


def _int_missing(obs: ObsSpace, group: str, var: str) -> np.ndarray:
    a = np.asarray(obs.get(group, var))
    if a.dtype.kind not in "iu":
        raise FilterRefusal(f"{group}/{var} is not an integer variable")
    return a.astype(np.int32)


# ---------------------------------------------------------------------------------------------
# ObsFilterData
# ---------------------------------------------------------------------------------------------
@dataclass
class FilterData:
    """What a filter reads (``ufo::ObsFilterData``), one obs space at one stage."""

    obs: ObsSpace
    simulated: tuple[str, ...]
    qc: QCState
    mode: str = "correct"
    geovals: Mapping[str, np.ndarray] | None = None
    hofx: np.ndarray | None = None          # (nlocs, nvars) binary64, MISSING where failed

    @property
    def nlocs(self) -> int:
        return self.obs.n_locs

    def _col(self, var: str) -> int:
        try:
            return self.simulated.index(var)
        except ValueError:
            raise FilterRefusal(f"{var!r} is not a simulated variable of {self.obs.name}") from None

    def get(self, name: str, options: Mapping | None = None) -> np.ndarray:
        """``ObsFilterData::get``: binary32 for real data, int32 for integer data."""

        group, _, var = name.partition("/")
        if not var:
            raise FilterRefusal(f"filter variable {name!r} has no group")
        if group == "ObsFunction":
            return obs_function(var, self, options or {})
        if group == "HofX":
            if self.hofx is None:
                raise FilterRefusal(f"{name}: H(x) is not available before the post stage")
            return _f32(self.hofx[:, self._col(var)])
        if group == "GeoVaLs":
            if self.geovals is None:
                raise FilterRefusal(f"{name}: GeoVaLs are not available at the pre stage")
            gv = np.asarray(self.geovals[var])
            if gv.ndim == 2 and gv.shape[1] != 1:
                raise FilterRefusal(f"{name}: only single-level (surface) GeoVaLs are ported in filters")
            return _f32(gv.reshape(-1))
        if group == "ObsErrorData":
            return self.qc.obserr[:, self._col(var)].copy()
        if group == "QCflagsData":
            return self.qc.flags[:, self._col(var)].copy()
        if not self.obs.has(group, var):
            raise FilterRefusal(f"obs space {self.obs.name!r} has no {name}")
        a = np.asarray(self.obs.get(group, var))
        if a.dtype.kind == "f":
            return _f32(a)
        if a.dtype.kind in "iu":
            return a.astype(np.int32)
        raise FilterRefusal(f"{name}: {a.dtype} data are not ported in filters")


def required_groups(name: str, options: Mapping | None = None) -> set[str]:
    """The data groups a variable needs (an obs function's inputs, recursively)."""

    group, _, var = name.partition("/")
    if group != "ObsFunction":
        return {group}
    if var not in OBS_FUNCTIONS:
        raise FilterRefusal(f"ObsFunction/{var} is not ported (ported: {', '.join(OBS_FUNCTIONS)})")
    out: set[str] = set()
    for need in OBS_FUNCTIONS[var][1](options or {}):
        out |= required_groups(need)
    return out


# ---------------------------------------------------------------------------------------------
# obs functions
# ---------------------------------------------------------------------------------------------
def _velocity(d: FilterData, o: Mapping) -> np.ndarray:
    grp = o.get("type", "ObsValue")
    u = d.get(f"{grp}/{o.get('eastward wind variable', 'windEastward')}")
    v = d.get(f"{grp}/{o.get('northward wind variable', 'windNorthward')}")
    ok = (u != MISSING_F32) & (v != MISSING_F32)
    with np.errstate(over="ignore", invalid="ignore"):
        s = np.sqrt(u * u + v * v)
    return np.where(ok, s, MISSING_F32).astype(np.float32)


def _winds(d: FilterData, o: Mapping):
    hofx = o.get("test_hofx", "HofX")
    return (d.get("ObsValue/windEastward"), d.get("ObsValue/windNorthward"),
            d.get(f"{hofx}/windEastward"), d.get(f"{hofx}/windNorthward"))


def _wind_dir_angle_diff(d: FilterData, o: Mapping) -> np.ndarray:
    u, v, um, vm = _winds(d, o)
    min_uv = max(np.float32(0.0001), np.float32(o.get("minimum_uv", 0.5)))
    deg = 57.29577951308232
    if d.mode == "exact":  # std::atan2(float, float) is binary32, the host's (NumPy's) words
        atan2 = np.arctan2
    else:  # correct mode: the correctly rounded binary32, the same on every host
        from woof.core.atan2f_cr import atan2f as atan2
    with np.errstate(over="ignore", invalid="ignore"):
        wo = atan2(-u, -v).astype(np.float64) * deg
        wm = atan2(-um, -vm).astype(np.float64) * deg
        diff = np.minimum(np.minimum(np.abs(wo - wm), np.abs(wo - wm + 360.0)), np.abs(wo - wm - 360.0))
    out = np.where((np.abs(u) < min_uv) & (np.abs(v) < min_uv), np.float32(0.0), diff.astype(np.float32))
    return np.where((u != MISSING_F32) & (v != MISSING_F32), out, MISSING_F32).astype(np.float32)


def _lnvd(d: FilterData, o: Mapping) -> np.ndarray:
    u, v, um, vm = _winds(d, o)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        vd = np.sqrt((u - um) * (u - um) + (v - vm) * (v - vm))
        sp2 = u * u + v * v
        out = np.where(sp2 > np.float32(1.01), vd / np.log(np.sqrt(sp2)), vd).astype(np.float32)
    return np.where((u != MISSING_F32) & (v != MISSING_F32), out, MISSING_F32).astype(np.float32)


def _winds_spdb(d: FilterData, o: Mapping) -> np.ndarray:
    try:
        wndtype = [int(x) for x in o["wndtype"]]
        emin = np.asarray(o["error_min"], dtype=np.float32)
        emax = np.asarray(o["error_max"], dtype=np.float32)
        cgross = np.asarray(o["cgross"], dtype=np.float32)
        var = str(o["variable"])
    except KeyError as exc:
        raise FilterRefusal(f"WindsSPDBCheck needs {exc.args[0]!r}") from None
    if not (len(wndtype) == len(emin) == len(emax) == len(cgross)):
        raise FilterRefusal("WindsSPDBCheck: wndtype, error_min, error_max and cgross differ in length")
    if var not in ("windEastward", "windNorthward"):
        raise FilterRefusal(f"WindsSPDBCheck: variable {var!r}")
    u, v, um, vm = _winds(d, o)
    itype = d.get(f"ObsType/{var}")
    pres = d.get("MetaData/pressure")
    err = d.get(f"{o.get('test_obserr', 'ObsErrorData')}/{var}")
    flg = d.get(f"{o.get('test_qcflag', 'QCflagsData')}/{var}")
    out = np.full(d.nlocs, np.float32(1.0e20), dtype=np.float32)
    f32 = np.float32
    for j in range(d.nlocs):
        it = int(itype[j])
        if it not in wndtype:
            continue
        ii = wndtype.index(it)
        qcgross, errmax, errmin = cgross[ii], emax[ii], emin[ii]
        udiff, vdiff = f32(u[j] - um[j]), f32(v[j] - vm[j])
        residual = f32(np.sqrt(f32(udiff * udiff + vdiff * vdiff)))
        if it in (244, 245, 246, 253, 254, 257, 258, 259) and u[j] != MISSING_F32 and v[j] != MISSING_F32:
            presw = f32(0.01 * float(pres[j]))
            spdb = f32(np.sqrt(f32(u[j] * u[j] + v[j] * v[j])) - np.sqrt(f32(um[j] * um[j] + vm[j] * vm[j])))
            if spdb < 0.0:
                if (it == 244 or 257 <= it <= 259 or (it in (245, 246) and 300.0 < presw < 400.0)
                        or (it in (253, 254) and 200.0 < presw < 400.0)):
                    qcgross = f32(0.7 * float(qcgross))
        if flg[j] == 0:
            e = max(errmin, min(f32(err[j]), errmax))
            comp = udiff if var == "windEastward" else vdiff
            with np.errstate(divide="ignore", invalid="ignore"):
                out[j] = f32(f32(qcgross * e) * f32(abs(comp) / residual))
    return out


def _wind_inputs(o: Mapping) -> list[str]:
    h = o.get("test_hofx", "HofX")
    return ["ObsValue/windEastward", "ObsValue/windNorthward", f"{h}/windEastward", f"{h}/windNorthward"]


OBS_FUNCTIONS: dict[str, tuple[Callable, Callable[[Mapping], list[str]]]] = {
    "Velocity": (_velocity, lambda o: [f"{o.get('type', 'ObsValue')}/windEastward"]),
    "WindDirAngleDiff": (_wind_dir_angle_diff, _wind_inputs),
    "SatWindsLNVDCheck": (_lnvd, _wind_inputs),
    "WindsSPDBCheck": (_winds_spdb, lambda o: [*_wind_inputs(o), "MetaData/pressure", "QCflagsData/x",
                                               "ObsErrorData/x", "ObsType/x"]),
}


def obs_function(name: str, data: FilterData, options: Mapping) -> np.ndarray:
    if name not in OBS_FUNCTIONS:
        raise FilterRefusal(f"ObsFunction/{name} is not ported (ported: {', '.join(OBS_FUNCTIONS)})")
    return OBS_FUNCTIONS[name][0](data, options)


# ---------------------------------------------------------------------------------------------
# where
# ---------------------------------------------------------------------------------------------
def _int_set(spec) -> set[int]:
    out: set[int] = set()
    items = spec if isinstance(spec, (list, tuple)) else str(spec).split(",")
    for item in items:
        s = str(item).strip()
        if "-" in s[1:]:  # a range a-b (non-negative bounds, as UFO's parseIntSet)
            a, b = s.split("-", 1)
            out.update(range(int(a), int(b) + 1))
        elif s:
            out.add(int(s))
    return out


def _as_f32(a: np.ndarray) -> np.ndarray:
    """An integer variable read as float (``ObsFilterData::get`` into floats): missing -> missing."""

    if a.dtype == np.float32:
        return a
    return np.where(a == MISSING_INT, MISSING_F32, a.astype(np.float32))


def _var_spec(v) -> tuple[str, Mapping]:
    if isinstance(v, Mapping):
        bad = set(v) - {"name", "options"}
        if bad:
            raise FilterRefusal(f"variable {v.get('name')!r}: {sorted(bad)} are not ported")
        return str(v["name"]), dict(v.get("options") or {})
    return str(v), {}


WHERE_KEYS = {"variable", "minvalue", "maxvalue", "is_in", "is_not_in", "is_defined", "is_not_defined"}


def process_where(where: Sequence[Mapping], data: FilterData, operator: str = "and") -> np.ndarray:
    """``ufo::processWhere``: the locations a filter applies to."""

    n = data.nlocs
    if not where:
        return np.ones(n, dtype=bool)
    if operator not in ("and", "or"):
        raise FilterRefusal(f"where operator {operator!r}")
    # Each test of each clause is combined into ``where`` on its own (processWhere.cc), so under
    # ``or`` a clause with two tests is their union, and a clause with no test adds nothing.
    tests = []
    for clause in where:
        bad = set(clause) - WHERE_KEYS
        if bad:
            raise FilterRefusal(f"where: {sorted(bad)} are not ported")
        name, opts = _var_spec(clause["variable"])
        x = data.get(name, opts)
        is_float = x.dtype == np.float32
        miss = (x == MISSING_F32) if is_float else (x == MISSING_INT)
        if "minvalue" in clause or "maxvalue" in clause:
            cast = np.float32 if is_float else np.float64
            lo, hi = clause.get("minvalue"), clause.get("maxvalue")
            xv = x.astype(cast)
            m = np.ones(n, dtype=bool)
            if lo is not None:
                m &= miss | ~(xv < cast(lo))
            if hi is not None:
                m &= miss | ~(xv > cast(hi))
            tests.append(m)
        if clause.get("is_defined"):
            tests.append(~miss)
        if clause.get("is_not_defined"):
            tests.append(miss.copy())
        for key in ("is_in", "is_not_in"):
            if key in clause:
                if is_float:
                    raise FilterRefusal(f"where: {key} takes integer variables only ({name})")
                isin = np.isin(x, list(_int_set(clause[key])))
                tests.append(isin if key == "is_in" else ~miss & ~isin)
    if operator == "and":
        return np.logical_and.reduce(tests) if tests else np.ones(n, dtype=bool)
    return np.logical_or.reduce(tests) if tests else np.zeros(n, dtype=bool)


# ---------------------------------------------------------------------------------------------
# filters
# ---------------------------------------------------------------------------------------------
COMMON = {"filter", "filter variables", "where", "where operator", "action", "actions", "apply at iterations",
          "defer to post"}


def _iterations(spec) -> set[int]:
    return _int_set(spec)


@dataclass
class Filter:
    """One UFO filter: its stage, the locations it flags, and its action."""

    config: Mapping
    simulated: tuple[str, ...]
    filter_vars: tuple[str, ...] = field(init=False)
    stage: str = field(init=False)

    name = ""
    qc_flag = 0
    keys = frozenset()

    def __post_init__(self) -> None:
        bad = set(self.config) - COMMON - set(self.keys)
        if bad:
            raise FilterRefusal(f"{self.name}: options {sorted(bad)} are not ported")
        fv = self.config.get("filter variables")
        self.filter_vars = (tuple(_var_spec(v)[0] for v in fv) if fv else self.simulated)
        for v in self.filter_vars:
            if v not in self.simulated:
                raise FilterRefusal(f"{self.name}: filter variable {v!r} is not simulated")
        actions = self.config.get("actions") or ([self.config["action"]] if "action" in self.config else [])
        self.actions = [dict(a) for a in actions] or [{"name": "reject"}]
        if any(a.get("name") == "reject" for a in self.actions[:-1]):
            raise FilterRefusal(f"{self.name}: an action that sets QC flags must be the last (FilterBase)")
        for a in self.actions:
            if a.get("name") not in ("reject", "inflate error", "assign error"):
                raise FilterRefusal(f"{self.name}: action {a.get('name')!r} is not ported")
            if a["name"] == "inflate error" and "inflation factor" not in a:
                raise FilterRefusal(f"{self.name}: inflate error needs 'inflation factor' (variables are not ported)")
            if a["name"] == "assign error" and "error parameter" not in a and "error parameter vector" not in a:
                raise FilterRefusal(f"{self.name}: assign error needs 'error parameter' or 'error parameter vector'")
        groups: set[str] = set()
        for clause in self.config.get("where") or ():
            groups |= required_groups(*_var_spec(clause["variable"]))
        groups |= self.required()
        if groups & {"HofX", "ObsDiag", "ObsBiasData"} or self.config.get("defer to post"):
            self.stage = "post"
        elif "GeoVaLs" in groups:
            self.stage = "prior"
        else:
            self.stage = "pre"

    def required(self) -> set[str]:
        return set()

    def geovars(self) -> set[str]:
        out = set()
        for name in self._names():
            if name.startswith("GeoVaLs/"):
                out.add(name.split("/", 1)[1])
        for clause in self.config.get("where") or ():
            n = _var_spec(clause["variable"])[0]
            if n.startswith("GeoVaLs/"):
                out.add(n.split("/", 1)[1])
        return out

    def _names(self) -> list[str]:
        return []

    def applies_at(self, iteration: int) -> bool:
        spec = self.config.get("apply at iterations")
        if spec is None:
            return iteration == 0
        return iteration in _iterations(spec)

    # flagged: (nlocs, len(filter_vars)) bool
    def flag(self, apply: np.ndarray, data: FilterData, vars: tuple[str, ...]) -> np.ndarray:
        raise NotImplementedError

    def run(self, data: FilterData) -> None:
        """``FilterBase::doFilter``."""

        apply = process_where(self.config.get("where") or (), data, self.config.get("where operator", "and"))
        vars = self.filter_vars
        flagged = self.flag(apply, data, vars)
        qc = data.qc
        for a in self.actions:
            for jv, var in enumerate(vars):
                iv = data._col(var)
                f = flagged[:, jv]
                passing = qc.flags[:, iv] == PASS
                if a["name"] == "reject":
                    qc.flags[f & passing, iv] = self.qc_flag
                elif a["name"] == "inflate error":
                    sel = f & passing
                    qc.obserr[sel, iv] = (qc.obserr[sel, iv] * np.float32(a["inflation factor"])).astype(np.float32)
                else:
                    e = (np.float32(a["error parameter"]) if "error parameter" in a
                         else np.float32(a["error parameter vector"][jv]))
                    if e != MISSING_F32:
                        qc.obserr[f, iv] = e


class PreQC(Filter):
    name, qc_flag, keys = "PreQC", PREQC, frozenset({"inputQC", "minvalue", "maxvalue"})

    def flag(self, apply, data, vars):
        lo, hi = int(self.config.get("minvalue", 0)), int(self.config.get("maxvalue", 0))
        grp = self.config.get("inputQC", "PreQC")
        out = np.zeros((data.nlocs, len(vars)), dtype=bool)
        for jv, v in enumerate(vars):
            q = _int_missing(data.obs, grp, v)
            out[:, jv] = apply & ((q == MISSING_INT) | (q > hi) | (q < lo))
        return out


class DomainCheck(Filter):
    name, qc_flag = "Domain Check", DOMAIN

    def flag(self, apply, data, vars):
        return np.repeat(~apply[:, None], len(vars), axis=1)


class BlackList(Filter):
    name, qc_flag = "BlackList", BLACK

    def flag(self, apply, data, vars):
        return np.repeat(apply[:, None], len(vars), axis=1)


class PerformAction(Filter):
    name, qc_flag = "Perform Action", 0

    def __post_init__(self):
        if "action" not in self.config and "actions" not in self.config:
            raise FilterRefusal("Perform Action needs an action")
        super().__post_init__()

    def flag(self, apply, data, vars):
        return np.repeat(apply[:, None], len(vars), axis=1)


def _bounds(x: np.ndarray, lo, hi, apply, min_excl=False, max_excl=False, missing_out=False) -> np.ndarray:
    """``flagWhereOutOfBounds`` / ``flagWhereDiffOut`` (binary32)."""

    flagged = np.zeros(x.shape, dtype=bool)
    good = x != MISSING_F32
    if lo is not None:
        lo = np.float32(lo)
        flagged |= good & ((x < lo) | (min_excl & (x <= lo)))
    if hi is not None:
        hi = np.float32(hi)
        flagged |= good & ((x > hi) | (max_excl & (x >= hi)))
    if missing_out:
        flagged |= ~good
    return flagged & apply


class BoundsCheck(Filter):
    name, qc_flag = "Bounds Check", BOUNDS
    keys = frozenset({"minvalue", "maxvalue", "test variables", "minvalue exclusive", "maxvalue exclusive",
                      "treat missing as out of bounds", "flag all filter variables if any test variable is out of bounds"})

    def _tests(self):
        return [_var_spec(v) for v in self.config.get("test variables") or ()]

    def _names(self):
        return [n for n, _ in self._tests()]

    def required(self):
        out: set[str] = set()
        for n, o in self._tests():
            out |= required_groups(n, o)
        return out

    def flag(self, apply, data, vars):
        c = self.config
        kw = dict(min_excl=bool(c.get("minvalue exclusive", False)), max_excl=bool(c.get("maxvalue exclusive", False)),
                  missing_out=bool(c.get("treat missing as out of bounds", True)))  # UFO's default
        lo, hi = c.get("minvalue"), c.get("maxvalue")
        tests = self._tests()
        if tests:
            vals = [data.get(n, o) for n, o in tests]
            if len(vals) == 1 or c.get("flag all filter variables if any test variable is out of bounds"):
                anyout = np.zeros(data.nlocs, dtype=bool)
                for x in vals:
                    anyout |= _bounds(x, lo, hi, apply, **kw)
                return np.repeat(anyout[:, None], len(vars), axis=1)
            if len(vals) != len(vars):
                raise FilterRefusal("Bounds Check: test variables and filter variables differ in number")
            return np.stack([_bounds(x, lo, hi, apply, **kw) for x in vals], axis=1)
        return np.stack([_bounds(data.get(f"ObsValue/{v}"), lo, hi, apply, **kw) for v in vars], axis=1)


class DifferenceCheck(Filter):
    name, qc_flag = "Difference Check", DIFFREF
    keys = frozenset({"reference", "value", "minvalue", "maxvalue", "threshold", "minvalue exclusive",
                      "maxvalue exclusive"})

    def _names(self):
        return [str(self.config["reference"]), str(self.config["value"])]

    def required(self):
        if "reference" not in self.config or "value" not in self.config:
            raise FilterRefusal("Difference Check needs reference and value")
        return required_groups(str(self.config["reference"])) | required_groups(str(self.config["value"]))

    def flag(self, apply, data, vars):
        c = self.config
        ref, val = (_as_f32(data.get(str(c[k]))) for k in ("reference", "value"))
        lo, hi = c.get("minvalue"), c.get("maxvalue")
        if c.get("threshold") is not None:
            t = np.float32(c["threshold"])
            lo, hi = -t, t
        miss = (ref == MISSING_F32) | (val == MISSING_F32)
        diff = np.where(miss, np.float32(0), (val - ref).astype(np.float32))
        f = _bounds(diff, lo, hi, np.ones_like(apply), bool(c.get("minvalue exclusive", False)),
                    bool(c.get("maxvalue exclusive", False)))
        f = apply & (miss | f)
        return np.repeat(f[:, None], len(vars), axis=1)


class BackgroundCheck(Filter):
    name, qc_flag = "Background Check", FGUESS
    keys = frozenset({"threshold", "absolute threshold", "function absolute threshold"})

    def __post_init__(self):
        for k in ("threshold", "absolute threshold"):
            v = self.config.get(k)
            if v is not None and not isinstance(v, (int, float)):
                raise FilterRefusal(f"Background Check: {k} must be a number (filter-data thresholds are not ported)")
        super().__post_init__()
        c = self.config
        if not (c.get("threshold") is not None or c.get("absolute threshold") is not None
                or c.get("function absolute threshold")):
            raise FilterRefusal("Background Check needs a threshold")
        if c.get("function absolute threshold") and (c.get("threshold") is not None
                                                     or c.get("absolute threshold") is not None):
            raise FilterRefusal("Background Check: function absolute threshold excludes the other thresholds")

    def required(self):
        out = {"HofX"}
        for n, o in (_var_spec(v) for v in self.config.get("function absolute threshold") or ()):
            out |= required_groups(n, o)
        return out

    def flag(self, apply, data, vars):
        c, qc = self.config, data.qc
        out = np.zeros((data.nlocs, len(vars)), dtype=bool)
        fat = c.get("function absolute threshold")
        thr_fn = data.get(*_var_spec(fat[0])) if fat else None
        for jv, v in enumerate(vars):
            iv = data._col(v)
            obs, hofx = data.get(f"ObsValue/{v}"), data.get(f"HofX/{v}")
            err = qc.obserr[:, iv]
            live = apply & (qc.flags[:, iv] == PASS) & (err != MISSING_F32)
            if np.any(live & ((obs == MISSING_F32) | (hofx == MISSING_F32))):
                raise FilterRefusal(f"Background Check: {v} has a passing observation with a missing value or H(x)")
            if thr_fn is not None:
                zz = thr_fn
            else:
                abs_thr = np.full(data.nlocs, FLT_MAX if c.get("absolute threshold") is None
                                  else np.float32(c["absolute threshold"]), dtype=np.float32)
                if c.get("threshold") is None:
                    zz = abs_thr
                else:
                    with np.errstate(over="ignore"):  # a missing error is never live
                        zz = np.minimum(abs_thr, (np.float32(c["threshold"]) * err).astype(np.float32))
            with np.errstate(over="ignore", invalid="ignore"):
                dep = np.abs((hofx - obs).astype(np.float32))
            out[:, jv] = live & (dep > zz)
        return out


class ROobserror(Filter):
    """``ROobserror`` with ``errmodel: NCEP`` for refractivity (``refractivity_obserr_NCEP``)."""

    name, qc_flag = "ROobserror", ROOBSERROR_FLAG
    keys = frozenset({"variable", "errmodel", "n_horiz"})

    def __post_init__(self):
        super().__post_init__()
        if self.config.get("errmodel", "NBAM") != "NCEP":
            raise FilterRefusal(f"ROobserror: errmodel {self.config.get('errmodel', 'NBAM')!r} (NCEP is ported)")
        if self.simulated[0] != "atmosphericRefractivity":
            raise FilterRefusal("ROobserror: only atmosphericRefractivity (NCEP) is ported")

    def run(self, data: FilterData) -> None:
        from .ufo import _math

        m = _math(data.mode)
        qc = data.qc
        z = data.obs.get_f64("MetaData", "height")
        lat = data.obs.get_f64("MetaData", "latitude")
        h = z / 1000.0
        c = lambda x: float(np.float32(x))  # noqa: E731  Fortran default-real literals, promoted
        mid = np.where(np.abs(lat) >= 20.0, c(-1.321) + c(0.341) * h - c(0.005) * h ** 2,
                       np.where(h > 10.0, c(2.013) - c(0.060) * h + c(0.0045) * h ** 2,
                                c(-1.18) + c(0.058) * h + c(0.025) * h ** 2))
        err = 1.0 / np.abs(np.asarray(m.exp(mid), dtype=np.float64))
        ok = qc.flags[:, 0] == PASS
        qc.obserr[:, 0] = _f32(np.where(ok, err, MISSING))


FILTERS: dict[str, type[Filter]] = {
    "PreQC": PreQC, "Domain Check": DomainCheck, "BlackList": BlackList, "Bounds Check": BoundsCheck,
    "Difference Check": DifferenceCheck, "Background Check": BackgroundCheck, "Perform Action": PerformAction,
    "ROobserror": ROobserror,
}


def make_filter(config: Mapping, simulated: Sequence[str]) -> Filter:
    name = config.get("filter")
    if name not in FILTERS:
        raise FilterRefusal(f"filter {name!r} is not ported (ported: {', '.join(FILTERS)})")
    return FILTERS[name](dict(config), tuple(simulated))


# ---------------------------------------------------------------------------------------------
# ObsFilters + QCmanager
# ---------------------------------------------------------------------------------------------
class ObsFilters:
    """``ufo::ObsFilters`` (``obs filters``, the automatic staging) plus ``ufo::QCmanager``."""

    def __init__(self, configs: Sequence[Mapping], simulated: Sequence[str]):
        self.simulated = tuple(simulated)
        self.filters = [make_filter(c, simulated) for c in configs]

    def __bool__(self) -> bool:
        return bool(self.filters)

    def geovars(self) -> set[str]:
        out: set[str] = set()
        for f in self.filters:
            out |= f.geovars()
        return out

    def _stage(self, stage: str, data: FilterData, iteration: int) -> None:
        for f in self.filters:
            if f.stage == stage and f.applies_at(iteration):
                f.run(data)

    def pre(self, data: FilterData, iteration: int) -> None:
        """``QCmanager::preSetQc`` and the pre filters."""

        qc = data.qc
        for jv, v in enumerate(self.simulated):
            y = data.obs.get("ObsValue", v) if data.obs.has("ObsValue", v) else None
            bad = qc.flags[:, jv] == MISSING_INT
            if y is None:
                bad |= True
            else:
                bad |= _f32(y) == MISSING_F32
            qc.flags[bad, jv] = MISSING_FLAG
        self._stage("pre", data, iteration)

    def prior(self, data: FilterData, iteration: int) -> None:
        self._stage("prior", data, iteration)

    def post(self, data: FilterData, iteration: int) -> None:
        """``QCmanager::postSetQc``, the post filters, ``QCmanager::finalSetQc`` and the error mask."""

        qc = data.qc
        qc.flags[(qc.flags == PASS) & (data.hofx == MISSING)] = HFAILED
        self._stage("post", data, iteration)
        qc.flags[(qc.flags == PASS) & (qc.obserr == MISSING_F32)] = MISSING_FLAG
        qc.obserr[qc.flags != PASS] = MISSING_F32


# ---------------------------------------------------------------------------------------------
# Huber VarQC (woof's; opt-in)
# ---------------------------------------------------------------------------------------------
def huber_options(value) -> float | None:
    """``varqc:`` of an obs space -> the Huber threshold delta (None when off)."""

    if value is None or value is False:
        return None
    if not isinstance(value, Mapping) or set(value) - {"huber"}:
        raise FilterRefusal("varqc: give {huber: <delta>} (the Huber threshold in obs-error units)")
    delta = float(value["huber"])
    if not np.isfinite(delta) or delta <= 0.0:
        raise FilterRefusal(f"varqc: huber delta must be positive, not {delta}")
    return delta


def huber_rho(z: np.ndarray, delta: float) -> np.ndarray:
    """The Huber norm of normalised departures z."""

    a = np.abs(z)
    return np.where(a <= delta, 0.5 * z * z, delta * a - 0.5 * delta * delta)


def huber_error(err: np.ndarray, d: np.ndarray, delta: float) -> np.ndarray:
    """The reweighted error sigma max(1, sqrt(|z| / delta)), z = d / sigma (IRLS about this state)."""

    z = np.abs(d) / err
    return err * np.sqrt(np.maximum(1.0, z / delta))


#: the smallest IRLS weight a VarQC family uses, so the reweighted error sigma / sqrt(w) stays finite
VARQC_WEIGHT_FLOOR = 1.0e-30
VARQC_FAMILIES = ("huber", "andersson_jarvinen", "student_t")


@dataclass(frozen=True)
class VarQC:
    """One obs space's robust-norm family and its parameters (:func:`varqc_options`).

    :meth:`rho` is the norm of normalised departures z = d / sigma, :meth:`weight` the IRLS weight w
    with d rho / dz = w z, and :meth:`error` the reweighted error about the loop's state.
    """

    family: str
    delta: float | None = None                  # huber
    gross_error_probability: float | None = None  # andersson_jarvinen: A
    half_width: float | None = None             # andersson_jarvinen: D
    nu: float | None = None                     # student_t

    @property
    def is_gaussian(self) -> bool:
        """True when the family is the plain Gaussian Jo (Andersson-Jarvinen with A = 0)."""

        return self.family == "andersson_jarvinen" and self.gross_error_probability == 0.0

    def _log_gamma(self) -> float:
        a, d = self.gross_error_probability, self.half_width
        return -np.inf if a == 0.0 else float(np.log(a / (1.0 - a) * np.sqrt(2.0 * np.pi) / (2.0 * d)))

    def rho(self, z: np.ndarray) -> np.ndarray:
        """The robust norm of the normalised departures z."""

        z = np.asarray(z, dtype=np.float64)
        if self.family == "huber":
            return huber_rho(z, self.delta)
        if self.family == "student_t":
            return 0.5 * (self.nu + 1.0) * np.log1p(z * z / self.nu)
        half = 0.5 * z * z
        lg = self._log_gamma()
        if lg == -np.inf:
            return half
        return np.log1p(np.exp(lg)) - np.logaddexp(-half, lg)

    def weight(self, z: np.ndarray) -> np.ndarray:
        """The IRLS weight w(z) = (d rho / dz) / z."""

        z = np.asarray(z, dtype=np.float64)
        if self.family == "huber":
            return np.minimum(1.0, self.delta / np.maximum(np.abs(z), np.finfo(np.float64).tiny))
        if self.family == "student_t":
            return (self.nu + 1.0) / (self.nu + z * z)
        w = np.exp(-np.logaddexp(0.0, 0.5 * z * z + self._log_gamma()))
        return np.maximum(w, VARQC_WEIGHT_FLOOR)

    def error(self, err: np.ndarray, d: np.ndarray) -> np.ndarray:
        """The reweighted error sigma / sqrt(w), z = d / sigma (IRLS about this state)."""

        if self.family == "huber":
            return huber_error(err, d, self.delta)
        return err / np.sqrt(self.weight(d / err))


def varqc_options(value) -> VarQC | None:
    """``varqc:`` of an obs space -> its :class:`VarQC` (None when off); exactly one family, else refuse."""

    if value is None or value is False:
        return None
    if not isinstance(value, Mapping) or len(value) != 1 or next(iter(value)) not in VARQC_FAMILIES:
        raise FilterRefusal(f"varqc: give exactly one of {{huber: <delta>}}, {{andersson_jarvinen: "
                            f"{{gross_error_probability: A, half_width: D}}}} or {{student_t: {{nu: nu}}}}, "
                            f"not {dict(value) if isinstance(value, Mapping) else value!r}")
    family, body = next(iter(value.items()))
    if family == "huber":
        return VarQC("huber", delta=huber_options(value))

    def number(name: str, v) -> float:
        try:
            x = float(v)
        except (TypeError, ValueError):
            raise FilterRefusal(f"varqc: {family} {name} must be a number, not {v!r}") from None
        if not np.isfinite(x):
            raise FilterRefusal(f"varqc: {family} {name} must be finite, not {x}")
        return x

    keys = {"andersson_jarvinen": {"gross_error_probability", "half_width"}, "student_t": {"nu"}}[family]
    if not isinstance(body, Mapping) or set(body) != keys:
        raise FilterRefusal(f"varqc: {family} needs exactly the keys {sorted(keys)}, not "
                            f"{sorted(body) if isinstance(body, Mapping) else body!r}")
    if family == "student_t":
        nu = number("nu", body["nu"])
        if nu <= 0.0:
            raise FilterRefusal(f"varqc: student_t nu must be positive, not {nu}")
        return VarQC("student_t", nu=nu)
    a, d = number("gross_error_probability", body["gross_error_probability"]), number("half_width", body["half_width"])
    if not 0.0 <= a < 1.0:
        raise FilterRefusal(f"varqc: andersson_jarvinen gross_error_probability must be in [0, 1), not {a}")
    if d <= 0.0:
        raise FilterRefusal(f"varqc: andersson_jarvinen half_width must be positive, not {d}")
    return VarQC("andersson_jarvinen", gross_error_probability=a, half_width=d)
