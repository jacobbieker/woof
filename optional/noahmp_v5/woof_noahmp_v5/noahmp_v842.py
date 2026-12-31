# WOOF-OPTIN: noahmp-v5
"""Noah-MP v5.0 on the hex MPAS v8.4.2 suite route's resident GPU path (R2): ``config_lsm_scheme='sf_noahmp'``.

UCAR's Noah-MP terms govern this module (../LICENSE), not the Apache License 2.0.  The licence gate
(woof.hex.licence_gate.install_optional_port) registers it as ``woof.hex.mpasphys.noahmp_v842`` for a run that names
``--licence-opt-in ucar-noahmp``; importing it registers sf_noahmp with the resident land-surface slot and its
init with the ported framework (:func:`_register`).  Nothing registers without the opt-in, and sf_noahmp then stays
refused by name, as in every distribution.

What runs, as MPAS-A v8.4.2 runs it:

* init_lsm_noahmp (mpas_atmphys_lsm_noahmpinit.F), at physics_init after the microphysics' init:
  noahmp_read_dimensions and noahmp_read_namelist (here, with MPAS's refusals of iopt_soil = 4, crop, irrigation
  and tile drainage), NoahmpIOVarInitDefault and NoahmpReadTable (host_init: the NoahmpIO state they leave, word for
  word), then noahmp_init, NoahmpInitMain and NoahmpSnowInitMain translated (kernels/noahmp_v5.cuh,
  tools/mpas_glue.py) on the device.  The NoahmpIO state stays on the device for the run, as MPAS's module
  variable mpas_noahmp stays in memory.
* driver_lsm_noahmp (mpas_atmphys_driver_lsm_noahmp.F) each land-surface step: lsm_noahmp_fromMPAS (and its
  sounding), NoahmpDriverMain, lsm_noahmp_toMPAS, translated, on the slot's resident pools.

The pools the glue binds are given to the kernels in arenas of NoahmpIO's layout (``NmpPools``): gathered from the
resident fields before a call and the fields it writes scattered back after, so the kernels hold no device
addresses (the same code runs on Metal).

RP6 (correct mode, ``config_pbl_interval``): Noah-MP steps by MPAS's model time step (dtbl, noahmpinit.F:289); in
correct mode it steps by dt_pbl, the interval the land surface is called at.  Without config_pbl_interval the two
are the same word.

OB6 and FQ37 (correct mode; they act under ``config_noahmp_iopt_runsrf = 8``): RunoffSurfaceDynamicVic reads DepthYTmp
before setting it on the two branches where the inflow exceeds the point infiltration capacity (exact mode gives
gfortran's frame word there, tools/translate.py DYNAMIC_VIC_WORD; OB6 a defined start), and its iteration 3 raises a
negative base in RunoffInfilExcessDynamicVic (exact mode keeps glibc's NaN; FQ37 floors the base at 0).  FQ38 floors
the top-layer moisture the infiltration capacity is computed from at 0 (a soil substep can leave it negative, a NaN
capacity in exact mode).  With all three, no NaN arises in dynamic VIC, so gfortran's minss NaN select and glibc's negative-base powf word, which exact mode
keeps, are not reached.  column.TEXT_CORRECTIONS says what each changes and why; the step compiles the translation
with the applied findings' text (:data:`TEXT_FINDINGS`).
"""
from __future__ import annotations

import json
import os
import re
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import column

#: woof's suite-table name for this port (cuda_entries land_surface sf_noahmp)
SCHEME = "sf_noahmp"
#: MPAS's refusals at init (noahmp_read_namelist, mpas_atmphys_lsm_noahmpinit.F:206-210), by the same words
MPAS_REFUSALS = (("iopt_soil", lambda v: v == 4, "NOAHmp: iopt_soil = 4 is not an available option"),
                 ("iopt_crop", lambda v: v > 0, "NOAHmp: crop model is not an available option. set iopt_crop = 0"),
                 ("iopt_irr", lambda v: v > 0, "NOAHmp: irrigation is not an available option. set iopt_irr = 0"),
                 ("iopt_irrm", lambda v: v > 0, "NOAHmp: irrigation is not an available option. set iopt_irrm = 0"),
                 ("iopt_tdrn", lambda v: v > 0, "NOAHmp: drainage is not an available option. set iopt_tdrn = 0"))
OPTIONS = ("dveg", "crs", "btr", "runsrf", "runsub", "sfc", "frz", "inf", "rad", "alb", "snf", "tksno", "tbot", "stc",
           "gla", "rsf", "soil", "pedo", "crop", "irr", "irrm", "infdv", "tdrn")
#: the microphysics and convection fields fromMPAS reads only when that scheme is on (absent from the pools
#: otherwise); their arena words are then zero and never read
SCHEME_FIELDS = {("diag_physics", "sr"): "config_microp_scheme", ("diag_physics", "rainncv"): "config_microp_scheme",
                 ("diag_physics", "snowncv"): "config_microp_scheme",
                 ("diag_physics", "graupelncv"): "config_microp_scheme",
                 ("diag_physics", "raincv"): "config_convection_scheme"}
#: the frozen grid-scale amounts a microphysics without snow or graupel (Kessler) leaves unallocated
NO_FROZEN_FIELDS = (("diag_physics", "snowncv"), ("diag_physics", "graupelncv"))

KERNELS = r"""
struct NmpV842Args { NoahmpIOType io; NmpPools pools; };
__device__ static inline void nmp_v842_bind(NoahmpIOType& io, NmpPools& pools, const NoahmpIOScalars* sc,
    const NmpDesc* desc, float* f, int* ia, double* da, const NmpDesc* pdesc, float* pf, int* pi)
{
  io.s = *sc; io._f = f; io._i = ia; io._d = da; io._desc = desc;
  pools._f = pf; pools._i = pi; pools._d = 0; pools._desc = pdesc;
}

// which: 0 noahmp_init (init_lsm_noahmp), 1 lsm_noahmp_fromMPAS
extern "C" __global__ void nmp_v842_one(int which, NoahmpIOScalars* sc, const NmpDesc* desc, float* f, int* ia,
    double* da, const NmpDesc* pdesc, float* pf, int* pi, const NmpGlue* g, int* stops)
{
  if (blockIdx.x * blockDim.x + threadIdx.x != 0) return;
  NoahmpIOType io; NmpPools pools;
  nmp_v842_bind(io, pools, sc, desc, f, ia, da, pdesc, pf, pi);
  NmpGlue gl = *g;
  int stop = 0;
  if (which == 0) nmp_noahmp_init__one(io, pools, gl, io.s.its, stop);
  else nmp_lsm_noahmp_frommpas__one(io, pools, gl, io.s.its, stop);
  *sc = io.s;
  stops[0] = stop;
}

// which: 0 noahmp_init, 1 lsm_noahmp_fromMPAS, 2 NoahmpDriverMain's column then lsm_noahmp_toMPAS
extern "C" __global__ void nmp_v842_col(int which, const NoahmpIOScalars* sc, const NmpDesc* desc, float* f,
    int* ia, double* da, const NmpDesc* pdesc, float* pf, int* pi, const NmpGlue* g, int ncol, int* stops)
{
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= ncol) return;
  NoahmpIOType io; NmpPools pools;
  nmp_v842_bind(io, pools, sc, desc, f, ia, da, pdesc, pf, pi);
  NmpGlue gl = *g;
  int icol = io.s.its + k;
  int stop = 0;
  if (which == 0) {
    nmp_noahmp_init__col(io, pools, gl, icol, stop);
  } else if (which == 1) {
    nmp_lsm_noahmp_frommpas__col(io, pools, gl, icol, stop);
  } else {
    NoahmpType noahmp;
    nmp_v5_zero(noahmp);
    nmp_noahmpdrivercolumn(io, noahmp, icol);
    stop = noahmp.nmp_stop;
    if (stop == 0) nmp_lsm_noahmp_tompas__col(io, pools, gl, icol, stop);
  }
  stops[k] = stop;
}
"""


# ---------------------------------------------------------------------------------------------- the header's glue
#: the tree whose translation this module runs (column.HEADERS); rrfs_noahmp runs the same binding on the RRFSx fork's
TREE = "mpas-v842"


@lru_cache(maxsize=None)
def glue_table(tree: str = TREE) -> dict:
    """The glue's pool fields (NMPPOOL_ ids, in enum order), NmpGlue members and the fields each entry writes."""
    text = column.HEADERS[tree].read_text()
    table = json.loads(re.search(r"^// NMP_GLUE_TABLE (.*)$", text, re.M).group(1))
    enum = text[text.index("enum NmpPoolField {"):]
    order = [m.group(1) for m in re.finditer(r"(NMPPOOL_\w+) = \d+,", enum[:enum.index("};")])]
    table["order"] = order
    body = text[text.index("struct NmpGlue {") + len("struct NmpGlue {"):]
    body = body[:body.index("};")]
    members, size = [], 0
    for line in body.strip().splitlines():
        m = re.match(r"\s*(int|float|char) (\w+)(?:\[(\d+)\])?;", line)
        if not m:
            raise ValueError(f"NmpGlue member {line!r}")
        ctype, name, count = m.group(1), m.group(2), int(m.group(3) or 1)
        width = 1 if ctype == "char" else 4
        size = (size + width - 1) // width * width
        members.append((name, ctype, count, size))
        size += width * count
    table["glue_layout"] = members
    table["glue_size"] = (size + 3) // 4 * 4
    return table


def glue_bytes(values: dict, tree: str = TREE) -> np.ndarray:
    """NmpGlue as bytes, from ``values`` (every member named; char members blank-padded as Fortran's)."""
    table = glue_table(tree)
    out = bytearray(table["glue_size"])
    for name, ctype, count, offset in table["glue_layout"]:
        if name not in values:
            raise KeyError(f"NmpGlue member {name} has no value")
        value = values[name]
        if ctype == "char":
            raw = str(value).encode()[:count]
            out[offset:offset + count] = raw.ljust(count, b" ")
        else:
            dt = np.int32 if ctype == "int" else np.float32
            out[offset:offset + 4] = np.asarray(value, dtype=dt).tobytes()
    return np.frombuffer(bytes(out), dtype=np.uint8)


#: the findings this slot applies by compiling the translation's correct-mode text (column.TEXT_CORRECTIONS); the suite
#: table's land_surface sf_noahmp entry declares them with RP6 (driver_v842.table_declarations)
TEXT_FINDINGS = tuple(sorted(column.TEXT_CORRECTIONS))


def kernels(device: int = 0, tree: str = TREE, corrections: tuple = ()):
    return column.module(device, KERNELS, column.HEADERS[tree], tuple(sorted(corrections)))


@lru_cache(maxsize=None)
def layout(tree: str = TREE) -> column.Layout:
    return column.Layout(column.HEADERS[tree].read_text())


# ---------------------------------------------------------------------------------------------- NoahmpIO on the device
class NoahmpState:
    """MPAS's mpas_noahmp for the run: NoahmpIO's scalars, arenas and descriptors on the device."""

    def __init__(self, members: dict, cp, tree: str = TREE, corrections: tuple = ()):
        self.cp, self.tree = cp, tree
        #: the applied findings whose correct-mode text the kernels compile (empty: exact text)
        self.corrections = tuple(sorted(corrections))
        lay = self.layout = layout(tree)
        scalars = bytearray(lay.size)
        from .kernels.noahmp_v5_init import STATIC
        for name, (offset, ctype, count) in lay.offsets.items():
            m = members.get(name)
            if m is None and name in STATIC:
                # NoahmpIO_type's default initialisation (NoahmpIOVarType.F90), which mpas_noahmp starts with
                value = STATIC[name][-1]
                m = _member(name, 4 if STATIC[name][0] == "str" else 0, [], value.encode() if isinstance(value, str)
                            else value)
            if m is None:
                continue
            if ctype == "char":
                raw = m.value if isinstance(m.value, bytes) else str(m.value).encode()
                scalars[offset:offset + count] = raw[:count].ljust(count, b" ")
            else:
                dt = {"int": np.int32, "float": np.float32, "double": np.float64}[ctype]
                scalars[offset:offset + np.dtype(dt).itemsize] = np.asarray(m.value, dtype=dt).tobytes()
        desc = np.zeros((lay.count, 7), dtype=np.int32)
        arenas = {"f": [], "i": [], "d": []}
        sizes = {"f": 0, "i": 0, "d": 0}
        self.arrays = {}
        for name, ident in lay.ids.items():
            m = members.get(name)
            if m is None or np.ndim(m.value) == 0:
                continue
            a = np.asarray(m.value)
            which = {1: "f", 2: "d", 0: "i", 3: "i"}[m.kind]
            dt = {"f": np.float32, "d": np.float64, "i": np.int32}[which]
            flat = np.ascontiguousarray(a.astype(dt).ravel(order="F"))
            desc[ident, 0] = sizes[which]
            desc[ident, 1:4] = (list(m.lb) + [1, 1, 1])[:3]
            desc[ident, 4:7] = (list(a.shape) + [1, 1, 1])[:3]
            arenas[which].append(flat)
            self.arrays[name] = (which, sizes[which], a.shape, list(m.lb), m.kind)
            sizes[which] += flat.size
        empty = {"f": np.float32, "d": np.float64, "i": np.int32}
        self.f, self.i, self.d = (cp.asarray(np.concatenate(arenas[k]) if arenas[k] else np.zeros(1, empty[k]))
                                  for k in ("f", "i", "d"))
        self.scalars = cp.asarray(np.frombuffer(bytes(scalars), dtype=np.uint8))
        self.desc = cp.asarray(desc)
        self.kinds = {name: m.kind for name, m in members.items()}
        self.its = int(members["its"].value)
        self.ite = int(members["ite"].value)

    def members(self) -> dict:
        """The state as oracle/dump.py members (a host copy): every allocated array and every scalar."""
        lay = self.layout
        host = {"f": self.cp.asnumpy(self.f), "i": self.cp.asnumpy(self.i), "d": self.cp.asnumpy(self.d)}
        sc = self.cp.asnumpy(self.scalars).tobytes()
        out = {}
        for name, (offset, ctype, count) in lay.offsets.items():
            if ctype == "char":
                out[name] = _member(name, 4, [], sc[offset:offset + count])
            else:
                dt = {"int": np.int32, "float": np.float32, "double": np.float64}[ctype]
                kind = self.kinds.get(name, {"int": 0, "float": 1, "double": 2}[ctype])
                out[name] = _member(name, kind, [], np.frombuffer(sc, dtype=dt, count=1, offset=offset)[0])
        for name, (which, offset, shape, lb, kind) in self.arrays.items():
            count = int(np.prod(shape))
            dt = {1: np.float32, 2: np.float64, 0: np.int32, 3: np.int32}[kind]
            out[name] = _member(name, kind, lb, host[which][offset:offset + count].astype(dt).reshape(shape, order="F"))
        return out


def _member(name, kind, lb, value):
    from types import SimpleNamespace
    return SimpleNamespace(name=name, kind=kind, lb=list(lb), value=value, clen=len(value) if kind == 4 else 0)


class PoolArenas:
    """The glue's pool fields as NoahmpIO-layout arenas: Fortran order, lower bounds 1 (``NmpPools``)."""

    def __init__(self, fields: dict, cp, tree: str = TREE):
        """``fields``: NMPPOOL_ id -> the field's array (Fortran dimension order, any memory order), or None."""
        table = glue_table(tree)
        self.cp, self.fields = cp, fields
        desc = np.zeros((max(len(table["order"]), 1), 7), dtype=np.int32)
        sizes = {"f": 0, "i": 0}
        self.slots = {}
        for k, ident in enumerate(table["order"]):
            row = table["pools"][ident]
            a = fields.get(ident)
            if a is None:
                continue
            if a.ndim != row["rank"]:
                raise ValueError(f"{row['pool']}.{row['field']}: rank {a.ndim}, the glue binds rank {row['rank']}")
            desc[k, 0] = sizes[row["kind"]]
            desc[k, 1:4] = 1
            desc[k, 4:7] = (list(a.shape) + [1, 1, 1])[:3]
            self.slots[ident] = (row["kind"], sizes[row["kind"]], a.size)
            sizes[row["kind"]] += a.size
        self.f = cp.zeros(max(sizes["f"], 1), dtype=cp.float32)
        self.i = cp.zeros(max(sizes["i"], 1), dtype=cp.int32)
        self.desc = cp.asarray(desc)

    def gather(self):
        for ident, (kind, offset, size) in self.slots.items():
            arena = self.f if kind == "f" else self.i
            a = self.fields[ident]
            arena[offset:offset + size] = self.cp.asarray(a).astype(arena.dtype, copy=False).ravel(order="F")

    def scatter(self, idents):
        for ident in idents:
            if ident not in self.slots:
                continue
            kind, offset, size = self.slots[ident]
            arena = self.f if kind == "f" else self.i
            a = self.fields[ident]
            words = arena[offset:offset + size].reshape(a.shape, order="F")
            if isinstance(a, np.ndarray):
                a[...] = self.cp.asnumpy(words)
            else:
                a[...] = words


def _launch(state: NoahmpState, pools: PoolArenas, glue: np.ndarray, *, entry: str, block: int = 64):
    """One glue entry on the device: 'init' (noahmp_init), 'from' (lsm_noahmp_fromMPAS) or 'step' (prologue,
    columns, toMPAS).  Returns the device stop words (one per column, 0: none)."""
    cp = state.cp
    mod = kernels(tree=state.tree, corrections=state.corrections)
    ncol = state.ite - state.its + 1
    g = cp.asarray(glue)
    common = (state.scalars, state.desc, state.f, state.i, state.d, pools.desc, pools.f, pools.i, g)
    stops = cp.zeros(max(ncol, 1), dtype=cp.int32)
    grid = ((ncol + block - 1) // block,)
    if entry in ("init", "from"):
        which = np.int32(0 if entry == "init" else 1)
        one = cp.zeros(1, dtype=cp.int32)
        mod.get_function("nmp_v842_one")((1,), (1,), (which, *common, one))
        mod.get_function("nmp_v842_col")(grid, (block,), (which, *common, np.int32(ncol), stops))
        stops[0:1] = cp.maximum(stops[0:1], one)
    elif entry == "step":
        mod.get_function("nmp_v5_prologue")((1,), (1,), (state.scalars, state.desc, state.f, state.i, state.d))
        mod.get_function("nmp_v842_col")(grid, (block,), (np.int32(2), *common, np.int32(ncol), stops))
    else:
        raise ValueError(entry)
    return stops


# ---------------------------------------------------------------------------------------------- the framework hooks
def _configs(layout_configs) -> dict:
    return {name: int(layout_configs[f"config_noahmp_iopt_{name}"]) for name in OPTIONS}


def refusal(configs) -> str | None:
    """MPAS's own init refusals (noahmp_read_namelist), or None.  config_urban_physics runs as MPAS runs it
    (noahmp_init: sf_urban_physics = 1; no urban canopy model is coupled to Noah-MP in MPAS v8.4.2)."""
    options = _configs(configs)
    for name, test, words in MPAS_REFUSALS:
        if test(options[name[5:]]):
            return words
    return None


def _glue_values(configs, *, xice_threshold, calendar, itimestep, dt, index_qv, nsoilcomps) -> dict:
    return dict(xice_threshold=np.float32(xice_threshold), year=int(calendar["year"]), month=int(calendar["month"]),
                day=int(calendar["day"]), curr_julday=np.float32(calendar["curr_julday"]), itimestep=int(itimestep),
                time_lev=1, dt=np.float32(dt), config_do_restart=int(bool(configs["config_do_restart"])),
                config_convection_scheme=str(configs["config_convection_scheme"]),
                config_microp_scheme=str(configs["config_microp_scheme"]),
                config_urban_physics=int(bool(configs.get("config_urban_physics", False))),
                nsoilcomps=int(nsoilcomps), index_qv=int(index_qv))


def _table(native, name):
    found = native.get_table("mpas_atmphys_manager." + name)
    if found is None:
        # the RRFS fork's framework returns None for a table not set yet (v8.4.2's raises KeyError)
        raise KeyError(name)
    return found[0][()]


def _calendar(native) -> dict:
    """mpas_atmphys_manager's year, month, day and curr_julday.  Before the first step (init_lsm_noahmp, which reads
    none of them) month and day are not set yet: the start's are given, as MPAS's clock holds them."""
    out = {}
    for name in ("year", "month", "day", "curr_julday"):
        try:
            out[name] = _table(native, name)
        except KeyError:
            start = native.clock_state.start_time
            out[name] = getattr(start, name)
    return out


def _pool_fields(get, configs, *, entries, tree: str = TREE) -> dict:
    """NMPPOOL_ id -> array, through ``get(pool, field)`` (None when absent), for the glue ``entries``."""
    table = glue_table(tree)
    wanted = set()
    for entry in entries:
        wanted |= set(table["reads"].get(entry, ())) | set(table["written"].get(entry, ()))
    out = {}
    for ident in table["order"]:
        if ident not in wanted:
            continue
        row = table["pools"][ident]
        a = get(row["pool"], row["field"])
        if a is None:
            selector = SCHEME_FIELDS.get((row["pool"], row["field"]))
            if selector is not None and str(configs[selector]) == "off":
                continue
            if (row["pool"], row["field"]) in NO_FROZEN_FIELDS:
                # a microphysics with no snow or graupel (Kessler): no Registry package allocates the field and
                # MPAS reads an unallocated array; the zero arena words are the snow and graupel it makes
                continue
            if row["pool"] == "mesh" and row["field"] in ("soilcomp", "soilcl1", "soilcl2", "soilcl3", "soilcl4") \
                    and int(configs["config_noahmp_iopt_soil"]) <= 1:
                continue
            raise ValueError(f"MPAS Noah-MP reads {row['pool']}.{row['field']}, which this run's pools do not carry")
        if row["component"]:
            a = a[int(configs["__" + row["component"]]) - 1]
        out[ident] = a
    return out


def init_lsm_noahmp(get, configs, *, dims, llanduse, dt, calendar, xice_threshold, cp, tree: str = TREE,
                    corrections: tuple = ()) -> NoahmpState:
    """init_lsm_noahmp (mpas_atmphys_lsm_noahmpinit.F:31-95) on the pools ``get(pool, field)`` returns (arrays in
    Fortran dimension order, solve cells; None when absent), which it updates in place.  Returns MPAS's mpas_noahmp.

    ``configs`` holds the MPAS configs and ``__index_qv``; ``dims`` nCellsSolve, nVertLevels, nSoilLevels,
    nSnowLevels (and nSoilComps when the mesh has it); ``dt`` the time step noahmp_init stores as dtbl;
    ``corrections`` the applied findings of :data:`TEXT_FINDINGS` (correct mode), empty for MPAS's own words."""
    from . import host_init
    why = refusal(configs)
    if why is not None:
        raise ValueError(why)
    ncs = int(dims["nCellsSolve"])
    options = {f"iopt_{k}": v for k, v in _configs(configs).items()}
    # NoahmpReadTable copies IRRI, which NoahmpTable.TBL does not give (gfortran: a zero stack word; no Noah-MP
    # v5.0 routine reads irri_table), and five arrays NoahmpIOVarInitDefault allocates are never assigned before
    # NoahmpInitMain writes or MPAS reads them (fresh, zeroed memory in MPAS's process): host_init names both.
    members = host_init.default_state(its=1, ite=ncs, kts=1, kte=int(dims["nVertLevels"]),
                                      nsoil=int(dims["nSoilLevels"]), nsnow=int(dims["nSnowLevels"]),
                                      options=options, llanduse=llanduse, undefined_locals={"irri": 0.0},
                                      allocated_undefined="zero", wrf_hydro=tree in HYDRO_TREES)
    unknown = set(corrections) - set(TEXT_FINDINGS)
    if unknown:
        raise ValueError(f"sf_noahmp has no correct-mode text for {sorted(unknown)}")
    state = NoahmpState(members, cp, tree, corrections)
    values = _glue_values(configs, xice_threshold=xice_threshold, calendar=calendar, itimestep=0, dt=dt,
                          index_qv=configs["__index_qv"], nsoilcomps=dims.get("nSoilComps", 0))
    fields = _pool_fields(get, configs, entries=("noahmp_init",), tree=tree)
    pools = PoolArenas(fields, cp, tree)
    pools.gather()
    extra = dict(dims=dict(dims), options=options, llanduse=llanduse, tree=tree)
    _capture("init", state=None, pools=fields, after=False, values=values, extra=extra, tree=tree)
    stops = _launch(state, pools, glue_bytes(values, tree), entry="init")
    words = cp.asnumpy(stops)
    if words.any():
        raise RuntimeError(f"MPAS Noah-MP init stopped (NoahmpInitMain STOP word {int(words.max())})")
    pools.scatter(glue_table(tree)["written"]["noahmp_init"])
    _capture("init", state=state, pools=fields, after=True, values=values, extra=extra, tree=tree)
    return state


def driver_lsm_noahmp(state: NoahmpState, fields: dict, values: dict, hydro: dict | None = None):
    """driver_lsm_noahmp (mpas_atmphys_driver_lsm_noahmp.F:1050-1080): lsm_noahmp_fromMPAS, NoahmpDriverMain,
    lsm_noahmp_toMPAS on ``fields`` (NMPPOOL_ id -> array, updated in place).  Returns the device stop words.

    ``hydro`` (the -DWRF_HYDRO translation only): the WRF-Hydro exchange planes (woof.wrf_hydro_route.LSM_PLANES[4],
    float32 rows over the solve cells).  sfcheadrt is NoahmpIO's before the step (WaterVarInTransfer reads it); the
    step's infxsrt, soldrain and qtiledrain (WaterVarOutTransfer) are handed back.  MPAS's glue binds none of them
    to a pool: the planes are the coupling's, as WRF's are its driver's."""
    cp, tree = state.cp, state.tree
    if (hydro is not None) != (tree in HYDRO_TREES):
        raise ValueError(f"WRF-Hydro planes need the -DWRF_HYDRO translation and it needs them (tree {tree!r}, "
                         f"planes {'given' if hydro is not None else 'absent'})")
    if hydro is not None:
        _hydro_in(state, hydro)
    pools = PoolArenas(fields, cp, tree)
    pools.gather()
    step = int(values["itimestep"])
    _capture("step", state=state, pools=fields, after=False, values=values, itimestep=step, tree=tree)
    glue = glue_bytes(values, tree)
    stops = _launch(state, pools, glue, entry="from")
    stops = cp.maximum(stops, _launch(state, pools, glue, entry="step"))
    pools.scatter(glue_table(tree)["written"]["lsm_noahmp_tompas"])
    if hydro is not None:
        _hydro_out(state, hydro)
    _capture("step", state=state, pools=fields, after=True, values=values, itimestep=step, tree=tree)
    return stops


#: the translations built with -DWRF_HYDRO, and the NoahmpIO arrays each plane is
HYDRO_TREES = ("mpas-v842-wrf-hydro",)
HYDRO_IN = ("sfcheadrt",)
HYDRO_OUT = ("infxsrt", "soldrain", "qtiledrain")


def _hydro_word(state, name, ncells):
    which, offset, shape, _lb, _kind = state.arrays[name]
    if which != "f" or shape != (ncells,):
        raise ValueError(f"NoahmpIO%{name}: {which} {shape}, not a binary32 row of {ncells} cells")
    return state.f[offset:offset + ncells]


def _hydro_plane(hydro, name, ncells):
    plane = hydro[name].reshape(-1)
    if plane.size < ncells:
        raise ValueError(f"WRF-Hydro plane {name} has {plane.size} cells, the land surface {ncells}")
    return plane[:ncells]


def _hydro_in(state, hydro):
    ncells = state.ite - state.its + 1
    for name in HYDRO_IN:
        _hydro_word(state, name, ncells)[...] = state.cp.asarray(_hydro_plane(hydro, name, ncells), state.cp.float32)


def _hydro_out(state, hydro):
    ncells = state.ite - state.its + 1
    for name in HYDRO_OUT:
        _hydro_plane(hydro, name, ncells)[...] = _hydro_word(state, name, ncells)


def initialize(framework, *, tree: str = TREE, dt=None, corrections=None) -> None:
    """init_lsm_noahmp on the ported framework (FrameworkInitialization.physics_init's land-surface step).

    ``tree`` names the translation (rrfs_noahmp: the RRFSx fork's); ``dt`` the step noahmp_init stores as dtbl when
    the caller decides it (None: this route's, below); ``corrections`` the findings of :data:`TEXT_FINDINGS` to
    apply when the caller decides them (None: those this route's correct mode applies, below).

    THE BREAKAGE THIS PREVENTS: without it the resident land-surface slot would start from an unset NoahmpIO
    (MPAS's mpas_noahmp), and the Noah-MP pools (diag_physics_noahmp, output_noahmp) would hold the init file's
    zeros instead of NoahmpInitMain's state."""
    fi = framework
    c, d = fi.configs, fi.dimensions
    ncs = int(d["nCellsSolve"])
    if tree == TREE:
        from woof.wrf_hydro_route import configured
        if configured() is not None:
            # --wrf-hydro: physics_noahmp as a -DWRF_HYDRO build compiles it (the exchange planes in NoahmpIO)
            tree = HYDRO_TREES[0]
    if dt is None:
        # noahmpinit.F:289 dtbl = the clock's time step; RP6 (correct mode): dt_pbl, the land surface's interval
        dt = (fi.native.get_variable("dt_pbl")[0][()] if fi.session.config.correct("RP6")
              else np.float32(float(fi.native.clock_state.dt)))
    if corrections is None:
        # the suite route's settled findings (driver_v842.settle_corrections; empty in exact mode)
        corrections = tuple(f for f in TEXT_FINDINGS if fi.session.config.correct(f))
    configs = dict(c)
    configs["__index_qv"] = int(fi.session.layout.indices["state", "index_qv"])
    host = {}

    def get(pool, field):
        if (pool, field) not in fi.native._fields:
            return None
        if (pool, field) not in host:
            host[pool, field] = np.array(fi.field(pool, field)[..., :ncs], order="F")
        return host[pool, field]

    dims = {k: int(d[k]) for k in ("nCellsSolve", "nVertLevels", "nSoilLevels", "nSnowLevels") }
    if "nSoilComps" in d:
        dims["nSoilComps"] = int(d["nSoilComps"])
    provider = fi.session.device_pools
    state = init_lsm_noahmp(get, configs, dims=dims, llanduse=fi.native.get_text_field("sfc_input", "mminlu").strip(),
                            dt=dt, calendar=_calendar(fi.native),
                            xice_threshold=fi.native.get_variable("xice_threshold")[0][()], cp=provider.cp,
                            tree=tree, corrections=corrections)
    for ident in glue_table(tree)["written"]["noahmp_init"]:
        row = glue_table(tree)["pools"][ident]
        if (row["pool"], row["field"]) in host:
            fi.write(row["pool"], row["field"], host[row["pool"], row["field"]], count=ncs)
    provider.noahmp_v842_state = state


def bind_forecast(provider, call) -> dict:
    """driver_lsm_noahmp's arguments: the resident pools the glue binds, NoahmpIO and NmpGlue's values."""
    state = getattr(provider, "noahmp_v842_state", None)
    if state is None:
        raise RuntimeError("sf_noahmp's land-surface slot was called before init_lsm_noahmp (no NoahmpIO state)")
    configs = dict(provider["configs"])
    for key in ("config_microp_scheme", "config_convection_scheme"):
        configs[key] = call.options.get(key, configs.get(key))
    configs["__index_qv"] = int(provider.session.layout.indices["state", "index_qv"])

    def get(pool, field):
        try:
            return provider.field(pool, field)
        except KeyError:
            return None

    fields = _pool_fields(get, configs, entries=("lsm_noahmp_frommpas", "lsm_noahmp_tompas"), tree=state.tree)
    values = _glue_values(configs, xice_threshold=provider["scalar_state"]["xice_threshold"],
                          calendar=_calendar(provider.native), itimestep=call.itimestep, dt=state_dt(state),
                          index_qv=configs["__index_qv"],
                          nsoilcomps=provider.session.layout.dimensions.get("nSoilComps", 0))
    bound = dict(state=state, fields=fields, values=values)
    coupling = getattr(provider.session, "wrf_hydro_service", None)
    if coupling is not None:
        # --wrf-hydro (woof.hex.mpasphys.wrf_hydro_v842): the routing's planes, attached at the first call on the
        # pools as they stand (MPAS's soil layers, the dominant land use and soil class)
        soil = {name: get("sfc_input", name) for name in ("smois", "sh2o", "ivgtyp", "isltyp", "dzs")}
        soil = {name: a for name, a in soil.items() if a is not None}   # dzs is optional to the attach
        bound["hydro"] = coupling.planes(provider, soil)
    return bound


def state_dt(state):
    """NoahmpIO's dtbl as init set it (the glue's dt is read only at init)."""
    offset, _ctype, _count = state.layout.offsets["dtbl"]
    return np.frombuffer(state.cp.asnumpy(state.scalars[offset:offset + 4]).tobytes(), dtype=np.float32)[0]


def forecast_callback(call):
    """The land-surface slot: driver_lsm_noahmp on the bound resident pools; a STOP refuses the run (deferred)."""
    bound = call.pools
    stops = driver_lsm_noahmp(bound["state"], bound["fields"], bound["values"], hydro=bound.get("hydro"))
    from woof.hex.mpasphys.deferred_checks_v842 import defer
    defer(stops, "MPAS Noah-MP stopped a column (STOP word {value})", error=RuntimeError)
    return stops


# ---------------------------------------------------------------------------------------------- capture (grading)
def _capture_dir():
    path = os.environ.get("WOOF_NOAHMP_V5_CAPTURE")
    return Path(path) if path else None


def _capture(kind, *, state, pools, after, values, itimestep=0, extra=None, tree: str = TREE):
    """WOOF_NOAHMP_V5_CAPTURE=DIR: NoahmpIO, the glue's pools and NmpGlue's values around each call, in
    oracle/dump.py's format, for the oracle replay (oracle/replay.py).  Off by default: nothing is read back."""
    directory = _capture_dir()
    if directory is None:
        return
    dump = _dump_module()
    directory.mkdir(parents=True, exist_ok=True)
    tag = f"{kind}{itimestep:06d}-{'after' if after else 'before'}"
    if state is not None:
        dump.write(directory / f"{tag}.noahmpio.dump", state.members())
    table = glue_table(tree)
    out = {}
    for ident, a in pools.items():
        row = table["pools"][ident]
        host = np.asarray(a) if isinstance(a, np.ndarray) else _asnumpy(a)
        name = f"{row['pool']}/{row['field']}" + (f"/{row['component']}" if row["component"] else "")
        out[name] = _member(name, 1 if row["kind"] == "f" else 0, [1] * host.ndim, host)
    dump.write(directory / f"{tag}.pools.dump", out)
    record = {k: (v.item() if hasattr(v, "item") else v) for k, v in values.items()}
    record.update(extra or {})
    (directory / f"{tag}.settings.json").write_text(json.dumps(record, indent=1, default=float) + "\n")


@lru_cache(maxsize=1)
def _dump_module():
    """oracle/dump.py, loaded by its path (the oracle directory is not put on sys.path)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("woof_noahmp_v5_oracle_dump",
                                                  Path(__file__).resolve().parents[1] / "oracle" / "dump.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _asnumpy(a):
    import cupy
    return cupy.asnumpy(a)


# ---------------------------------------------------------------------------------------------- registration
def _register():
    """Register sf_noahmp with the resident land-surface slot and its init with the ported framework.

    Runs when the licence gate loads this module (the run named ucar-noahmp); a run without the opt-in never
    imports it, so neither registration exists there."""
    from woof.hex.mpasphys import framework_init_v842, resident_v842
    resident_v842.register_resident_scheme("land_surface", SCHEME)
    # driver_seaice's sf_noahmp case (mpas_atmphys_driver_seaice.F:519), the derived seaice row's existing slot
    resident_v842.register_resident_scheme("seaice", SCHEME)
    framework_init_v842.register_land_surface_init(SCHEME, initialize)
    # --wrf-hydro on this route (wrf_hydro_v842): WRF's Noah-MP planes (sf_surface_physics = 4) on the -DWRF_HYDRO
    # translation
    from woof.hex.mpasphys import wrf_hydro_v842
    wrf_hydro_v842.register_scheme(SCHEME, 4, "sf_noahmp (Noah-MP v5.0, MPAS v8.4.2's physics_noahmp, -DWRF_HYDRO)")


_register()
