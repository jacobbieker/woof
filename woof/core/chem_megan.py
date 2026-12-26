"""WRF-Chem's MEGAN v2.04 biogenic emissions for RADM2 and RADM2SORG
(``bio_emiss_opt = 3``, MEGAN2; process ``emission.megan``).

``bio_emiss_opt = 3`` is opt-in: the RunConfig default is 0, which emits
nothing, as WRF does with its Registry default.

What WRF does (WRF 4.8.1):

* ``bio_emissions_megan2`` (chem/module_bioemi_megan2.F).  emissions_driver
  calls it at ``ktau = 1`` and at every multiple of ``stepbioe``
  (chem/emissions_driver.F:940-975), the same cadence as bio_emiss_opt = 1
  (:func:`woof.core.chem_bioemi.bio_due`).  For each column it computes the
  MEGAN activity factors from the 2 m temperature ``T2``, the surface
  downward shortwave ``swdown``, the latitude and longitude, and the input
  fields bio_emiss.exe writes to ``wrfbiochemi_d<nn>`` (Registry
  registry.chem:667-674, stream i06): the isoprene emission factor
  ``MSEBIO_ISOP``, the four plant-functional-type percentages ``PFTP_BT``,
  ``PFTP_NT``, ``PFTP_SB``, ``PFTP_HB``, and the monthly ``MLAI``, ``MTSA``
  and ``MSWDOWN``.  The current month's LAI and the previous month's LAI,
  temperature and shortwave are read.  The 138 speciated MEGAN species are
  converted to RADM2 classes through get_megan2radm2_table
  (chem/module_data_mgn2mech.F:751-926) and the column loop's IF chain
  (:1080-1147), which adds to iso oli hc3 olt ket ald hcho eth ora2 co no ol2
  hc5 hc8 ora1 (the table's ch4, hno3, nh3, no2, so2 and tol entries reach no
  branch of the chain and are dropped).  ``e_bio`` is in ppm m min-1.
* ``add_biogenics`` (chem/module_emissions_anthropogenics.F, case MEGAN2
  :429-440), every step: ``chem(kts, n+1) += dtstep/(dz8w(kts)*60.) *
  e_bio(n)`` for every slot.

The clock WRF hands it: ``julday`` is chem_driver's ``ijulian``
(:func:`woof.core.chem_context.wrf_ijulian`), ``current_month`` the month of
the domain's current date (chem/chem_driver.F:434), and the hour of day
``tmidh`` is formed from ``curr_secs``, ``gmt`` and ``dtstep`` in WRF's mixed
binary32/binary64 arithmetic (:395-405; :func:`tmidh`).

The arithmetic is in ``kernels/chem_megan.cu`` (binary32, no FMA
contraction, glibc 2.39's expf, sinf and cosf).  The tables are WRF's DATA,
in ``chem_megan_tables`` (generated from WRF's own words by
tools/chem_wrf481_oracle/megan/make_tables.py).
tests/test_chem_megan_wrf481_parity.py grades the e_bio words and the chem
words after the add against the Fortran, word for word.

The input file is the user's: WOOF neither ships nor fetches the MEGAN
input data (bio_emiss.exe and its input are distributed by NCAR ACOM behind
a registration form, with no licence stated).  ``RunConfig.bio_emiss_input``
names the ``wrfbiochemi_d<nn>`` file of the run's grid.

What this port refuses:

* a file whose grid is not the run's (another domain's file, so a nest,
  whose grid differs, is refused by name), or that lacks a field.
* the hex route (no tool writes MEGAN input on an MPAS mesh).
"""
from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from woof.core.chem_context import ChemAllocation, wrf_ijulian

#: The process key (woof.chem_table.CHEM_PROCESS_MODULES).
KEY = "emission.megan"
LEDGER = "emitted"
KERNEL_MODULES = ("chem_megan",)
#: The bio_emiss_opt value this process implements (MEGAN2).
OPTION = 3
#: Context fields read with the option on.
ACTIVE_REQUIRES = ("rho", "dz8w", "t2", "swdown", "xlat", "xlong")

#: The RADM2 rows the IF chain adds to (chem/module_bioemi_megan2.F
#: :1094-1142), in its order: the kernel's slot order.
ROWS = ("iso", "oli", "hc3", "olt", "ket", "ald", "hcho", "eth", "ora2",
        "co", "no", "ol2", "hc5", "hc8", "ora1")
#: wrfbiochemi variables (Registry dataname upper-cased).
INPUT_2D = ("MSEBIO_ISOP", "PFTP_BT", "PFTP_NT", "PFTP_SB", "PFTP_HB")
INPUT_MONTHLY = ("MLAI", "MTSA", "MSWDOWN")
#: GAMMA_A's leaf-age category (AINDX) of each MEGAN class 1..20
#: (chem/module_bioemi_megan2.F GAMMA_A, the IF chain on i_spc): 1 acetone,
#: acetaldehyde, formic acid, methane, NO, CO; 2 the monoterpenes; 3 the
#: sesquiterpenes; 4 methanol; 5 isoprene and MBO.
AINDX = (5, 5, 2, 2, 2, 2, 2, 2, 2, 3, 3, 4, 1, 1, 1, 1, 1, 2, 3, 1)
#: bio_emissions_megan2's DaysInMonth (:247).
DAYS_IN_MONTH = (31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)

ALLOCATES = (
    ChemAllocation("megan_e_bio", "rows_2d", restart="serialize",
                   units="ppm m min-1",
                   description="WRF e_bio: the MEGAN v2.04 biogenic flux of "
                               "each emission.megan row, last computed at a "
                               "stepbioe step (bio_emissions_megan2) and "
                               "added every step (add_biogenics)"),
)


class MeganInputError(ValueError):
    """The MEGAN input file is missing, incomplete or for another grid."""


# ---------------------------------------------------------------------------
# Host constants and the clock.
# ---------------------------------------------------------------------------

_F = np.float32


def folded_constants() -> np.ndarray:
    """The constant expressions gfortran folds at compile time, as binary32:
    D2RAD = PI/180.0 (PI = 3.14159), 2.*PI, 2.*3.14, 4.766*0.5 and
    -SIN(0.40907)."""
    pi = _F(3.14159)
    msin = -_F(np.sin(np.float64(_F(0.40907))))
    return np.array([pi / _F(180.0), _F(2.0) * pi, _F(2.0) * _F(3.14),
                     _F(4.766) * _F(0.5), msin], dtype=np.float32)


def tmidh(curr_secs: float, gmt: float, dtstep: float) -> np.float32:
    """bio_emissions_megan2's hour of day (:395-405)::

        xtime = curr_secs/60._8 + real(dtstep/120.,8)
        ixhour = int(gmt + 0.01) + int(xtime/60._8)
        xhour = real(ixhour,8)
        xmin = 60.*gmt + real(xtime-xhour*60._8,8)       ! REAL
        gmtp = MOD(xhour,24._8)                           ! REAL
        tmidh = gmtp + xmin/60.
    """
    g = _F(gmt)
    xtime = np.float64(curr_secs) / 60.0 + np.float64(_F(dtstep) / _F(120.0))
    ixhour = int(g + _F(0.01)) + int(xtime / 60.0)
    xhour = np.float64(ixhour)
    xmin = _F(np.float64(_F(60.0) * g) + (xtime - xhour * 60.0))
    gmtp = _F(np.fmod(xhour, 24.0))
    return _F(gmtp + xmin / _F(60.0))


def current_month(ctx) -> int:
    """chem_driver's ``current_month``: the month of the domain's date at
    the step's start (chem/chem_driver.F:434)."""
    clock = ctx.clock
    state = getattr(ctx, "state", None)
    start = (getattr(getattr(ctx, "cfg", None), "start_time", None)
             or getattr(getattr(state, "chem", None), "start_time", None)
             or getattr(state, "start_time", None))
    if not isinstance(start, datetime):
        raise ValueError("bio_emiss_opt = 3 reads the month of the run's "
                         "date, and this run carries no start time")
    return (start + timedelta(seconds=float(clock.curr_secs))).month


def previous_month(month: int) -> int:
    return month - 1 if month > 1 else 12


# ---------------------------------------------------------------------------
# Tables.
# ---------------------------------------------------------------------------


def conversion_entries():
    """The RADM2 conversion entries the IF chain adds, in the table's order:
    ``[(slot, megan species index (1-based), radm2_per_megan)]``."""
    from woof.core import chem_megan_tables as t

    out = []
    for species, target, factor in t.RADM2_TABLE:
        if target in ROWS:
            out.append((ROWS.index(target), species, factor))
    return out


def packed_tables():
    """Host arrays the kernel reads: (tab, aindx, slot, cls, sp, isop)."""
    from woof.core import chem_megan_tables as t

    tab = np.concatenate([
        np.asarray(t.EF, dtype=np.float32).reshape(-1),
        np.asarray(t.TDF_PRM, dtype=np.float32),
        np.asarray(t.LDF_FCT, dtype=np.float32),
        np.asarray(t.RHO_FCT, dtype=np.float32),
        np.asarray(t.ANEW, dtype=np.float32), np.asarray(t.AGRO, dtype=np.float32),
        np.asarray(t.AMAT, dtype=np.float32), np.asarray(t.AOLD, dtype=np.float32),
        folded_constants()])
    entries = conversion_entries()
    slot = np.array([e[0] for e in entries], dtype=np.int32)
    species = [e[1] for e in entries]
    cls = np.array([t.MG20_MAP[s - 1] for s in species], dtype=np.int32)
    sp = np.array([[e[2], t.SPCA_MWT[s - 1], *t.EF_FRAC[s - 1]]
                   for e, s in zip(entries, species)], dtype=np.float32)
    isop = np.array([1 if s == t.IS_ISOPRENE else 0 for s in species],
                    dtype=np.int32)
    return (tab, np.array(AINDX, dtype=np.int32), slot, cls, sp, isop)


# ---------------------------------------------------------------------------
# The input file.
# ---------------------------------------------------------------------------


def input_path(cfg) -> Path:
    raw = str(getattr(cfg, "bio_emiss_input", "") or "")
    if not raw:
        raise MeganInputError(
            "bio_emiss_opt = 3 reads MEGAN's input (the wrfbiochemi_d<nn> "
            "file bio_emiss.exe writes); set bio_emiss_input to its path")
    return Path(raw).expanduser()


def read_input(path: Path, ny: int, nx: int) -> dict:
    """The MEGAN fields of ``wrfbiochemi_d<nn>`` as float32 host arrays:
    ``isop`` (ny, nx), ``pftp`` (4, ny, nx) in bt nt sb hb order, and
    ``mlai``, ``mtsa``, ``mswdown`` (12, ny, nx)."""
    from netCDF4 import Dataset
    from woof.io.netcdf_serialization import NETCDF4_IO_LOCK

    path = Path(path)
    if not path.is_file():
        raise MeganInputError(f"bio_emiss_opt = 3: MEGAN input {path} does "
                              "not exist")
    fields = {}
    with NETCDF4_IO_LOCK, Dataset(path) as ds:
        for name, want in ([(n, (ny, nx)) for n in INPUT_2D]
                           + [(n, (12, ny, nx)) for n in INPUT_MONTHLY]):
            if name not in ds.variables:
                raise MeganInputError(f"{path} has no {name}")
            values = np.asarray(ds.variables[name][:], dtype=np.float32)
            if values.ndim == len(want) + 1:
                if values.shape[0] != 1:
                    raise MeganInputError(
                        f"{path}: {name} has {values.shape[0]} times; "
                        "bio_emiss.exe writes one")
                values = values[0]
            if values.shape != want:
                raise MeganInputError(
                    f"{path}: {name} is {values.shape}, the run's grid needs "
                    f"{want}: the file was made for another domain")
            if not np.all(np.isfinite(values)):
                raise MeganInputError(f"{path}: {name} holds non-finite values")
            fields[name] = np.ascontiguousarray(values)
    return {"isop": fields["MSEBIO_ISOP"],
            "pftp": np.ascontiguousarray(np.stack(
                [fields[n] for n in INPUT_2D[1:]])),
            "mlai": fields["MLAI"], "mtsa": fields["MTSA"],
            "mswdown": fields["MSWDOWN"]}


# ---------------------------------------------------------------------------
# The kernel.
# ---------------------------------------------------------------------------


def _device_tables():
    import cupy as cp
    return tuple(cp.asarray(a) for a in packed_tables())


def launch_megan(rows, e_bio, *, inputs, month, t2, swdown, rho1, dz1, xlat,
                 xlong, julday, tmidh_hours, dtstep, compute: bool,
                 tables=None):
    """One chem step of the MEGAN biogenics, in place.

    rows: the chem rows of :data:`ROWS`, in that order (float32 (nz, ny, nx)
    ppmv; only level 0 is touched).  e_bio: float32 (len(ROWS), ny, nx),
    rewritten first when ``compute`` is true.  inputs: device arrays of
    :func:`read_input`.  t2, swdown, rho1 (level-0 moist density), dz1,
    xlat, xlong: float32 (ny, nx).  month: chem_driver's current_month.
    """
    import cupy as cp
    from woof.core.kernels import get_kernel

    if len(rows) != len(ROWS):
        raise ValueError(f"MEGAN biogenics need the {len(ROWS)} rows {ROWS}")
    nz, ny, nx = rows[0].shape
    for i, a in enumerate(rows):
        if a.dtype != cp.float32 or a.shape != (nz, ny, nx) \
                or not a.flags.c_contiguous:
            raise ValueError(f"row {ROWS[i]} must be C-contiguous float32 "
                             f"({nz}, {ny}, {nx})")
    if e_bio.dtype != cp.float32 or e_bio.shape != (len(ROWS), ny, nx) \
            or not e_bio.flags.c_contiguous:
        raise ValueError(f"e_bio must be C-contiguous float32 "
                         f"({len(ROWS)}, {ny}, {nx})")
    planes = {"t2": t2, "swdown": swdown, "rho1": rho1, "dz1": dz1,
              "xlat": xlat, "xlong": xlong}
    for name, a in planes.items():
        if a.dtype != cp.float32 or a.shape != (ny, nx) or not a.flags.c_contiguous:
            raise ValueError(f"{name} must be C-contiguous float32 ({ny}, {nx})")
    if tables is None:
        tables = _device_tables()
    tab, aindx, slot, cls, sp, isop = tables
    cur = int(month)
    prev = previous_month(cur)
    laic = inputs["mlai"][cur - 1]
    laip = inputs["mlai"][prev - 1]
    tsa24 = inputs["mtsa"][prev - 1]
    swd24 = inputs["mswdown"][prev - 1]
    ptrs = cp.asarray(np.array([a.data.ptr for a in rows], dtype=np.uint64))
    ncol = ny * nx
    threads = 128
    kernel = get_kernel("chem_megan", "chem_megan")
    kernel(
        ((ncol + threads - 1) // threads,), (threads,),
        (ptrs, e_bio, t2, swdown, rho1, dz1, xlat, xlong, inputs["isop"],
         inputs["pftp"], cp.ascontiguousarray(laic), cp.ascontiguousarray(laip),
         cp.ascontiguousarray(tsa24), cp.ascontiguousarray(swd24), tab, aindx,
         np.int32(int(slot.size)), slot, cls, sp, isop,
         np.int32(bool(compute)), np.int32(int(julday)),
         np.float32(tmidh_hours), np.int32(DAYS_IN_MONTH[prev - 1]),
         np.float32(dtstep), np.int64(ncol)))


# ---------------------------------------------------------------------------
# The process (``emission.megan``): the chem driver's view.
# ---------------------------------------------------------------------------


def rows(table):
    return table.rows_for(KEY)


def _ordered(table):
    by_name = {row.name: row for row in rows(table)}
    return [by_name[name] for name in ROWS]


def _active(cfg) -> bool:
    return int(getattr(cfg, "bio_emiss_opt", 0) or 0) == OPTION


def requires(cfg):
    return ACTIVE_REQUIRES if _active(cfg) else ()


def refusal(cfg):
    """The chem law's hook (woof.config.validate_chem_config)."""
    if not _active(cfg):
        return None
    if not str(getattr(cfg, "bio_emiss_input", "") or ""):
        return ("bio_emiss_opt = 3 reads MEGAN's input (the wrfbiochemi_d<nn> "
                "file bio_emiss.exe writes; WOOF neither ships nor fetches "
                "it), and bio_emiss_input names none")
    from woof.chem_table import load

    table = load(cfg)
    if table is None:
        return None
    names = {row.name for row in rows(table)}
    missing = [name for name in ROWS if name not in names]
    if missing:
        return (f"bio_emiss_opt = 3 adds to the RADM2 rows {list(ROWS)}, and "
                f"{missing} do not name {KEY} in this selection, so their "
                "biogenic emission would be dropped")
    return None


def init(ctx):
    if not _active(ctx.cfg):
        return
    reason = refusal(ctx.cfg)
    if reason:
        raise ValueError(reason)
    import cupy as cp

    nz, ny, nx = ctx.state.p.shape
    host = read_input(input_path(ctx.cfg), ny, nx)
    chem = ctx.state.chem
    chem.megan_inputs = {k: cp.asarray(v) for k, v in host.items()}
    chem.megan_tables = _device_tables()


def _level1(value):
    import cupy as cp
    return cp.ascontiguousarray(value[0], dtype=cp.float32)


def _plane(value):
    import cupy as cp
    return cp.ascontiguousarray(value, dtype=cp.float32)


def step(ctx, dt, ktau):
    if not _active(ctx.cfg):
        return
    from woof.core.chem_bioemi import bio_due

    chem = ctx.state.chem
    clock = ctx.clock
    launch_megan([ctx.field(row) for row in _ordered(ctx.table)],
                 ctx.diag["megan_e_bio"], inputs=chem.megan_inputs,
                 month=current_month(ctx), t2=_plane(ctx.met("t2")),
                 swdown=_plane(ctx.met("swdown")),
                 rho1=_level1(ctx.met("rho")), dz1=_level1(ctx.met("dz8w")),
                 xlat=_plane(ctx.met("xlat")), xlong=_plane(ctx.met("xlong")),
                 julday=wrf_ijulian(ctx),
                 tmidh_hours=tmidh(clock.curr_secs, clock.gmt, dt),
                 dtstep=float(dt),
                 compute=bio_due(ktau, getattr(ctx.cfg, "bioemdt", 0.0), dt),
                 tables=chem.megan_tables)

