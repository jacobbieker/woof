"""WRF-Chem's simple biogenic emissions for RADM2 and RADM2SORG
(``bio_emiss_opt = 1``, GUNTHER1; process ``emission.biogenic``).

``bio_emiss_opt = 1`` is opt-in: the RunConfig default is 0, which emits
nothing, as WRF does with its Registry default.

What WRF does (WRF 4.8.1; every file named here is byte-identical in 4.7.1
except module_emissions_anthropogenics.F, whose add_biogenics is unchanged):

* ``bio_emissions`` (chem/module_bioemi_simple.F:16-148).  emissions_driver
  calls it at ``ktau = 1`` and at every multiple of ``stepbioe``
  (chem/emissions_driver.F:901-911).  ``stepbioe`` is
  ``max(nint(bioemdt*60./dt), 1)`` (chem/chemics_init.F:642-647).  For each
  column it fills ``e_bio`` (ppm m min-1) from the lowest level's
  temperature and pressure, the surface shortwave ``gsw`` and the land class
  ``ivgtyp``:

  - ``bioemiin`` (:152-949) sets the USGS emission-factor tables.  WRF
    hard-codes ``luse_typ = 'USGS'`` (:11, :83).  ``vegflag`` is always false
    (:838-850), so the winter factors (:852-916) apply whenever ``julday < 90``
    or ``julday > 270`` (:86-90).  The ``julday`` chem_driver hands it is
    ``ijulian = ifix(grid%julian)`` (chem/chem_driver.F:349, :825): the
    CURRENT day of year, counted from 0 at 0Z on 1 January
    (frame/module_domain.F:2165, advanced every step), not the start day.
    :func:`wrf_ijulian` forms it.
  - ``biogen`` (:953-1151) applies the Guenther and Schoenemeyer temperature
    and light factors.
  - ``biosplit`` (:1155-1374, the RADM2/RACM branch) splits the result into
    RADM2 classes.

* ``add_biogenics`` (chem/module_emissions_anthropogenics.F:274-446, case
  GUNTHER1 :317-384).  emissions_driver calls it on every step, right after
  add_anthropogenics (chem/emissions_driver.F:1123-1138).  It adds
  ``e_bio*dtstep/(dz8w(kts)*60.)`` to the lowest level of iso, oli, xyl,
  olt, ket, ald, hcho, ora2 and no, then hc3 (the "RADM only" block).
  biosplit never sets eth, co or ol2, so those adds are zero and this port
  leaves them out.

**WRF quirk, corrected by default: ket is emitted twice.**  The
CRIMECH-only block (:351-353) is guarded by ``p_ket >= param_first_scalar``,
and RADM2 also has ket.  So ket gets ``e_bio(lket)*conv_rho`` a second time
(``lket = p_ket - 1``), after its add in the common block (:325).  Correct-mode
finding FQ23 (``RunConfig.bioemi_ket_added_once``, on by default) adds it
once; exact mode (``physics.mode = 'exact'``, or the key set false) keeps
WRF's double add word for word.  Every other row is the same either way.

The tables below are WRF's DATA, transcribed with the line they come from.
The arithmetic is in ``kernels/chem_bioemi.cu``.  It runs one thread per
column, rounds every operation to binary32 with no FMA contraction, and
uses glibc 2.39's ``expf``.  tests/test_chem_bioemi_wrf481_parity.py grades
both the e_bio words and the chem words after the add against the Fortran,
word for word.

What this port refuses:

* a land-use dataset other than USGS.  WRF reads ``ivgtyp`` through its
  USGS tables whatever the dataset, so a MODIS class number would index the
  USGS factor of a different class.
* any ``ivgtyp`` outside the tables' 25 classes, such as the USGS lake
  class 28.  WRF would read past the end of its tables.
"""
from __future__ import annotations

from types import MappingProxyType

import numpy as np

from woof.core.chem_context import ChemAllocation

#: The process key (woof.chem_table.CHEM_PROCESS_MODULES).
KEY = "emission.biogenic"
LEDGER = "emitted"
#: The kernel translation unit step() launches (priced by the preflight).
KERNEL_MODULES = ("chem_bioemi",)
REQUIRES = ("t_phy", "p_phy", "dz8w", "gsw", "ivgtyp")

#: The RADM2 rows add_biogenics adds to, in its order (GUNTHER1 case,
#: :320-337; ket again at :351-353), and the kernel's e_bio slot order
#: (the bio_e_bio allocation is indexed in this order, not the table's).
ROWS = ("iso", "oli", "xyl", "olt", "ket", "ald", "hcho", "ora2", "no",
        "hc3")
#: The one land-use dataset whose class numbers the tables index.
LANDUSE = "USGS"
#: The tables' classes (nlu = 25, chem/module_bioemi_simple.F:8).
NLU = 25
#: chem/module_bioemi_simple.F:8-9: iswater_temp = 16, isice_temp = 24.
ISWATER, ISICE = 16, 24

#: USGS emission factors, bioemiin (chem/module_bioemi_simple.F): isoprene
#: :281-332, monoterpenes :400-451, other VOC :519-570 (ug C m-2 h-1), and
#: nitrogen :638-689 (ng N m-2 s-1), classes 1..25.
AEFISO = (0., 8., 8., 8., 4., 2204., 0., 0., 0., 0., 4400., 780., 4400.,
          780., 5775., 0., 0., 5775., 0., 70., 70., 70., 0., 0., 0.)
AEFMTER = (0., 20., 20., 20., 20., 202.5, 20., 20., 20., 0., 385., 1380.,
           385., 1380., 1001., 0., 0., 1001., 0., 0., 0., 0., 0., 0., 0.)
AEFOVOC = (0., 12., 12., 12., 46., 363.5, 80., 80., 80., 0., 715., 840.,
           715., 840., 924., 0., 0., 924., 0., 0., 0., 0., 0., 0., 0.)
AEF_N = (0., 9., 9., 9., 4.95, 4.535, 0.9, 0.07, 0.07, 0., 0.07, 0.07, 0.07,
         0.07, 0.07, 0., 0., 0.07, 0., 0., 0., 0., 0., 0., 0.)
#: The simplified land-use scheme, bioemiin :756-782: 1 urban or bare,
#: 2 agricultural, 3 grassland, 4 deciduous forest, 5 coniferous and mixed
#: forest, 6 other natural, 0 water and ice.
IXXXLU = (1, 2, 2, 2, 2, 4, 3, 6, 3, 6, 4, 5, 4, 5, 5, 0, 6, 4, 1, 6, 4, 6,
          1, 0, 1)
#: The winter factors (isn = 2 with vegflag false), bioemiin :852-916, as
#: {table: {class: factor}}.  5775./2. and the others are exact in binary32.
WINTER = MappingProxyType({
    "aefiso": MappingProxyType({2: 0., 3: 0., 4: 0., 5: 0., 6: 0., 11: 0.,
                                12: 0., 15: 5775. / 2., 18: 5775. / 2.,
                                20: 0., 21: 0., 22: 0.}),
    "aefmter": MappingProxyType({2: 0., 3: 0., 4: 0., 5: 10., 6: 0., 11: 0.,
                                 12: 0., 15: 1001. / 2., 18: 1001. / 2.}),
    "aefovoc": MappingProxyType({2: 0., 3: 0., 4: 0., 5: 40., 6: 0., 11: 0.,
                                 12: 0., 15: 924. / 2., 18: 924. / 2.}),
})

ALLOCATES = (
    ChemAllocation("bio_e_bio", "rows_2d", restart="serialize",
                   units="ppm m min-1",
                   description="WRF e_bio: the Guenther biogenic flux of each "
                               "emission.biogenic row, last computed at a "
                               "stepbioe step (bio_emissions) and added "
                               "every step (add_biogenics)"),
)


def winter(julday: int) -> bool:
    """bio_emissions' season (chem/module_bioemi_simple.F:86-90)."""
    return julday < 90 or julday > 270


def wrf_ijulian(ctx) -> int:
    """chem_driver's ``ijulian = ifix(grid%julian)`` (chem/chem_driver.F:349)
    at this step's start: ``grid%julian = REAL(dayOfYear_r8) - 1.0``
    (frame/module_domain.F:2159-2165), the clock's fractional day of year,
    0 at 0Z on 1 January."""
    from datetime import datetime, timedelta

    clock = ctx.clock
    start = (getattr(ctx.cfg, "start_time", None)
             or getattr(getattr(ctx.state, "chem", None), "start_time", None))
    if isinstance(start, datetime):
        now = start + timedelta(seconds=float(clock.curr_secs))
        seconds = (now.hour * 3600 + now.minute * 60 + now.second
                   + now.microsecond / 1e6)
        day = now.timetuple().tm_yday + seconds / 86400.0
    else:
        day = (int(clock.julday)
               + (float(clock.gmt) * 3600.0 + float(clock.curr_secs)) / 86400.0)
    julian = np.float32(np.float32(day) - np.float32(1.0))
    return int(julian)


def factor_tables(julday: int) -> np.ndarray:
    """(4, NLU) float32: aefiso, aefmter, aefovoc, aef_n for the season.

    bioemiin sets the summer table on every call and then applies the
    winter corrections, so the season is fixed per call.
    """
    tables = {"aefiso": list(AEFISO), "aefmter": list(AEFMTER),
              "aefovoc": list(AEFOVOC), "aef_n": list(AEF_N)}
    if winter(int(julday)):
        for name, changes in WINTER.items():
            for land, value in changes.items():
                tables[name][land - 1] = value
    return np.array([tables[name] for name in
                     ("aefiso", "aefmter", "aefovoc", "aef_n")],
                    dtype=np.float32)


def stepbioe(bioemdt, dt) -> int:
    """WRF's stepbioe: ``max(nint(bioemdt*60./dt), 1)`` with binary32
    operands (chem/chemics_init.F:642-647).  nint rounds half away from
    zero."""
    steps = np.float32(np.float32(bioemdt) * np.float32(60.0)) / np.float32(dt)
    steps = float(np.float32(steps))
    rounded = int(np.floor(abs(steps) + 0.5)) * (1 if steps >= 0 else -1)
    return max(rounded, 1)


def bio_due(ktau: int, bioemdt, dt) -> bool:
    """emissions_driver's GUNTHER1 test (chem/emissions_driver.F:902):
    ``ktau.eq.1.or.mod(ktau,stepbioe).eq.0``."""
    return int(ktau) == 1 or int(ktau) % stepbioe(bioemdt, dt) == 0


def _device_tables(julday: int):
    import cupy as cp
    return (cp.asarray(factor_tables(julday)),
            cp.asarray(np.array(IXXXLU, dtype=np.int32)))


def launch_bioemi(rows, e_bio, *, t1, p1, gsw, ivgtyp, dz1, julday, dtstep,
                  compute: bool, tables=None, ket_once: bool = False):
    """One chem step of the Guenther biogenics, in place.

    rows: the chem rows of :data:`ROWS`, in that order (float32
    (nz, ny, nx) ppmv; only level 0 is touched).  e_bio: float32
    (len(ROWS), ny, nx).  When ``compute`` is true it is rewritten first, as
    bio_emissions does.  t1, p1, dz1: level-0 t_phy (K), p_phy (Pa) and
    dz8w (m).  gsw: W m-2.  All are float32 (ny, nx).  ivgtyp: int32
    (ny, nx), USGS classes 1..25.  dtstep: the model step in seconds.
    ``ket_once`` adds ket's biogenic flux once (finding FQ23,
    ``RunConfig.bioemi_ket_added_once``); False is WRF's double add.
    """
    import cupy as cp
    from woof.core.kernels import get_kernel, get_kernel_int_defines

    if len(rows) != len(ROWS):
        raise ValueError(f"biogenic emissions need the {len(ROWS)} rows {ROWS}")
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
    for name, a in (("t1", t1), ("p1", p1), ("gsw", gsw), ("dz1", dz1)):
        if a.dtype != cp.float32 or a.shape != (ny, nx) or not a.flags.c_contiguous:
            raise ValueError(f"{name} must be C-contiguous float32 ({ny}, {nx})")
    if ivgtyp.dtype != cp.int32 or ivgtyp.shape != (ny, nx) \
            or not ivgtyp.flags.c_contiguous:
        raise ValueError(f"ivgtyp must be C-contiguous int32 ({ny}, {nx})")
    if compute:
        land = ivgtyp
        if bool(cp.any((land < 1) | (land > NLU))):
            raise ValueError(
                f"ivgtyp outside the USGS classes 1..{NLU} (e.g. the lake "
                "class 28): WRF's biogenic tables would be read past their "
                "end")
    if tables is None:
        tables = _device_tables(julday)
    factors, ixxxlu = tables
    ptrs = cp.asarray(np.array([a.data.ptr for a in rows], dtype=np.uint64))
    ncol = ny * nx
    threads = 128
    kernel = (get_kernel_int_defines("chem_bioemi", "chem_bioemi",
                                     (("BIOEMI_KET_ONCE", 1),))
              if ket_once else get_kernel("chem_bioemi", "chem_bioemi"))
    kernel(
        ((ncol + threads - 1) // threads,), (threads,),
        (ptrs, e_bio, t1, p1, gsw, ivgtyp, dz1, factors, ixxxlu,
         np.int32(bool(compute)), np.float32(dtstep), np.int64(ncol)))


# ---------------------------------------------------------------------------
# The process (``emission.biogenic``): the chem driver's view.
# ---------------------------------------------------------------------------


def rows(table):
    return table.rows_for(KEY)


def _ordered(table):
    by_name = {row.name: row for row in rows(table)}
    return [by_name[name] for name in ROWS]


def _active(cfg) -> bool:
    return int(getattr(cfg, "bio_emiss_opt", 0) or 0) == 1


def _landuse_dataset(ctx) -> str:
    from woof.core.chem_drydep_gas import _landuse_dataset as dataset
    return dataset(ctx)


def refusal(cfg):
    """The chem law's hook (woof.config.validate_chem_config)."""
    if not _active(cfg):
        return None
    from woof.chem_table import load

    table = load(cfg)
    if table is None:
        return None
    names = {row.name for row in rows(table)}
    missing = [name for name in ROWS if name not in names]
    if missing:
        return (f"bio_emiss_opt = 1 adds to the RADM2 rows {list(ROWS)}, and "
                f"{missing} do not name emission.biogenic in this selection, "
                "so their biogenic emission would be dropped")
    return None


def init(ctx):
    if not _active(ctx.cfg):
        return
    reason = refusal(ctx.cfg)
    if reason:
        raise ValueError(reason)
    dataset = _landuse_dataset(ctx)
    if dataset != LANDUSE:
        raise ValueError(
            f"bio_emiss_opt = 1 with the {dataset} land-use dataset: WRF's "
            "Guenther biogenics read ivgtyp through USGS tables "
            "(chem/module_bioemi_simple.F:11, luse_typ = 'USGS') whatever the "
            "dataset, so each class would take another class's emission "
            "factors.  Use USGS land use, or bio_emiss_opt = 0")
    missing = [name for name in REQUIRES if not ctx.has(name)]
    if missing:
        raise ValueError(f"bio_emiss_opt = 1 reads {missing}, which this run "
                         "does not produce")


def _level1(value):
    import cupy as cp
    return cp.ascontiguousarray(value[0], dtype=cp.float32)


def step(ctx, dt, ktau):
    if not _active(ctx.cfg):
        return
    import cupy as cp
    from woof.quirk_corrections import run_reads

    chem = ctx.state.chem
    cache = getattr(chem, "bioemi_tables", None)
    julday = wrf_ijulian(ctx)
    if cache is None or cache[0] != julday:
        cache = chem.bioemi_tables = (julday, _device_tables(julday))
    compute = bio_due(ktau, getattr(ctx.cfg, "bioemdt", 0.0), dt)
    launch_bioemi([ctx.field(row) for row in _ordered(ctx.table)],
                  ctx.diag["bio_e_bio"],
                  t1=_level1(ctx.met("t_phy")), p1=_level1(ctx.met("p_phy")),
                  gsw=cp.ascontiguousarray(ctx.met("gsw"), dtype=cp.float32),
                  ivgtyp=cp.ascontiguousarray(ctx.met("ivgtyp"), dtype=cp.int32),
                  dz1=_level1(ctx.met("dz8w")), julday=julday,
                  dtstep=float(dt), compute=compute, tables=cache[1],
                  ket_once=run_reads(ctx.cfg, "bioemi_ket_added_once"))
