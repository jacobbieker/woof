"""E3SM v3.2.0's coupler budget diagnostics (``seq_diag_mct``) on the GPU, and the X1 conservation checks; opt-in.

Part 1: the budget tables, word for word
========================================

E3SM's coupler keeps heat, water and area budgets of what each component
sends and receives (``driver-mct/main/seq_diag_mct.F90``). :class:`SeqDiag`
is that module for one task: its tables ``budg_dataL``, ``budg_dataG`` and
``budg_ns`` (``(f_size, c_size, p_size)`` in Fortran order, held here as
``(p_size, c_size, f_size)`` C arrays, the same words in the same places) and
its routines:

- :meth:`SeqDiag.ocn` (``seq_diag_ocn_mct``), :meth:`SeqDiag.atm`
  (``seq_diag_atm_mct``) and :meth:`SeqDiag.ice` (``seq_diag_ice_mct``, its
  send and receive halves) add each bundle's area-weighted fluxes into the
  instantaneous table (``p_inst``), point by point in the Fortran's loop
  order, each budget word its own sum;
- :meth:`SeqDiag.accum` (``seq_diag_accum_mct``) adds the instantaneous table
  into the daily, monthly, annual and all-time ones and counts the samples;
- :meth:`SeqDiag.sum0` (``seq_diag_sum0_mct``) adds the local table into the
  global one (one task: ``shr_mpi_sum`` is the task's own words) and zeroes it;
- :meth:`SeqDiag.zero` (``seq_diag_zero_mct``) by clock or by mode;
- :meth:`SeqDiag.print` (``seq_diag_print_mct``) returns the coupler log's
  tables, character for character: the periods due at the date (``inst``
  always, ``daily`` at 0 s, ``monthly`` on day 1, ``annual`` and the long-term
  table on 1 January, the long-term one at the stop alarm too) at the print
  levels (1: the net area, heat and water tables; 2: per component, lnd, ocn,
  ice nh, ice sh; 3: the atmosphere's send and receive breakdown).

The driver's order each coupler step (``cime_comp_mod``, RASM_OPTION1):
``cime_run_calc_budgets3`` (in the atm-ocean setup) calls
``ocn(o2x, x2o, xao)``; ``cime_run_calc_budgets1`` (old fractions) calls
``ice(x2i)``; ``cime_run_calc_budgets2`` (new fractions) calls ``atm(a2x,
x2a)``, ``ice(i2x)``, :meth:`accum`, :meth:`print` and :meth:`zero` with the
clock. :meth:`SeqDiag.coupler_step` runs that order for a step.

Units and signs are E3SM's: positive is the component gaining heat or water;
area is on the unit sphere (the domains' ``aream``, steradians), heat W/m2
and water kg/m2/s times area; the printed tables divide by 4*pi (global
means) and the sample count, water times 1e6. The atmosphere's own columns
(``c2a_atm``/``a2c_atm``) carry the negated area. ``hlatfus`` and ``hiroff``
are ``-latice`` times the table's snow and frozen-runoff water so far (as E3SM
computes them, from the running sums, after each loop).

seq_diag_mct v3.2.0 has no salt budget (``Fioi_salt`` is looked up and never
used); the salt check is part 2's.

What is not ported, refused by name: the water isotopes (a bundle with
``*_16O`` fields, ``flds_wiso``), the BGC budgets (``do_bgc_budg``), and the
land, runoff and land-ice routines (their columns stay zero, as in X1). The
quirks kept, as E3SM has them: ``do_*`` flags are presence flags (a present
``.false.`` still adds the bundle); each routine looks its bundles' fields up
only on its first call (``first_time``) and reuses those positions after; the
atmosphere's land fraction is ``lfrac`` when ``infodata``'s atmosphere and
land grid names agree, else ``lfrin`` (taken on the first call), and
``lfrin`` must exist either way; ``budg_ns`` counts every word, so a table
printed before any :meth:`accum` divides by 0. Where MCT stops (a field a
routine needs is missing) this raises :class:`CouplingAbort` with MCT's line;
where E3SM calls ``shr_sys_abort``, :class:`DiagAbort`. Where E3SM would read
outside a vector (a bundle whose fields were never looked up because the first
call did not carry it; a polar o2x without ``Foxo_rrofl``), it is refused
(:class:`NotPorted`).

Part 2: the X1 coupled-conservation checks
==========================================

Pure functions of one coupling window's data, for the coupled run (the hex
atmosphere with :class:`woof.hex.coupled.hybrid_ocean.HybridOcean` on the
ocean cells, a copy mapper):

- :func:`check_exchange`: (a) per field, the atmosphere's export integrated
  over the ocean cells equals the ocean's import (word for word per cell, so
  the integrals are identical, for a copy mapper);
- :func:`check_ocean_window`: (b) the change of the ocean's heat content
  equals the integral of the heat it imported (and the heat the ocean itself
  attaches to the water fluxes) times area, relative error <= 1e-12; (c) the
  change of its volume equals the integral of the water it imported (P - E +
  R) over ``rho_sw``, same bound; salt unchanged (relative to the content)
  but for an imported salt flux.

All sums run on the device in one fixed order (cells in index order, levels
top down) carried in double-double through error-free transformations, so
the check's own rounding is far below 1e-12 and the words are identical on
CUDA, Metal and the host.

The ocean's own state is r8, and each word of ``T * h`` it holds carries a
rounding of about 1e-16 of the column's content; a window's heat change is a
small part of the content (an hour of 100 W/m2 into a 4 km column at 15 C is
about 1e-6 of it), so the model's rounding alone can reach 1e-12 of the
change. :class:`ConservationReport` therefore also gives the heat and
volume errors relative to the window's starting content
(``heat_rel_to_content``, ``volume_rel_to_content``), the scale the model's
rounding works at; ``ok`` is the 1e-12 bound on the change, as specified.

The data contract (what each side hands over each window)
---------------------------------------------------------

Arrays are float64, on the device (cupy; numpy is copied over), cells in the
ocean mesh's order unless named "atm grid".

The atmosphere, at the window's end, for :func:`check_exchange`:
  ``atm_export``: field name -> (n_atm,) array on the atm grid, the
  window-mean flux the atmosphere applied at its surface over the ocean, in
  x2o's names and E3SM's signs (positive into the ocean): ``Foxx_taux``,
  ``Foxx_tauy`` (N/m2, the stress on the ocean), ``Foxx_swnet``,
  ``Faxa_lwdn``, ``Foxx_lwup``, ``Foxx_lat``, ``Foxx_sen`` (W/m2),
  ``Faxa_rain``, ``Faxa_snow``, ``Foxx_evap`` (kg/m2/s; evaporation
  negative), and, if the atmosphere routes runoff, ``Foxx_rofl``,
  ``Foxx_rofi``; ``atm_area`` (n_atm,) its cell areas, optionally
  ``atm_frac`` (its ocean fraction); ``atm_cells`` (n_ocn,) int, the copy
  mapper: ocean cell i is atm cell ``atm_cells[i]``.

The ocean (via the coupler), for :func:`check_exchange` and
:func:`check_ocean_window`:
  ``x2o`` (n_ocn, nflds) with ``x2o_fields``: the x2o the ocean imported for
  the window (after ``prep_ocn_accum_avg``); ``ocn_area`` (n_ocn,) m2
  (``areaCell``), optionally ``ocn_frac`` (fractions_o's ``ofrac``);
  :class:`OceanWindow`: the window's length, ``areaCell``, ``maxLevelCell``
  and, at the window's start and end, ``layerThickness``, ``temperature`` and
  ``salinity`` ((n_ocn, nVertLevels), levels beyond ``maxLevelCell`` not
  read); ``water_heat`` (n_ocn,) J/m2, the heat the ocean attached to the
  water it took in over the window (MPAS-Ocean's ``bulkThicknessFluxOn``
  terms: rain and evaporation at the surface temperature, runoff at
  max(SST, 0), sea-ice meltwater at the freezing point, times ``cp_sw``;
  summed over the ocean's steps), and ``other_heat`` (n_ocn,) J/m2 (frazil,
  anything else the ocean adds that is not in x2o), both zero by default;
  ``rho_sw`` and ``cp_sw``, the ocean's constants (the heat content is
  ``rho_sw * cp_sw * sum(T * h)``, the volume flux ``water / rho_sw``, as
  MPAS-Ocean's bulk forcing converts it).

:func:`x2o_window_imports` turns x2o into the per-cell heat (J/m2: the
radiative and turbulent fluxes, sea-ice melt heat and iceberg heat, less
``latice`` times snow and ice runoff, as MPAS-Ocean melts them and
seq_diag counts ``hlatfus``/``hiroff``) and water (kg/m2: rain, snow,
evaporation, liquid and frozen runoff, sea-ice melt water and iceberg water)
it gave the ocean over the window.

Nothing in woof calls this on a default path. The kernels
(``seq_diag_e3sm.cu``) are held word for word to E3SM's routines cut
verbatim, on the pinned MCT, built with gfortran ``-O0 -ffp-contract=off``
(``tools/e3sm_coupler_oracle/run_seq_diag.F90``,
``tests/test_e3sm_seq_diag_parity.py``).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import lru_cache
from importlib.resources import files

import numpy as np

E3SM_TAG = "v3.2.0"
E3SM_COMMIT = "648b167b7f95267a159a9fdee25faf604c2bfc4f"
MCT_COMMIT = "82b0071e69d14330b75d23b0bc68543ebea9aadc"
SOURCE_FILES = ("driver-mct/main/seq_diag_mct.F90:seq_diag_zero_mct,seq_diag_accum_mct,seq_diag_sum0_mct,"
                "seq_diag_atm_mct,seq_diag_ocn_mct,seq_diag_ice_mct,seq_diag_print_mct",)
COMPILE_OPTIONS = ("--std=c++17", "--fmad=false", "--ftz=false", "--prec-div=true", "--prec-sqrt=true")
_BLOCK = 128

#: shr_const_mod's SHR_CONST_LATICE and SHR_CONST_PI
SHR_CONST_LATICE = 3.337e5
SHR_CONST_PI = 3.14159265358979323846

# --- the tables' axes (seq_diag_mct.F90:99-219), 0-based here ---
CNAME = (" c2a_atm", " a2c_atm", " c2i_inh", " i2c_inh", " c2i_ish", " i2c_ish", " c2l_lnd", " l2c_lnd",
         " c2o_ocn", " o2c_ocn", " c2r_rof", " r2c_rof", " c2g_glc", " g2c_glc", " c2a_inh", " a2c_inh",
         " c2a_ish", " a2c_ish", " c2a_lnd", " a2c_lnd", " c2a_ocn", " a2c_ocn")
(C_ATM_AS, C_ATM_AR, C_INH_IS, C_INH_IR, C_ISH_IS, C_ISH_IR, C_LND_LS, C_LND_LR, C_OCN_OS, C_OCN_OR,
 C_ROF_RS, C_ROF_RR, C_GLC_GS, C_GLC_GR, C_INH_AS, C_INH_AR, C_ISH_AS, C_ISH_AR, C_LND_AS, C_LND_AR,
 C_OCN_AS, C_OCN_AR) = range(22)
FNAME = ("        area", "     hfreeze", "       hmelt", "      hnetsw", "       hlwdn", "       hlwup",
         "     hlatvap", "     hlatfus", "      hiroff", "        hsen", "      hpolar", "    hh2otemp",
         "       hgsmb", "     wfreeze", "       wmelt", "       wrain", "       wsnow", "      wpolar",
         "       wgsmb", "       wevap", "     wrunoff", "     wfrzrof", "      wirrig",
         " wfreeze_16O", "   wmelt_16O", "   wrain_16O", "   wsnow_16O", "   wevap_16O", " wrunoff_16O",
         " wfrzrof_16O", " wfreeze_18O", "   wmelt_18O", "   wrain_18O", "   wsnow_18O", "   wevap_18O",
         " wrunoff_18O", " wfrzrof_18O", " wfreeze_HDO", "   wmelt_HDO", "   wrain_HDO", "   wsnow_HDO",
         "   wevap_HDO", " wrunoff_HDO", " wfrzrof_HDO")
(F_AREA, F_HFRZ, F_HMELT, F_HSWNET, F_HLWDN, F_HLWUP, F_HLATV, F_HLATF, F_HIOFF, F_HSEN, F_HPOLAR, F_HH2OT,
 F_HGSMB, F_WFRZ, F_WMELT, F_WRAIN, F_WSNOW, F_WPOLAR, F_WGSMB, F_WEVAP, F_WROFF, F_WIOFF, F_WIRRIG) = range(23)
F_SIZE, C_SIZE, P_SIZE = len(FNAME), len(CNAME), 5
#: the heat rows f_h..f_h_end and the water rows f_w..f_w_end (half-open)
F_H, F_H_END, F_W, F_W_END = F_HFRZ, F_HGSMB + 1, F_WFRZ, F_WIRRIG + 1
PNAME = ("    inst", "   daily", " monthly", "  annual", "all_time")
P_INST, P_DAY, P_MON, P_ANN, P_INF = range(5)

_TERM = 10


class CouplingAbort(RuntimeError):
    """MCT stopping the coupler (``die``), with its line."""


class DiagAbort(RuntimeError):
    """``shr_sys_abort`` from seq_diag_mct, with its line."""


class NotPorted(ValueError):
    """A seq_diag_mct path this port does not hold to E3SM, refused by name."""


def module_source() -> str:
    return files("woof.hex.coupled").joinpath("seq_diag_e3sm.cu").read_text(encoding="utf-8")


@lru_cache(maxsize=None)
def _module_on(device: int, options: tuple[str, ...]):
    import cupy as cp
    from woof.nvrtc_ptx_cache import compile_using_nvrtc

    image, _ = compile_using_nvrtc(module_source(), options, None, "seq_diag_e3sm.cu")
    with cp.cuda.Device(device):
        module = cp.cuda.function.Module()
        module.load(image.encode() if isinstance(image, str) else image)
    return module


def _options() -> tuple[str, ...]:
    from woof.hex import numerics as _hex_numerics
    return _hex_numerics.options(COMPILE_OPTIONS, keep_ftz=True, numerics=_hex_numerics._bind())


def _kernel(name: str, device: int):
    return _module_on(device, _options()).get_function(name)


def _grid(n: int) -> tuple[tuple[int], tuple[int]]:
    return (max(1, (n + _BLOCK - 1) // _BLOCK),), (_BLOCK,)


def _word(nf: int, ic: int, ip: int = P_INST) -> int:
    return (ip * C_SIZE + ic) * F_SIZE + nf


def _index_ra(fields, item: str, *, quiet: bool = False):
    """MCT's ``mct_aVect_indexRA``: the field's position, None when quiet and
    missing, else MCT's stop."""
    fields = tuple(fields)
    if item in fields:
        return fields.index(item)
    if quiet:
        return None
    # the first line MCT writes as it stops (its traceback follows on the next)
    raise CouplingAbort(f'MCT::m_AttrVect::indexRA_:: FATAL--attribute not found: "{item}" Traceback:')


def _device_array(a, name: str, ncols: int | None = None):
    import cupy as cp
    a = cp.ascontiguousarray(cp.asarray(a, dtype=cp.float64))
    if a.ndim != 2 or (ncols is not None and a.shape[1] != ncols):
        raise ValueError(f"{name} must be (lsize, {ncols if ncols is not None else 'nflds'}) float64; "
                         f"it is {tuple(a.shape)}")
    return a


class _Loop:
    """One seq_diag loop's terms, grouped by the budget word each sums into."""

    def __init__(self):
        self.groups: dict[int, list[list[int]]] = {}

    def add(self, nf, ic, ca, f1, x1, *, f2=-1, sub=False, maxed=False, x2=-1, sub2=False, lat=0):
        word = _word(nf, ic)
        self.groups.setdefault(word, []).append(
            [word, ca, f1, f2, x1, int(sub), int(maxed), x2, int(sub2), lat])

    def tables(self):
        terms, starts = [], [0]
        for rows in self.groups.values():
            terms.extend(rows)
            starts.append(len(terms))
        return (np.asarray(terms, dtype=np.int32).reshape(-1), np.asarray(starts, dtype=np.int32),
                len(starts) - 1)


# cell-area kinds (the kernel's term[1])
_CA, _NEG_CA, _CA_OI, _CA_C = 0, 1, 2, 3
_NORTH, _SOUTH = 1, 2


def _fmt_f(x: float, w: int = 15, d: int = 8) -> str:
    """gfortran's ``Fw.d`` output of a real(8)."""
    if math.isnan(x):
        return "NaN".rjust(w)
    if math.isinf(x):
        s = "Infinity" if x > 0 else "-Infinity"
        return s.rjust(w) if len(s) <= w else "*" * w
    s = "%.*f" % (d, x)
    return s.rjust(w) if len(s) <= w else "*" * w


def _fmt_a(s: str, w: int) -> str:
    """Fortran ``Aw`` output: right-justified when shorter, the leftmost ``w`` when longer."""
    return s.rjust(w) if len(s) <= w else s[:w]


def _fmt_i(v: int, w: int) -> str:
    s = str(int(v))
    return s.rjust(w) if len(s) <= w else "*" * w


def _fsum(values) -> float:
    """gfortran's SUM at -O0: from 0, in order."""
    s = 0.0
    for v in values:
        s = s + float(v)
    return s


def _fold(values) -> float:
    """``a1 + a2 + ... + an`` as gfortran evaluates it: left to right from a1."""
    out = float(values[0])
    for v in values[1:]:
        out = out + float(v)
    return out


class SeqDiag:
    """``seq_diag_mct``'s module state for one task and its routines.

    ``samegrid_al`` is ``trim(atm_gnam) == trim(lnd_gnam)`` from infodata (read
    by E3SM on the atmosphere routine's first call)."""

    def __init__(self, *, samegrid_al: bool = True, device: int | None = None):
        import cupy as cp
        self.device = cp.cuda.Device().id if device is None else int(device)
        with cp.cuda.Device(self.device):
            self.budg_dataL = cp.zeros((P_SIZE, C_SIZE, F_SIZE), dtype=np.float64)
            self.budg_dataG = cp.zeros((P_SIZE, C_SIZE, F_SIZE), dtype=np.float64)
            self.budg_ns = cp.zeros((P_SIZE, C_SIZE, F_SIZE), dtype=np.float64)
        self._samegrid_input = bool(samegrid_al)
        self.samegrid_al = None
        self.flds_wiso = False
        self._atm_first = self._ocn_first = self._ice_first = True
        self._idx: dict[str, dict[str, int | None]] = {}
        self.flds_polar = False

    # ------------------------------------------------------------ kernels
    def _run_loop(self, loop: _Loop, dom, kdom_area, kdom_lat, frac, av, n):
        import cupy as cp
        if not loop.groups or n == 0:
            return
        terms, starts, ng = loop.tables()
        with cp.cuda.Device(self.device):
            t, g = cp.asarray(terms), cp.asarray(starts)
            grid, block = _grid(ng)
            _kernel("seq_diag_terms", self.device)(grid, block, (
                self.budg_dataL, dom, np.int32(dom.shape[1]), np.int32(kdom_area),
                np.int32(-1 if kdom_lat is None else kdom_lat), frac, np.int32(frac.shape[1]), av,
                np.int32(av.shape[1]), t, g, np.int32(ng), np.int32(n)))

    def _latent(self, pairs):
        import cupy as cp
        flat = np.asarray([[_word(dst, ic), _word(src, ic)] for ic, dst, src in pairs], dtype=np.int32).reshape(-1)
        with cp.cuda.Device(self.device):
            _kernel("seq_diag_latent", self.device)((1,), (1,), (
                self.budg_dataL, cp.asarray(flat), np.int32(len(pairs)), np.float64(SHR_CONST_LATICE)))

    @staticmethod
    def _check_lsize(n, **arrays):
        for name, a in arrays.items():
            if a.shape[0] != n:
                raise NotPorted(f"{name} has {a.shape[0]} points and the bundle {n}: seq_diag_mct reads them "
                                "point for point (one grid)")

    def _lookup(self, key: str, first: bool, fields, names, quiet=()):
        """The routine's index variables for a bundle: looked up on the
        routine's first call only (E3SM's ``first_time``)."""
        if first:
            idx = {}
            for name in names:
                idx[name] = _index_ra(fields, name, quiet=name in quiet)
            self._idx[key] = idx
        elif key not in self._idx:
            raise NotPorted(f"{key}'s fields were never looked up (the routine's first call did not carry it), "
                            "so E3SM reads rAttr(0,:), outside the vector")
        idx = self._idx[key]
        nf = len(tuple(fields))
        for name, k in idx.items():
            if k is not None and k >= nf:
                raise NotPorted(f"{key}'s field {name!r} was at position {k} on the first call and the vector now "
                                f"has {nf} fields: E3SM reads outside it")
        return idx

    @staticmethod
    def _refuse_wiso(fields, name, bundle):
        if name in tuple(fields):
            raise NotPorted(f"{bundle} carries water isotopes ({name}): seq_diag_mct's isotope budgets "
                            "(flds_wiso) are not ported")

    # ------------------------------------------------------------ seq_diag_zero_mct
    def zero(self, *, clock=None, mode: str | None = None) -> None:
        """``seq_diag_zero_mct(EClock, mode)``; ``clock`` is ``(yr, mon, day, tod)``."""
        if clock is None and mode is None:
            raise DiagAbort("shr_sys_abort: (seq_diag_zero_mct)  ERROR EClock or mode should be present")
        tables = (self.budg_dataL, self.budg_dataG, self.budg_ns)
        if clock is not None:
            yr, mon, day, sec = (int(v) for v in clock)
            for ip in range(P_SIZE):
                if (ip == P_INST or (ip == P_DAY and sec == 0) or (ip == P_MON and day == 1 and sec == 0)
                        or (ip == P_ANN and mon == 1 and day == 1 and sec == 0)):
                    for t in tables:
                        t[ip] = 0.0
        if mode is not None:
            which = {"inst": [P_INST], "day": [P_DAY], "mon": [P_MON], "ann": [P_ANN], "inf": [P_INF],
                     "all": list(range(P_SIZE))}.get(mode.rstrip())
            if which is None:
                raise DiagAbort(f"shr_sys_abort: (seq_diag_zero_mct)  ERROR in mode {mode.rstrip()}")
            for ip in which:
                for t in tables:
                    t[ip] = 0.0

    # ------------------------------------------------------------ seq_diag_accum_mct, seq_diag_sum0_mct
    def accum(self) -> None:
        import cupy as cp
        fc = F_SIZE * C_SIZE
        with cp.cuda.Device(self.device):
            grid, block = _grid(fc)
            _kernel("seq_diag_accum", self.device)(grid, block, (self.budg_dataL, self.budg_ns, np.int32(fc),
                                                                np.int32(P_SIZE)))

    def sum0(self) -> None:
        import cupy as cp
        n = F_SIZE * C_SIZE * P_SIZE
        with cp.cuda.Device(self.device):
            grid, block = _grid(n)
            _kernel("seq_diag_sum0", self.device)(grid, block, (self.budg_dataG, self.budg_dataL, np.int32(n)))

    # ------------------------------------------------------------ seq_diag_atm_mct
    def atm(self, dom, dom_fields, frac, frac_fields, *, a2x=None, a2x_fields=(), x2a=None, x2a_fields=()) -> None:
        """``seq_diag_atm_mct(atm, frac_a, infodata, do_a2x, do_x2a)``: ``dom``
        is the atmosphere domain's data (``aream``, ``lat``), ``frac``
        fractions_a; a bundle given is a ``do_*`` present."""
        first = self._atm_first
        dom = _device_array(dom, "dom_a", len(tuple(dom_fields)))
        frac = _device_array(frac, "fractions_a", len(tuple(frac_fields)))
        k_area = _index_ra(dom_fields, "aream")
        k_lat = _index_ra(dom_fields, "lat")
        ka = _index_ra(frac_fields, "afrac")
        kl = _index_ra(frac_fields, "lfrin")
        ko = _index_ra(frac_fields, "ofrac")
        ki = _index_ra(frac_fields, "ifrac")
        if first:
            self.samegrid_al = self._samegrid_input
        kl = _index_ra(frac_fields, "lfrac") if self.samegrid_al else _index_ra(frac_fields, "lfrin")
        columns = ((C_ATM_AR, C_ATM_AS, _NEG_CA, ka, 0), (C_LND_AR, C_LND_AS, _CA, kl, 0),
                   (C_OCN_AR, C_OCN_AS, _CA, ko, 0), (C_INH_AR, C_INH_AS, _CA, ki, _NORTH),
                   (C_ISH_AR, C_ISH_AS, _CA, ki, _SOUTH))
        if a2x is not None:
            if first:
                self._refuse_wiso(a2x_fields, "Faxa_rainc_16O", "a2x")
            idx = self._lookup("a2x", first, a2x_fields, ("Faxa_swnet", "Faxa_lwdn", "Faxa_rainc", "Faxa_rainl",
                                                          "Faxa_snowc", "Faxa_snowl"))
            a2x = _device_array(a2x, "a2x", len(tuple(a2x_fields)))
            self._check_lsize(a2x.shape[0], dom_a=dom, fractions_a=frac)
            loop = _Loop()
            for ic, _, ca, kf, lat in columns:
                loop.add(F_AREA, ic, ca, kf, -1, lat=lat)
                loop.add(F_HSWNET, ic, ca, kf, idx["Faxa_swnet"], lat=lat)
                loop.add(F_HLWDN, ic, ca, kf, idx["Faxa_lwdn"], lat=lat)
                loop.add(F_WRAIN, ic, ca, kf, idx["Faxa_rainc"], x2=idx["Faxa_rainl"], lat=lat)
                loop.add(F_WSNOW, ic, ca, kf, idx["Faxa_snowc"], x2=idx["Faxa_snowl"], lat=lat)
            self._run_loop(loop, dom, k_area, k_lat, frac, a2x, a2x.shape[0])
            self._latent([(ic, F_HLATF, F_WSNOW) for ic in (C_ATM_AR, C_LND_AR, C_OCN_AR, C_INH_AR, C_ISH_AR)])
        if x2a is not None:
            idx = self._lookup("x2a", first, x2a_fields, ("Faxx_lwup", "Faxx_lat", "Faxx_sen", "Faxx_evap",
                                                          "Faoo_h2otemp"))
            x2a = _device_array(x2a, "x2a", len(tuple(x2a_fields)))
            self._check_lsize(x2a.shape[0], dom_a=dom, fractions_a=frac)
            loop = _Loop()
            for _, ic, ca, kf, lat in columns:
                loop.add(F_AREA, ic, ca, kf, -1, lat=lat)
                loop.add(F_HLWUP, ic, ca, kf, idx["Faxx_lwup"], lat=lat)
                loop.add(F_HLATV, ic, ca, kf, idx["Faxx_lat"], lat=lat)
                loop.add(F_HSEN, ic, ca, kf, idx["Faxx_sen"], lat=lat)
                loop.add(F_HH2OT, ic, ca, kf, idx["Faoo_h2otemp"], lat=lat)
                loop.add(F_WEVAP, ic, ca, kf, idx["Faxx_evap"], lat=lat)
            self._run_loop(loop, dom, k_area, k_lat, frac, x2a, x2a.shape[0])
        self._atm_first = False

    # ------------------------------------------------------------ seq_diag_ocn_mct
    def ocn(self, dom, dom_fields, frac, frac_fields, *, o2x=None, o2x_fields=(), x2o=None, x2o_fields=(),
            xao=None, xao_fields=()) -> None:
        """``seq_diag_ocn_mct(ocn, xao_o, frac_o, infodata, do_o2x, do_x2o,
        do_xao)``: ``dom`` the ocean domain's data (``aream``), ``frac``
        fractions_o; a bundle given is a ``do_*`` present."""
        if o2x is None and x2o is None and xao is None:
            raise DiagAbort("shr_sys_abort: (seq_diag_ocn_mct) ERROR: must input a bundle")
        first = self._ocn_first
        dom = _device_array(dom, "dom_o", len(tuple(dom_fields)))
        frac = _device_array(frac, "fractions_o", len(tuple(frac_fields)))
        k_area = _index_ra(dom_fields, "aream")
        ko = _index_ra(frac_fields, "ofrac")
        ki = _index_ra(frac_fields, "ifrac")
        if o2x is not None:
            if first:
                idx = {"Fioo_frazil": _index_ra(o2x_fields, "Fioo_frazil"),
                       "Foxo_frazil_li": _index_ra(o2x_fields, "Foxo_frazil_li", quiet=True),
                       "Fioo_q": _index_ra(o2x_fields, "Fioo_q"),
                       "Foxo_q_li": _index_ra(o2x_fields, "Foxo_q_li", quiet=True),
                       "Faoo_h2otemp": _index_ra(o2x_fields, "Faoo_h2otemp"),
                       "Foxo_ismw": _index_ra(o2x_fields, "Foxo_ismw", quiet=True)}
                if idx["Foxo_ismw"] is not None:
                    self.flds_polar = True
                if self.flds_polar:
                    for name in ("Foxo_rrofl", "Foxo_rrofi", "Foxo_ismh", "Foxo_rrofih"):
                        idx[name] = _index_ra(o2x_fields, name, quiet=True)
                self._idx["o2x"] = idx
            idx = self._lookup("o2x", False, o2x_fields, ())
            if self.flds_polar:
                missing = [k for k in ("Foxo_frazil_li", "Foxo_q_li", "Foxo_rrofl", "Foxo_rrofi", "Foxo_ismh",
                                       "Foxo_rrofih") if idx.get(k) is None]
                if missing:
                    raise NotPorted(f"o2x carries Foxo_ismw (flds_polar) without {', '.join(missing)}: E3SM "
                                    "looks them up quietly and reads rAttr(0,:), outside the vector")
            o2x = _device_array(o2x, "o2x", len(tuple(o2x_fields)))
            self._check_lsize(o2x.shape[0], dom_o=dom, fractions_o=frac)
            loop = _Loop()
            ic = C_OCN_OR
            loop.add(F_AREA, ic, _CA, ko, -1)
            loop.add(F_WFRZ, ic, _CA_OI, ko, idx["Fioo_frazil"], f2=ki, sub=True, maxed=True)
            loop.add(F_HFRZ, ic, _CA_OI, ko, idx["Fioo_q"], f2=ki, maxed=True)
            loop.add(F_HH2OT, ic, _CA_OI, ko, idx["Faoo_h2otemp"], f2=ki)
            if self.flds_polar:
                loop.add(F_WPOLAR, ic, _CA_C, ko, idx["Foxo_frazil_li"], sub=True)
                loop.add(F_WPOLAR, ic, _CA_C, ko, idx["Foxo_ismw"])
                loop.add(F_WPOLAR, ic, _CA_OI, ko, idx["Foxo_rrofl"], f2=ki, sub=True)
                loop.add(F_WPOLAR, ic, _CA_OI, ko, idx["Foxo_rrofi"], f2=ki, sub=True)
                loop.add(F_HPOLAR, ic, _CA_C, ko, idx["Foxo_q_li"])
                loop.add(F_HPOLAR, ic, _CA_C, ko, idx["Foxo_ismh"])
                loop.add(F_HPOLAR, ic, _CA_C, ko, idx["Foxo_rrofih"])
            self._run_loop(loop, dom, k_area, None, frac, o2x, o2x.shape[0])
        if xao is not None:
            if first:
                self._refuse_wiso(xao_fields, "Faox_evap_16O", "xao")
            idx = self._lookup("xao", first, xao_fields, ("Faox_lwup", "Faox_lat", "Faox_sen", "Faox_evap"))
            xao = _device_array(xao, "xao", len(tuple(xao_fields)))
            self._check_lsize(xao.shape[0], dom_o=dom, fractions_o=frac)
            loop = _Loop()
            for nf, name in ((F_HLWUP, "Faox_lwup"), (F_HLATV, "Faox_lat"), (F_HSEN, "Faox_sen"),
                             (F_WEVAP, "Faox_evap")):
                loop.add(nf, C_OCN_OR, _CA, ko, idx[name])
            self._run_loop(loop, dom, k_area, None, frac, xao, xao.shape[0])
        if x2o is not None:
            idx = self._lookup("x2o", first, x2o_fields, (
                "Fioi_melth", "Fioi_meltw", "PFioi_bergh", "PFioi_bergw", "Fioi_salt", "Foxx_swnet", "Faxa_lwdn",
                "Faxa_rain", "Faxa_snow", "Foxx_lwup", "Foxx_lat", "Foxx_sen", "Foxx_evap", "Foxx_rofl",
                "Foxx_rofi"))
            x2o = _device_array(x2o, "x2o", len(tuple(x2o_fields)))
            self._check_lsize(x2o.shape[0], dom_o=dom, fractions_o=frac)
            if xao is None:
                # in x2o, but the coupler's atm/ocean flux, "like" an o2x
                loop = _Loop()
                for nf, name in ((F_HLWUP, "Foxx_lwup"), (F_HLATV, "Foxx_lat"), (F_HSEN, "Foxx_sen"),
                                 (F_WEVAP, "Foxx_evap")):
                    loop.add(nf, C_OCN_OR, _CA_OI, ko, idx[name], f2=ki)
                self._run_loop(loop, dom, k_area, None, frac, x2o, x2o.shape[0])
            loop = _Loop()
            ic = C_OCN_OS
            loop.add(F_AREA, ic, _CA, ko, -1)
            for nf, name in ((F_HMELT, "Fioi_melth"), (F_HSWNET, "Foxx_swnet"), (F_HLWDN, "Faxa_lwdn"),
                             (F_HPOLAR, "PFioi_bergh"), (F_WMELT, "Fioi_meltw"), (F_WRAIN, "Faxa_rain"),
                             (F_WSNOW, "Faxa_snow"), (F_WPOLAR, "PFioi_bergw"), (F_WROFF, "Foxx_rofl"),
                             (F_WIOFF, "Foxx_rofi")):
                loop.add(nf, ic, _CA_OI, ko, idx[name], f2=ki)
            self._run_loop(loop, dom, k_area, None, frac, x2o, x2o.shape[0])
            self._latent([(C_OCN_OS, F_HLATF, F_WSNOW), (C_OCN_OS, F_HIOFF, F_WIOFF)])
        self._ocn_first = False

    # ------------------------------------------------------------ seq_diag_ice_mct
    def ice(self, dom, dom_fields, frac, frac_fields, *, i2x=None, i2x_fields=(), x2i=None, x2i_fields=()) -> None:
        """``seq_diag_ice_mct(ice, frac_i, infodata, do_i2x, do_x2i)``: ``dom``
        the sea ice domain's data (``aream``, ``lat``), ``frac`` fractions_i."""
        first = self._ice_first
        dom = _device_array(dom, "dom_i", len(tuple(dom_fields)))
        frac = _device_array(frac, "fractions_i", len(tuple(frac_fields)))
        k_area = _index_ra(dom_fields, "aream")
        k_lat = _index_ra(dom_fields, "lat")
        ki = _index_ra(frac_fields, "ifrac")
        ko = _index_ra(frac_fields, "ofrac")
        if i2x is not None:
            # looked up on every call (no first_time here)
            idx = self._lookup("i2x", True, i2x_fields, (
                "Fioi_melth", "Fioi_meltw", "Fioi_swpen", "Faii_swnet", "Faii_lwup", "Faii_lat", "Faii_sen",
                "Faii_evap", "Fioi_salt"))
            self._refuse_wiso(i2x_fields, "Fioi_meltw_16O", "i2x")
            i2x = _device_array(i2x, "i2x", len(tuple(i2x_fields)))
            self._check_lsize(i2x.shape[0], dom_i=dom, fractions_i=frac)
            loop = _Loop()
            for ic, lat in ((C_INH_IR, _NORTH), (C_ISH_IR, _SOUTH)):
                loop.add(F_AREA, ic, _CA, ki, -1, lat=lat)
                loop.add(F_HMELT, ic, _CA, ki, idx["Fioi_melth"], sub=True, lat=lat)
                loop.add(F_HSWNET, ic, _CA, ki, idx["Faii_swnet"], x2=idx["Fioi_swpen"], sub2=True, lat=lat)
                loop.add(F_HLWUP, ic, _CA, ki, idx["Faii_lwup"], lat=lat)
                loop.add(F_HLATV, ic, _CA, ki, idx["Faii_lat"], lat=lat)
                loop.add(F_HSEN, ic, _CA, ki, idx["Faii_sen"], lat=lat)
                loop.add(F_WMELT, ic, _CA, ki, idx["Fioi_meltw"], sub=True, lat=lat)
                loop.add(F_WEVAP, ic, _CA, ki, idx["Faii_evap"], lat=lat)
            self._run_loop(loop, dom, k_area, k_lat, frac, i2x, i2x.shape[0])
        if x2i is not None:
            if first:
                self._refuse_wiso(x2i_fields, "Faxa_rain_16O", "x2i")
            idx = self._lookup("x2i", first, x2i_fields, ("Faxa_lwdn", "Faxa_rain", "Faxa_snow", "Fioo_frazil",
                                                          "Fioo_q", "Fixx_rofi"))
            x2i = _device_array(x2i, "x2i", len(tuple(x2i_fields)))
            self._check_lsize(x2i.shape[0], dom_i=dom, fractions_i=frac)
            loop = _Loop()
            for ic, lat in ((C_INH_IS, _NORTH), (C_ISH_IS, _SOUTH)):
                loop.add(F_AREA, ic, _CA, ki, -1, lat=lat)
                loop.add(F_HLWDN, ic, _CA, ki, idx["Faxa_lwdn"], lat=lat)
                loop.add(F_WRAIN, ic, _CA, ki, idx["Faxa_rain"], lat=lat)
                loop.add(F_WSNOW, ic, _CA, ki, idx["Faxa_snow"], lat=lat)
                loop.add(F_WIOFF, ic, _CA, ki, idx["Fixx_rofi"], lat=lat)
                loop.add(F_WFRZ, ic, _CA_OI, ko, idx["Fioo_frazil"], f2=ki, maxed=True, lat=lat)
                loop.add(F_HFRZ, ic, _CA_OI, ko, idx["Fioo_q"], f2=ki, maxed=True, sub=True, lat=lat)
            self._run_loop(loop, dom, k_area, k_lat, frac, x2i, x2i.shape[0])
            self._latent([(C_INH_IS, F_HLATF, F_WSNOW), (C_INH_IS, F_HIOFF, F_WIOFF),
                          (C_ISH_IS, F_HLATF, F_WSNOW), (C_ISH_IS, F_HIOFF, F_WIOFF)])
        self._ice_first = False

    # ------------------------------------------------------------ seq_diag_print_mct
    def print(self, clock, *, stop_alarm: bool = False, inst: int = 0, daily: int = 0, month: int = 0,
              ann: int = 0, ltann: int = 0, ltend: int = 0, do_bgc_budg: bool = False) -> str:
        """``seq_diag_print_mct``: the coupler log's lines (each ending in a
        newline) for the periods and levels due at ``clock`` ``(yr, mon, day,
        tod)``; a print sums the local table into the global one first
        (:meth:`sum0`), as E3SM does."""
        if do_bgc_budg:
            raise NotPorted("do_bgc_budg: seq_diagBGC_mct's budgets are not ported")
        import cupy as cp
        yr, mon, day, sec = (int(v) for v in clock)
        cdate = yr * 10000 + mon * 100 + day
        sub = "(seq_diag_print_mct) "
        out: list[str] = []
        dg = None

        def fah(text, ip):
            out.append(sub + text + PNAME[ip].rstrip() + ": date = " + _fmt_i(cdate, 9) + _fmt_i(sec, 6))

        def fa0(names):
            out.append("    " + " " * 12 + "".join(" " * 6 + _fmt_a(s, 8) + (" " if j < len(names) - 1 else "")
                                                for j, s in enumerate(names)))

        def fa1(name, values):
            out.append("    " + _fmt_a(name, 12) + "".join(_fmt_f(v) for v in values))

        def blank():
            out.append("  ")

        for ip in range(P_SIZE):
            plev = 0
            if ip == P_INST:
                plev = max(plev, inst)
            if ip == P_DAY and sec == 0:
                plev = max(plev, daily)
            if ip == P_MON and day == 1 and sec == 0:
                plev = max(plev, month)
            if ip == P_ANN and mon == 1 and day == 1 and sec == 0:
                plev = max(plev, ann)
            if ip == P_INF and mon == 1 and day == 1 and sec == 0:
                plev = max(plev, ltann)
            if ip == P_INF and stop_alarm:
                plev = max(plev, ltend)
            if plev <= 0:
                continue
            if dg is None:
                self.sum0()
                with cp.cuda.Device(self.device):
                    g = cp.asnumpy(self.budg_dataG).astype(np.float64)
                    ns = cp.asnumpy(self.budg_ns).astype(np.float64)
                # (p, c, f): old budget normalisations (global area, 1e6 for water), per sample
                with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                    g = g / (4.0 * SHR_CONST_PI)
                    g[:, :, F_W:F_W_END] = g[:, :, F_W:F_W_END] * 1.0e6
                    g = g / ns
                dg = g

            def d(nf, ic):
                return float(dg[ip, ic, nf])

            def s(lo, hi, ic):
                return _fsum(dg[ip, ic, lo:hi])

            if plev >= 3:
                for ica, icl, icn, ics, ico, label in (
                        (C_ATM_AR, C_LND_AR, C_INH_AR, C_ISH_AR, C_OCN_AR, "ATM_to_CPL"),
                        (C_ATM_AS, C_LND_AS, C_INH_AS, C_ISH_AS, C_OCN_AS, "CPL_TO_ATM")):
                    cols = (ica, icl, icn, ics, ico)
                    heads = [CNAME[c] for c in cols] + [" *SUM*  "]
                    for title, lo, hi, total in ((" AREA BUDGET (m2/m2): period = ", F_AREA, F_AREA + 1, False),
                                                 (" HEAT BUDGET (W/m2): period = ", F_H, F_H_END, True),
                                                 (" WATER BUDGET (kg/m2s*1e6): period = ", F_W, F_W_END, True)):
                        blank()
                        fah(label + title, ip)
                        fa0(heads)
                        for nf in range(lo, hi):
                            v = [d(nf, c) for c in cols]
                            fa1(FNAME[nf], v + [(((v[0] + v[1]) + v[2]) + v[3]) + v[4]])
                        if total:
                            v = [s(lo, hi, c) for c in cols]
                            fa1("   *SUM*", v + [(((v[0] + v[1]) + v[2]) + v[3]) + v[4]])
            if plev >= 2:
                for icar, icxs, icxr, icas, label in (
                        (C_LND_AR, C_LND_LS, C_LND_LR, C_LND_AS, "LND"),
                        (C_OCN_AR, C_OCN_OS, C_OCN_OR, C_OCN_AS, "OCN"),
                        (C_INH_AR, C_INH_IS, C_INH_IR, C_INH_AS, "ICE_NH"),
                        (C_ISH_AR, C_ISH_IS, C_ISH_IR, C_ISH_AS, "ICE_SH")):
                    cols = (icar, icxs, icxr, icas)
                    heads = [CNAME[c] for c in cols] + [" *SUM*  "]
                    for title, lo, hi in ((" HEAT BUDGET (W/m2): period = ", F_H, F_H_END),
                                          (" WATER BUDGET (kg/m2s*1e6): period = ", F_W, F_W_END)):
                        blank()
                        fah(label + title, ip)
                        fa0(heads)
                        for nf in range(lo, hi):
                            a, b, c, e = (d(nf, k) for k in cols)
                            fa1(FNAME[nf], [-a, b, c, -e, ((-a + b) + c) - e])
                        a, b, c, e = (s(lo, hi, k) for k in cols)
                        fa1("   *SUM*", [-a, b, c, -e, ((-a + b) + c) - e])
            if plev >= 1:
                blank()
                fah("NET AREA BUDGET (m2/m2): period = ", ip)
                fa0(["     atm", "     lnd", "     ocn", "  ice nh", "  ice sh", " *SUM*  "])
                cols = (C_ATM_AR, C_LND_LR, C_OCN_OR, C_INH_IR, C_ISH_IR)
                v = [d(F_AREA, c) for c in cols]
                fa1(FNAME[F_AREA], v + [(((v[0] + v[1]) + v[2]) + v[3]) + v[4]])
                pairs = ((C_ATM_AR, C_ATM_AS), (C_LND_LR, C_LND_LS), (C_ROF_RR, C_ROF_RS), (C_OCN_OR, C_OCN_OS),
                         (C_INH_IR, C_INH_IS), (C_ISH_IR, C_ISH_IS), (C_GLC_GR, C_GLC_GS))
                heads = ["     atm", "     lnd", "     rof", "     ocn", "  ice nh", "  ice sh", "     glc", " *SUM*  "]
                for title, lo, hi in (("NET HEAT BUDGET (W/m2): period = ", F_H, F_H_END),
                                      ("NET WATER BUDGET (kg/m2s*1e6): period = ", F_W, F_W_END)):
                    blank()
                    fah(title, ip)
                    fa0(heads)
                    for nf in range(lo, hi):
                        terms = [d(nf, c) for pair in pairs for c in pair]
                        fa1(FNAME[nf], [terms[2 * j] + terms[2 * j + 1] for j in range(7)] + [_fold(terms)])
                    terms = [s(lo, hi, c) for pair in pairs for c in pair]
                    fa1("   *SUM*", [terms[2 * j] + terms[2 * j + 1] for j in range(7)] + [_fold(terms)])
        return "".join(line + "\n" for line in out)

    # ------------------------------------------------------------ the driver's order
    def coupler_step(self, clock, *, ocn=None, atm=None, ice_x2i=None, ice_i2x=None, levels=None,
                     stop_alarm: bool = False) -> str:
        """One coupler step's budgets in ``cime_comp_mod``'s order: the ocean
        (``cime_run_calc_budgets3``: ``ocn`` is :meth:`ocn`'s keyword
        arguments), the sea ice's x2i (``budgets1``), then the atmosphere and
        the sea ice's i2x, :meth:`accum`, :meth:`print` and :meth:`zero` at
        ``clock`` (``budgets2``). ``levels`` are the print levels
        (``budget_inst`` ... ``budget_ltend`` as :meth:`print`'s keywords).
        Returns the print's lines."""
        if ocn is not None:
            self.ocn(**ocn)
        if ice_x2i is not None:
            self.ice(**ice_x2i)
        if atm is not None:
            self.atm(**atm)
        if ice_i2x is not None:
            self.ice(**ice_i2x)
        self.accum()
        text = self.print(clock, stop_alarm=stop_alarm, **(levels or {}))
        self.zero(clock=clock)
        return text

    def tables(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``budg_dataL``, ``budg_dataG``, ``budg_ns`` on the host, ``(p, c, f)``."""
        import cupy as cp
        return tuple(cp.asnumpy(t).astype(np.float64) for t in (self.budg_dataL, self.budg_dataG, self.budg_ns))


# ==================================================================== part 2: the X1 checks

#: the fields check_exchange compares by default: stress, heat, water (x2o's names, E3SM's signs)
EXCHANGE_FIELDS = ("Foxx_taux", "Foxx_tauy", "Foxx_swnet", "Faxa_lwdn", "Foxx_lwup", "Foxx_lat", "Foxx_sen",
                   "Faxa_rain", "Faxa_snow", "Foxx_evap")
#: x2o's heat (W/m2, + into the ocean), the snow and ice runoff the ocean melts (kg/m2/s, times
#: -latice) and its water (kg/m2/s), in the order x2o_window_imports sums them
X2O_HEAT_FIELDS = ("Foxx_swnet", "Faxa_lwdn", "Foxx_lwup", "Foxx_lat", "Foxx_sen", "Fioi_melth", "PFioi_bergh")
X2O_FUSION_FIELDS = ("Faxa_snow", "Foxx_rofi")
X2O_WATER_FIELDS = ("Faxa_rain", "Faxa_snow", "Foxx_evap", "Foxx_rofl", "Foxx_rofi", "Fioi_meltw", "PFioi_bergw")
CONSERVATION_RTOL = 1.0e-12


def _dev(a, dtype=np.float64):
    import cupy as cp
    return cp.ascontiguousarray(cp.asarray(a, dtype=dtype))


def _device_of_current() -> int:
    import cupy as cp
    return cp.cuda.Device().id


def _dd_total(hi, lo) -> float:
    """The cells' double-doubles summed in cell order, one thread: hi + lo."""
    import cupy as cp
    dev = _device_of_current()
    out = cp.zeros(2, dtype=np.float64)
    _kernel("x1_dd_sum", dev)((1,), (1,), (hi, lo, np.int32(hi.shape[0]), out))
    o = cp.asnumpy(out).astype(np.float64)
    return float(o[0]) + float(o[1])


def _integrand(q, area, *, weight=None, index=None, column: int = 0):
    """Per cell i, ``area[j] * weight[j] * q[j]`` (j = ``index[i]`` or i) as a
    double-double on the device: (hi, lo)."""
    import cupy as cp
    dev = _device_of_current()
    q = _dev(q)
    if q.ndim == 1:
        q = q.reshape(-1, 1)
        column = 0
    area = _dev(area)
    n = int(index.shape[0]) if index is not None else int(area.shape[0])
    if index is None and q.shape[0] != area.shape[0]:
        raise ValueError(f"q has {q.shape[0]} cells and area {area.shape[0]}")
    w = _dev(weight) if weight is not None else area
    idx = _dev(index, np.int32) if index is not None else cp.zeros(1, dtype=np.int32)
    hi, lo = cp.zeros(max(n, 1), dtype=np.float64), cp.zeros(max(n, 1), dtype=np.float64)
    if n:
        grid, block = _grid(n)
        _kernel("x1_cell_integrand", dev)(grid, block, (
            q, np.int32(q.shape[1]), np.int32(column), area, w, np.int32(weight is not None), idx,
            np.int32(index is not None), hi, lo, np.int32(n)))
    return cp.asnumpy(hi[:n]).astype(np.float64), cp.asnumpy(lo[:n]).astype(np.float64)


def _dd_sum_of(parts) -> float:
    """The double-doubles of every part, part after part and cell after cell, summed on the device."""
    hi = np.concatenate([p[0] for p in parts]) if parts else np.zeros(0)
    lo = np.concatenate([p[1] for p in parts]) if parts else np.zeros(0)
    return _dd_total(_dev(hi), _dev(lo)) if hi.shape[0] else 0.0


def area_integral(q, area, *, weight=None, index=None, column: int = 0) -> float:
    """Sum over cells i (in order) of ``area[j] * weight[j] * q[j]`` with
    ``j = index[i]`` (or i), carried in double-double on the device. ``q`` is
    (n,) or (n, ncols) (then its ``column``)."""
    return _dd_sum_of([_integrand(q, area, weight=weight, index=index, column=column)])


def column_change(h0, h1, max_level, area, *, x0=None, x1=None) -> float:
    """Sum over cells (in order) of ``area * sum_{k < max_level} (x1*h1 -
    x0*h0)`` (a tracer's content change) or of ``h1 - h0`` (volume) when no
    tracer is given, in double-double (exact products) on the device."""
    import cupy as cp
    dev = _device_of_current()
    h0, h1 = _dev(h0), _dev(h1)
    tracer = x0 is not None
    if tracer != (x1 is not None):
        raise ValueError("give both x0 and x1, or neither")
    x0 = _dev(x0) if tracer else h0
    x1 = _dev(x1) if tracer else h1
    for name, a in (("h1", h1), ("x0", x0), ("x1", x1)):
        if a.shape != h0.shape:
            raise ValueError(f"{name} is {tuple(a.shape)}, h0 {tuple(h0.shape)}")
    n, nvert = h0.shape
    nlev = _dev(max_level, np.int32)
    if int(cp.asnumpy(nlev).max(initial=0)) > nvert or int(cp.asnumpy(nlev).min(initial=0)) < 0:
        raise ValueError("max_level must be in 0..nVertLevels")
    area = _dev(area)
    hi, lo = cp.zeros(max(n, 1), dtype=np.float64), cp.zeros(max(n, 1), dtype=np.float64)
    if n:
        grid, block = _grid(n)
        _kernel("x1_column_change", dev)(grid, block, (
            x0, h0, x1, h1, nlev, area, np.int32(nvert), np.int32(tracer), hi, lo, np.int32(n)))
    return _dd_total(hi[:n], lo[:n]) if n else 0.0


def column_content(h, max_level, area, *, x=None) -> float:
    """Sum over cells of ``area * sum_k x*h`` (or ``h``): a content, as :func:`column_change` from zero."""
    h = _dev(h)
    z = _dev(np.zeros(tuple(h.shape)))
    return column_change(z, h, max_level, area, x0=None if x is None else z, x1=x)


def x2o_window_imports(x2o, x2o_fields, seconds: float, *, latice: float = SHR_CONST_LATICE):
    """Per ocean cell, the heat (J/m2) and water (kg/m2) x2o gives the ocean
    over a window of ``seconds``: ``(sum of X2O_HEAT_FIELDS - latice * sum
    of X2O_FUSION_FIELDS) * seconds`` and ``sum of X2O_WATER_FIELDS *
    seconds``, each summed in that order (fields x2o lacks skipped)."""
    import cupy as cp
    dev = _device_of_current()
    fields = tuple(x2o_fields)
    x = _device_array(x2o, "x2o", len(fields))
    cols = [np.asarray([fields.index(f) if f in fields else -1 for f in group], dtype=np.int32)
            for group in (X2O_HEAT_FIELDS, X2O_FUSION_FIELDS, X2O_WATER_FIELDS)]
    n = x.shape[0]
    heat, water = cp.zeros(n, dtype=np.float64), cp.zeros(n, dtype=np.float64)
    if n:
        grid, block = _grid(n)
        h, f, w = (cp.asarray(c) for c in cols)
        _kernel("x1_x2o_per_area", dev)(grid, block, (
            x, np.int32(x.shape[1]), h, np.int32(len(cols[0])), f, np.int32(len(cols[1])), w, np.int32(len(cols[2])),
            np.float64(latice), np.float64(seconds), heat, water, np.int32(n)))
    return heat, water


def relative_error(a: float, b: float) -> float:
    """``|a - b| / max(|a|, |b|)``, 0 when both are 0."""
    scale = max(abs(a), abs(b))
    return 0.0 if scale == 0.0 else abs(a - b) / scale


@dataclass
class ExchangeReport:
    """Per field: the atmosphere's and the ocean's area integrals, their
    relative difference, and the ocean cells whose two words differ."""

    atm: dict[str, float] = field(default_factory=dict)
    ocn: dict[str, float] = field(default_factory=dict)
    rel: dict[str, float] = field(default_factory=dict)
    words_differ: dict[str, int] = field(default_factory=dict)

    @property
    def exact(self) -> bool:
        """Word for word on every compared field; False (fail closed) when nothing was compared."""
        return bool(self.atm) and all(self.atm[k] == self.ocn[k] and self.words_differ[k] == 0 for k in self.atm)

    def missing(self, expected=EXCHANGE_FIELDS) -> tuple:
        """The ``expected`` fields this report did not compare (an empty tuple when it compared them all)."""
        return tuple(k for k in expected if k not in self.atm)


def check_exchange(atm_export, x2o, x2o_fields, *, atm_area, ocn_area, atm_cells, atm_frac=None,
                   ocn_frac=None, fields=EXCHANGE_FIELDS) -> ExchangeReport:
    """(a) The atmosphere's export (``atm_export``: name -> (n_atm,) on the
    atm grid) against the ocean's import (``x2o``, (n_ocn, nflds)), per field
    of ``fields`` both carry: integrals over the ocean cells (ocean-cell
    order; the atm side gathered through ``atm_cells``), and the count of
    cells whose words differ. For a copy mapper (``atm_area[atm_cells] ==
    ocn_area`` and the same fractions) :attr:`ExchangeReport.exact` holds."""
    import cupy as cp
    xf = tuple(x2o_fields)
    x = _device_array(x2o, "x2o", len(xf))
    cells = _dev(atm_cells, np.int32)
    if cells.shape[0] != x.shape[0]:
        raise ValueError(f"atm_cells has {cells.shape[0]} entries and x2o {x.shape[0]} cells")
    report = ExchangeReport()
    for name in fields:
        if name not in xf or name not in atm_export:
            continue
        a = _dev(atm_export[name])
        report.atm[name] = area_integral(a, atm_area, weight=atm_frac, index=cells)
        report.ocn[name] = area_integral(x, ocn_area, weight=ocn_frac, column=xf.index(name))
        gathered = np.ascontiguousarray(cp.asnumpy(a).astype(np.float64)[cp.asnumpy(cells)], dtype=np.float64)
        mine = np.ascontiguousarray(cp.asnumpy(x[:, xf.index(name)]), dtype=np.float64)
        report.words_differ[name] = int((gathered.view(np.int64) != mine.view(np.int64)).sum())
        report.rel[name] = relative_error(report.atm[name], report.ocn[name])
    return report


@dataclass
class OceanWindow:
    """One coupling window of the ocean (see the module's data contract)."""

    seconds: float
    area: object
    max_level_cell: object
    thickness_start: object
    thickness_end: object
    temperature_start: object
    temperature_end: object
    salinity_start: object
    salinity_end: object
    imported_heat: object  # (n,) J/m2 over the window, e.g. x2o_window_imports(...)[0]
    imported_water: object  # (n,) kg/m2 over the window, e.g. x2o_window_imports(...)[1]
    water_heat: object = None  # (n,) J/m2, the heat the ocean attached to the water it took in
    other_heat: object = None  # (n,) J/m2, frazil and the like
    imported_salt: object = None  # (n,) psu*m over the window (sea-ice salt), none in X1
    frazil_heat: object = None  # (n,) J/m2 over the window, the ocean's frazil (X3), none in X1
    frazil_volume: object = None  # (n,) m over the window, the ocean's frazil (X3), none in X1
    frazil_salt: object = None  # (n,) psu*m over the window, the ocean's frazil (X3), none in X1
    rho_sw: float = 1026.0
    cp_sw: float = 3.996e3


@dataclass
class ConservationReport:
    heat_change: float
    heat_imported: float
    heat_rel_error: float
    volume_change: float
    volume_imported: float
    volume_rel_error: float
    salt_change: float
    salt_imported: float
    salt_content: float
    salt_rel_error: float
    rtol: float
    #: the window's starting heat content (J) and volume (m3), and the heat and volume errors relative
    #: to them: the scale the ocean model's own r8 rounding works at (see the module's notes)
    heat_content: float = 0.0
    volume: float = 0.0
    heat_rel_to_content: float = 0.0
    volume_rel_to_content: float = 0.0

    @property
    def ok(self) -> bool:
        return max(self.heat_rel_error, self.volume_rel_error, self.salt_rel_error) <= self.rtol


def _rel_to_content(error: float, content: float) -> float:
    """``|error| / |content|``; 0 only when both are 0, inf (fail closed) when the content is 0 and the error is not."""
    if content == 0.0:
        return 0.0 if error == 0.0 else float("inf")
    return abs(error) / abs(content)


def check_ocean_window(w: OceanWindow, *, rtol: float = CONSERVATION_RTOL) -> ConservationReport:
    """(b) heat, (c) volume and salt of one window: the change of
    ``rho_sw * cp_sw * sum(A * T * h)`` against ``sum(A * (imported_heat +
    water_heat + other_heat + frazil_heat))``; of ``sum(A * h)`` against ``sum(A *
    imported_water) / rho_sw`` (plus ``sum(A * frazil_volume)``); of ``sum(A * S * h)``
    against ``sum(A * (imported_salt + frazil_salt))`` (0 in X1), relative to the salt content."""
    dT = column_change(w.thickness_start, w.thickness_end, w.max_level_cell, w.area,
                       x0=w.temperature_start, x1=w.temperature_end)
    heat_change = (w.rho_sw * w.cp_sw) * dT
    # each heat source's cells in double-double, then all of them in one sum (no rounding in between)
    heat_imported = _dd_sum_of([_integrand(q, w.area) for q in (w.imported_heat, w.water_heat, w.other_heat,
                                                                   w.frazil_heat) if q is not None])
    volume_change = column_change(w.thickness_start, w.thickness_end, w.max_level_cell, w.area)
    volume_imported = area_integral(w.imported_water, w.area) / w.rho_sw
    if w.frazil_volume is not None:
        volume_imported += area_integral(w.frazil_volume, w.area)
    salt_change = column_change(w.thickness_start, w.thickness_end, w.max_level_cell, w.area,
                                x0=w.salinity_start, x1=w.salinity_end)
    salt_imported = _dd_sum_of([_integrand(q, w.area) for q in (w.imported_salt, w.frazil_salt) if q is not None])
    salt_content = column_content(w.thickness_start, w.max_level_cell, w.area, x=w.salinity_start)
    salt_rel = _rel_to_content(salt_change - salt_imported, salt_content)
    heat_content = (w.rho_sw * w.cp_sw) * column_content(w.thickness_start, w.max_level_cell, w.area,
                                                         x=w.temperature_start)
    volume = column_content(w.thickness_start, w.max_level_cell, w.area)
    return ConservationReport(
        heat_change=heat_change, heat_imported=heat_imported,
        heat_rel_error=relative_error(heat_change, heat_imported),
        volume_change=volume_change, volume_imported=volume_imported,
        volume_rel_error=relative_error(volume_change, volume_imported),
        salt_change=salt_change, salt_imported=salt_imported, salt_content=salt_content,
        salt_rel_error=salt_rel, rtol=rtol, heat_content=heat_content, volume=volume,
        heat_rel_to_content=_rel_to_content(heat_change - heat_imported, heat_content),
        volume_rel_to_content=_rel_to_content(volume_change - volume_imported, volume))
