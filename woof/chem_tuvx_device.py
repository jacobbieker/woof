"""WOOF's TUV-x port on the device: ``Tuvx.run`` for a batch of columns as translated kernels (CUDA and Metal).

The configuration-time pieces stay woof.chem_tuvx's (built once on the host, binary64); the per-column part
(spherical geometry, air mass, the O2 Lyman-alpha and Schumann-Runge bands, the radiators, the delta-Eddington
two-stream solve and the rate constants) runs in woof/chem_tuvx_device.cu, every expression in chem_tuvx.py's
order, so the device words differ from the host route's only through the libm (exp, log, cos, sin, pow: CUDA's
libdevice, or the vendor libm64 on Metal, where the host route takes glibc's or the platform's).  Measured
against the host route: see tests/test_chem_tuvx_device.py.

This is the default for ``"photolysis": "tuvx"`` on the hex route in the corrected (fast) mode on CUDA and
Metal (user decision 2026-12-17); exact mode keeps the host route (glibc's words, the TUV-x oracle's), and so
does ``WOOF_TUVX_HOST=1`` or the tuvx block's ``"route": "host"`` (woof.hex.chem_micm_hex).  The columns are
tiled by free device memory (:func:`tile_columns`).
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

from woof import chem_tuvx as tx

MODULE_OPTIONS = ("--fmad=false",)
MODULE_KEY = "woof.chem_tuvx_device:tuvx"
#: kernel kinds (chem_tuvx_device.cu K_*)
K_CONST, K_TINT, K_TINT_FLOOR, K_O3QY, K_O3PQY = range(5)
#: the share of the device's free memory one tile may take
MEMORY_SHARE = 0.25
_THREADS = 128


def constants(bands: tx.LaSrBands) -> np.ndarray:
    """The kernels' constants buffer, in chem_tuvx_device.cu's C_* order."""
    O3 = tx.O3QuantumYield
    head = [tx.RADIUS_KM, tx.D2R, tx.LARGEST, 0.1 * tx.LARGEST, tx.KFLOOR, tx._NO_BEAM,
            1.0 / np.sqrt(tx.LARGEST), np.sqrt(tx.LARGEST), 1.0 - tx.PRECIS, 2.0 * tx.PRECIS, 1.0e-3,
            tx.SRB_COLMIN, tx._LA_XSMIN, tx._LA_TINY, tx._LA_EXP_LIM, tx._LA_LARGE_OD,
            *tx._LA_B, *tx._LA_C, *tx._LA_D, *tx._LA_E, *tx._SRB_XSLOD, *O3.A, *O3.X, *O3.OM,
            0.695, -825.518, 0.0765, 0.90, 0.08]
    assert len(head) == 59, len(head)
    if bands.has_srb:
        cheb = [np.asarray(bands.ac, dtype=np.float64).ravel(), np.asarray(bands.bc, dtype=np.float64).ravel()]
    else:
        cheb = [np.zeros(tx.NPOLY * tx.NSRB), np.zeros(tx.NPOLY * tx.NSRB)]
    return np.concatenate([np.asarray(head, dtype=np.float64)] + cheb)


class _Tables:
    """Every cross-section and quantum-yield calculator packed for tuvx_table: desc (ncalc, nbin, 4), terms
    (nterm, 5) and the values they point into."""

    def __init__(self, nbin):
        self.nbin = nbin
        self.desc = []
        self.terms = []
        self.vals = []
        self._ids = {}
        self._tables = {}

    def _put(self, values):
        at = len(self.vals)
        self.vals.extend(float(v) for v in np.asarray(values, dtype=np.float64).ravel())
        return at

    def _term(self, table, b, flags):
        if table.get("delta") is None:
            raise tx.TuvxPortError("a temperature-interpolated table needs two or more temperatures")
        if id(table) not in self._tables:
            self._tables[id(table)] = (self._put(table["temperature"]), self._put(table["delta"]))
        t_at, d_at = self._tables[id(table)]
        row = self._put(np.asarray(table["array"], dtype=np.float64)[b])
        self.terms.append((t_at, d_at, int(np.asarray(table["temperature"]).size), flags, row))
        return len(self.terms) - 1

    def _tint(self, files, b, flags, kind):
        first = len(self.terms)
        for table in files:
            self._term(table, b, flags)
        return (kind, first, len(files), 0)

    def add(self, calc):
        """The calculator's id, packing it on first sight."""
        key = id(calc)
        if key in self._ids:
            return self._ids[key]
        nbin, rows = self.nbin, []
        if isinstance(calc, tx.BaseCrossSection):
            values = np.asarray(calc.parms[0], dtype=np.float64)[:, 0]
            rows = [(K_CONST, 0, 0, self._put([values[b]])) for b in range(nbin)]
        elif isinstance(calc, tx.RayleighCrossSection):
            rows = [(K_CONST, 0, 0, self._put([calc.values[b]])) for b in range(nbin)]
        elif isinstance(calc, tx.BaseQuantumYield):
            at = self._put([calc.value])
            rows = [(K_CONST, 0, 0, at)] * nbin
        elif isinstance(calc, tx.O3TintCrossSection):
            edge = calc.grid.edge[:calc.grid.ncells]
            choice = np.where(edge < calc.v185, 2, np.where(edge < calc.v195, 3, np.where(edge < calc.v345, 1, 0)))
            for b in range(nbin):
                if choice[b] == 0:
                    rows.append((K_CONST, 0, 0, self._put([0.0 + calc.files[0]["array"][b, 0]])))
                else:
                    rows.append(self._tint([calc.files[int(choice[b])]], b, 1, K_TINT))
        elif isinstance(calc, tx.NO2TintCrossSection):
            rows = [self._tint(calc.files, b, 1 | 2, K_TINT) for b in range(nbin)]
        elif isinstance(calc, tx.NO2TintQuantumYield):
            rows = [self._tint(calc.files, b, 2, K_TINT_FLOOR) for b in range(nbin)]
        elif isinstance(calc, tx.O3QuantumYield):
            kind = K_O3PQY if calc.o3p else K_O3QY
            rows = [(kind, 0, 0, self._put([calc.mid[b]])) for b in range(nbin)]
        else:
            raise tx.TuvxPortError(f"{type(calc).__name__} has no device form")
        self.desc.append(rows)
        self._ids[key] = len(self.desc) - 1
        return self._ids[key]


#: the largest allocation, in elements (MLX sizes an array with int32)
MAX_ELEMENTS = 2 ** 31 - 1


def _f64(a):
    """``a`` as a C-contiguous float64 device array, copied only when it is not one already (the Metal facade
    runs a same-dtype ``astype`` on the host)."""
    import cupy as cp
    a = cp.asarray(a)
    if a.dtype != cp.float64:
        a = a.astype(cp.float64)
    return a if a.flags.c_contiguous else cp.ascontiguousarray(a)


def _source():
    return (Path(__file__).with_name("chem_tuvx_device.cu")).read_text(encoding="utf-8")


@lru_cache(maxsize=None)
def _module(device):
    import cupy as cp
    from woof.certify.kernel_manifest import record_module
    source = _source()
    module = cp.RawModule(code=source, options=MODULE_OPTIONS)
    record_module(MODULE_KEY, source=source, options=MODULE_OPTIONS, module=module)
    return module


def _launch(name, n, args):
    import cupy as cp
    fn = _module(cp.cuda.Device().id).get_function(name)
    fn(((int(n) + _THREADS - 1) // _THREADS,), (_THREADS,), args)


def bytes_per_column(nz, nbin):
    """Device bytes one column of a tile takes (the kernels' arrays and the two-stream scratch)."""
    nl = nz - 1
    values = nz * nl + nbin * (3 * nl + (14 * nl + 1) + nz) + nz * (tx.NSRB + 6) + nl * 5
    return 8 * values


def tile_columns(ncol, nz, nbin, *, free_bytes=None):
    """Columns per tile: :data:`MEMORY_SHARE` of the device's free memory, no array past :data:`MAX_ELEMENTS`,
    at least one, at most ``ncol``."""
    if free_bytes is None:
        import cupy as cp
        free_bytes = int(cp.cuda.Device().mem_info[0])
    fit = int(MEMORY_SHARE * free_bytes) // bytes_per_column(nz, nbin)
    largest = (14 * (nz - 1) + 1) * nbin          # the two-stream scratch, the largest array per column
    return max(1, min(int(ncol), fit, MAX_ELEMENTS // largest))


class DeviceTuvx:
    """A woof.chem_tuvx.Tuvx core's per-column calculation on the device (the core's tables uploaded once)."""

    def __init__(self, core: tx.Tuvx):
        import cupy as cp
        self.core = core
        nbin = core.grid.ncells
        self.nbin = nbin
        tables = _Tables(nbin)
        rad = []
        self.o2rad = -1
        bands = core.bands
        band_od = bands.has_la or bands.has_srb
        for r, (name, _profile, section, is_air) in enumerate(core.radiators.radiators):
            profile = {"air": 0, "O2": 1, "O3": 2}.get(_profile)
            if profile is None:
                raise tx.TuvxPortError(f"radiator {name!r}: profile {_profile!r} has no device form")
            rad.append((tables.add(section), profile, int(bool(is_air))))
            if name == "O2" and band_od:
                self.o2rad = r
        react = []
        for name, xs, qy, apply_bands in core.photolysis.reactions:
            react.append((tables.add(xs), tables.add(qy), int(bool(apply_bands))))
        self.ila = int(bands.ila) if bands.has_la else -1
        self.isrb = int(bands.isrb) if bands.has_srb else -1
        self.nrad, self.nreact = len(rad), len(react)
        self.rad = cp.asarray(np.asarray(rad, dtype=np.int32).reshape(-1, 3))
        self.react = cp.asarray(np.asarray(react, dtype=np.int32).reshape(-1, 3))
        self.scaling = cp.asarray(np.asarray(core.scaling, dtype=np.float64))
        self.desc = cp.asarray(np.asarray(tables.desc, dtype=np.int32).reshape(-1))
        self.terms = cp.asarray(np.asarray(tables.terms or [(0, 0, 0, 0, 0)], dtype=np.int32).reshape(-1))
        self.vals = cp.asarray(np.asarray(tables.vals or [0.0], dtype=np.float64))
        self.cst = cp.asarray(constants(bands))
        self.albedo = cp.asarray(np.asarray(core.albedo, dtype=np.float64))

    @property
    def reactions(self):
        return self.core.reactions

    def etf(self, etf_factor=None):
        """The extraterrestrial flux the run takes (Tuvx.run's ``etf_factor`` check and product), on the device."""
        import cupy as cp
        etf = self.core.etf
        if etf_factor is not None:
            factor = np.asarray(etf_factor, dtype=np.float64)
            if factor.shape != etf.shape or not np.all(np.isfinite(factor)) or np.any(factor <= 0.0):
                raise tx.TuvxPortError(f"etf_factor must be {etf.size} finite positive factors, one per wavelength bin")
            etf = etf * factor
        return cp.asarray(np.asarray(etf, dtype=np.float64))

    def run(self, edges_km, temperature, air_layer, o2_layer, o3_layer, sza_deg, earth_sun_distance,
            etf_factor=None, *, etf=None):
        """Tuvx.run on the device for one tile: ``{reaction: rate constants (ncol, nedge) device float64}``."""
        import cupy as cp
        f64 = _f64
        z, tlev = f64(edges_km), f64(temperature)
        if z.ndim == 1:
            z, tlev = z[None, :], tlev[None, :]
        lay = [f64(a) for a in (air_layer, o2_layer, o3_layer)]
        lay = [a[None, :] if a.ndim == 1 else a for a in lay]
        ncol, nz = z.shape
        nl, nbin = nz - 1, self.nbin
        sza = f64(sza_deg).reshape(-1)
        if sza.shape != (ncol,):
            raise tx.TuvxPortError(f"{sza.size} solar zenith angles for {ncol} columns")
        esd = cp.asarray(np.ascontiguousarray(np.broadcast_to(
            np.asarray(earth_sun_distance, dtype=np.float64), (ncol,))))
        etf = self.etf(etf_factor) if etf is None else etf
        i32 = np.int32
        nid = cp.empty((ncol, nz), dtype=cp.int32)
        dsdh = cp.empty((ncol, nz, nl), dtype=cp.float64)
        _launch("tuvx_geometry", ncol, (z, sza, self.cst, i32(ncol), i32(nz), nid, dsdh))
        avc = cp.empty((ncol, nl), dtype=cp.float64)
        asc = cp.empty((ncol, nz), dtype=cp.float64)
        osc = cp.empty((ncol, nz), dtype=cp.float64)
        _launch("tuvx_air_mass", ncol, (lay[0], lay[1], nid, dsdh, i32(ncol), i32(nz), avc, asc, osc))
        if self.isrb >= 0:
            srbxs = cp.empty((ncol, nz, tx.NSRB), dtype=cp.float64)
            o2col1 = cp.empty((ncol, nz), dtype=cp.float64)
            _launch("tuvx_srb_xs", ncol, (osc, tlev, self.cst, i32(ncol), i32(nz), srbxs, o2col1))
        else:
            srbxs = o2col1 = cp.zeros(1, dtype=cp.float64)
        od = cp.empty((ncol, nl, nbin), dtype=cp.float64)
        ssa = cp.empty_like(od)
        g = cp.empty_like(od)
        _launch("tuvx_radiators", ncol * nl * nbin,
                (tlev, lay[0], lay[1], lay[2], self.rad, i32(self.nrad), i32(self.o2rad), i32(self.ila), i32(self.isrb), avc, asc,
                 osc, srbxs, o2col1, self.desc, self.terms, self.vals, self.cst, i32(ncol), i32(nz), i32(nbin),
                 od, ssa, g))
        scratch = cp.empty(((14 * nl + 1) * ncol * nbin,), dtype=cp.float64)
        actinic = cp.empty((ncol, nz, nbin), dtype=cp.float64)
        _launch("tuvx_delta_eddington", ncol * nbin,
                (od, ssa, g, nid, dsdh, sza, self.albedo, esd, etf, self.cst, i32(ncol), i32(nz), i32(nbin),
                 scratch, actinic))
        del scratch, od, ssa, g, dsdh
        rates = cp.empty((self.nreact, ncol, nz), dtype=cp.float64)
        _launch("tuvx_rates", ncol * nz,
                (tlev, actinic, self.react, i32(self.nreact), self.scaling, i32(self.ila), i32(self.isrb), osc,
                 srbxs, self.desc, self.terms, self.vals, self.cst, i32(ncol), i32(nz), i32(nbin), rates))
        return {name: rates[r] for r, name in enumerate(self.reactions)}


def prep_constants():
    """tuvx_hex_columns' constants (woof.hex.chem_micm_hex's column completion), in the kernel's order."""
    from woof.hex import chem_micm_hex as h
    head = [h.BOLTZMANN, h.AVOGADRO, h.O2_FRACTION, h.AIR_SCALE_HEIGHT_KM, h.TUVX_TOP_KM, float(np.degrees(1.0))]
    return np.asarray(head + list(h._US76_Z) + list(h._US76_T), dtype=np.float64)


@lru_cache(maxsize=None)
def _prep_constants_on(device):
    import cupy as cp
    return cp.asarray(prep_constants())


def hex_columns(z_m, temperature, pressure, conc, o3_index, cosz):
    """woof.hex.chem_micm_hex.tuvx_columns and the solar zenith angle on the device: ``(edges km, edge
    temperatures, air, O2, O3 layer columns, sza degrees)``, cell first, from model columns [level, cell]
    (``z_m`` interfaces, the rest layers), the mechanism's concentrations (cell-level rows) and cos SZA.  One
    scalar read (the lowest model top, which sets the levels added to 120 km for every cell)."""
    import cupy as cp
    from woof.hex import chem_micm_hex as h
    f64 = _f64
    zm, t, p = f64(z_m), f64(temperature), f64(pressure)
    n, nc = t.shape
    o3 = f64(cp.asarray(conc)[:, o3_index])             # the O3 column only, (level*cell,)
    top_min = float(cp.min(zm[n])) / 1000.0
    nxt = int(np.ceil(float((h.TUVX_TOP_KM - top_min) / h.TUVX_EXTENSION_KM))) if top_min < h.TUVX_TOP_KM else 0
    nxt = max(nxt, 0)
    nz = n + 1 + nxt
    edges = cp.empty((nc, nz), dtype=cp.float64)
    tall = cp.empty((nc, nz), dtype=cp.float64)
    air, o2l, o3l = (cp.empty((nc, nz - 1), dtype=cp.float64) for _ in range(3))
    sza = cp.empty((nc,), dtype=cp.float64)
    pc = _prep_constants_on(cp.cuda.Device().id)
    i32 = np.int32
    _launch("tuvx_hex_columns", nc,
            (zm, t, p, o3, i32(1), i32(0), f64(cosz).reshape(-1), pc, i32(len(h._US76_Z)),
             i32(n), i32(nc), i32(nxt), edges, tall, air, o2l, o3l, sza))
    return edges, tall, air, o2l, o3l, sza
