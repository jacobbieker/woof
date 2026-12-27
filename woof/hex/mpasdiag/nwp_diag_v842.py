"""WRF's nwp_diagnostics history maxima on the MPAS-A v8.4.2 suite route (config_nwp_diagnostics).

A WOOF-only output; MPAS-A v8.4.2 has none.  The WOOF namelist group ``&diagnostics`` option
``config_nwp_diagnostics`` (logical, default false; :func:`resolve`) adds the maxima the WRF route writes under
``nwp_diagnostics = 1`` and ``output_diagnostics = 1`` as ``diag`` fields [nCells] (package ``nwp_diagnostics``,
members of the ``diagnostics`` stream); with it off nothing here is allocated, constructed or compiled.

Fields (MPAS style lower case of WRF's name)::

    wspd10max  WSPD10MAX   m s-1   max 10 m wind speed
    u10max     U10MAX      m s-1   10 m u at the instant WSPD10MAX last grew
    v10max     V10MAX      m s-1   10 m v at that instant
    gust       GUST        m s-1   max UPP-method surface gust
    w_up_max   W_UP_MAX    m s-1   max w below 400 hPa
    w_dn_max   W_DN_MAX    m s-1   min w below 400 hPa
    grpl_max   GRPL_MAX    kg m-2  max column-integrated graupel
    refd_max   REFD_MAX    dBZ     max lowest-level reflectivity (refl10cm)
    hail_maxk1 HAIL_MAXK1  m       max PSD hail diameter at the lowest level
    hail_max2d HAIL_MAX2D  m       max PSD hail diameter in the column
    refdm10c_max REFDM10C_MAX dBZ  max reflectivity at the -10 C level (HRRR gsd diagnostics)
    rel_vort_max   REL_VORT_MAX   s-1  max relative vertical vorticity below 2 km AGL (HRRR gsd diagnostics)
    rel_vort_max01 REL_VORT_MAX01 s-1  the same below 1 km AGL
    t2max      T2MAX       K       max 2 m temperature
    t2min      T2MIN       K       min 2 m temperature
    w_mean     W_MEAN      m s-1   interval mean of the column-mean w over p/psfc 0.5-0.8 (a WOOF definition)

Nothing is re-derived: the WRF 4.7.1 module_diag_nwp.F windows run through the WRF route's own kernels
(woof/core/kernels/nwp_windows.cu via ``nwp_prepare_resident``/``nwp_window_resident``, and
woof/core/kernels/nwp_hail.cu via woof.core.nwp_hail), U10MAX/V10MAX/GUST through the WRF route's
woof/core/kernels/wind_gust_diag.cu (``mass_winds``: the gust reads mass-point winds), each with one mesh
cell as one WRF column (``ny = 1``, ``nx = nCells``; every kernel is column local).  The kernels see the mesh
column the way WRF's see a column:

* ``PH = 0`` and ``PHB = 9.81 * zgrid`` (as solar_diagnostics_v842), so heights are ``zgrid`` as WRF's;
* ``p`` is ``pressure_base + pressure_p``; the interface pressures of the 400 hPa test interpolate with MPAS's
  own ``fzm``/``fzp`` weights (the vertical interpolation weights to w points, WRF's ``fnm``/``fnp``);
* the density is the moist density ``rho_zz * zz * (1 + qv)`` (WRF's ``(1/alt)*(1+qv)`` with ``alt = 1/(rho_zz*zz)``);
* the winds are MPAS's cell-centre reconstructed ``uReconstructZonal/Meridional``; 10 m wind, 2 m temperature
  and the boundary-layer height are ``u10``, ``v10``, ``t2m`` and ``hpbl``.

Reset semantics.  WRF zeroes each maximum on the first step after a history write (``MOD(itimestep-1, idump) == 0``)
and then folds that step.  Here a maximum is folded after every step and zeroed right after the frame that carries
it is written (and, like MPAS's own maxima, only when a stream due at that frame carries it), so each frame's
window is (previous frame, this frame] exactly as in WRF.  The kernels' own step counter is held off their reset
(``idump`` far beyond any step), so one reset rule is in force.  The t = 0 frame carries the initial state's
fold, as MPAS's convective maxima do.  T2MAX/T2MIN are WRF's CLWRF words (woof/core/kernels/clwrf.cu
``clwrf_six``): the running extremes of ``t2 - 273`` seeded by the interval's first sample, ``+ 273`` when
published.

Definitional differences from the WRF route:

* UP_HELI_MAX is not repeated: the route's ``updraft_helicity_max`` is MPAS's 2-5 km updraft helicity
  (vertex vorticity kite-averaged to the cell, mpas_convective_diagnostics.F) and WRF's finite-difference
  ``cal_helicity`` needs the structured grid's staggered metrics; the optional 0-1/0-2/0-3 km layers are
  woof.hex.uh_layers.
* W_MEAN is a WOOF definition, not MPAS's (MPAS-A v8.4.2 has no W_MEAN) and not WRF's word for word (WRF selects
  its full levels by eta, which a height-coordinate mesh does not have).  WRF 4.7.1 module_diag_nwp.F lines 315-365
  sums w over the full levels with ``znw`` in [0.5, 0.8], adds that column mean to W_MEAN every step and divides by
  the interval's step count on the step before the write.  Here the full levels are the ones whose interface pressure
  over the column's surface interface pressure, ``p8w(k) / p8w(1)``, is in [0.5, 0.8] (both ends included, the
  comparison WRF makes on ``znw``): the closest match to WRF's dry hydrostatic eta.  ``p8w`` is WRF's phy_prep
  interface pressure on the mesh column (module_big_step_utilities_em.F lines 4861-4936: the ``fzm``/``fzp`` weights
  inside, the height extrapolations at the surface and the top; every product and sum rounded on its own).  The rest
  is WRF's: each step adds ``(sum of w over the layer, bottom up) / (number of levels in it)``, and the published
  word is that sum divided by the number of steps folded in the interval (WRF's ``w_mean / idump``; counted, so it
  holds under an adaptive step too), reset after the frame that carries it.  A column with no level in the layer
  takes WRF's 0/0.  The history attribute ``definition`` says it is WOOF's.  Computed only when a stream due in the
  run carries ``w_mean``.
* REFDM10C_MAX is the WRF route's gsd diagnostics kernel (woof/core/kernels/gsd_diagnostics.cu ``gsd_columns``,
  HRRR module_diag_gsd.F) run on the mesh columns, one cell per column, written word for word as WRF's: the
  reflectivity is the kernel's own Rayleigh sum of qr, qs and qg (``gd_refl``, not ``refl10cm``), interpolated
  to the highest crossing of 263.15 K by the kernel's own temperature ((theta * (p / 1e5)^0.2859), theta the dry
  potential temperature, ``PHB`` as above).  It is computed only when a stream due in the run carries the field,
  every other output of that kernel (lightning, winds, cloud paths) is discarded, and a column that never
  crosses -10 C stays 0.  It needs ``qr`` (``qs``, ``qg`` are zero where the scheme has none).
* REL_VORT_MAX / REL_VORT_MAX01 keep WRF's fold (HRRR cal_helicity, woof/core/kernels/gsd_helicity.cu
  ``gsd_vorticity_fold``) but not WRF's vorticity: WRF's ``gsd_vorticity`` is a finite difference of the staggered
  C-grid winds with map factors and terrain metrics, which a Voronoi mesh does not have.  The vorticity here is
  MPAS's own: the vertex relative vorticity the dycore solves (circulation about the dual triangle, ``diag
  vorticity``), kite-averaged to the cell (sum of kiteAreasOnVertex * vorticity over the cell's vertices in its
  ``verticesOnCell`` order, over areaCell; the same average MPAS's updraft_helicity_max and woof.hex.uh_layers use).
  So the field is evidence-graded (E2: both discretisations converge to the same analytic vorticity), not word
  for word.  The fold is WRF's, literally: on every step, for each level from the second up whose mid-layer
  height ``(zgrid(k) + zgrid(k+1)) / 2 - zgrid(1)`` is below 2001 m (1001 m for REL_VORT_MAX01) the field is
  overwritten with ``max(that level's vorticity, the previous step's REL_VORT_MAX)``, so the highest such level
  wins and REL_VORT_MAX01 is compared with the previous 0-2 km value (the HRRR fork's ordering; QUIRKS.md
  candidate, kept so a hex field means what the WRF route's means).  Computed only when a stream due in the run
  carries one of the two fields.
* REFD_MAX reads ``refl10cm`` (``diag_physics``; Thompson/WSM6 packages); without it the field stays 0, as WRF's does without
  reflectivity.  HAIL_* run for Thompson (mp 8), Thompson-aerosol (28) and WSM6 (6) and stay 0 for the other
  schemes, WRF's no-PSD branch.
* The 400 hPa mask uses the end-of-step state (WRF: the pressure built from the start-of-step state), as
  woof/core/wind_gust_diag.py's ratified divergence 2.
* GRPL_MAX needs ``qg`` and stays 0 without it; WSPD10MAX/U10MAX/V10MAX/GUST need the surface layer package
  (``u10``) and GUST also ``hpbl``.
"""
from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from ._registry import add_diag_field
from .utils import Direction

GROUP = "diagnostics"
OPTION = "config_nwp_diagnostics"
PACKAGE = "nwp_diagnostics"

#: MPAS field name -> (WRF name, units, description), in the order the accumulators are listed.
_ROWS = (
    ("wspd10max", "WSPD10MAX", "m s-1", "Maximum 10 m wind speed in history interval"),
    ("u10max", "U10MAX", "m s-1", "10 m u wind at the time of maximum 10 m wind speed in history interval"),
    ("v10max", "V10MAX", "m s-1", "10 m v wind at the time of maximum 10 m wind speed in history interval"),
    ("gust", "GUST", "m s-1", "Maximum UPP-method surface wind gust in history interval"),
    ("w_up_max", "W_UP_MAX", "m s-1", "Maximum updraft velocity below 400 hPa"),
    ("w_dn_max", "W_DN_MAX", "m s-1", "Minimum downdraft velocity below 400 hPa"),
    ("grpl_max", "GRPL_MAX", "kg m-2", "Maximum column integrated graupel"),
    ("refd_max", "REFD_MAX", "dBZ", "Maximum lowest-level derived radar reflectivity"),
    ("refdm10c_max", "REFDM10C_MAX", "dBZ", "Maximum reflectivity at the -10 C level"),
    ("rel_vort_max", "REL_VORT_MAX", "s-1", "Maximum relative vertical vorticity below 2 km AGL"),
    ("rel_vort_max01", "REL_VORT_MAX01", "s-1", "Maximum relative vertical vorticity below 1 km AGL"),
    ("hail_maxk1", "HAIL_MAXK1", "m", "Maximum PSD hail diameter at lowest level"),
    ("hail_max2d", "HAIL_MAX2D", "m", "Maximum PSD hail diameter in column"),
    ("t2max", "T2MAX", "K", "Maximum 2 m temperature in history interval"),
    ("t2min", "T2MIN", "K", "Minimum 2 m temperature in history interval"),
    ("w_mean", "W_MEAN", "m s-1",
     "Mean vertical velocity between p/psfc 0.5 and 0.8 in history interval (WOOF definition, not MPAS)"),
)
FIELDS: dict[str, dict[str, Any]] = {
    name: {"type": "real", "dimensions": ["nCells", "Time"],
           "attrs": {"units": units, "long_name": description, "wrf_name": wrf},
           # one WRF array each, also written by the AFWA severe package (afwa_diag_v842.NWP_SHARED)
           "gates": [PACKAGE + (";afwa_severe_opt" if name in ("wspd10max", "w_up_max", "w_dn_max") else "")]}
    for name, wrf, units, description in _ROWS}
NAMES = tuple(FIELDS)
#: W_MEAN's layer is WOOF's, so its history attributes say so (module docstring).
W_MEAN_DEFINITION = ("WOOF definition (not MPAS-A v8.4.2, which has no W_MEAN): WRF 4.7.1 nwp_diagnostics W_MEAN "
                     "with the full levels where p8w/p8w(surface) is in [0.5, 0.8] in place of WRF's eta 0.5-0.8")
FIELDS["w_mean"]["attrs"]["definition"] = W_MEAN_DEFINITION

#: MPAS config_microp_scheme -> the mp_physics number WRF's PSD hail leaf (nwp_hail.py) takes.
HAIL_MP = {"mp_thompson": 8, "mp_thompson_aerosols": 28, "mp_wsm6": 6}

#: Prefix of this module's keys in the output diagnostics' checkpoint accumulator dict.
STATE_PREFIX = "nwp:"
#: Held beyond any step count so the WRF kernels' own history reset never fires (see the module docstring).
_NO_RESET_MINUTES = 1_000_000
_G = np.float32(9.81)
#: The fields of the relative-vorticity fold (WRF's two outputs of gsd_vorticity_fold).
REL_VORT_NAMES = ("rel_vort_max", "rel_vort_max01")
#: The checkpoint key of W_MEAN's step count (the interval's folds so far).
W_MEAN_STEPS = "w_mean_steps"

# W_MEAN (module docstring): WRF phy_prep's interface pressure on the mesh column (PH = 0, PHB = 9.81 * zgrid), the
# full levels with p8w(k) / p8w(1) in [0.5, 0.8], and WRF's per-step fold of the layer's column mean.  Every operation
# rounds on its own (no contraction), so the host reference (w_mean_reference) is word for word.
W_MEAN_SOURCE = r'''
extern "C" __global__ void nwp_w_mean_fold(
    const int n, const int nl, const float* __restrict__ p, const float* __restrict__ phb,
    const float* __restrict__ fnm, const float* __restrict__ fnp, const float* __restrict__ w,
    float* __restrict__ pw, float* __restrict__ acc)
{
    const int c = blockDim.x * blockIdx.x + threadIdx.x;
    if (c >= n) return;
    const float g = 9.81f;
    const long long N = n;
    // the surface interface: phy_prep's height extrapolation from the two lowest mass levels
    float z0 = __fdiv_rn(phb[c], g);
    float za = __fdiv_rn(phb[N + c], g), zb = __fdiv_rn(phb[2 * N + c], g);
    float z1 = __fmul_rn(0.5f, __fadd_rn(z0, za)), z2 = __fmul_rn(0.5f, __fadd_rn(za, zb));
    float w1 = __fdiv_rn(__fsub_rn(z0, z2), __fsub_rn(z1, z2)), w2 = __fsub_rn(1.0f, w1);
    const float bottom = __fadd_rn(__fmul_rn(w1, p[c]), __fmul_rn(w2, p[N + c]));
    pw[c] = bottom;
    for (int k = 1; k < nl; k++)
        pw[k * N + c] = __fadd_rn(__fmul_rn(fnm[k], p[k * N + c]), __fmul_rn(fnp[k], p[(k - 1) * N + c]));
    // the top interface: the log-linear extrapolation from the two highest mass levels
    z0 = __fdiv_rn(phb[nl * N + c], g);
    za = __fdiv_rn(phb[(nl - 1) * N + c], g);
    zb = __fdiv_rn(phb[(nl - 2) * N + c], g);
    z1 = __fmul_rn(0.5f, __fadd_rn(z0, za));
    z2 = __fmul_rn(0.5f, __fadd_rn(za, zb));
    w1 = __fdiv_rn(__fsub_rn(z0, z2), __fsub_rn(z1, z2));
    w2 = __fsub_rn(1.0f, w1);
    pw[nl * N + c] = expf(__fadd_rn(__fmul_rn(w1, logf(p[(nl - 1) * N + c])),
                                    __fmul_rn(w2, logf(p[(nl - 2) * N + c]))));
    float mean = 0.0f, count = 0.0f;
    for (int k = 0; k <= nl; k++) {
        const float r = __fdiv_rn(pw[k * N + c], bottom);
        if (r >= 0.5f && r <= 0.8f) {
            mean = __fadd_rn(mean, w[k * N + c]);
            count = __fadd_rn(count, 1.0f);
        }
    }
    acc[c] = __fadd_rn(acc[c], __fdiv_rn(mean, count));
}
'''


def w_mean_reference(p, phb, fnm, fnp, w, acc):
    """The host words of one ``nwp_w_mean_fold`` step: (interface pressure (nl + 1, n), the new accumulator).

    ``p`` (nl, n), ``phb`` and ``w`` (nl + 1, n), ``fnm``/``fnp`` (nl,), ``acc`` (n,), all float32.  The top
    interface uses NumPy's float32 log/exp (a device's ``logf``/``expf`` may differ there in the last places, Metal's
    by tens of units; the top is far above any layer of 0.5-0.8 of the surface pressure, so the W_MEAN words do not
    depend on it)."""
    f = np.float32
    p, phb, w = (np.asarray(a, dtype=f) for a in (p, phb, w))
    fnm, fnp, acc = (np.asarray(a, dtype=f) for a in (fnm, fnp, acc))
    nl = p.shape[0]
    g = f(9.81)
    z = phb / g
    pw = np.empty((nl + 1, p.shape[1]), f)
    z1, z2 = f(0.5) * (z[0] + z[1]), f(0.5) * (z[1] + z[2])
    w1 = (z[0] - z2) / (z1 - z2)
    bottom = w1 * p[0] + (f(1) - w1) * p[1]
    pw[0] = bottom
    pw[1:nl] = fnm[1:nl, None] * p[1:nl] + fnp[1:nl, None] * p[:nl - 1]
    z1, z2 = f(0.5) * (z[nl] + z[nl - 1]), f(0.5) * (z[nl - 1] + z[nl - 2])
    w1 = (z[nl] - z2) / (z1 - z2)
    pw[nl] = np.exp(w1 * np.log(p[nl - 1]) + (f(1) - w1) * np.log(p[nl - 2]))
    mean = np.zeros(p.shape[1], f)
    count = np.zeros(p.shape[1], f)
    with np.errstate(invalid="ignore", divide="ignore"):
        for k in range(nl + 1):
            r = pw[k] / bottom
            inside = (r >= f(0.5)) & (r <= f(0.8))
            mean = np.where(inside, mean + w[k], mean)
            count = np.where(inside, count + f(1), count)
        return pw, (acc + mean / count).astype(f)

# gsd_vorticity_fold (woof/core/kernels/gsd_helicity.cu, HRRR cal_helicity) on MPAS's cell vorticity: the vertex
# relative vorticity kite-averaged to the cell (woof.hex.uh_layers' average, its CSR plan), then WRF's fold with
# its overwrite ordering (module docstring).  Heights rise with k, so the levels above 2001 m end the loop.
REL_VORT_SOURCE = r'''
extern "C" __global__ void nwp_rel_vort_fold(
    const int n, const int nl, const int degree,
    const int* __restrict__ offsets, const int* __restrict__ entries, const float* __restrict__ kite,
    const float* __restrict__ vort, const long long vstride,
    const float* __restrict__ z, const long long zstride, const float* __restrict__ area,
    float* __restrict__ max02, float* __restrict__ max01)
{
    const int c = blockDim.x * blockIdx.x + threadIdx.x;
    if (c >= n) return;
    const float old = max02[c];
    const float ht = z[c];
    const int e0 = offsets[c], e1 = offsets[c + 1];
    for (int k = 1; k < nl; k++) {
        const float zm = __fsub_rn(__fmul_rn(0.5f, __fadd_rn(z[(long long)k * zstride + c],
                                                              z[(long long)(k + 1) * zstride + c])), ht);
        if (!(zm < 2001.0f)) break;
        float s = 0.0f;
        for (int e = e0; e < e1; e++) {
            const int ix = entries[e];
            s = __fadd_rn(s, __fmul_rn(kite[ix], vort[(long long)k * vstride + ix / degree]));
        }
        const float rv = __fdiv_rn(s, area[c]);
        max02[c] = fmaxf(rv, old);
        if (zm < 1001.0f) max01[c] = fmaxf(rv, old);
    }
}
'''


class RelativeVorticityFold:
    """REL_VORT_MAX / REL_VORT_MAX01 on the mesh (module docstring): the cell plan built once from the mesh, one
    kernel launch per fold.  ``cells_on_vertex`` (nVertices, degree), ``vertices_on_cell`` (nCells, maxEdges), both
    zero-based (MPAS's nCells+1 sentinel then reads as nCells and is dropped)."""

    def __init__(self, cp, *, cells_on_vertex, kite_areas_on_vertex, area_cell, n_cells, vertices_on_cell=None,
                 n_edges_on_cell=None):
        from woof.hex.uh_layers import _plan
        cov = np.asarray(cells_on_vertex)
        kite = np.asarray(kite_areas_on_vertex, dtype=np.float32)
        if cov.ndim != 2 or kite.shape != cov.shape:
            raise ValueError(f"cellsOnVertex {cov.shape} and kiteAreasOnVertex {kite.shape} must be (nVertices, degree)")
        self.cp, self.n, self.degree = cp, int(n_cells), int(cov.shape[1])
        offsets, entries = _plan(cov, self.n, vertices_on_cell, n_edges_on_cell)
        self.offsets, self.entries = cp.asarray(offsets), cp.asarray(entries)
        self.kite = cp.asarray(np.ascontiguousarray(kite.ravel()))
        self.area = cp.asarray(np.ascontiguousarray(np.asarray(area_cell, dtype=np.float32).reshape(-1)[:self.n]))
        self.kernel = cp.RawKernel(REL_VORT_SOURCE, "nwp_rel_vort_fold")

    def fold(self, vorticity, zgrid, max02, max01):
        """Fold one step: ``vorticity`` (nl, >= nVertices) and ``zgrid`` (nl + 1, >= nCells) float32, level-major."""
        cp = self.cp
        vort = cp.ascontiguousarray(vorticity, dtype=cp.float32)
        z = cp.ascontiguousarray(zgrid, dtype=cp.float32)
        nl = int(vort.shape[0])
        if z.shape[0] < nl + 1 or z.shape[1] < self.n:
            raise ValueError(f"zgrid {z.shape} does not cover {nl + 1} levels of {self.n} cells")
        self.kernel(((self.n + 127) // 128,), (128,), (
            np.int32(self.n), np.int32(nl), np.int32(self.degree), self.offsets, self.entries, self.kite,
            vort, np.int64(vort.shape[1]), z, np.int64(z.shape[1]), self.area, max02, max01))


def field_definition(name: str) -> dict[str, Any]:
    row = FIELDS[name]
    return {"type": row["type"], "dimensions": list(row["dimensions"]),
            "attrs": dict(row["attrs"]), "gates": list(row["gates"])}


def parse_flag(groups: Mapping[str, Mapping[str, Any]]) -> bool:
    """The option from the namelist's &diagnostics group (false when absent)."""
    supplied = {str(k).casefold(): v for k, v in groups.get(GROUP, {}).items()}
    value = supplied.get(OPTION, False)
    if isinstance(value, str) and value.strip().strip(".").casefold() in ("true", "t", "false", "f"):
        value = value.strip().strip(".").casefold() in ("true", "t")
    if not isinstance(value, bool):
        raise ValueError(f"{OPTION} is logical (.true./.false.), not {value!r}")
    return value


def packages(config: Any) -> set[str]:
    return {PACKAGE} if getattr(config, "nwp_diagnostics", False) else set()


def extend_registry(root, active: set[str]) -> None:
    """Add the fields to the ``diag`` struct and the ``diagnostics`` stream of a parsed Registry tree when the
    package is active; otherwise leave it as parsed."""
    if PACKAGE not in active:
        return
    struct = root.find("./var_struct[@name='diag']")
    stream = root.find("./streams/stream[@name='diagnostics']")
    for name, row in FIELDS.items():
        add_diag_field(struct, stream, name, row, PACKAGE)


class NwpDiagnosticsModule:
    """Fold the maxima after every step, publish them before a write, reset them after it.

    ``owner`` is the route's ResidentOutputDiagnostics (its device pools, buffers and stream views).
    """

    def __init__(self, owner):
        self.owner = owner

    # -- setup -----------------------------------------------------------------------------------------
    def setup(self, utils):
        cp = self.cp = self.owner.cp
        session = self.owner.session
        dims = session.layout.dimensions
        self.nc, self.nl = int(dims["nCellsSolve"]), int(dims["nVertLevels"])
        self.utils = utils
        included = [n for n in NAMES if utils.stream_inclusion_count(n, Direction.OUTPUT) > 0]
        self.accumulates = bool(included)
        options = getattr(session.config, "execution_options", None) or {}
        self.mp = HAIL_MP.get(options.get("config_microp_scheme"), 0)
        self.thompson = self.mp in (8, 28)
        nc = self.nc
        f32 = cp.float32
        self.acc = {name: cp.zeros(nc, dtype=f32) for name in NAMES}
        # Celsius extremes (CLWRF), seeded by the first sample.
        self.acc["t2max"] = cp.full(nc, -np.inf, dtype=f32)
        self.acc["t2min"] = cp.full(nc, np.inf, dtype=f32)
        # Private carriers of the kernels' outputs this module does not publish.
        self.scratch = {name: cp.zeros(nc, dtype=f32)
                        for name in ("up_heli", "w_mean", "g_wspd", "g_wup", "g_wdn")}
        self.zero2d = cp.zeros(nc, dtype=f32)
        self.below = cp.zeros(((self.nl + 1 + 31) // 32, nc), dtype=cp.uint32)
        self.rho = cp.zeros((self.nl, nc), dtype=f32)
        self.fnm = cp.ascontiguousarray(self._get("mesh", "fzm")[:self.nl], dtype=f32)
        self.fnp = cp.ascontiguousarray(self._get("mesh", "fzp")[:self.nl], dtype=f32)
        self.znw = cp.zeros(self.nl + 1, dtype=f32)     # no eta: W_MEAN is this module's own fold (w_mean_fold)
        self.ph = cp.zeros((self.nl + 1, nc), dtype=f32)
        self.m10 = utils.stream_inclusion_count("refdm10c_max", Direction.OUTPUT) > 0
        if self.m10:
            # gsd_columns' unused-here arrays and the outputs this module discards
            self.gsd_zero3 = cp.zeros((self.nl + 1, nc), dtype=f32)
            self.gsd_thb = cp.zeros(self.nl, dtype=f32)
            self.gsd_msft = cp.ones(nc, dtype=f32)
            self.gsd_pw = cp.zeros((self.nl + 1, nc), dtype=f32)
            self.gsd_out = [cp.zeros(nc, dtype=f32) for _ in range(21)]
        # W_MEAN: the fold's kernel and its interface-pressure words, only when a stream carries the field
        self.w_mean_kernel, self.w_mean_steps = None, 0
        if utils.stream_inclusion_count("w_mean", Direction.OUTPUT) > 0:
            self.w_mean_kernel = cp.RawKernel(W_MEAN_SOURCE, "nwp_w_mean_fold")
            self.w_mean_pw = cp.zeros((self.nl + 1, nc), dtype=f32)
        self.rel_vort = None
        if any(utils.stream_inclusion_count(n, Direction.OUTPUT) > 0 for n in REL_VORT_NAMES):
            self.rel_vort = self._rel_vort_fold()

    def _rel_vort_fold(self):
        """The mesh's cell plan for the vorticity fold (native one-based (degree, nVertices) connectivity)."""
        cp, dims = self.cp, self.owner.session.layout.dimensions
        host = lambda name: np.asarray(cp.asnumpy(self._get("mesh", name)))
        nv = int(dims.get("nVertices", host("cellsOnVertex").shape[-1]))
        cov = host("cellsOnVertex")[:, :nv].T.astype(np.int64) - 1
        voc = host("verticesOnCell")[:, :self.nc].T.astype(np.int64) - 1
        count = host("nEdgesOnCell").reshape(-1)[:self.nc]
        return RelativeVorticityFold(cp, cells_on_vertex=cov, kite_areas_on_vertex=host("kiteAreasOnVertex")[:, :nv].T,
                                     area_cell=host("areaCell").reshape(-1)[:self.nc], n_cells=self.nc,
                                     vertices_on_cell=voc, n_edges_on_cell=count)

    # -- inputs ----------------------------------------------------------------------------------------
    def _has(self, pool, name):
        return any(row["pool"] == pool and row.get("pool_name", row.get("name")) == name
                   for row in self.owner.session.layout.fields)

    def _get(self, pool, name):
        return self.owner.authority(pool, name)

    def _levels(self, pool, name, levels):
        """(levels, nCells) contiguous float32 words of a native (level, cell) field."""
        cp = self.cp
        return cp.ascontiguousarray(self._get(pool, name)[:levels, :self.nc], dtype=cp.float32)

    def _plane(self, pool, name):
        cp = self.cp
        if not self._has(pool, name):
            return self.zero2d
        return cp.ascontiguousarray(self._get(pool, name)[:self.nc], dtype=cp.float32)

    def _scalar(self, name):
        key = ("state", "index_" + name)
        indices = self.owner.session.layout.indices
        # RegistryLayout keeps index_<name> = -1 for a scalar the scheme does not carry.
        if key not in indices or int(indices[key]) < 1:
            return None
        row = int(indices[key]) - 1
        return self.cp.ascontiguousarray(self._get("state", "scalars")[row, :self.nl, :self.nc],
                                         dtype=self.cp.float32)

    # -- the per-step fold -----------------------------------------------------------------------------
    def update(self):
        """The WRF windows (and PSD hail, gust, t2 extremes) on this step's end state."""
        if not self.accumulates or not self.nc:
            return
        from woof.core.kernels import get_kernel
        from woof.core.nwp_hail import update as update_psd
        from woof.core.wind_gust_diag import device_wind_maxima_step
        cp, nc, nl = self.cp, self.nc, self.nl
        f32, i32 = np.float32, np.int32
        w = self._levels("state", "w", nl + 1)
        zgrid = self._levels("mesh", "zgrid", nl + 1)
        phb = cp.multiply(zgrid, _G)
        p = cp.add(self._levels("diag", "pressure_base", nl), self._levels("diag", "pressure_p", nl))
        rho_dry = cp.multiply(self._levels("state", "rho_zz", nl), self._levels("mesh", "zz", nl))
        alt = cp.divide(f32(1), rho_dry)
        qv, qg = self._scalar("qv"), self._scalar("qg")
        u10, v10 = self._plane("diag_physics", "u10"), self._plane("diag_physics", "v10")
        has_surface = self._has("diag_physics", "u10")
        n = nc
        grid = ((n + 127) // 128,)
        get_kernel("nwp_windows", "nwp_prepare_resident")(grid, (128,),
            (p, alt, alt if qv is None else qv, i32(qv is not None), self.ph, phb, i32(1),
             self.fnm, self.fnp, self.rho, self.below, self.rho, i32(0), i32(nl), i32(n)))
        refl = self.zero2d
        if self._has("diag_physics", "refl10cm"):
            refl = self._levels("diag_physics", "refl10cm", 1)[0]
        acc, scratch = self.acc, self.scratch
        # U10MAX/V10MAX/GUST first: they follow the 10 m peak of their own running WSPD copy, so the
        # published WSPD10MAX stays the nwp window's word.
        if has_surface:
            u = self._levels("diag", "uReconstructZonal", nl).reshape(nl, 1, nc)
            v = self._levels("diag", "uReconstructMeridional", nl).reshape(nl, 1, nc)
            hpbl = self._plane("diag_physics", "hpbl").reshape(1, nc) if self._has("diag_physics", "hpbl") else None
            device_wind_maxima_step(
                u, v, w.reshape(nl + 1, 1, nc), p.reshape(nl, 1, nc), self.ph.reshape(nl + 1, 1, nc),
                phb.reshape(nl + 1, 1, nc), self.fnm, self.fnp,
                (u10.reshape(1, nc), v10.reshape(1, nc), hpbl),
                dict(wspd10max=scratch["g_wspd"], u10max=acc["u10max"], v10max=acc["v10max"],
                     w_up_max=scratch["g_wup"], w_dn_max=scratch["g_wdn"], gust_max=acc["gust"]),
                mass_winds=True)
        get_kernel("nwp_windows", "nwp_window_resident")(grid, (128,),
            (w, self.below, self.znw, self.rho if qg is None else qg, i32(qg is not None), self.rho,
             self.ph, phb, i32(1), u10, v10, refl,
             acc["wspd10max"], scratch["up_heli"], acc["w_up_max"], acc["w_dn_max"], scratch["w_mean"],
             acc["grpl_max"], acc["refd_max"], acc["hail_maxk1"], acc["hail_max2d"],
             i32(nl), i32(1), i32(nc), f32(1), f32(0), i32(_NO_RESET_MINUTES), i32(2), i32(0), i32(0), f32(0)))
        kw = {}
        if self.thompson:
            kw.update(qr=self._scalar("qr"), nr=self._scalar("nr"))
        if self.mp and (qg is not None or self.mp in (8, 28) and kw["qr"] is not None):
            rho3 = self.rho.reshape(nl, 1, nc)
            update_psd(rho3 if qg is None else qg.reshape(nl, 1, nc), rho3,
                       acc["hail_maxk1"].reshape(1, nc), acc["hail_max2d"].reshape(1, nc),
                       mp_physics=self.mp,
                       **{k: v.reshape(nl, 1, nc) for k, v in kw.items() if v is not None})
        if self.m10:
            self._minus10c(w, phb, p, alt, qv, u10, v10)
        if self.w_mean_kernel is not None:
            self.w_mean_kernel(grid, (128,), (i32(nc), i32(nl), p, phb, self.fnm, self.fnp, w, self.w_mean_pw,
                                              acc["w_mean"]))
            self.w_mean_steps += 1
        if self.rel_vort is not None:
            # the step's vertex vorticity: the owner solves it before every fold (flush / before_write)
            self.rel_vort.fold(self.owner.buffer("diag", "vorticity")[:nl], zgrid, acc["rel_vort_max"],
                               acc["rel_vort_max01"])
        if self._has("diag_physics", "t2m"):
            # clwrf_six on t2 - 273 (Celsius, as WRF accumulates), extremes seeded by the first sample.
            c = cp.subtract(self._plane("diag_physics", "t2m"), f32(273))
            cp.maximum(acc["t2max"], c, out=acc["t2max"])
            cp.minimum(acc["t2min"], c, out=acc["t2min"])

    def _theta(self, qv):
        """Dry potential temperature (level, cell): ``diag theta`` or ``theta_m / (1 + Rv/Rd qv)``."""
        cp, nl = self.cp, self.nl
        if self._has("diag", "theta"):
            return self._levels("diag", "theta", nl)
        theta_m = self._levels("state", "theta_m", nl)
        if qv is None:
            return theta_m
        return cp.divide(theta_m, cp.add(np.float32(1), cp.multiply(np.float32(461.6 / 287.0), qv)))

    def _minus10c(self, w, phb, p, alt, qv, u10, v10):
        """REFDM10C_MAX: the WRF route's ``gsd_columns`` on the mesh columns (module docstring)."""
        from woof.core.kernels import get_kernel
        cp, nc, nl = self.cp, self.nc, self.nl
        qr = self._scalar("qr")
        if qr is None:
            return
        qs, qg = self._scalar("qs"), self._scalar("qg")
        z3 = self.gsd_zero3
        zl = z3[:nl]
        theta = self._theta(qv)
        o = self.gsd_out
        f32, i32 = np.float32, np.int32
        # outputs in the kernel's order: wspdmax umax vmax wup wdn wmean wsum count grplmax refmax refm10 ...
        outs = o[:10] + [self.acc["refdm10c_max"]] + o[10:]
        get_kernel("gsd_diagnostics", "gsd_columns")(((nc + 127) // 128,), (128,),
            (zl, zl, w, z3, phb, i32(1), theta, self.gsd_thb, i32(0), p, alt,
             zl if qv is None else qv, zl, qr, zl, zl if qs is None else qs, zl if qg is None else qg, zl,
             self.znw, self.rho, zl, zl, zl, self.gsd_msft, zl, zl, u10, v10, self.gsd_pw, *outs,
             i32(nc), i32(1), i32(nl), f32(0), i32(0), i32(0), i32(0)))

    # -- publication and reset -------------------------------------------------------------------------
    def compute(self):
        """Publish the accumulators into the diag buffers a due stream will write."""
        cp, nc, f32 = self.cp, self.nc, np.float32
        for name in NAMES:
            if not self.utils.field_will_be_written(name):
                continue
            value = self.acc[name]
            if name in ("t2max", "t2min"):
                value = cp.where(cp.isfinite(value), cp.add(value, f32(273)), f32(0))
            elif name == "w_mean":
                # WRF's w_mean / idump: the interval's sum over the steps folded in it
                value = cp.divide(value, f32(self.w_mean_steps)) if self.w_mean_steps else cp.zeros_like(value)
            self.owner.buffer("diag", name)[:nc] = value

    def reset(self):
        """MPAS's reset-after-output: only a maximum a due stream carries."""
        f32 = np.float32
        names = [n for n in NAMES if self.utils.field_will_be_written(n)]
        for name in names:
            self.acc[name][...] = (-np.inf if name == "t2max" else np.inf if name == "t2min" else 0.0)
        if {"u10max", "v10max", "wspd10max"} & set(names):
            self.scratch["g_wspd"][...] = f32(0)
        if "w_mean" in names:
            self.w_mean_steps = 0

    # -- checkpoint continuation -----------------------------------------------------------------------
    def state(self):
        cp = self.cp
        out = {STATE_PREFIX + name: cp.asnumpy(value) for name, value in self.acc.items()}
        out[STATE_PREFIX + "g_wspd"] = cp.asnumpy(self.scratch["g_wspd"])
        if self.w_mean_kernel is not None:
            # one word per cell (the same count everywhere), so a partitioned run's continuation assembles it
            # like every other accumulator
            out[STATE_PREFIX + W_MEAN_STEPS] = np.full(self.nc, self.w_mean_steps, dtype=np.int32)
        return out

    def resume(self, state):
        for key, value in state.items():
            if not key.startswith(STATE_PREFIX):
                continue
            name = key[len(STATE_PREFIX):]
            if name == W_MEAN_STEPS:
                words = np.asarray(value).reshape(-1)
                self.w_mean_steps = int(words[0]) if words.size else 0
                continue
            target = self.acc.get(name, self.scratch.get(name))
            if target is not None:
                target[...] = self.cp.asarray(value).reshape(target.shape)
