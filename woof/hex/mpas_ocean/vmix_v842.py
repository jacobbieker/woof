"""MPAS-Ocean v8.4.2: vertical mixing, the implicit step, on the GPU.

:func:`vmix_implicit` is ``ocn_vmix_implicit`` (``mpas_ocn_vmix.F``) for one
block, in the Fortran's order and halo extents:

1. ``ocn_vmix_coefs``: the viscosity and diffusivity zeroed, then the
   constant coefficients (``config_use_const_visc``/``_diff``), the tanh
   profiles (``config_use_tanh_visc``/``_diff``: ``(max+min)/2 -
   (max-min)/2 tanh((refBottomDepth(k-1) + zMid)/zWidth)`` added at levels
   2..nVertLevels, the host libm's correctly rounded ``tanh``/``tanhf``) and
   the Richardson-number ones (``config_use_rich_visc``/``_diff``: density and
   displaced density through :mod:`~woof.hex.mpas_ocean.eos_v842`, then
   ``ocn_vmix_get_rich_numbers``), then CVMix (``config_use_cvmix``,
   ``ocn_vmix_coefs_cvmix_build``: :mod:`~woof.hex.mpas_ocean.cvmix_v842`,
   RKIND 8), then Redi's vertical diffusion (``ocn_vmix_coefs_redi_build``,
   with ``config_use_standardGM``: GM's ``k33`` added over ``nCellsSolve``);
   with CVMix, the cell viscosity averaged to the edges;
2. ``ocn_vel_vmix_tend_implicit``: the edge thicknesses and a tridiagonal
   solve of each edge's column, with the implicit bottom drag
   (``config_use_implicit_bottom_drag``);
3. ``ocn_tracer_vmix_tend_implicit`` for each tracer group, in the tracers
   pool's order (the active tracers, then the debug tracers when the pool
   holds them), with the active tracers' vertical-mixing
   budget (``config_compute_active_tracer_budgets``) and KPP's non-local flux
   in the right-hand side (``config_cvmix_kpp_nonlocal_with_implicit_mix``,
   ``ocn_compute_kpp_rhs``: ``vertNonLocalFlux(1, :)`` times the group's
   surface flux, ``nonLocalSurfaceTracerFlux`` for the active tracers and
   ``<group>SurfaceFlux`` for the others).

The kernels (``vmix_v842.cu``) are held word for word to the v8.4.2
routines, compiled verbatim with gfortran ``-O0 -ffp-contract=off`` at RKIND
4 and 8 (``tools/mpas_ocean_oracle/run_vmix.F90``,
``tests/test_mpas_ocean_vmix_parity.py``).

v8.4.2's own behaviours kept as written: the bottom drag of a column reads the
kinetic energy and edge thickness at the level the Fortran's loop index ends
on (level 2 for a one-level edge); below a cell's column the tracers become
``-1e34``, a default-real literal: the single-precision word widened as the
routines compile verbatim, binary64 under :data:`DEFAULT_REAL_8` (MPAS's
double build, ``-fdefault-real-8``, which ``woof hex ocean run`` reproduces);
and the budget is taken over every level.

v8.4.2 adds Redi's ``k33`` (GM's tapered slope squared, dimensionless) to
the diffusivity as it is, without ``config_Redi_kappa``, which
``ocn_vmix_coefs_redi_init`` reads and never uses (the Registry gives ``k33``
in m^2/s; E3SM later multiplies by the Redi kappa). That is the default here,
word for word; ``woof_redi_k33 = 'kappa'`` adds ``config_Redi_kappa * k33``
instead (:func:`redi_k33_kappa_scaled`).

Refused by name, as not ported: tracer groups other than the active and
debug tracers, and CVMix's own refusals
(:func:`woof.hex.mpas_ocean.cvmix_v842.check_config`: CVMix at RKIND 4 among
them). One-level meshes raise (the bottom drag reads level 2).
"""
from __future__ import annotations

from functools import lru_cache
from importlib.resources import files
from pathlib import Path

import numpy as np

from woof.hex.errors import ConfigurationRefusal

from . import cvmix_v842, eos_v842
from .tend_v842 import COMPILE_OPTIONS, PRECISIONS, _precision_of, launch_options

SOURCE_FILES = (
    "src/core_ocean/shared/mpas_ocn_vmix.F:88-631,646-858",
    "src/core_ocean/shared/mpas_ocn_vmix_coefs_const.F",
    "src/core_ocean/shared/mpas_ocn_vmix_coefs_tanh.F",
    "src/core_ocean/shared/mpas_ocn_vmix_coefs_rich.F",
    "src/core_ocean/shared/mpas_ocn_vmix_coefs_redi.F",
)
MODULE_OPTIONS = COMPILE_OPTIONS
GRAVITY = 9.80616
_BLOCK = 128


#: the tanh: glibc 2.44's tanhf (CORE-MATH, correctly rounded) at RKIND 4, its tanh (CORE-MATH) at RKIND 8
MATH_HEADERS = {"r4": ("glibc_flt32.cuh", "sfire_libm.cuh"), "r8": ("glibc_flt64.cuh", "cr_tanh_flt64.cuh")}
#: the tracer groups this port's implicit solve carries, in v8.4.2's Registry order
GROUPS = ("activeTracers", "debugTracers")


#: configs key: the build promotes the default real to binary64 (MPAS's double
#: build, ``-fdefault-real-8``; ``woof hex ocean run`` at RKIND 8). Without it
#: the default-real literals are binary32, as the routines compile verbatim.
DEFAULT_REAL_8 = "build:default_real_8"


def module_source(precision: str = "r4", default_real_8: bool = False) -> str:
    if precision not in PRECISIONS:
        raise ValueError(f"precision must be one of {sorted(PRECISIONS)}")
    import woof.core.kernels as kernels
    root = Path(kernels.__file__).parent
    math = "\n".join((root / name).read_text(encoding="utf-8") for name in MATH_HEADERS[precision])
    body = files("woof.hex.mpas_ocean").joinpath("vmix_v842.cu").read_text(encoding="utf-8")
    promote = "#define MPAS_DEFAULT_REAL8 1\n" if default_real_8 else ""
    return ("#define MPAS_RKIND8 1\n" if precision == "r8" else "") + promote + math + "\n" + body


@lru_cache(maxsize=None)
def _module_on(device: int, precision: str, options: tuple[str, ...], default_real_8: bool = False):
    import cupy as cp
    from woof.nvrtc_ptx_cache import compile_using_nvrtc

    image, _ = compile_using_nvrtc(module_source(precision, default_real_8), options, None,
                                   f"ocn_vmix_v842_{precision}{'_dr8' if default_real_8 else ''}.cu")
    with cp.cuda.Device(device):
        module = cp.cuda.function.Module()
        module.load(image.encode() if isinstance(image, str) else image)
    return module


def _launch(precision: str, name: str, n: int, args: tuple, default_real_8: bool = False) -> None:
    import cupy as cp
    if n > 0:
        options = launch_options()
        _module_on(cp.cuda.Device().id, precision, options, default_real_8).get_function(name)(
            ((n + _BLOCK - 1) // _BLOCK,), (_BLOCK,), args)


def check_config(configs: dict, precision: str | None = None) -> None:
    """Refuse, by name, the coefficient schemes this port does not carry (CVMix
    at ``precision``'s RKIND among them)."""
    cvmix_v842.check_config(configs, precision)
    eos_v842.eos_type(configs)
    redi_k33_kappa_scaled(configs)


def redi_k33_kappa_scaled(configs: dict) -> bool:
    """Redi's vertical diffusion scaled by ``config_Redi_kappa``, opt-in (``woof_redi_k33``).

    v8.4.2's ``ocn_tracer_vmix_coefs_redi`` adds ``k33`` to
    ``vertDiffTopOfCell`` as it is: ``k33`` is GM's tapered isoneutral slope
    squared, a dimensionless number, added to a diffusivity in m^2/s, and the
    ``config_Redi_kappa`` its init reads is never used. The default keeps
    that, word for word (``'v842'``). With ``woof_redi_k33 = 'kappa'`` the
    diffusivity takes ``config_Redi_kappa * k33``, the small-slope Redi
    tensor's vertical element (as E3SM's later MPAS-Ocean has it).
    """
    from woof import quirk_corrections
    # its own key, else 'kappa' under woof_quirk_corrections = 'all' (an explicit 'v842' then is refused by name)
    value = quirk_corrections.option(configs, "woof_redi_k33")
    if value not in ("v842", "kappa"):
        raise ConfigurationRefusal(
            knob="woof_redi_k33", value=value,
            reason="Redi's vertical diffusion adds k33 as v8.4.2 does or config_Redi_kappa * k33",
            declaration="woof_redi_k33 = 'v842' | 'kappa'")
    return value == "kappa"


def vmix_implicit(*, dt: float, mesh: dict, state: dict, tracers: dict, diagnostics: dict, configs: dict,
                  forcing: dict | None = None, tracers_surface_flux: dict | None = None) -> None:
    """``ocn_vmix_implicit`` for one block, in place on the state's velocity and
    tracers and the diagnostics' coefficients, edge thicknesses and budget.

    ``forcing`` (``iceFraction``) is read with CVMix's KPP and
    ``tracers_surface_flux`` (``nonLocalSurfaceTracerFlux``) with
    ``config_cvmix_kpp_nonlocal_with_implicit_mix``."""
    import cupy as cp
    h = state["layerThickness"]
    u = state["normalVelocity"]
    precision = _precision_of(h)
    check_config(configs, precision)
    for knob, on, missing in (
            ("config_use_cvmix_kpp", configs.get("config_use_cvmix", False)
             and configs.get("config_use_cvmix_kpp", False), forcing is None),
            ("config_cvmix_kpp_nonlocal_with_implicit_mix",
             configs.get("config_cvmix_kpp_nonlocal_with_implicit_mix", False), tracers_surface_flux is None)):
        if on and missing:
            raise ConfigurationRefusal(
                knob=knob, value=True, reason="this caller does not pass the forcing (sea-ice fraction) or the "
                "tracers' surface flux (nonLocalSurfaceTracerFlux) it reads", declaration=f"{knob} = .false.")
    real = PRECISIONS[precision]
    i32 = np.int32
    m, d = mesh, diagnostics
    nl = int(m["nVertLevels"])
    if nl < 2:
        raise ValueError("v8.4.2's implicit bottom drag reads level 2: one-level meshes are not run")
    cells = [int(x) for x in m["nCellsArray"]]
    edges = [int(x) for x in m["nEdgesArray"]]
    n_cells_solve, n_edges_solve = int(m["nCellsSolve"]), int(m["nEdgesSolve"])
    rdt = real(dt)
    visc, diff = d["vertViscTopOfEdge"], d["vertDiffTopOfCell"]

    # ocn_vmix_coefs
    visc[: edges[1]] = 0
    diff[: cells[1]] = 0
    if configs.get("config_use_const_visc", False):
        _launch(precision, "ocn_vmix_add_const_v842", n_edges_solve * (nl + 1), (
            visc, i32(n_edges_solve), i32(nl + 1), real(configs["config_vert_visc"])))
    if configs.get("config_use_const_diff", False):
        _launch(precision, "ocn_vmix_add_const_v842", n_cells_solve * (nl + 1), (
            diff, i32(n_cells_solve), i32(nl + 1), real(configs["config_vert_diff"])))
    for knob, coef, n, top, bottom in (
            ("config_use_tanh_visc", visc, n_edges_solve, "config_max_visc_tanh", "config_min_visc_tanh"),
            ("config_use_tanh_diff", diff, n_cells_solve, "config_max_diff_tanh", "config_min_diff_tanh")):
        if configs.get(knob, False):
            _launch(precision, "ocn_vmix_add_tanh_v842", n * (nl - 1), (
                coef, m["refBottomDepth"], i32(n), i32(nl), real(configs[top]), real(configs[bottom]),
                real(configs["config_zMid_tanh"]), real(configs["config_zWidth_tanh"])))
    rich_visc = configs.get("config_use_rich_visc", False)
    rich_diff = configs.get("config_use_rich_diff", False)
    if rich_visc or rich_diff:
        eos_args = dict(mesh={"maxLevelCell": m["maxLevelCell"], "refBottomDepth": m["refBottomDepth"]},
                        active_tracers=tracers["activeTracers"], tracers_surface_value=d["tracersSurfaceValue"],
                        index_temperature=int(tracers["index_temperature"]),
                        index_salinity=int(tracers["index_salinity"]), configs=configs, n_cells=n_cells_solve)
        eos_v842.equation_of_state_density(density=d["density"], k_displaced=0, displacement_type="relative",
                                           **eos_args)
        eos_v842.equation_of_state_density(density=d["displacedDensity"], k_displaced=1,
                                           displacement_type="relative", **eos_args)
        n_rows_c, n_rows_e = h.shape[0], u.shape[0]
        dd_cell = cp.zeros((n_rows_c, nl + 1), dtype=real)
        du2_cell = cp.zeros((n_rows_c, nl + 1), dtype=real)
        dd_edge = cp.zeros((n_rows_e, nl + 1), dtype=real)
        du2_edge = cp.zeros((n_rows_e, nl + 1), dtype=real)
        d["RiTopOfCell"][: cells[-1]] = 0
        d["RiTopOfEdge"][: edges[-1]] = 0
        _launch(precision, "ocn_vmix_ddensity_cell_v842", cells[1] * nl, (
            dd_cell, d["displacedDensity"], d["density"], m["maxLevelCell"], i32(cells[1]), i32(nl)))
        _launch(precision, "ocn_vmix_rich_edge_v842", edges[1] * nl, (
            dd_edge, du2_edge, dd_cell, u, m["cellsOnEdge"], m["maxLevelEdgeTop"], i32(edges[1]), i32(nl)))
        _launch(precision, "ocn_vmix_du2_cell_v842", cells[0] * nl, (
            du2_cell, du2_edge, m["dcEdge"], m["dvEdge"], m["areaCell"], m["nEdgesOnCell"], m["edgesOnCell"],
            m["maxLevelEdgeBot"], i32(cells[0]), i32(nl), i32(m["edgesOnCell"].shape[1])))
        coef = real(-(real(GRAVITY) / real(configs["config_density0"]))) / real(2.0)
        _launch(precision, "ocn_vmix_ri_edge_v842", edges[1] * nl, (
            d["RiTopOfEdge"], dd_edge, du2_edge, d["layerThicknessEdge"], m["maxLevelEdgeTop"], i32(edges[1]),
            i32(nl), coef))
        _launch(precision, "ocn_vmix_ri_cell_v842", cells[0] * nl, (
            d["RiTopOfCell"], dd_cell, du2_cell, h, m["maxLevelCell"], i32(cells[0]), i32(nl), coef))
        if rich_visc:
            _launch(precision, "ocn_vmix_rich_visc_v842", n_edges_solve * nl, (
                visc, d["RiTopOfEdge"], m["maxLevelEdgeTop"], i32(n_edges_solve), i32(nl),
                real(configs["config_rich_mix"]), real(configs["config_bkrd_vert_visc"]),
                real(configs["config_convective_visc"])))
        if rich_diff:
            _launch(precision, "ocn_vmix_rich_diff_v842", n_cells_solve * nl, (
                diff, d["RiTopOfCell"], m["maxLevelCell"], i32(n_cells_solve), i32(nl),
                real(configs["config_rich_mix"]), real(configs["config_bkrd_vert_diff"]),
                real(configs["config_bkrd_vert_visc"]), real(configs["config_convective_diff"])))
    cvmix = bool(configs.get("config_use_cvmix", False))
    if cvmix:
        cvmix_v842.coefs_build(mesh=m, state=state, diagnostics=d, forcing=forcing, configs=configs)
    if configs.get("config_use_standardGM", False):
        _launch(precision, "ocn_vmix_add_redi_k33_v842", n_cells_solve * (nl + 1), (
            diff, d["k33"], i32(n_cells_solve), i32(nl + 1), real(configs.get("config_Redi_kappa", 0.0)),
            i32(redi_k33_kappa_scaled(configs))))

    if cvmix:
        cvmix_v842.visc_to_edges(mesh=m, diagnostics=d)

    # the implicit velocity and tracer steps
    if not configs.get("config_disable_vel_vmix", False):
        drag = real(configs["config_implicit_bottom_drag_coeff"]) if configs.get(
            "config_use_implicit_bottom_drag", True) else real(0.0)
        work = cp.zeros((max(edges[0], 1), 6 * nl), dtype=real)
        _launch(precision, "ocn_vmix_vel_implicit_v842", edges[0], (
            u, d["layerThicknessEdge"], work, h, visc, d["kineticEnergyCell"], m["cellsOnEdge"],
            m["maxLevelEdgeTop"], i32(edges[0]), i32(nl), rdt, drag))
    kpp = bool(configs.get("config_cvmix_kpp_nonlocal_with_implicit_mix", False))
    for name in _groups(tracers):
        group = tracers[name]
        nt = group.shape[2]
        budgets = name == "activeTracers" and bool(configs.get("config_compute_active_tracer_budgets", False))
        if budgets:
            d["activeTracerVertMixTendency"][: cells[0]] = group[: cells[0]]
        if not configs.get("config_disable_tr_vmix", False):
            work = cp.zeros((max(cells[0], 1), (4 + 2 * nt) * nl), dtype=real)
            nonlocal_flux = d["vertNonLocalFlux"] if kpp else group
            if kpp:
                flux_name = "nonLocalSurfaceTracerFlux" if name == "activeTracers" else f"{name}SurfaceFlux"
                if flux_name not in tracers_surface_flux:
                    raise ConfigurationRefusal(
                        knob="config_cvmix_kpp_nonlocal_with_implicit_mix", value=True,
                        reason=f"this caller does not pass {flux_name}, the {name}' surface flux it reads",
                        declaration="config_cvmix_kpp_nonlocal_with_implicit_mix = .false.")
                surface_flux = tracers_surface_flux[flux_name]
            else:
                surface_flux = group
            _launch(precision, "ocn_vmix_tracer_implicit_v842", cells[0], (
                group, work, h, diff, m["maxLevelCell"], i32(cells[0]), i32(nl), i32(nt), rdt, nonlocal_flux,
                i32(nonlocal_flux.shape[-1] if kpp else 0), surface_flux, i32(kpp)),
                default_real_8=precision == "r8" and bool(configs.get(DEFAULT_REAL_8, False)))
        if budgets:
            _launch(precision, "ocn_vmix_budget_v842", cells[0] * nl * nt, (
                d["activeTracerVertMixTendency"], group, i32(cells[0] * nl * nt), rdt))


def _groups(tracers: dict) -> list[str]:
    """The tracer groups the implicit solve iterates: the tracers pool's
    groups present (associated, as v8.4.2 tests them), in Registry order;
    another group present is refused by name."""
    for name, value in tracers.items():
        if name.endswith("Tracers") and name not in GROUPS and value is not None:
            raise ConfigurationRefusal(knob=f"config_use_{name}", value=True,
                                       reason=f"the {name} group is not ported",
                                       declaration=f"config_use_{name} = .false.")
    return [g for g in GROUPS if tracers.get(g) is not None]
