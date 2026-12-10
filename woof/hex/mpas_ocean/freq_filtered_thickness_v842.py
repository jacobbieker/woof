"""MPAS-Ocean v8.4.2: the frequency-filtered thickness (z-tilde) on the GPU.

``config_use_freq_filtered_thickness`` (package ``thicknessFilter``) carries
two prognostic fields on the state, ``highFreqThickness`` (the high-frequency
part of the layer thickness, which the ALE thickness adds;
:mod:`~woof.hex.mpas_ocean.vert_transport_v842`) and ``lowFreqDivergence``,
with their tendencies on the tend pool:

- :func:`tend` is ``ocn_tend_freq_filtered_thickness``
  (``mpas_ocn_tendency.F``): the low-frequency divergence relaxed toward the
  baroclinic thickness divergence over ``config_thickness_filter_timescale``
  days, the high-frequency thickness driven by the same divergence less the
  low-frequency part, restored toward zero over
  ``config_highFreqThick_restore_time`` days under
  ``config_use_highFreqThick_restore``, and diffused with
  ``config_highFreqThick_del2`` under ``config_use_highFreqThick_del2``
  (``ocn_high_freq_thickness_hmix_del2_tend``);
- :func:`axpy` and :func:`split_mid` are the integrators' updates
  (``mpas_ocn_time_integration_split.F``, ``mpas_ocn_time_integration_rk4.F``),
  which :mod:`~woof.hex.mpas_ocean.split_step_v842` and
  :mod:`~woof.hex.mpas_ocean.rk4_v842` call in v8.4.2's places.

Every kernel (``freq_filtered_thickness_v842.cu``) is one thread per column
or word, its sums serial in the Fortran's order, held word for word to
v8.4.2 compiled verbatim with gfortran ``-O0 -ffp-contract=off`` at RKIND 4
and 8 through the forward mode on both integrators
(``tests/test_mpas_ocean_ztilde_parity.py``).
"""
from __future__ import annotations

from functools import lru_cache
from importlib.resources import files

import numpy as np

from woof.hex.errors import ConfigurationRefusal

from .tend_v842 import COMPILE_OPTIONS, PRECISIONS, _precision_of, launch_options

SOURCE_FILES = (
    "src/core_ocean/shared/mpas_ocn_tendency.F:908-1020,1034-1049",
    "src/core_ocean/shared/mpas_ocn_high_freq_thickness_hmix_del2.F",
    "src/core_ocean/shared/mpas_ocn_thick_ale.F:168-177",
)
MODULE_OPTIONS = COMPILE_OPTIONS
_BLOCK = 128
#: the Registry.xml (v8.4.2) defaults of the filter's options
DEFAULTS = {"config_thickness_filter_timescale": 5.0, "config_use_highFreqThick_restore": False,
            "config_highFreqThick_restore_time": 30.0, "config_use_highFreqThick_del2": False,
            "config_highFreqThick_del2": 100.0}
#: the state's two-level fields of the thicknessFilter package
TWO_LEVEL = ("highFreqThickness", "lowFreqDivergence")


def module_source(precision: str = "r4") -> str:
    if precision not in PRECISIONS:
        raise ValueError(f"precision must be one of {sorted(PRECISIONS)}")
    body = files("woof.hex.mpas_ocean").joinpath("freq_filtered_thickness_v842.cu").read_text(encoding="utf-8")
    return ("#define MPAS_RKIND8 1\n" if precision == "r8" else "") + body


@lru_cache(maxsize=None)
def _module_on(device: int, precision: str, options: tuple[str, ...]):
    import cupy as cp
    from woof.nvrtc_ptx_cache import compile_using_nvrtc

    image, _ = compile_using_nvrtc(module_source(precision), options, None, f"ocn_fft_v842_{precision}.cu")
    with cp.cuda.Device(device):
        module = cp.cuda.function.Module()
        module.load(image.encode() if isinstance(image, str) else image)
    return module


def _launch(precision: str, name: str, n: int, args: tuple) -> None:
    import cupy as cp
    if n > 0:
        _module_on(cp.cuda.Device().id, precision, launch_options()).get_function(name)(
            ((n + _BLOCK - 1) // _BLOCK,), (_BLOCK,), args)


def active(configs: dict) -> bool:
    """Whether the filter runs (``config_use_freq_filtered_thickness``; the
    forward mode then activates the ``thicknessFilter`` package)."""
    return bool(configs.get("config_use_freq_filtered_thickness", False))


def check_pools(pools: dict) -> None:
    """Refuse, by name, a filter run whose pools lack the package's fields."""
    missing = [f"{pool}/{name}" for pool, names in (("state", (*TWO_LEVEL, *(f"{n}@2" for n in TWO_LEVEL))),
                                                    ("tend", TWO_LEVEL))
               for name in names if pools[pool].get(name) is None]
    if missing:
        raise ConfigurationRefusal(
            knob="config_use_freq_filtered_thickness", value=True,
            reason=f"the thicknessFilter package's fields are not in the pools: {', '.join(missing)}",
            declaration="config_use_freq_filtered_thickness = .false., or pools carrying highFreqThickness and "
                        "lowFreqDivergence (both time levels) and their tendencies")


def tend(*, mesh: dict, normal_velocity, layer_thickness, low_freq_divergence, high_freq_thickness,
         layer_thickness_edge, tend_low_freq_divergence, tend_high_freq_thickness, configs: dict) -> None:
    """``ocn_tend_freq_filtered_thickness`` on cells 1..nCells, in place on the two tendencies."""
    import cupy as cp
    m = mesh
    c = {k: configs.get(k, v) for k, v in DEFAULTS.items()}
    precision = _precision_of(layer_thickness)
    real = PRECISIONS[precision]
    i32 = np.int32
    nc, nl, me = int(m["nCells"]), int(m["nVertLevels"]), int(m["edgesOnCell"].shape[1])
    div_hu = cp.zeros((max(nc, 1), nl), dtype=real)
    _launch(precision, "ocn_fft_tend_v842", nc, (
        tend_low_freq_divergence, tend_high_freq_thickness, div_hu, normal_velocity, layer_thickness_edge,
        layer_thickness, low_freq_divergence, high_freq_thickness, m["dvEdge"], m["areaCell"], m["nEdgesOnCell"],
        m["edgesOnCell"], m["edgeSignOnCell"], m["maxLevelCell"], m["maxLevelEdgeBot"], i32(nc), i32(nl), i32(me),
        real(c["config_thickness_filter_timescale"]), real(c["config_highFreqThick_restore_time"]),
        i32(bool(c["config_use_highFreqThick_restore"]))))
    if c["config_use_highFreqThick_del2"]:
        _launch(precision, "ocn_fft_hmix_del2_v842", nc, (
            tend_high_freq_thickness, high_freq_thickness, m["meshScalingDel2"], m["dvEdge"], m["dcEdge"],
            m["areaCell"], m["nEdgesOnCell"], m["edgesOnCell"], m["edgeSignOnCell"], m["cellsOnEdge"],
            m["edgeMask"], m["maxLevelEdgeTop"], i32(nc), i32(nl), i32(me), real(c["config_highFreqThick_del2"])))


def axpy(out, a, w, b, *, mesh: dict, to_max_level: bool) -> None:
    """``out = a + w*b`` on cells 1..nCells, down to ``maxLevelCell`` or over
    the whole column (``out`` may be ``a``)."""
    m = mesh
    nc, nl = int(m["nCells"]), int(m["nVertLevels"])
    precision = _precision_of(out)
    _launch(precision, "ocn_fft_axpy_v842", nc * nl, (
        out, a, b, m["maxLevelCell"], np.int32(nc), np.int32(nl), PRECISIONS[precision](w), np.int32(to_max_level)))


def split_mid(*, mesh: dict, hhf_new, lfd_new, hhf_cur, lfd_cur, lfd_tend, dt) -> None:
    """The split step's update before its last iteration: both fields at n+1/2."""
    m = mesh
    nc, nl = int(m["nCells"]), int(m["nVertLevels"])
    precision = _precision_of(hhf_new)
    _launch(precision, "ocn_fft_split_mid_v842", nc * nl, (
        hhf_new, lfd_new, hhf_cur, lfd_cur, lfd_tend, m["maxLevelCell"], np.int32(nc), np.int32(nl),
        PRECISIONS[precision](dt)))
