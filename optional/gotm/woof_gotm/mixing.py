# WOOF-OPTIN: gotm
"""E3SM v3.2.0's ``ocn_vmix_gotm`` on the GPU, over the GOTM routines in ``kernels/`` (GPL; ../NOTICE.md).

``config_gotm_namelist_file`` (``gotmturb.nml``) picks the closure: every ``tke_method``, ``len_scale_method``,
``stab_method``, second-order model and boundary condition GOTM runs, with ``turb_method`` 2 (a stability function) or
3 (a second-order model). The turbulence (``STATE``) is part of the state: :func:`cold_start` sets it, a step reads
time level 1 and writes ``@2``. ``config_dt`` is the closure's time step.

Four faults of E3SM's are corrected in correct mode (``woof.hex.mpas_ocean_e3sm.vmix``): ``woof_e3sm_gotm_surface``,
``woof_e3sm_gotm_redi``, ``woof_e3sm_gotm_length`` and ``woof_e3sm_gotm_length_search``.

Refused by name: a namelist GOTM stops at (a missing group, an unknown name, a method it has not coded, constants with
no solution), another vertical mixing scheme beside it, and columns of fewer than three levels, where GOTM reads
arrays it never set.
"""
from __future__ import annotations

from functools import lru_cache
from importlib.resources import files
from pathlib import Path

import numpy as np

from woof.hex.errors import ConfigurationRefusal
from woof.hex.mpas_ocean.tend_v842 import launch_options

from .namelist import read
from .scalars import FIELDS, SCALARS

#: E3SM's state fields, in the kernels' order, with the scalar or value a cold start gives them
STATE = {"gotmVertViscTopOfCell": 1.0e-6, "gotmVertDiffTopOfCell": 1.0e-6, "gotmTKETopOfCell": "k_min",
         "gotmDissTopOfCell": "eps_min", "gotmLengthTopOfCell": "l_min", "gotmKbTopOfCell": "kb_min",
         "gotmEpsbTopOfCell": "epsb_min"}
#: what E3SM's module still holds of the stability functions (exact mode), carried in the state pool
CARRY = "woofGotmModuleStability"
OTHER_MIXING = ("config_use_cvmix",)
ORDER = ("column.cuh", "declarations.cuh", "tridiagonal.cuh", "diff_face.cuh", "fk_craig.cuh", "production.cuh",
         "alpha_mnb.cuh", "cmue_c.cuh", "cmue_d.cuh", "cmue_ma.cuh", "cmue_rf.cuh", "cmue_sg.cuh", "compute_rist.cuh",
         "compute_cpsi3.cuh", "tkealgebraic.cuh", "tkeeq.cuh", "q2over2eq.cuh", "kbalgebraic.cuh", "kbeq.cuh",
         "epsbalgebraic.cuh", "ispralength.cuh", "algebraiclength.cuh", "potentialml.cuh", "dissipationeq.cuh",
         "genericeq.cuh", "lengthscaleeq.cuh", "internal_wave.cuh", "interface.cu")
_BLOCK = 128
#: columns a launch takes: the work arrays are 32 doubles a level and column
BATCH = 16384


def _refuse(knob, value, reason, declaration):
    raise ConfigurationRefusal(knob=knob, value=value, reason=reason, declaration=declaration)


def _names() -> list[str]:
    return [*SCALARS, "l_min", "length_layer", "length_search", "status"]


def module_source() -> str:
    import woof.core.kernels as kernels
    root = files("woof_gotm").joinpath("kernels")
    math = (Path(kernels.__file__).parent / "glibc_flt64.cuh").read_text(encoding="utf-8")
    parts = {name: root.joinpath(name).read_text(encoding="utf-8") for name in (*ORDER, "turbulence.cuh")}
    # the module's enums come before the declarations, its routines after every other file's
    head, _, body = parts["turbulence.cuh"].partition("\n__device__")
    order = [parts["column.cuh"], head, *(parts[name] for name in ORDER[1:-1]), "__device__" + body, parts[ORDER[-1]]]
    return "\n".join([math, *order])


@lru_cache(maxsize=None)
def _module_on(device: int, options: tuple[str, ...]):
    import cupy as cp
    from woof.nvrtc_ptx_cache import compile_using_nvrtc

    image, _ = compile_using_nvrtc(module_source(), options, None, "ocn_gotm_e3sm.cu")
    with cp.cuda.Device(device):
        module = cp.cuda.function.Module()
        module.load(image.encode() if isinstance(image, str) else image)
    return module


def _launch(name: str, n: int, args: tuple) -> None:
    import cupy as cp
    if n > 0:
        _module_on(cp.cuda.Device().id, launch_options()).get_function(name)(
            ((n + _BLOCK - 1) // _BLOCK,), (_BLOCK,), args)


def scalars(configs: dict) -> dict:
    """The namelist's values, checked as init_turbulence and do_turbulence would stop."""
    knob = "config_gotm_namelist_file"
    path = Path(str(configs.get(knob, "gotmturb.nml")).strip())
    if not path.is_file():
        _refuse(knob, str(path), "no such file (E3SM stops too)", "the path of a gotmturb.nml")
    return _checked(str(path), path.stat().st_mtime_ns)


@lru_cache(maxsize=8)
def _checked(path: str, _written: int) -> dict:
    try:
        values = read(Path(path).read_text(encoding="utf-8"))
    except ValueError as error:
        _refuse("config_gotm_namelist_file", path, str(error), "a namelist GOTM reads")
    second = values["turb_method"] == 3
    allowed = {"turb_method": (2, 3), "tke_method": (1, 2, 3), "len_scale_method": range(1, 11),
               "my_length": (1, 2, 3), "iw_model": (0, 1, 2), "ubc_type": (1, 2), "lbc_type": (1, 2),
               **{name: (0, 1) for name in ("k_ubc", "k_lbc", "psi_ubc", "psi_lbc")},
               **({"scnd_method": (1, 2), "kb_method": (1, 2), "epsb_method": (1,), "scnd_coeff": range(8)} if second
                  else {"stab_method": (1, 2, 3, 4)})}
    for name, choices in allowed.items():
        if values[name] not in choices:
            _refuse("config_gotm_namelist_file", f"{path}: {name} = {values[name]}", "GOTM stops or leaves its fields "
                    "unset", f"{name} = " + " | ".join(str(x) for x in choices))
    return values


@lru_cache(maxsize=8)
def _model(device: int, options: tuple, path: str, written: int, length_layer: bool, length_search: bool):
    """The module's scalars after init_turbulence, on the device; refuses constants GOTM stops at."""
    import cupy as cp
    values = {**_checked(path, written), "length_layer": length_layer, "length_search": length_search}
    host = np.array([float(values.get(name, 0.0)) for name in _names()], dtype=np.float64)
    g, work = cp.asarray(host), cp.zeros(3 * FIELDS, dtype=np.float64)
    _launch("gotm_init_model", 1, (g, work))
    done = cp.asnumpy(g)
    if done[-1] != 0.0:
        _refuse("config_gotm_namelist_file", path, "GOTM finds no closure constants for these parameters (it stops)",
                "parameters its generate_model or analyse_model accepts")
    return g, dict(zip(_names(), done.tolist(), strict=True))


def model(configs: dict, length_layer: bool = False, length_search: bool = False):
    import cupy as cp
    scalars(configs)
    path = Path(str(configs.get("config_gotm_namelist_file", "gotmturb.nml")).strip())
    return _model(cp.cuda.Device().id, launch_options(), str(path), path.stat().st_mtime_ns, length_layer,
                  length_search)


def check_config(configs: dict) -> None:
    for knob in OTHER_MIXING:
        if configs.get(knob, False):
            _refuse(knob, True, "GOTM replaces the other vertical mixing schemes, whose coefficients it zeroes; E3SM "
                    "says they should be off", f"{knob} = .false.")
    scalars(configs)


def check_pools(*, mesh: dict, state: dict) -> None:
    if len(mesh["nCellsArray"]) < 3:
        _refuse("config_use_gotm", True, "E3SM's coefficients run to the cells of the second halo",
                "a mesh with its halo tables")
    missing = [n for name in STATE for n in (name, f"{name}@2") if state.get(n) is None]
    if missing:
        _refuse("config_use_gotm", True, "the state pool lacks " + ", ".join(missing), "GOTM's fields in the state")
    if mesh.get("woofGotmShortColumns") is None:  # counted once a mesh
        mesh["woofGotmShortColumns"] = int((mesh["maxLevelCell"][: int(mesh["nCellsArray"][2])] < 3).sum())
    short = mesh["woofGotmShortColumns"]
    if short:
        _refuse("config_use_gotm", True, f"{short} column(s) have fewer than three levels, where GOTM reads arrays it "
                "never set", "columns of three levels or more")


def cold_start(*, mesh: dict, state: dict, configs: dict) -> None:
    """``ocn_vmix_gotm_init``'s fields for a run that is no restart: time level 1, every cell."""
    _, values = model(configs)
    n = int(mesh["nCellsArray"][-1])
    for name, start in STATE.items():
        state[name][:n] = values[start] if isinstance(start, str) else start
    state.pop(CARRY, None)


def coefs_build(*, mesh: dict, state: dict, velocity, layer_thickness, diagnostics: dict, configs: dict,
                dt: float, clear_surface: bool, length_layer: bool, length_search: bool) -> None:
    """``ocn_vmix_coefs_gotm_build`` in place on ``vertViscTopOfCell``, ``vertDiffTopOfCell`` and the state's time
    level 2 of :data:`STATE`; ``velocity`` and ``layer_thickness`` are the time level the mixing acts on, and
    ``clear_surface`` is ``woof_e3sm_gotm_surface``'s 'zero', ``length_layer`` ``woof_e3sm_gotm_length``'s 'layer' and
    ``length_search`` ``woof_e3sm_gotm_length_search``'s 'energy'."""
    import cupy as cp
    m, d = mesh, diagnostics
    check_config(configs)
    check_pools(mesh=m, state=state)
    g, values = model(configs, length_layer, length_search)
    i32, real = np.int32, np.float64
    nl, cells = int(m["nVertLevels"]), [int(x) for x in m["nCellsArray"]]
    visc, diff = d["vertViscTopOfCell"], d["vertDiffTopOfCell"]
    visc[: cells[-1]] = 0
    diff[: cells[-1]] = 0
    new, cur = [state[f"{name}@2"] for name in STATE], [state[name] for name in STATE]
    module = not clear_surface and values["turb_method"] == 3
    if module and state.get(CARRY) is None:
        state[CARRY] = cp.zeros((nl + 1, 2), dtype=real)
    work = cp.empty(min(BATCH, max(cells[2], 1)) * FIELDS * (nl + 1), dtype=real)
    for first in range(0, cells[2], BATCH):
        cols = min(BATCH, cells[2] - first)
        _launch("gotm_coefs_build", cols, (
            visc, diff, *new, *cur, velocity, layer_thickness, d["zMid"], d["BruntVaisalaFreqTop"],
            d["kineticEnergyCell"], d["surfaceFrictionVelocity"], m["areaCell"], m["dcEdge"], m["dvEdge"],
            m["nEdgesOnCell"], m["edgesOnCell"], m["maxLevelCell"], work, g, i32(first), i32(cols), i32(nl),
            i32(m["edgesOnCell"].shape[1]), real(dt), real(configs["config_gotm_constant_bottom_drag_coeff"]),
            real(configs["config_gotm_constant_surface_roughness_length"]),
            real(configs["config_gotm_constant_bottom_roughness_length"])))
        if module:
            _launch("gotm_module_surface", cols, (visc, diff, new[0], new[1], m["maxLevelCell"], work, state[CARRY],
                                                  i32(first), i32(cols), i32(nl)))
            _launch("gotm_module_carry", nl + 1, (state[CARRY], m["maxLevelCell"], work, i32(first), i32(cols),
                                                  i32(nl)))
