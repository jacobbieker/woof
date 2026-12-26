"""NTU multi-moment microphysics, WRF mp_physics=56.

The column transcription follows the pinned public WRF 4.7.1 module without
its recovered prototype's F1-F6 physics changes. Native INIT_AEROSOL's
unfilled top density is completed analytically in the cold-start driver.
A real native capture witnesses LARGE_DT's undefined DNGRM read at v4.7.1;
WRF v4.8.0 sets DNGRM before that read, and ``ntu_version = "wrf_480"``
composes that statement order (woof.mp_generations).  ``wrf_481`` (the
default) is WRF v4.8.1's module: the LOG_GAMMA intrinsic in place of GAMLN,
and MP_NTU's own 10 cm reflectivity DBZM, which is REFL_10CM on the steps
WRF's driver passes diagflag.

CUDA runs each column, including native substeps, activation, all moments,
ice shape/density, and sedimentation. The default uses CUDA transcendental
math; strict numerics selects the host-word proof vocabulary. Fixed native
AERO_CONST tables are uploaded once, with source/licence and byte hashes.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from woof.core.device_cache import module_cache

#: Registry.EM_COMMON ntu package, scalar order after the moist masses.
#: (WRF name, engine attribute).  ``as`` is a Python keyword, so the snow
#: second moment lives at ``state.as_``.
NTU_SCALARS = (
    ("qnc", "nc"), ("qnr", "nr"), ("qni", "ni"), ("qns", "ns"),
    ("qng", "ng"), ("qnh", "nh"), ("qdcn", "qdcn"), ("qtcn", "qtcn"),
    ("qccn", "qccn"), ("qrcn", "qrcn"), ("qnin", "qnin"), ("fi", "fi"),
    ("fs", "fs"), ("vi", "vi"), ("vs", "vs"), ("vg", "vg"), ("ai", "ai"),
    ("as", "as_"), ("ag", "ag"), ("ah", "ah"), ("i3m", "i3m"),
)
NTU_MASS_SPECIES = ("qi", "qs", "qg", "qh")
NTU_SCALAR_ATTRS = tuple(attr for _, attr in NTU_SCALARS)
#: Every transported species beyond qv/qc/qr, in Registry order.
NTU_SPECIES = NTU_MASS_SPECIES + NTU_SCALAR_ATTRS
#: The five aerosol tracers NTU_INIT fills on a cold start.
NTU_AEROSOL = ("qdcn", "qtcn", "qccn", "qrcn", "qnin")

#: Kernel field-table order (ntu.cu NtuField3), then the dry air's density, which only a default run's kernel reads
#: (woof.core.ntu_corrections, NTU_DRY_FALL).
_FIELD3 = ("theta", "p", "dz", "pii", "qv", "qc", "qr", "qi", "qs", "qg",
           "qh", "nc", "nr", "ni", "ns", "ng", "nh", "qdcn", "qtcn", "qccn",
           "qrcn", "qnin", "fi", "fs", "vi", "vs", "vg", "ai", "as_", "ag",
           "ah", "i3m", "w", "rho_dry")
_FIELD2 = ("rainnc", "rainncv", "snownc", "snowncv", "graupelnc",
           "graupelncv", "hailnc", "hailncv", "sr")

#: Column array tiers: the kernel's per-column work arrays are sized at
#: compile time.  A deeper column would overrun them, so it is refused.
KMAX_TIERS = (64, 128, 256)
VERTICAL_LEVEL_BOUNDS = (2, KMAX_TIERS[-1])
#: WRF Registry rconfig CCNTY default (Registry.EM_COMMON:2429).
CCNTY_DEFAULT = 2
CCNTY_CHOICES = (1, 2, 3, 4)
# Full optimization is the fast default. The recovered fast-compile mode
# increased resident stage time substantially; strict proof controls contraction
# independently of optimization.
MODULE_OPTIONS = ("-std=c++17", "--ftz=false")
_TPB = 64
#: WRF source generation (woof.mp_generations); RunConfig.ntu_version.
DEFAULT_GENERATION = "wrf_481"
#: The generations whose post-flux kernel takes MP_NTU's diagnostic outputs.
DIAGNOSTIC_GENERATIONS = ("wrf_481",)


def kmax_for(nz: int) -> int:
    for tier in KMAX_TIERS:
        if nz <= tier:
            return tier
    raise ValueError(
        f"mp_physics=56: nz={nz} exceeds the NTU column arrays "
        f"({KMAX_TIERS[-1]} levels); a deeper column would overrun them")


def module_source(kmax: int, kernel_dir=None, version: str = DEFAULT_GENERATION) -> str:
    from woof.core.kernels import module_source_int_defines
    from woof.mp_generations import ntu_source
    from pathlib import Path
    kw = {} if kernel_dir is None else {"kernel_dir": kernel_dir}
    source = ntu_source(
        module_source_int_defines("ntu", (("NTU_KMAX", int(kmax)),), **kw), version,
        kernel_dir)
    directory = Path(kernel_dir) if kernel_dir is not None else Path(__file__).with_name("kernels")
    from woof.core.pass_bound import bounded
    layout = "ntu_parallel_wrf481.cuh" if version == "wrf_481" else "ntu_parallel.cuh"
    source += "\n" + bounded((directory / layout).read_text(encoding="utf-8"))
    # This is an NVRTC-only source. Remove its dead host include so the
    # direct image cache can key a self-contained compilation.
    source = source.replace("#if !defined(__CUDACC_RTC__)\n#include <stdint.h>\n#else\n", "").replace(
        "typedef int int32_t;\n#endif", "typedef int int32_t;")
    from woof import numerics
    from woof.correct_mode import matched_text
    if not matched_text():
        from woof.core.ntu_corrections import corrected
        source = corrected(source)
    if numerics.mode() != "strict":
        source = source.replace("#define NTU_EXPF(x)  gfk_exp(x)", "#define NTU_EXPF(x) expf(x)")
        source = source.replace("#define NTU_LOGF(x)  gfk_log(x)", "#define NTU_LOGF(x) logf(x)")
        # Hail and cloud held at a size limit (1 mm, 0.1 mm) get the number that puts them exactly there, and further on
        # the same limit turns hail to graupel and cloud to rain: the last bit decides.  CUDA's logf errs to one side
        # there and turned all of that hail to graupel; WRF's logarithm divides it 2 to 1.
        for held in ("LAMC", "LAMH"):
            line = f"+ (3.0f * NTU_LOGF({held}))"
            if source.count(line) != 2:
                raise ValueError(f"NTU's size limits: {line!r} is in the source {source.count(line)} times, not 2")
            source = source.replace(line, f"+ (3.0f * gfk_log({held}))")
        source = source.replace("#define NTU_POWF(x, y) gfk_pow((x), (y))", "#define NTU_POWF(x, y) powf((x), (y))")
        source = source.replace("#define NTU_EXP(x)   glibc_exp(x)", "#define NTU_EXP(x) exp(x)")
        source = source.replace("#define NTU_LOG(x)   glibc_log(x)", "#define NTU_LOG(x) log(x)")
        source = source.replace("#define NTU_ERFF(x)   ntu_erff(x)", "#define NTU_ERFF(x) erff(x)")
        source = source.replace("#define NTU_ERF(x)    ntu_erf(x)", "#define NTU_ERF(x) erf(x)")
        source = source.replace("#define NTU_LOG10F(x) ntu_log10(x)", "#define NTU_LOG10F(x) log10f(x)")
        source = source.replace("#define NTU_COSF(x)   glibc_cosf(x)", "#define NTU_COSF(x) cosf(x)")
        source = source.replace("#define NTU_SINF(x)   glibc_sinf(x)", "#define NTU_SINF(x) sinf(x)")
    return source


def compile_options() -> tuple[str, ...]:
    """The NVRTC options of the active arm.

    The strict arm's options are spelled out here, not only applied by the
    GPUWM_WRF_EXACT hook at the NVRTC boundary, because the direct-route
    image cache keys on the options it is handed: without them a strict
    image and a default image of the same source would share one key.
    """
    from woof import wrf_exact
    if wrf_exact.ENABLED:
        return wrf_exact.effective_options(MODULE_OPTIONS)
    return MODULE_OPTIONS


def module_key(kmax: int, version: str = DEFAULT_GENERATION) -> str:
    """The manifest key; the v4.7.1 tier keeps the key it always had."""
    tier = f"NTU_KMAX={kmax}" + {"wrf_471": "", "wrf_480": ",NTU_WRF=480"}.get(
        version, ",NTU_WRF=481")
    return f"woof.core.ntu:ntu[{tier}]"


def compile_image(kmax: int, arch=None, version: str = DEFAULT_GENERATION):
    """Compile (or fetch from the direct-route cache) one KMAX tier."""
    from woof.nvrtc_ptx_cache import compile_using_nvrtc
    source = module_source(kmax, version=version)
    image, _ = compile_using_nvrtc(source, compile_options(), arch, "ntu.cu")
    from woof.certify.kernel_manifest import record_module
    record_module(module_key(kmax, version), source=source,
                  options=compile_options(), module=None)
    return image


@module_cache(maxsize=None)
def _module(device: int, kmax: int, version: str = DEFAULT_GENERATION):
    import cupy as cp
    from woof.kernel_compile_notice import observe_module_compile
    with cp.cuda.Device(device), observe_module_compile(module_key(kmax, version)):
        image = compile_image(kmax, version=version)
        module = cp.cuda.function.Module()
        module.load(image.encode() if isinstance(image, str) else image)
    return module


def _kernel(name: str, kmax: int, version: str = DEFAULT_GENERATION):
    import cupy as cp
    return _module(cp.cuda.Device().id, kmax, version).get_function(name)


@lru_cache(maxsize=None)
def aero_constants(device: int, ccnty: int):
    """Upload the pinned native AERO_CONST state once for this device/CCNTY."""
    import cupy as cp
    if ccnty not in CCNTY_CHOICES:
        raise ValueError(f"ccnty={ccnty} names no NTU aerosol background "
                         f"(module_mp_ntu.F AERO_CONST takes {CCNTY_CHOICES})")
    import hashlib
    import json
    from pathlib import Path
    bank = json.loads((Path(__file__).parents[1] / "data" / "ntu_aero_v471.json").read_text(encoding="utf-8"))
    row = bank["ccnty"][str(ccnty)]
    raw = bytes.fromhex(row["bytes_hex"])
    if len(raw) != 800 or hashlib.sha256(raw).hexdigest() != row["sha256"]:
        raise RuntimeError("NTU native aerosol constants have invalid bytes or digest")
    with cp.cuda.Device(device):
        buf = cp.asarray(np.frombuffer(raw, dtype=np.uint8))
    return buf


@lru_cache(maxsize=256)
def _pointer_table(device, pointers):
    import cupy as cp
    with cp.cuda.Device(device):
        return cp.asarray(np.array(pointers, dtype=np.uint64))


def _ptr_table(arrays):
    import cupy as cp
    # A prepared state keeps its pointers. Upload its table once, rather
    # than putting pageable host-to-device pointer copies in every step.
    return _pointer_table(cp.cuda.Device().id, tuple(a.data.ptr for a in arrays))


@lru_cache(maxsize=None)
def _unwritten(device):
    """The argument for an output the call does not write: never read."""
    import cupy as cp
    with cp.cuda.Device(device):
        return cp.zeros(1, dtype=cp.float32)


def _require(name, a, shape):
    if a.shape != shape or a.dtype != np.float32 or not a.flags.c_contiguous:
        raise ValueError(f"mp_physics=56 field {name} must be contiguous "
                         f"float32 {shape}, got {a.dtype} {a.shape}")


def launch_init(phb, ph, p, pb, alt, qv, aerosol, *, ccnty: int,
                restart: bool, version: str = DEFAULT_GENERATION) -> None:
    """NTU_INIT over every column: fills the five aerosol tracers in place
    (left unchanged on a restart, as WRF).  ``phb``/``ph`` are (nz+1, ny, nx)
    geopotential on w levels; ``p``/``pb`` are the pressure pair WRF sums;
    ``alt`` is the inverse dry density."""
    import cupy as cp
    nz, ny, nx = p.shape
    kmax = kmax_for(nz)
    for name, a in (("p", p), ("pb", pb), ("alt", alt), ("qv", qv)):
        _require(name, a, (nz, ny, nx))
    for name, a in (("phb", phb), ("ph", ph)):
        _require(name, a, (nz + 1, ny, nx))
    if len(aerosol) != 5:
        raise ValueError("NTU_INIT takes qdcn, qtcn, qccn, qrcn, qnin")
    for name, a in zip(NTU_AEROSOL, aerosol):
        _require(name, a, (nz, ny, nx))
    ac = aero_constants(cp.cuda.Device().id, int(ccnty))
    status = cp.zeros(1, dtype=cp.uint32)
    table = _ptr_table(aerosol)
    ncol = ny * nx
    _kernel("ntu_init_kernel", kmax, version)(
        ((ncol + _TPB - 1) // _TPB,), (_TPB,),
        (ac, phb, ph, p, pb, alt, qv, table, np.int64(ncol), np.int32(nz),
         np.int32(1 if restart else 0), status))


def launch(fields: dict, surface: dict, dt: float, *, ccnty: int, workspace=None,
           version: str = DEFAULT_GENERATION, diagnostics: dict | None = None,
           has_req: bool = False, diagflag: bool = False,
           do_radar_ref: int = 1) -> None:
    """One MP_NTU call over every column, fields updated in place.

    ``fields`` maps the names in ``_FIELD3`` to (nz, ny, nx) arrays (``w``
    is (nz+1, ny, nx)); ``surface`` maps ``_FIELD2`` to (ny, nx) arrays.
    ``theta`` and every moment are INOUT; p, dz, pii, w and rho_dry (the
    dry air's density, 1/alt) are read-only.

    ``wrf_481`` also writes MP_NTU's outputs into ``diagnostics`` (keys
    ``re_cloud``, ``re_ice``, ``re_snow``, ``dbzm``, each (nz, ny, nx)):
    the effective radii when ``has_req`` (WRF's has_reqc, has_reqi and
    has_reqs all set), DBZM when ``diagflag`` and ``do_radar_ref == 1``.
    Arrays a call does not write may be omitted.
    """
    import cupy as cp
    nz, ny, nx = fields["theta"].shape
    kmax = kmax_for(nz)
    if nz < VERTICAL_LEVEL_BOUNDS[0]:
        raise ValueError("mp_physics=56 needs at least two levels")
    if not np.isfinite(dt) or dt <= 0.0:
        raise ValueError(f"mp_physics=56 dt must be positive, got {dt}")
    arrays = []
    for name in _FIELD3:
        a = fields[name]
        _require(name, a, (nz + 1 if name == "w" else nz, ny, nx))
        arrays.append(a)
    sarrays = []
    for name in _FIELD2:
        a = surface[name]
        _require(name, a, (ny, nx))
        sarrays.append(a)
    ac = aero_constants(cp.cuda.Device().id, int(ccnty))
    t3, t2 = _ptr_table(arrays), _ptr_table(sarrays)
    ncol = ny * nx
    volumes = work_volumes(version)
    if workspace is None:
        workspace = cp.empty((volumes, nz, ny, nx), dtype=cp.float32)
    _require("workspace", workspace, (volumes, nz, ny, nx))
    post = None
    if version in DIAGNOSTIC_GENERATIONS:
        diagnostics = diagnostics or {}
        wanted = (("re_cloud", "re_ice", "re_snow") if has_req else ()) + (
            ("dbzm",) if diagflag and do_radar_ref == 1 else ())
        outputs = []
        for name in ("re_cloud", "re_ice", "re_snow", "dbzm"):
            a = diagnostics.get(name)
            if a is None:
                if name in wanted:
                    raise ValueError(f"mp_physics=56 {version} writes {name}; "
                                     "pass its array")
                outputs.append(_unwritten(cp.cuda.Device().id))
            else:
                _require(name, a, (nz, ny, nx))
                outputs.append(a)
        post = (*outputs, np.int32(1 if has_req else 0),
                np.int32(1 if diagflag else 0), np.int32(do_radar_ref))
    elif diagnostics or has_req or diagflag:
        raise ValueError(f"mp_physics=56 {version} has no MP_NTU diagnostic "
                         "outputs (they are WRF v4.8.1's)")
    launch_stages(_module(cp.cuda.Device().id, kmax, version), ac, t3, t2,
                  workspace, ncol, nz, dt, post=post)


WORK_VOLUMES = 28
#: wrf_481 carries LARGE_DT's three melting fractions to its reflectivity.
WORK_VOLUMES_BY_GENERATION = {"wrf_481": 31}


def work_volumes(version: str = DEFAULT_GENERATION) -> int:
    """The stage workspace depth of ``version``'s parallel layout."""
    return WORK_VOLUMES_BY_GENERATION.get(version, WORK_VOLUMES)


def launch_stages(module, constants, fields, surface, workspace, ncol, nz, dt,
                  post=None):
    """The production layout; also used by the native word replay.

    ``post`` is the v4.8.1 post-flux kernel's diagnostic arguments
    (re_cloud, re_ice, re_snow, dbzm, has_req, diagflag, do_radar_ref).
    """
    cell_args = (constants, fields, workspace, np.int64(ncol), np.int32(nz), np.float32(dt))
    cell_grid = ((ncol*nz+127)//128,)
    module.get_function("ntu_level_pre_kernel")(cell_grid, (128,), cell_args)
    module.get_function("ntu_column_flux_kernel")(
        ((ncol+127)//128,), (128,),
        (fields, surface, workspace, np.int64(ncol), np.int32(nz), np.float32(dt)))
    module.get_function("ntu_level_post_kernel")(
        cell_grid, (128,), cell_args if post is None else cell_args + tuple(post))


#: The precipitation accumulators WRF's NTU driver arm binds
#: (module_microphysics_driver.F:1301-1316), as woof's canonical slots.
PRECIPITATION_SLOTS = (
    "mp_rainnc", "mp_rainncv", "mp_snownc", "mp_snowncv",
    "mp_graupelnc", "mp_graupelncv", "mp_hailnc", "mp_hailncv", "mp_sr",
)
#: The adapter's per-call preparation volumes (write-before-read).
PREP_SLOTS = ("ntu_theta", "ntu_pii", "ntu_dz", "ntu_z8w", "ntu_rho_dry", "ntu_workspace")


def ccnty_of(cfg) -> int:
    return int(getattr(cfg, "ntu_ccnty", CCNTY_DEFAULT))


def version_of(cfg) -> str:
    from woof.mp_generations import selected
    return DEFAULT_GENERATION if cfg is None else selected(cfg, "ntu_version")


def apply(state, cfg, dt: float, *, refl_10cm_due: bool = False):
    """Prepare WRF's driver inputs and apply NTU to ``state`` in place.

    module_microphysics_driver.F:1301-1316 hands MP_NTU the full potential
    temperature, the full pressure, dz8w, the staggered w, pi_phy and every
    moment; the scheme returns theta and the moments and accumulates the
    rain, snow, graupel and hail totals.  Before WRF v4.8.1 the NTU arm
    writes no REFL_10CM and the reflectivity diagnostic
    (:func:`reflectivity`) is WOOF's, from the scheme's own size
    distributions.  At ``wrf_481`` the driver binds DBZM to refl_10cm
    (module_microphysics_driver.F v4.8.1:1534-1536), so a due step runs
    MP_NTU with diagflag and do_radar_ref = 1 and stashes DBZM; DBZM moves no
    prognostic word.  has_reqc/i/s stay 0: module_physics_init.F v4.8.1:
    1092-1113 does not list NTU, so stock WRF never writes its re_cloud,
    re_ice or re_snow.
    """
    import cupy as cp
    from woof.core import constants as c
    from woof.core.microphysics import (MicrophysicsDiagnostics,
                                         moist_physics_finish,
                                         save_pre_mp_theta)
    from woof.core.state import DTYPE
    nz, ny, nx = state.p.shape
    missing = [name for name in NTU_SPECIES
               if getattr(state, name, None) is None]
    if missing:
        raise ValueError("mp_physics=56 state lacks NTU fields: "
                         + ", ".join(missing))
    thb = state.thb if state.thb.ndim == 3 else state.thb[:, None, None]
    phb = state.phb if state.phb.ndim == 3 else state.phb[:, None, None]
    theta = state.scratch((nz, ny, nx), "ntu_theta")
    pii = state.scratch((nz, ny, nx), "ntu_pii")
    dz = state.scratch((nz, ny, nx), "ntu_dz")
    z8w = state.scratch((nz + 1, ny, nx), "ntu_z8w")
    # Dry theta, also when the run carries moist theta (moist_physics_finish would add the vapour factor as heating).
    theta[...] = state.total_theta() if getattr(state, "use_theta_m", 0) else thb + state.thp
    pii[...] = cp.power(state.p / DTYPE(c.P0), DTYPE(c.RCP))
    # phy_prep: z_at_w = (phb+ph)/g, dz8w = z_at_w(k+1) - z_at_w(k).
    z8w[...] = (phb + state.php) / DTYPE(c.G)
    cp.subtract(z8w[1:], z8w[:-1], out=dz)
    surface = (ny, nx)
    slots = {name: state.scratch(surface, name) for name in PRECIPITATION_SLOTS}
    rho_dry = state.scratch((nz, ny, nx), "ntu_rho_dry")
    cp.divide(DTYPE(1.0), state.alt, out=rho_dry)
    fields = {"theta": theta, "p": state.p, "dz": dz, "pii": pii,
              "w": state.w, "rho_dry": rho_dry}
    for name in ("qv", "qc", "qr") + NTU_SPECIES:
        fields[name] = getattr(state, name)
    save_pre_mp_theta(state)
    version = version_of(cfg)
    refl, diagnostic = None, {}
    if refl_10cm_due and version in DIAGNOSTIC_GENERATIONS:
        refl = state.scratch((nz, ny, nx), "refl_10cm")
        diagnostic = dict(diagnostics={"dbzm": refl}, diagflag=True,
                          do_radar_ref=1)
    launch(fields,
           {"rainnc": slots["mp_rainnc"], "rainncv": slots["mp_rainncv"],
            "snownc": slots["mp_snownc"], "snowncv": slots["mp_snowncv"],
            "graupelnc": slots["mp_graupelnc"],
            "graupelncv": slots["mp_graupelncv"],
            "hailnc": slots["mp_hailnc"], "hailncv": slots["mp_hailncv"],
            "sr": slots["mp_sr"]},
           dt, ccnty=ccnty_of(cfg),
           workspace=state.scratch((work_volumes(version), nz, ny, nx),
                                   "ntu_workspace"),
           version=version, **diagnostic)
    if refl_10cm_due:
        from woof.core.refl import stash_refl_10cm
        if refl is None:
            refl = reflectivity(state, theta=theta, pii=pii, cfg=cfg)
        stash_refl_10cm(state, refl)
    moist_physics_finish(state, cfg, theta, dt)
    return MicrophysicsDiagnostics(
        rainnc=slots["mp_rainnc"], rainncv=slots["mp_rainncv"],
        sr=slots["mp_sr"], snownc=slots["mp_snownc"],
        snowncv=slots["mp_snowncv"], graupelnc=slots["mp_graupelnc"],
        graupelncv=slots["mp_graupelncv"], hailnc=slots["mp_hailnc"],
        hailncv=slots["mp_hailncv"])


def reflectivity(state, *, temperature=None, pressure=None, theta=None,
                 pii=None, cfg=None):
    """10 cm reflectivity (dBZ) from NTU's own predicted distributions.

    WOOF's diagnostic: before v4.8.1 WRF's NTU arm writes no REFL_10CM (at
    ``wrf_481`` a history step takes MP_NTU's own DBZM instead, see
    :func:`apply`; this operator remains for the other readers).  Each category's
    gamma distribution is rebuilt by the scheme's own SOLVE_AFA* routines on
    copies of the moments and contributes its Rayleigh sixth moment; frozen
    categories carry the ice dielectric factor and their predicted density.
    Returns the state's ``refl_10cm`` scratch slot.
    """
    import cupy as cp
    from woof.core import constants as c
    from woof.core.state import DTYPE
    nz, ny, nx = state.p.shape
    if theta is None or pii is None:
        thb = state.thb if state.thb.ndim == 3 else state.thb[:, None, None]
        theta = state.scratch((nz, ny, nx), "ntu_theta")
        pii = state.scratch((nz, ny, nx), "ntu_pii")
        theta[...] = state.total_theta() if getattr(state, "use_theta_m", 0) else thb + state.thp
        pii[...] = cp.power(state.p / DTYPE(c.P0), DTYPE(c.RCP))
    refl = state.scratch((nz, ny, nx), "refl_10cm")
    arrays = {"theta": theta, "p": state.p, "dz": theta, "pii": pii,
              "w": state.w, "rho_dry": theta}  # dz and rho_dry are not read
    for name in ("qv", "qc", "qr") + NTU_SPECIES:
        arrays[name] = getattr(state, name)
    table = _ptr_table([arrays[name] for name in _FIELD3])
    ccnty = ccnty_of(cfg) if cfg is not None else CCNTY_DEFAULT
    ac = aero_constants(cp.cuda.Device().id, ccnty)
    ncell = nz * ny * nx
    _kernel("ntu_refl_kernel", kmax_for(nz), version_of(cfg))(
        ((ncell + 127) // 128,), (128,), (ac, table, np.int64(ncell), refl))
    return refl


def init_state(state, cfg, *, restart: bool) -> dict:
    """NTU_INIT for a domain: the scheme's own aerosol climatology
    (AERO_CONST + INIT_AEROSOL) on a cold start, nothing on a restart."""
    import cupy as cp
    if restart:
        return {"ntu_aerosol": "restart: carried fields kept (WRF skips "
                               "INIT_AEROSOL when restart)"}
    nz, ny, nx = state.p.shape
    phb = state.phb if state.phb.ndim == 3 else cp.broadcast_to(
        state.phb[:, None, None], (nz + 1, ny, nx))
    phb = cp.ascontiguousarray(phb)
    alt = state.alt
    zeros = cp.zeros((nz, ny, nx), dtype=cp.float32)
    launch_init(phb, cp.ascontiguousarray(state.php), state.p, zeros,
                alt, state.qv, [getattr(state, n) for n in NTU_AEROSOL],
                ccnty=ccnty_of(cfg), restart=False, version=version_of(cfg))
    return {"ntu_aerosol": f"INIT_AEROSOL climatology, ccnty={ccnty_of(cfg)}"}


def frame_module():
    """Measure the widest admitted depth image, including the staged driver.

    Production selects 64, 128 or 256 levels. The current-platform depth
    sweep reads 2344, 4648 and 9256 bytes in both modes on sm_120. Measuring
    the deepest tier avoids recording only the inactive column wrapper.
    """
    import cupy as cp
    kmax = KMAX_TIERS[-1]
    return _module(cp.cuda.Device().id, kmax), module_source(kmax)


__all__ = ["NTU_SCALARS", "NTU_SPECIES", "NTU_MASS_SPECIES",
           "NTU_SCALAR_ATTRS", "NTU_AEROSOL", "KMAX_TIERS",
           "VERTICAL_LEVEL_BOUNDS", "CCNTY_DEFAULT", "kmax_for",
           "launch", "launch_init", "aero_constants", "module_source",
           "apply", "init_state", "reflectivity", "PRECIPITATION_SLOTS",
           "PREP_SLOTS"]
