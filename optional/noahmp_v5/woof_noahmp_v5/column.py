# WOOF-OPTIN: noahmp-v5
"""The translated Noah-MP v5.0 driver step on the GPU: CUDA through NVRTC, Metal through woof's translator.

UCAR's Noah-MP terms govern this module (../LICENSE), not the Apache License 2.0.

One step is MPAS's NoahmpDriverMain: its prologue on one thread, then every column on its own thread with its
own noahmp_type and its own copy of NoahmpIO's scalars (the step's loop scratch: i, j, ice).  The state is a
NoahmpIO: scalars in ``NoahmpIOScalars``, arrays as words in three arenas (binary32, int32, binary64) with a
descriptor table (``NMPIO_`` ids), the layout kernels/noahmp_v5.cuh declares.
"""
from __future__ import annotations

import ctypes
import re
from functools import lru_cache
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
KERNELS = HERE / "kernels"
GENERATED = KERNELS / "noahmp_v5.cuh"
#: the translation of each upstream tree (tools/translate.py --tree): MPAS v8.4.2's, and the RRFSx fork's where its
#: physics_noahmp or glue differs in words (rrfs_noahmp.py says which fork commit runs which)
HEADERS = {"mpas-v842": GENERATED, "rrfs-1d6e370e": KERNELS / "noahmp_v5_rrfs_1d6e370e.cuh",
           # MPAS v8.4.2's physics_noahmp built with -DWRF_HYDRO (tools/translate.py --wrf-hydro): the WRF-Hydro
           # exchange planes in NoahmpIO (noahmp_v842's --wrf-hydro coupling)
           "mpas-v842-wrf-hydro": KERNELS / "noahmp_v5_wrf_hydro.cuh"}
#: woof's shared math headers, in the order they depend on each other
SHARED_HEADERS = ("glibc_flt32.cuh", "glibc_trig_flt32.cuh", "glibc_flt64.cuh", "sfire_libm.cuh", "corem_log10f.cuh")
CUDA_OPTIONS = ("--std=c++17", "--fmad=false", "--prec-div=true", "--prec-sqrt=true", "--ftz=false")
#: NoahmpIO scalars each column writes for itself (MPAS's loop scratch); a step does not return them
COLUMN_SCRATCH = ("i", "j", "ice")

KERNEL_WRAPPERS = r"""
extern "C" __global__ void nmp_v5_prologue(NoahmpIOScalars* sc, const NmpDesc* desc, float* f, int* ia, double* da)
{
  if (blockIdx.x * blockDim.x + threadIdx.x != 0) return;
  NoahmpIOType io;
  io.s = *sc; io._f = f; io._i = ia; io._d = da; io._desc = desc;
  nmp_noahmpdriverprologue(io);
  *sc = io.s;
}

extern "C" __global__ void nmp_v5_columns(const NoahmpIOScalars* sc, const NmpDesc* desc, float* f, int* ia,
                                          double* da, int ncol, int* stops)
{
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= ncol) return;
  NoahmpIOType io;
  io.s = *sc; io._f = f; io._i = ia; io._d = da; io._desc = desc;
  NoahmpType noahmp;
  nmp_v5_zero(noahmp);
  nmp_noahmpdrivercolumn(io, noahmp, io.s.its + k);
  stops[k] = noahmp.nmp_stop;
}
"""


def _shared(name: str) -> str:
    import woof
    return (Path(woof.__file__).resolve().parent / "core" / "kernels" / name).read_text()


#: Correct-mode text of the translation, as woof.hex.mpasphys.driver_v842.correct_source rows (finding: (exact text,
#: corrected text, count)).  Exact mode compiles the generated header byte for byte; a run whose correct mode applies a
#: finding below (the suite route's settle_corrections, the slot declaring it) compiles its rows substituted.  The
#: rows hold in each translation (column.HEADERS): v8.4.2's, its -DWRF_HYDRO build's and the RRFSx fork's.
#:
#: OB6: RunoffSurfaceDynamicVic (iopt_runsrf = 8, RunoffSurfaceDynamicVicMod.F90:155-158 and 232-235) reads DepthYTmp
#: before setting it.  On both branches where the inflow exceeds the point infiltration capacity
#: (InfilSfcMax*TimeStep < WaterInSoilSfc), ``call RunoffSatExcessDynamicVic(..., DepthYTmp, RunoffSatExcTmp)`` runs
#: first and ``RunoffSatExcTmp + InfilSfcMax*TimeStep <= WaterInSoilSfc`` then picks iteration 2 (infiltration at
#: capacity) or iteration 3.  gfortran leaves whatever its frame word holds there (exact mode: tools/translate.py
#: DYNAMIC_VIC_WORD): +0 on SoilWaterMain's first call, the previous call's value on the first substep, and a NaN from
#: SoilMoistureSolver's spill on every later one, which always sends the branch to iteration 3.  +0 would make the
#: call meaningless too: RunoffSatExcess(0) is 0 for every column (WaterTableDepth = WaterDepthInit), so the test
#: would always pass and iteration 3 could never be reached.  Correct mode sets DepthYTmp, before each of the two
#: calls, to the largest depth the step admits, min(WaterDepthMax - WaterDepthInit, WaterInSoilSfc): the depth that
#: fills the top layers to saturation, capped at the inflow (the routine's own range for DepthYTmp, which every
#: iteration clamps to [0, WaterInSoilSfc]).  Where the inflow can saturate the top layers (WaterInSoilSfc +
#: WaterDepthInit > WaterDepthMax) this is WaterDepthMax - WaterDepthInit, the value the sibling branch sets before
#: its identical call (:129-131); the nested test that follows (:159, WaterDepthMax - WaterDepthInit -
#: RunoffSatExcTmp - InfilSfcMax*TimeStep <= 0: saturate the whole layer) is that branch's TmpVar1 test (:132-134) at
#: InfilSfcMax, and only reads as one with this DepthYTmp.  RunoffSatExcess grows with DepthYTmp, so at the largest
#: admissible depth the test asks whether infiltration capacity binds for every depth the step can reach.  The
#: declaration's frame word is replaced by 0 as well, so no word of the routine depends on the frame (nothing reads
#: it: every path sets DepthYTmp before its first read).
#:
#: RP11: RunoffInfilExcessDynamicVic (RunoffSurfaceExcessDynamicVicMod.F90:77-79), iteration 3's infiltration excess,
#: raises 1 - (WaterInSoilSfc - RunoffSatExcess)/(InfilRateMax*TimeStep) to InfilExpB + 1.  That is VIC's
#: infiltration curve, defined while the inflow left after saturation excess is below the largest point capacity; the
#: iteration reaches depths where it is above (iteration 3 runs only when InfilSfcMax*TimeStep < WaterInSoilSfc), and
#: the base is then negative: powf gives a NaN (glibc's, which exact mode keeps), RunoffInfilExcess stays NaN through
#: its own ``< 0`` guard, so does DepthYTmp, and the routine's ``min(RunoffSurface, SoilSfcInflowMean)`` (gfortran's
#: minss) then turns the NaN into "all inflow runs off".  Measured on x1.2562 128-cell glue cases with OB6 applied:
#: every NaN dynamic VIC produced started here.  Correct mode floors the base at 0, where every point of the cell
#: infiltrates at capacity: RunoffInfilExcess = WaterInSoilSfc - RunoffSatExcess - InfilRateMax*TimeStep, the
#: routine's own other branch (:81), so the curve is continuous at the point it leaves its domain; words where the
#: base is not negative are unchanged.
#:
#: RP12: the same routine's infiltration capacity WaterDepthInit = WaterDepthMax*(1 - (1 - (WaterDepthTop/
#: WaterDepthSatTop)**(1/(1+InfilFacDynVic)))) raises the top layers' relative moisture to a fractional power.  A soil
#: substep can leave the summed top-layer moisture WaterDepthTop negative (a very dry cell under light rain); the base
#: is then negative, powf gives a NaN capacity, and the cell's runoff is NaN.  Correct mode floors the moisture the
#: capacity is computed from at 0 (an empty top layer: WaterDepthInit = 0), the floor the routine itself puts on
#: WaterDepthTop after infiltrating, before it recomputes the capacity there.  WaterDepthTop itself, and so the water
#: the step infiltrates, is untouched; words where it is not negative are unchanged.  The WRF route's FQ31
#: (woof.core.noahmp_kernel_sources.DVIC_TEXT_CORRECTIONS) is the same correction.
TEXT_CORRECTIONS = {
    "RP11": (
        ("  if ((depthytmp >= depthyinit)) {\n"
         "    runoffinfilexcess = NMP_FSUB(NMP_FSUB(waterinsoilsfc, runoffsatexcess), NMP_FMUL(NMP_FMUL(infilratemax, "
         "timestep), NMP_FSUB(1.0f, NMP_POWF(NMP_FSUB(1.0f, NMP_FDIV(NMP_FSUB(waterinsoilsfc, runoffsatexcess), "
         "NMP_FMUL(infilratemax, timestep))), NMP_FADD(infilexpb, 1.0f)))));\n",
         "  if ((depthytmp >= depthyinit)) {\n"
         "    float nmp_capacitybase = NMP_FSUB(1.0f, NMP_FDIV(NMP_FSUB(waterinsoilsfc, runoffsatexcess), "
         "NMP_FMUL(infilratemax, timestep)));\n"
         "    if ((nmp_capacitybase < 0.0f)) {\n"
         "      nmp_capacitybase = 0.0f;\n"
         "    }\n"
         "    runoffinfilexcess = NMP_FSUB(NMP_FSUB(waterinsoilsfc, runoffsatexcess), NMP_FMUL(NMP_FMUL(infilratemax, "
         "timestep), NMP_FSUB(1.0f, NMP_POWF(nmp_capacitybase, NMP_FADD(infilexpb, 1.0f)))));\n", 1),
    ),
    "RP12": (
        ("NMP_POWF(NMP_FDIV(waterdepthtop, waterdepthsattop), ",
         "NMP_POWF(NMP_FDIV(nmp_max_float(waterdepthtop, 0.0f), waterdepthsattop), ", 6),
    ),
    "OB6": (
        ("\n  float depthytmp = depthytmpword;\n", "\n  float depthytmp = 0;\n", 1),
        ("        } else {\n"
         "          runoffsatexctmp = 0.0f;\n"
         "          depthytmpword = depthytmp;\n"
         "          nmp_runoffsatexcessdynamicvic(noahmp, waterdepthinit, waterdepthmax, depthytmp, runoffsatexctmp);\n"
         "          if ((NMP_FADD(runoffsatexctmp, NMP_FMUL(infilsfcmax, timestep)) <= waterinsoilsfc)) {\n",
         "        } else {\n"
         "          depthytmp = NMP_FSUB(waterdepthmax, waterdepthinit);\n"
         "          if ((depthytmp >= waterinsoilsfc)) {\n"
         "            depthytmp = waterinsoilsfc;\n"
         "          }\n"
         "          runoffsatexctmp = 0.0f;\n"
         "          depthytmpword = depthytmp;\n"
         "          nmp_runoffsatexcessdynamicvic(noahmp, waterdepthinit, waterdepthmax, depthytmp, runoffsatexctmp);\n"
         "          if ((NMP_FADD(runoffsatexctmp, NMP_FMUL(infilsfcmax, timestep)) <= waterinsoilsfc)) {\n", 2),
    ),
}


def translation(header: Path = GENERATED, corrections=()) -> str:
    """The generated ``header``'s text, with the rows of each applied finding in ``corrections`` substituted."""
    text = Path(header).read_text()
    applied = sorted(set(corrections) & set(TEXT_CORRECTIONS))
    if set(corrections) - set(TEXT_CORRECTIONS):
        raise ValueError(f"Noah-MP v5.0 has no correct-mode text for {sorted(set(corrections) - set(TEXT_CORRECTIONS))}")
    if not applied:
        return text
    from woof.hex.mpasphys.driver_v842 import correct_source
    return correct_source(text, TEXT_CORRECTIONS, applied, f"Noah-MP v5.0 ({Path(header).name})")


def unit_source(extra: str = "", header: Path = GENERATED, corrections=()) -> str:
    """The translation unit: woof's math headers, the generated ``header`` (with ``corrections``' text), its kernels
    and ``extra`` kernels."""
    parts = [_shared(name) for name in SHARED_HEADERS]
    parts.append((KERNELS / "noahmp_v5_math_device.cuh").read_text())
    generated = translation(header, corrections)
    parts.append(generated)
    parts.append(zero_function(generated))
    parts.append(KERNEL_WRAPPERS)
    parts.append(extra)
    return "\n".join(parts)


def zero_function(generated: str) -> str:
    """A device routine that zeroes a NoahmpType word by word (no memset on Metal)."""
    return ("__device__ static void nmp_v5_zero(NoahmpType& t) {\n"
            "  int* w = reinterpret_cast<int*>(&t);\n"
            "  for (unsigned k = 0; k < sizeof(NoahmpType) / 4; ++k) w[k] = 0;\n}\n")


@lru_cache(maxsize=None)
def module(device: int = 0, extra: str = "", header: Path = GENERATED, corrections: tuple = ()):
    import cupy as cp
    from woof import backend
    from woof.hex import numerics
    options = numerics.options(CUDA_OPTIONS, keep_ftz=True)
    source = unit_source(extra, header, corrections)
    if backend.active() in ("mlx", "host"):
        # Metal: woof's translator; host (WOOF_BACKEND=host): the host C++ compiler, through the facade's RawModule
        return cp.RawModule(code=source, options=options)
    from woof.backend import compilation_target
    with cp.cuda.Device(device):
        path = compiled(compilation_target(device, xp=cp), extra, header, corrections)
        mod = cp.cuda.function.Module()
        mod.load(path.read_bytes())
        return mod


def compiled(arch: str, extra: str = "", header: Path = GENERATED, corrections: tuple = ()) -> Path:
    """The cached device image for ``arch`` (e.g. '86'), compiled now if absent; NVRTC alone, no device."""
    import hashlib
    import os
    import threading
    from cupy.cuda import compiler
    from woof.hex import numerics
    from woof.hex.cuda_backend.aot import cache_identity
    options = numerics.options(CUDA_OPTIONS, keep_ftz=True)
    source = unit_source(extra, header, corrections)
    key = hashlib.sha256((repr((options, str(arch), cache_identity())) + source).encode()).hexdigest()
    directory = Path(os.environ.get("CUPY_CACHE_DIR", Path.home() / ".cupy/kernel_cache")) / "hex-noahmp-v5"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / (key + ".cubin")
    if not path.exists():
        # RawModule's cache compiler appends --ftz=true; NVRTC is called with the complete options instead, through
        # its program API: cupy's compile_using_nvrtc asks the runtime for the current device, which a build
        # outside a GPU job must not touch
        binary = _nvrtc_cubin(source, options, str(arch))
        temporary = path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
        temporary.write_bytes(binary)
        temporary.replace(path)
    return path


def _nvrtc_cubin(source: str, options, arch: str) -> bytes:
    """NVRTC alone (no CUDA runtime, no device): the unit's cubin for sm_``arch``."""
    from cupy.cuda import nvrtc
    from cupy.cuda import compiler
    includes = [f"-I{p}" for p in compiler._get_cupy_include_paths()] if hasattr(compiler, "_get_cupy_include_paths") \
        else []
    try:
        from cupy._environment import get_cuda_path
        cuda = get_cuda_path()
        if cuda:
            includes.append(f"-I{Path(cuda) / 'include'}")
    except Exception:  # noqa: BLE001 - the unit's one include (stdint.h) is NVRTC's own builtin on recent NVRTC
        pass
    prog = nvrtc.createProgram(source, "noahmp_v5.cu", [], [])
    try:
        try:
            nvrtc.compileProgram(prog, [*options, f"--gpu-architecture=sm_{arch}", *includes])
        except nvrtc.NVRTCError as error:
            raise RuntimeError(f"NVRTC: {error}\n{nvrtc.getProgramLog(prog)}") from None
        return nvrtc.getCUBIN(prog)
    finally:
        nvrtc.destroyProgram(prog)


class Layout:
    """The NoahmpIO layout of the generated header: scalar offsets in NoahmpIOScalars and the NMPIO_ ids."""

    def __init__(self, text: str | None = None):
        text = GENERATED.read_text() if text is None else text
        enum = text[text.index("enum NmpIOArray {"):]
        self.ids = {m.group(1): int(m.group(2)) for m in re.finditer(r"NMPIO_(\w+) = (\d+),", enum)}
        self.count = int(re.search(r"NMPIO_COUNT = (\d+)", enum).group(1))
        body = text[text.index("struct NoahmpIOScalars {") + len("struct NoahmpIOScalars {"):]
        body = body[:body.index("};")]
        self.scalars = []     # (name, ctype, count)
        for line in body.strip().splitlines():
            m = re.match(r"\s*(int|float|double|char) (\w+)(?:\[(\d+)\])?;", line)
            if not m:
                raise ValueError(f"NoahmpIOScalars member {line!r}")
            self.scalars.append((m.group(2).rstrip("_") if m.group(2).endswith("_") else m.group(2),
                                 m.group(1), int(m.group(3) or 1)))
        size, self.offsets = 0, {}
        for name, ctype, count in self.scalars:
            width = {"int": 4, "float": 4, "double": 8, "char": 1}[ctype]
            size = (size + width - 1) // width * width      # C's natural alignment
            self.offsets[name] = (size, ctype, count)
            size += width * count
        self.size = (size + 7) // 8 * 8 if any(c == "double" for _, c, _ in self.scalars) else (size + 3) // 4 * 4


def step(state: dict, *, device: int = 0, block: int = 64) -> dict:
    """One NoahmpDriverMain on ``state`` (dump.py members: name -> Member), returning the new state."""
    import cupy as cp
    lay = Layout()
    scalars = bytearray(lay.size)
    for name, (offset, ctype, count) in lay.offsets.items():
        m = state.get(name)
        if m is None:
            continue
        if ctype == "char":
            raw = m.value if isinstance(m.value, bytes) else bytes(m.value)
            scalars[offset:offset + count] = raw[:count].ljust(count, b" ")
        else:
            dt = {"int": np.int32, "float": np.float32, "double": np.float64}[ctype]
            scalars[offset:offset + np.dtype(dt).itemsize] = np.asarray(m.value, dtype=dt).tobytes()
    desc = np.zeros((lay.count, 7), dtype=np.int32)
    arenas = {"f": [], "i": [], "d": []}
    sizes = {"f": 0, "i": 0, "d": 0}
    present = {}
    for name, ident in lay.ids.items():
        m = state.get(name)
        if m is None:
            continue
        a = np.asarray(m.value)
        which = {1: "f", 2: "d", 0: "i", 3: "i"}[m.kind]
        dt = {"f": np.float32, "d": np.float64, "i": np.int32}[which]
        flat = np.ascontiguousarray(a.astype(dt).ravel(order="F"))
        desc[ident, 0] = sizes[which]
        rank = a.ndim
        desc[ident, 1:4] = (list(m.lb) + [1, 1, 1])[:3]
        desc[ident, 4:7] = (list(a.shape) + [1, 1, 1])[:3]
        arenas[which].append(flat)
        sizes[which] += flat.size
        present[name] = (which, int(desc[ident, 0]), a.shape, rank)
    dev = {k: cp.asarray(np.concatenate(v) if v else np.zeros(1, {"f": np.float32, "d": np.float64,
                                                                    "i": np.int32}[k])) for k, v in arenas.items()}
    d_sc = cp.asarray(np.frombuffer(bytes(scalars), dtype=np.uint8))
    d_desc = cp.asarray(desc)
    mod = module(device)
    its = int(state["its"].value)
    ncol = int(state["ite"].value) - its + 1
    if ncol <= 0:
        raise ValueError(f"NoahmpIO its {its} ite {int(state['ite'].value)}: no columns")
    stops = cp.zeros(ncol, dtype=cp.int32)
    mod.get_function("nmp_v5_prologue")((1,), (1,), (d_sc, d_desc, dev["f"], dev["i"], dev["d"]))
    mod.get_function("nmp_v5_columns")(((ncol + block - 1) // block,), (block,),
                                       (d_sc, d_desc, dev["f"], dev["i"], dev["d"], np.int32(ncol), stops))
    host = {k: cp.asnumpy(v) for k, v in dev.items()}
    sc = cp.asnumpy(d_sc).tobytes()
    out = {}
    import copy
    for name, m in state.items():
        m2 = copy.copy(m)
        if name in present:
            which, off, shape, rank = present[name]
            count = int(np.prod(shape)) if rank else 1
            words = host[which][off:off + count]
            dt = {1: np.float32, 2: np.float64, 0: np.int32, 3: np.int32}[m.kind]
            m2.value = words.astype(dt).reshape(shape, order="F") if rank else words.astype(dt)[0]
        elif name in lay.offsets and name not in COLUMN_SCRATCH:
            offset, ctype, count = lay.offsets[name]
            if ctype == "char":
                m2.value = sc[offset:offset + count]
            else:
                dt = {"int": np.int32, "float": np.float32, "double": np.float64}[ctype]
                m2.value = np.frombuffer(sc, dtype=dt, count=1, offset=offset)[0]
        out[name] = m2
    out["__stops__"] = cp.asnumpy(stops)
    return out
