# WOOF-OPTIN: wrfchem_pnnl
"""MOSAIC v1's box, WRF v4.8.1 ``mosaic`` (chem/module_mosaic_therm.F), on device.

``launch_box`` runs ``mosaic(k, m, dtchem, vbs_nbin)`` once per box, one thread each, as ``aerchemistry``
calls it: MESA's phase state and ASTEM's gas-particle mass transfer for every section, the secondary organic
partitioning, the dry and wet properties.  It is graded word for word against the gfortran -O0 oracle
(oracle/mosaic, tests/test_wrfchem_pnnl_mosaic_parity.py) on CUDA and Metal.  The kernel is
tools/transcribe_mosaic.py's translation (tools/chem_f2cu); nothing in it needs your own WRF tree.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from ._compile import raw_module

KERNEL = Path(__file__).resolve().parent / "mosaic.cu"
_DEPS = ("glibc_flt32.cuh", "glibc_flt64.cuh", "f64cr.cuh")
_MODULES: dict = {}
#: boxes per launch: each holds a MosaicModule (about 180 kB) in a device buffer
CHUNK = 2048


def _source() -> str:
    kernels = Path(__import__("woof.core.kernels", fromlist=["x"]).__file__).parent
    return "\n".join((kernels / dep).read_text(encoding="utf-8") for dep in _DEPS) + "\n" + \
        KERNEL.read_text(encoding="utf-8")


#: NVRTC options: unfused, IEEE subnormals kept (the oracle's gfortran -O0 flushes nothing)
OPTIONS = ("--fmad=false", "--ftz=false")


def _module():
    """The kernel module.  CUDA: a cubin NVRTC builds without touching the device (about six minutes, once:
    cached by source, options and architecture, so a build may run before the GPU is taken); Metal and the host
    backend: the facade's RawModule."""
    if "m" not in _MODULES:
        import cupy as cp
        from woof import backend
        if backend.active() != "cuda":
            _MODULES["m"] = raw_module(_source(), OPTIONS[:1])
        else:
            from woof.backend import compilation_target
            mod = cp.cuda.function.Module()
            mod.load(compiled(compilation_target(cp.cuda.Device().id, xp=cp)).read_bytes())
            _MODULES["m"] = mod
    return _MODULES["m"]


def compiled(arch: str) -> Path:
    """The cached sm_``arch`` cubin, built now if absent: NVRTC only, no CUDA runtime or device."""
    import hashlib
    import os
    import threading
    from cupy.cuda import nvrtc
    source = _source()
    key = hashlib.sha256((repr((OPTIONS, str(arch))) + source).encode()).hexdigest()
    directory = Path(os.environ.get("CUPY_CACHE_DIR", Path.home() / ".cupy/kernel_cache")) / "wrfchem-pnnl-mosaic"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / (key + ".cubin")
    if not path.exists():
        prog = nvrtc.createProgram(source, "mosaic.cu", [], [])
        try:
            try:
                nvrtc.compileProgram(prog, [*OPTIONS, f"--gpu-architecture=sm_{arch}"])
            except nvrtc.NVRTCError as error:
                raise RuntimeError(f"NVRTC: {error}\n{nvrtc.getProgramLog(prog)}") from None
            binary = nvrtc.getCUBIN(prog)
        finally:
            nvrtc.destroyProgram(prog)
        temporary = path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
        temporary.write_bytes(binary)
        temporary.replace(path)
    return path


def setup_counts() -> tuple[int, int, int]:
    """(ints, floats, doubles) the kernel's setup takes (transcribe_mosaic.setup_fields)."""
    text = KERNEL.read_text(encoding="utf-8")
    return tuple(int(re.search(rf"#define MO_SETUP_{k} (\d+)", text).group(1)) for k in ("NI", "NF", "ND"))


def module_bytes() -> int:
    """sizeof(MosaicModule): its members in order, C's natural alignment."""
    text = KERNEL.read_text(encoding="utf-8")
    body = text[text.index("struct MosaicModule {") + len("struct MosaicModule {"):]
    body = body[:body.index("};")]
    size, align = 0, 4
    for line in body.strip().splitlines():
        m = re.match(r"\s*(int|float|double|bool) (\w+)(?:\[(\d+)\])?;", line)
        if not m:
            raise ValueError(f"MosaicModule member {line!r}")
        width = {"int": 4, "float": 4, "double": 8, "bool": 1}[m.group(1)]
        align = max(align, width)
        size = (size + width - 1) // width * width + width * int(m.group(3) or 1)
    return (size + align - 1) // align * align


def launch_box(setup_i, setup_f, rsub, clm, dtchem: float, *, vbs_nbin: int = 0, state=None,
               return_state: bool = False):
    """``mosaic`` on every box.

    ``setup_i``/``setup_f``: the setup fields (the oracle's setup_i/setup_f), the same for every box.
    ``rsub``: (nbox, nl) float32, rsub(1:nl, k, m) of each box; ``clm``: (nbox, 3) cairclm, ptotclm,
    relhumclm.  Returns (rsub after the box, istat_mosaic_fe1 (nbox,), the first fatal's source line (nbox,),
    0 = none), and the module-state buffer when ``return_state``.

    Every box starts from gfortran's static module data, as WRF's first box does.  WRF's column loop instead
    hands each box the module variables the box before it left, and one of them is read stale:
    ``equilibrium`` partitions the organics over every section with ``kg``, the mass-transfer coefficients,
    which ``aerosolmtc`` sets only for sections holding aerosol and ``initialize_mosaic_variables`` zeroes only
    for the inorganic gases.  A box with an empty section can therefore differ from WRF's in the words that
    partitioning touches, by what the previous box left.  ``state`` (a buffer this function returned, one box
    per call) replays that order instead: each box keeps what the one before it left."""
    import cupy as cp
    ni, nf, nd = setup_counts()
    si = np.ascontiguousarray(setup_i, np.int32).ravel()
    sf = np.ascontiguousarray(setup_f, np.float32).ravel()
    if si.size != ni or sf.size != nf or nd:
        raise ValueError(f"setup takes {ni} ints and {nf} floats, given {si.size} and {sf.size}")
    rsub = np.ascontiguousarray(rsub, np.float32)
    nbox, nl = rsub.shape
    if nl > 1200:
        raise ValueError("rsub holds at most l2maxd = 1200 species")
    clm = np.ascontiguousarray(clm, np.float32).reshape(nbox, 3)
    if nbox == 0:
        return (rsub.copy(), np.zeros(0, np.int32), np.zeros(0, np.int32)) + ((state,) if return_state else ())
    d_si, d_sf, d_sd = cp.asarray(si), cp.asarray(sf), cp.zeros(1, cp.float64)
    d_rsub, d_clm = cp.asarray(rsub.ravel()), cp.asarray(clm.ravel())
    status = cp.zeros(2 * nbox, cp.int32)
    chunk = min(CHUNK, nbox)
    if state is not None and nbox != 1:
        raise ValueError("state replays WRF's column order: one box per call")
    # margin over the computed size
    mods = cp.zeros(chunk * (module_bytes() + 256) // 4, cp.int32) if state is None else state
    fn = _module().get_function("wrfchem_pnnl_mosaic_box")
    block = 32
    for offset in range(0, nbox, chunk):
        ipar = cp.asarray(np.array([vbs_nbin, nl, nbox, offset, int(state is not None)], np.int32))
        n = min(chunk, nbox - offset)
        fn(((n + block - 1) // block,), (block,),
           (mods, d_si, d_sf, d_sd, d_rsub, d_clm, ipar, np.float32(dtchem), status))
    st = cp.asnumpy(status).reshape(nbox, 2)
    out = cp.asnumpy(d_rsub).reshape(nbox, nl), st[:, 0], st[:, 1]
    return (*out, mods) if return_state else out
