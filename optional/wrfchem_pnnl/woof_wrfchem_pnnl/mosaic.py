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
#: the column step (aerchemistry, move_sections, newnuc, coag): tools/transcribe_mosaic_column.py
COLUMN_KERNEL = Path(__file__).resolve().parent / "mosaic_column.cu"
_DEPS = ("glibc_flt32.cuh", "glibc_flt64.cuh", "f64cr.cuh")
_MODULES: dict = {}
#: boxes per launch: each holds a MosaicModule (about 180 kB) in a device buffer
CHUNK = 2048


#: the driver layer's sea salt and dust code takes binary32 log10 too (glibc's log10f words)
_DEPS_EXTRA = {"mosaic_driver.cu": ("log10_flt32.cuh",), "cbmz.cu": ("log10_flt32.cuh",),
               "mosaic_cloudchem.cu": ("log10_flt32.cuh",), "mosaic_optics.cu": ("log10_flt32.cuh",)}


def _source(kernel: Path = KERNEL) -> str:
    kernels = Path(__import__("woof.core.kernels", fromlist=["x"]).__file__).parent
    deps = _DEPS + _DEPS_EXTRA.get(kernel.name, ())
    return "\n".join((kernels / dep).read_text(encoding="utf-8") for dep in deps) + "\n" + \
        kernel.read_text(encoding="utf-8")


#: NVRTC options: unfused, IEEE subnormals kept (the oracle's gfortran -O0 flushes nothing)
OPTIONS = ("--fmad=false", "--ftz=false")


def _module(kernel: Path = KERNEL):
    """The kernel module.  CUDA: a cubin NVRTC builds without touching the device (about six minutes, once:
    cached by source, options and architecture, so a build may run before the GPU is taken); Metal and the host
    backend: the facade's RawModule."""
    if kernel.name not in _MODULES:
        import cupy as cp
        from woof import backend
        if backend.active() != "cuda":
            _MODULES[kernel.name] = raw_module(_source(kernel), OPTIONS[:1])
        else:
            from woof.backend import compilation_target
            mod = cp.cuda.function.Module()
            mod.load(compiled(compilation_target(cp.cuda.Device().id, xp=cp), kernel).read_bytes())
            _MODULES[kernel.name] = mod
    return _MODULES[kernel.name]


def compiled(arch: str, kernel: Path = KERNEL) -> Path:
    """The cached sm_``arch`` cubin, built now if absent: NVRTC only, no CUDA runtime or device."""
    import hashlib
    import os
    import threading
    from cupy.cuda import nvrtc
    source = _source(kernel)
    key = hashlib.sha256((repr((OPTIONS, str(arch))) + source).encode()).hexdigest()
    directory = Path(os.environ.get("CUPY_CACHE_DIR", Path.home() / ".cupy/kernel_cache")) / "wrfchem-pnnl-mosaic"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / (key + ".cubin")
    if not path.exists():
        prog = nvrtc.createProgram(source, kernel.name, [], [])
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


def setup_counts(kernel: Path = KERNEL) -> tuple[int, int, int]:
    """(ints, floats, doubles) the kernel's setup takes (transcribe_mosaic.setup_fields)."""
    text = kernel.read_text(encoding="utf-8")
    return tuple(int(re.search(rf"#define MO_SETUP_{k} (\d+)", text).group(1)) for k in ("NI", "NF", "ND"))


def module_bytes(kernel: Path = KERNEL) -> int:
    """sizeof the unit's module struct (MosaicModule, CbmzModule): its members in order, C's natural alignment."""
    return _layout(kernel)[0]


def module_members(kernel: Path = KERNEL) -> dict:
    """``{member: (byte offset, dtype, count)}`` of the unit's module struct (the layout :func:`module_bytes` sizes)."""
    return _layout(kernel)[1]


def _layout(kernel):
    text = kernel.read_text(encoding="utf-8")
    members = {}
    head = re.search(r"struct \w+Module \{", text)      # MosaicModule, CbmzModule
    body = text[head.end():]
    body = body[:body.index("};")]
    size, align = 0, 4
    for line in body.strip().splitlines():
        pointers = re.match(r"\s*(?:int|float|double) \*\w+(?:, \*\w+)*;", line)
        if pointers:      # the workspace stack pointers: 8 bytes each
            for _ in range(line.split("//")[0].count("*")):
                size = (size + 7) // 8 * 8 + 8
            align = 8
            continue
        m = re.match(r"\s*(int|float|double|bool) (\w+)(?:\[(\d+)\])?;", line)
        if not m:
            raise ValueError(f"MosaicModule member {line!r}")
        width = {"int": 4, "float": 4, "double": 8, "bool": 1}[m.group(1)]
        align = max(align, width)
        offset = (size + width - 1) // width * width
        count = int(m.group(3) or 1)
        members[m.group(2)] = (offset, {"int": "<i4", "float": "<f4", "double": "<f8", "bool": "u1"}[m.group(1)], count)
        size = offset + width * count
    return (size + align - 1) // align * align, members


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


#: columns per launch: each holds a MosaicModule (about 0.5 MB with its 100 levels) and its scratch
COLUMN_CHUNK = 256
#: mosaic_column.cu's MO_COLUMN_WS: rsub0 (256 species x 100 levels) and the four pH columns
_COLUMN_WS = 256 * 100 + 4 * 100


def launch_column(setup_i, setup_f, rsub, clm, dtchem: float, *, vbs_nbin: int = 0, do_ph: int = 0):
    """MOSAIC's column step on every column, as ``mosaic_aerchem_driver`` runs it for one (i, j) between its two
    ``mapaer_tofrom_host`` calls: ``aerchemistry`` (``mosaic`` and ``move_sections`` on each level, bottom up,
    the module state carried from level to level as WRF carries it), ``mosaic_newnuc_1clm``, then
    ``mosaic_coag_1clm``.

    ``setup_i``/``setup_f``: the setup fields (the column oracle's), the same for every column.  ``rsub``:
    (ncol, nk, nl) float32, rsub(1:nl, k, 1) for levels 1..nk (nl <= 256, nk <= 100); ``clm``: (ncol, nk, 3)
    cairclm, ptotclm, relhumclm.  Each column starts from gfortran's static module data, as WRF's first column of
    a step does (the kg that equilibrium reads for an empty section is the previous level's within the column,
    as in WRF, but never another column's).  Returns (rsub after the step, status (ncol, 3): newnuc's istat,
    coag's istat, the first fatal's source line or 0)."""
    import cupy as cp
    ni, nf, nd = setup_counts(COLUMN_KERNEL)
    si = np.ascontiguousarray(setup_i, np.int32).ravel()
    sf = np.ascontiguousarray(setup_f, np.float32).ravel()
    if si.size != ni or sf.size != nf or nd:
        raise ValueError(f"setup takes {ni} ints and {nf} floats, given {si.size} and {sf.size}")
    rsub = np.ascontiguousarray(rsub, np.float32)
    ncol, nk, nl = rsub.shape
    if nl > 256 or nk > 100:
        raise ValueError("the column holds at most 256 species and 100 levels")
    clm = np.ascontiguousarray(clm, np.float32).reshape(ncol, nk, 3)
    if ncol == 0:
        return rsub.copy(), np.zeros((0, 3), np.int32)
    d_si, d_sf, d_sd = cp.asarray(si), cp.asarray(sf), cp.zeros(1, cp.float64)
    d_rsub, d_clm = cp.asarray(rsub.ravel()), cp.asarray(clm.ravel())
    status = cp.zeros(3 * ncol, cp.int32)
    chunk = min(COLUMN_CHUNK, ncol)
    mods = cp.zeros(chunk * (module_bytes(COLUMN_KERNEL) + 256) // 4, cp.int32)
    ws = cp.zeros(chunk * _COLUMN_WS, cp.float32)
    fn = _module(COLUMN_KERNEL).get_function("wrfchem_pnnl_mosaic_column")
    block = 32
    for offset in range(0, ncol, chunk):
        ipar = cp.asarray(np.array([vbs_nbin, nl, nk, ncol, offset, do_ph], np.int32))
        n = min(chunk, ncol - offset)
        fn(((n + block - 1) // block,), (block,),
           (mods, d_si, d_sf, d_sd, d_rsub, d_clm, ws, ipar, np.float32(dtchem), status))
    return cp.asnumpy(d_rsub).reshape(ncol, nk, nl), cp.asnumpy(status).reshape(ncol, 3)


#: the driver layer (set-up, chem <-> rsub, the aerosol step, dry deposition, emissions):
#: tools/transcribe_mosaic_driver.py
DRIVER_KERNEL = Path(__file__).resolve().parent / "mosaic_driver.cu"
#: the driver layer plus MOSAIC's cloud chemistry (chem_opt 9): tools/transcribe_mosaic_cloudchem.py
CLOUDCHEM_KERNEL = Path(__file__).resolve().parent / "mosaic_cloudchem.cu"
#: the driver layer plus the sectional aerosol optics (aer_op_opt 3-5): tools/transcribe_mosaic_optics.py
OPTICS_KERNEL = Path(__file__).resolve().parent / "mosaic_optics.cu"
#: per-thread workspace of mosaic_driver.cu (MO_WS_F, MO_WS_D, MO_WS_I)
_WS = (65536, 8192, 8192)
#: ... and of the units whose own differs (PFCNPARTICLE's ACAP(500000) and DMIESS' W(3,9000), COMPLEX*16: 8.5 MB a
#: thread, so that unit runs fewer columns per launch)
_WS_OF = {"mosaic_optics.cu": (65536, 1064960, 8192)}
_CHUNK_OF = {"mosaic_optics.cu": 32}
DRIVER_CHUNK = 128


def runtime_names(kernel: Path = DRIVER_KERNEL) -> list[str]:
    """The names ``setup`` takes values for, in order: the Registry's species indices (``p_*``) and counts and the
    namelist keys MOSAIC reads (``cfg_*``) -- oracle/mosaic_driver/runtime_names.txt, or
    oracle/mosaic_cloudchem/runtime_names.txt for the cloud-chemistry unit."""
    oracle = {CLOUDCHEM_KERNEL.name: "mosaic_cloudchem", OPTICS_KERNEL.name: "mosaic_optics"}.get(kernel.name,
                                                                                                "mosaic_driver")
    path = Path(__file__).resolve().parents[1] / "oracle" / oracle / "runtime_names.txt"
    return path.read_text().split()


def _workspace(n, kernel: Path = DRIVER_KERNEL):
    import cupy as cp
    ws = _WS_OF.get(kernel.name, _WS)
    return (cp.zeros(n * ws[0], cp.float32), cp.zeros(n * ws[1], cp.float64), cp.zeros(n * ws[2], cp.int32))


class Setup:
    """MOSAIC's set-up (WRF's ``init_data_mosaic_asect``) on device, once: ``runtime`` holds a value for every
    ``runtime_names()`` entry.  ``template`` is the module state every column starts from; ``is_aerosol`` the
    chem species MOSAIC carries."""

    def __init__(self, runtime, *, vbs_nbin: int = 0, kernel: Path = DRIVER_KERNEL):
        import cupy as cp
        rt = np.ascontiguousarray(runtime, np.int32).ravel()
        self._runtime = rt
        self.kernel = kernel
        if rt.size != len(runtime_names(kernel)):
            raise ValueError(f"setup takes {len(runtime_names(kernel))} runtime values, given {rt.size}")
        from woof import backend
        self.bytes = module_bytes(kernel) + 256
        # On Metal the set-up runs on the host compiler (the same CUDA source, woof's host facade): Metal's compiler
        # service drops the pipeline of init_data_mosaic_ptr's one 4,000-line routine (XPC_ERROR_CONNECTION_
        # INTERRUPTED).  The template it leaves is plain data, copied to the device as it is.
        xp = cp
        if backend.active() == "mlx":
            import woof.backend.hostfacade as xp
        template = xp.zeros(self.bytes // 4, xp.int32)
        flags = xp.zeros(256, xp.int32)
        status = xp.zeros(1, xp.int32)
        wf, wd, wi = (xp.zeros(n, t) for n, t in zip(_WS_OF.get(kernel.name, _WS),
                                                     (xp.float32, xp.float64, xp.int32)))
        unit = _module(kernel) if xp is cp else xp.RawModule(code=_source(kernel), options=OPTIONS[:1])
        unit.get_function("wrfchem_pnnl_mosaic_init")(
            (1,), (1,), (template, xp.asarray(rt), np.int32(vbs_nbin), flags, wf, wd, wi, status))
        if int(status.get()[0]):
            raise RuntimeError(f"MOSAIC set-up: fatal at line {int(status.get()[0])}")
        self.template = template if xp is cp else cp.asarray(template.get())
        flags = flags.get()
        names = runtime_names(kernel)
        self.num_chem = int(rt[names.index("num_chem")])
        self.num_moist = int(rt[names.index("num_moist")])
        self.vbs_nbin = vbs_nbin
        self.is_aerosol = np.asarray(flags)[:self.num_chem].astype(bool)

    def _run(self, name, ncol, args_of, block=32):
        import cupy as cp
        chunk = min(_CHUNK_OF.get(self.kernel.name, DRIVER_CHUNK), ncol)
        mods = cp.zeros(chunk * self.bytes // 4, cp.int32)
        wf, wd, wi = _workspace(chunk, self.kernel)
        status = cp.zeros(max(ncol, 1), cp.int32)
        fn = _module(self.kernel).get_function(name)
        for offset in range(0, ncol, chunk):
            n = min(chunk, ncol - offset)
            fn(((n + block - 1) // block,), (block,), args_of(offset, mods, wf, wd, wi, status))
        st = cp.asnumpy(status)[:ncol]
        if st.any():
            raise RuntimeError(f"{name}: fatal at line(s) {sorted(set(st[st != 0].tolist()))}")

    def aerchem(self, chem, moist, t_phy, p_phy, rho_phy, dtstep, *, curr_secs=0.0, ktau=1, ktauc=None,
                dtstepc=None):
        """``mosaic_aerchem_driver`` on each column: chem (ncol, num_chem, nk) and moist (ncol, num_moist, nk) in
        WRF's units, t/p/rho (ncol, nk).  Returns (chem after, pH (ncol, 4, nk))."""
        import cupy as cp
        chem = np.ascontiguousarray(chem, np.float32)
        ncol, nc, nk = chem.shape
        d = [cp.asarray(np.ascontiguousarray(a, np.float32).ravel()) for a in (chem, moist, t_phy, p_phy, rho_phy)]
        ph = cp.full(ncol * 4 * nk, -7.0, cp.float32)
        fpar = cp.asarray(np.array([dtstep, dtstep if dtstepc is None else dtstepc], np.float32))
        dpar = cp.asarray(np.array([curr_secs], np.float64))
        args = lambda off, mods, wf, wd, wi, st: (
            mods, self.template, d[0], d[1], d[2], d[3], d[4], ph, wf, wd, wi,
            cp.asarray(np.array([nk, ncol, off, ktau, ktau if ktauc is None else ktauc, self.vbs_nbin], np.int32)),
            fpar, dpar, st)
        self._run("wrfchem_pnnl_mosaic_aerchem", ncol, args)
        return cp.asnumpy(d[0]).reshape(ncol, nc, nk), cp.asnumpy(ph).reshape(ncol, 4, nk)

    def drydep(self, chem, moist, t_phy, p_phy, rho_phy, ust, aer_res, dtstep, *, curr_secs=0.0, ktau=1, gmt=12.0,
               julday=180):
        """``mosaic_drydep_driver`` on each column; ust, aer_res (ncol).  Returns (ddvel (ncol, num_chem), chem)."""
        import cupy as cp
        chem = np.ascontiguousarray(chem, np.float32)
        ncol, nc, nk = chem.shape
        d = [cp.asarray(np.ascontiguousarray(a, np.float32).ravel())
             for a in (chem, moist, t_phy, p_phy, rho_phy, ust, aer_res)]
        ddvel = cp.full(ncol * nc, -7.0, cp.float32)
        fpar = cp.asarray(np.array([dtstep, gmt], np.float32))
        dpar = cp.asarray(np.array([curr_secs], np.float64))
        args = lambda off, mods, wf, wd, wi, st: (
            mods, self.template, d[0], d[1], d[2], d[3], d[4], d[5], d[6], ddvel, wf, wd, wi,
            cp.asarray(np.array([nk, ncol, off, ktau, julday], np.int32)), fpar, dpar, st)
        self._run("wrfchem_pnnl_mosaic_drydep", ncol, args)
        return cp.asnumpy(ddvel).reshape(ncol, nc), cp.asnumpy(d[0]).reshape(ncol, nc, nk)

    def addemiss(self, chem, col, emis_ant, ipar, dtstep, dx, *, ebu=None, smois=None, erod=None):
        """``mosaic_addemiss`` on each column.  col (ncol, 6 + 6 nk): u10, v10, xland, slai, ust, g, then alt, dz8w,
        u_phy, v_phy, rho_phy and a spare row per level; emis_ant (ncol, num_emis_ant, kemit); ipar (ncol-free):
        ktau, biom_active, dust_opt, dust_emiss_active, seasalt_emiss_active, kemit, ivgtyp, isltyp.  Returns (chem
        after, seas_flux (ncol))."""
        import cupy as cp
        chem = np.ascontiguousarray(chem, np.float32)
        ncol, nc, nk = chem.shape
        nsoil = int(self._runtime_value("num_soil_layers"))
        nebu = int(self._runtime_value("num_ebu"))
        ebu = np.zeros((ncol, nebu, nk), np.float32) if ebu is None else ebu
        smois = np.full((ncol, nsoil), 0.2, np.float32) if smois is None else smois
        erod = np.zeros((ncol, 3), np.float32) if erod is None else erod
        d = [cp.asarray(np.ascontiguousarray(a, np.float32).ravel()) for a in (chem, col, emis_ant, ebu, smois, erod)]
        flux = cp.full(ncol, -7.0, cp.float32)
        ktau, biom, dust_opt, dust_act, seas_act, kemit, ivg, isl = (int(x) for x in ipar)
        args = lambda off, mods, wf, wd, wi, st: (
            mods, self.template, d[0], d[1], d[2], d[3], d[4], d[5], flux, wf, wd, wi,
            cp.asarray(np.array([nk, ncol, off, ktau, biom, dust_opt, dust_act, seas_act, kemit, ivg, isl], np.int32)),
            cp.asarray(np.array([dtstep, dx], np.float32)), st)
        self._run("wrfchem_pnnl_mosaic_addemiss", ncol, args)
        return cp.asnumpy(d[0]).reshape(ncol, nc, nk), cp.asnumpy(flux)

    def cloudchem(self, chem, moist, p_phy, t_phy, rho_phy, alt, cldfra, ph_no2, dtstepc, *, ktau=1, ktauc=1,
                  numgas_aqfrac):
        """``mosaic_cloudchem_driver`` on each column (the cloud-chemistry unit's Setup only): chem (ncol, num_chem,
        nk), moist (ncol, num_moist, nk), the rest (ncol, nk).  Returns (chem after, ph_cw (ncol, nk), gas_aqfrac
        (ncol, numgas_aqfrac, nk))."""
        import cupy as cp
        if self.kernel.name != CLOUDCHEM_KERNEL.name:
            raise ValueError("cloudchem runs on the cloud-chemistry unit: Setup(runtime, kernel=CLOUDCHEM_KERNEL)")
        chem = np.ascontiguousarray(chem, np.float32)
        ncol, nc, nk = chem.shape
        d = [cp.asarray(np.ascontiguousarray(a, np.float32).ravel())
             for a in (chem, moist, p_phy, t_phy, rho_phy, alt, cldfra, ph_no2)]
        ph_cw = cp.full(ncol * nk, -7.0, cp.float32)
        aqfrac = cp.full(ncol * numgas_aqfrac * nk, -7.0, cp.float32)
        fpar = cp.asarray(np.array([dtstepc], np.float32))
        args = lambda off, mods, wf, wd, wi, st: (
            mods, self.template, d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7], ph_cw, aqfrac, wf, wd, wi,
            cp.asarray(np.array([nk, ncol, off, ktau, ktauc, numgas_aqfrac], np.int32)), fpar, st)
        self._run("wrfchem_pnnl_mosaic_cloudchem", ncol, args)
        return (cp.asnumpy(d[0]).reshape(ncol, nc, nk), cp.asnumpy(ph_cw).reshape(ncol, nk),
                cp.asnumpy(aqfrac).reshape(ncol, numgas_aqfrac, nk))

    #: wetscav's per-level inputs, in the kernel's order
    WETSCAV_FIELDS = ("alt", "t_phy", "p8w", "t8w", "p_phy", "rho_phy", "cldfra", "qlsink", "precr", "preci", "precs",
                      "precg")

    def wetscav(self, chem, fields, gas_aqfrac, dtstep, dtstepc, *, ktau=1, ktauc=1):
        """``wetscav_cbmz_mosaic`` on each column (the cloud-chemistry unit's Setup only): chem (ncol, num_chem, nk +
        1), fields {WETSCAV_FIELDS: (ncol, nk + 1)} (p8w and t8w on the nk + 1 interfaces, the rest on levels with a
        spare top), gas_aqfrac (ncol, numgas_aqfrac, nk + 1).  Returns (chem after, qsrflx (ncol, num_chem))."""
        import cupy as cp
        if self.kernel.name != CLOUDCHEM_KERNEL.name:
            raise ValueError("wetscav runs on the cloud-chemistry unit: Setup(runtime, kernel=CLOUDCHEM_KERNEL)")
        chem = np.ascontiguousarray(chem, np.float32)
        ncol, nc, nw = chem.shape
        cols = np.stack([np.asarray(fields[k], np.float32) for k in self.WETSCAV_FIELDS], axis=1)
        d = [cp.asarray(np.ascontiguousarray(a, np.float32).ravel()) for a in (chem, cols, gas_aqfrac)]
        qsrflx = cp.full(ncol * nc, -7.0, cp.float32)
        ngas = np.asarray(gas_aqfrac).shape[1]
        fpar = cp.asarray(np.array([dtstep, dtstepc], np.float32))
        args = lambda off, mods, wf, wd, wi, st: (
            mods, self.template, d[0], d[1], d[2], qsrflx, wf, wd, wi,
            cp.asarray(np.array([nw - 1, ncol, off, ktau, ktauc, ngas], np.int32)), fpar, st)
        self._run("wrfchem_pnnl_mosaic_wetscav", ncol, args)
        return cp.asnumpy(d[0]).reshape(ncol, nc, nw), cp.asnumpy(qsrflx).reshape(ncol, nc)

    #: aer_op_opt -> optical_driver's (option_method, option_mie): the "exact" Mie options
    OPTICS_OPTIONS = {3: (1, 2), 4: (2, 2), 5: (3, 2)}
    #: the optics' shortwave outputs, in the kernel's order (each (ncol, 4, nk))
    OPTICS_SW = ("tauaersw", "extaersw", "gaersw", "waersw", "bscoefsw", "l2aer", "l3aer", "l4aer", "l5aer", "l6aer",
                 "l7aer")

    def optics(self, chem, alt, dz8w, aer_op_opt):
        """``optical_averaging`` on each column as optical_driver calls it for aer_op_opt 3-5 (the optics unit's Setup
        only): chem (ncol, num_chem, nk), alt and dz8w (ncol, nk).  Returns {OPTICS_SW name: (ncol, 4, nk),
        "tauaerlw"/"extaerlw": (ncol, 16, nk)}, WRF's (band, k) words."""
        import cupy as cp
        if self.kernel.name != OPTICS_KERNEL.name:
            raise ValueError("optics runs on the optics unit: Setup(runtime, kernel=OPTICS_KERNEL)")
        method, mie = self.OPTICS_OPTIONS[int(aer_op_opt)]
        chem = np.ascontiguousarray(chem, np.float32)
        ncol, nc, nk = chem.shape
        d = [cp.asarray(np.ascontiguousarray(a, np.float32).ravel()) for a in (chem, alt, dz8w)]
        zeros = cp.zeros(nk, cp.float32)
        out = cp.full(ncol * 11 * 4 * nk, -7.0, cp.float32)
        outlw = cp.full(ncol * 2 * 16 * nk, -7.0, cp.float32)
        args = lambda off, mods, wf, wd, wi, st: (
            mods, self.template, d[0], d[1], d[2], zeros, out, outlw, wf, wd, wi,
            cp.asarray(np.array([nk, ncol, off, method, mie], np.int32)), st)
        self._run("wrfchem_pnnl_mosaic_optics", ncol, args)
        sw = cp.asnumpy(out).reshape(ncol, 11, 4, nk)
        lw = cp.asnumpy(outlw).reshape(ncol, 2, 16, nk)
        res = {n: sw[:, k] for k, n in enumerate(self.OPTICS_SW)}
        res.update(tauaerlw=lw[:, 0], extaerlw=lw[:, 1])
        return res

    def member(self, name):
        """The set-up's module member ``name`` (host NumPy, flat, Fortran order), read from ``template``."""
        import cupy as cp
        offset, dtype, count = module_members(self.kernel)[name]
        raw = cp.asnumpy(self.template).view(np.uint8)
        return raw[offset:offset + np.dtype(dtype).itemsize * count].view(dtype).copy()

    def _runtime_value(self, name):
        return self._runtime[runtime_names(self.kernel).index(name)]
