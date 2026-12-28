"""Load translated CUDA units as Metal libraries; launch kernels in place.

:func:`load_unit` returns a :class:`MetalModule` with CuPy's ``RawModule``
interface (``get_function``); its functions have CuPy's launch signature,
``kernel(grid, block, args, shared_mem=0, stream=None)``, so every woof
launcher runs unchanged.

Arguments are bound by the kernel's translated signature:

* a pointer parameter takes a facade ``ndarray``; the launch binds its
  storage at the view's byte offset, and a non-``const`` pointer's storage
  is rebound to the launch output, which shares the input's buffer
  (``woof.backend.metal.ext``), so the kernel writes in place;
* a scalar parameter is packed as its C type (``struct`` format from the
  signature), whatever Python or NumPy scalar is passed.

Before encoding, every pending facade value is encoded first
(``facade._array.flush_pending``): a lazy reader of a buffer's old value
must run before the kernel writes over it.
"""

from __future__ import annotations

import os
import struct
import threading
from functools import lru_cache

import numpy as np

from woof.backend.translate import TranslatedUnit, translate

MATH_MODE_SAFE = 0


class LaunchError(RuntimeError):
    """A launch whose arguments do not fit the kernel's signature."""


def _dim3(value) -> tuple[int, int, int]:
    if isinstance(value, (int, np.integer)):
        return (int(value), 1, 1)
    dims = tuple(int(v) for v in value) + (1, 1, 1)
    return dims[:3]


class MetalFunction:
    def __init__(self, unit: TranslatedUnit, name: str, library_key: str, module=None):
        self.module = module
        if name not in unit.kernels:
            raise LaunchError(f"no kernel {name!r} in the translated unit "
                              f"(kernels: {', '.join(sorted(unit.kernels))})")
        self.unit = unit
        self.name = name
        self.signature = unit.kernels[name]
        self.library_key = library_key
        self.ptr = 0              # CUfunction handle stand-in (driver.funcGetAttribute)

    # CuPy's Function attributes.  Metal reports no CUDA local frame,
    # registers or PTX version (0 each); the thread limit is the pipeline's.
    local_size_bytes = shared_size_bytes = const_size_bytes = num_regs = 0
    ptx_version = binary_version = 0

    @property
    def max_threads_per_block(self):
        return int(getattr(self.module, "max_threads", {}).get(self.name, 1024)) if self.module else 1024

    @property
    def attributes(self):
        return {"max_threads_per_block": self.max_threads_per_block, "shared_size_bytes": 0,
                "const_size_bytes": 0, "local_size_bytes": 0, "num_regs": 0,
                "ptx_version": 0, "binary_version": 0}

    def __call__(self, grid, block, args, shared_mem=0, stream=None):
        from woof.backend.facade import _capture
        visible = [p for p in self.signature.params if p.global_name is None]
        if len(args) != len(visible):
            raise LaunchError(f"{self.name}: {len(args)} arguments for {len(visible)} parameters")
        # inside a CUDA-graph capture: recorded, run by each Graph.launch
        if _capture.record_launch(self, grid, block, tuple(args), shared_mem, stream):
            return
        self._launch(grid, block, args, shared_mem)

    def _launch(self, grid, block, args, shared_mem=0):
        from woof.backend.facade._array import flush_pending, ndarray
        from woof.backend.metal import ext
        sig = self.signature
        params = sig.params
        supplied = iter(args)
        buffers, offsets, writable, slots, targets = [], [], [], [], []
        stores, bound = [], {}            # each entry's storage; pointer name -> view
        null_slots, null_table = [], []
        ordinal = -1                      # the pointer's position: slot, or table entry
        blob = bytearray(sig.scalar_size)
        for p in params:
            if p.global_name is not None and self.unit.globals.get(p.global_name, {}).get("per_thread"):
                self.module.per_thread_slots(p.global_name, _dim3(grid), _dim3(block))
            a = self.module.globals[p.global_name] if p.global_name is not None else next(supplied)
            if p.pointer:
                ordinal += 1
                if a is None or (isinstance(a, (int, np.integer)) and not isinstance(a, (bool, np.bool_))
                                 and int(a) == 0):
                    # nullptr: nothing bound (direct) or the address 0 (table)
                    (null_slots if sig.pointer_mode == "direct" else null_table).append(ordinal)
                    continue
                if isinstance(a, (int, np.integer)) and not isinstance(a, (bool, np.bool_)) and int(a):
                    # an address (``x.data.ptr``): the storage that handed it out
                    from woof.backend.facade._array import storage_at
                    found = storage_at(int(a))
                    if found is None:
                        raise LaunchError(f"{self.name}: parameter {p.name!r} got the address "
                                          f"0x{int(a):x}, which no live facade array handed out")
                    st, off = found
                    a = ndarray((max(st.nbytes - off, 1) // st.dtype.itemsize or 1,), st.dtype,
                                _storage=st, _offset=off)
                if not isinstance(a, ndarray):
                    raise LaunchError(f"{self.name}: parameter {p.name!r} is a pointer; "
                                      f"got {type(a).__name__}")
                slots.append(ordinal if sig.pointer_mode == "direct" else -1)
                buffers.append(a._st.arr)
                offsets.append(a._offset)
                writable.append(not p.const)
                targets.append(a._st if not p.const else None)
                stores.append(a._st)
                bound[p.name] = a
            else:
                blob[p.offset:p.offset + p.size] = self._pack(p, a)
        # A kernel whose addresses arrive in a FLAT table -- by value in its
        # scalar block (rk_copy_words, glue_add_arrays, the Smagorinsky row
        # tables), or in a device table that holds only data addresses
        # (DEVICE_ADDRESS_TABLES) -- reaches the storages its bound pointers
        # and those words name, and no others: the named ones are bound as
        # hazard entries (no slot), MLX orders it after their writers and
        # their later readers after it, and it needs no synchronize.
        mode = _SERIAL_MODE if (not _SERIAL_ONLY or any(k in self.name for k in _SERIAL_ONLY)) else ""
        resolved = False
        words = None
        if sig.indirect and _RESOLVE_TABLES and sig.pointer_mode == "direct" and mode == "":
            if self.name in FLAT_ADDRESS_TABLES and blob and (_RESOLVE_BESIDE_POINTERS or not stores):
                words = np.frombuffer(bytes(blob[:len(blob) // 8 * 8]), dtype=np.uint64)
            elif _RESOLVE_BESIDE_POINTERS and self.name in DEVICE_ADDRESS_TABLES:
                tables = DEVICE_ADDRESS_TABLES[self.name]
                tables = (tables,) if isinstance(tables, str) else tables
                if all(t in bound for t in tables):
                    words = np.concatenate([_device_table_words(bound[t]) for t in tables])
        if words is not None:
            from woof.backend.facade._array import storages_holding
            entry = {}
            for i, st in enumerate(stores):
                entry.setdefault(id(st), i)
            for st in storages_holding(set(words[words != 0].tolist())):
                i = entry.get(id(st))
                if i is not None:
                    # already bound at a slot: that entry is the hazard
                    if not writable[i]:
                        writable[i] = True
                        targets[i] = st
                    continue
                slots.append(-1)
                buffers.append(st.arr)
                offsets.append(0)
                writable.append(True)
                targets.append(st)
                stores.append(st)
            resolved = True
        if not any(writable):
            # It writes only through device addresses it was handed (a pointer
            # table).  MLX schedules a primitive through its outputs, so a
            # one-word sentinel rides along at a slot the kernel never reads.
            spare = (sig.scalar_slot + 1) if sig.scalar_slot >= 0 else (
                2 if sig.pointer_mode == "table" else ordinal + 1)
            if spare > 30:
                raise LaunchError(f"{self.name}: no free buffer slot for the launch sentinel")
            sentinel = _sentinel()
            buffers.append(sentinel._st.arr)
            offsets.append(0)
            writable.append(True)
            slots.append(spare)
            targets.append(sentinel._st)
        if sig.pointer_mode == "table" or sig.indirect:
            _guard_residency(self.name)
        blobs, blob_slots = ([bytes(blob)], [sig.scalar_slot]) if sig.scalar_size else ([], [])
        flush_pending()
        if _TRACE:
            with open(_TRACE, "a") as f:
                f.write(self.name + "\n")
        if (sig.indirect and not resolved) or mode in ("1", "before"):
            # buffers reached through host-built address tables are invisible
            # to MLX's hazard tracking: let everything before finish first
            import mlx.core as mx
            mx.synchronize()
        # The library was built with the module (MetalModule._build), so the
        # launch names it by key and does not carry the unit's MSL: copying a
        # 560 KB source into every launch cost 28 us of host time per launch.
        outputs = ext.load().launch(
            self.library_key, "", self.name, _dim3(grid), _dim3(block),
            buffers, offsets, writable, slots, sig.table_slot, blobs, blob_slots,
            int(shared_mem or 0), MATH_MODE_SAFE, null_slots, null_table)
        written = iter(outputs)
        for st in targets:
            if st is not None:
                st.rebind_written(next(written))
        if (sig.indirect and not resolved) or mode in ("1", "after"):
            import mlx.core as mx
            mx.eval(*outputs)       # ... and finish before anything after it
            if sig.indirect and not resolved:
                # it may have written a device table through an address,
                # leaving the table's storage value as it was
                _TABLE_WORDS.clear()
            if mode == "1":
                mx.synchronize()

    def _pack(self, p, value) -> bytes:
        if p.fmt is None:
            if isinstance(value, (bytes, bytearray)) and len(value) == p.size:
                return bytes(value)
            if isinstance(value, np.ndarray) and value.nbytes == p.size:
                return value.tobytes()
            if isinstance(value, np.generic) and value.nbytes == p.size:
                return value.tobytes()
            raise LaunchError(f"{self.name}: by-value parameter {p.name!r} ({p.ctype}, "
                              f"{p.size} bytes) needs its bytes")
        if isinstance(value, np.generic):
            value = value.item()
        try:
            packed = struct.pack("<" + p.fmt, value)
        except struct.error as exc:
            raise LaunchError(f"{self.name}: parameter {p.name!r} ({p.ctype}): {exc}") from None
        if len(packed) != p.size:
            raise LaunchError(f"{self.name}: parameter {p.name!r} packs {len(packed)} bytes "
                              f"for a {p.size}-byte {p.ctype}")
        return packed


_SENTINEL = None


def _sentinel():
    global _SENTINEL
    if _SENTINEL is None:
        from woof.backend.facade._array import ndarray
        _SENTINEL = ndarray((1,), np.uint32)
    return _SENTINEL


def _guard_residency(kernel: str):
    """A table-bound kernel reaches its buffers through GPU addresses, which
    are valid only for resident memory: MLX's residency sets, bounded by
    the wired limit the backend sets (woof.backend.facade.configure)."""
    import mlx.core as mx
    limit = _wired_limit()
    if limit and mx.get_active_memory() > limit:
        raise LaunchError(
            f"{kernel}: {mx.get_active_memory()} bytes are allocated, past the "
            f"{limit}-byte wired limit; the buffers this kernel reaches through its "
            "argument table may not be resident")


_WIRED = None


def _wired_limit():
    return _WIRED


def set_wired_limit():
    """Enable MLX's residency sets for every allocation up to the device's
    recommended working set (called once when the mlx backend installs)."""
    global _WIRED
    import mlx.core as mx
    info = (getattr(mx, "device_info", None) or mx.metal.device_info)()
    _WIRED = int(info["max_recommended_working_set_size"])
    mx.set_wired_limit(_WIRED)
    return _WIRED


_SHARED_STREAM = None


def share_one_stream():
    """Every thread works on one MLX stream, as CUDA's arrays and its null
    stream are shared by every host thread.  MLX's own streams belong to
    the thread that made them: an array computed lazily in one thread could
    not be evaluated in another ("There is no Stream(gpu, N) in current
    thread"), which the ensemble's member threads do.  The stream is made
    the default here and in each thread as it starts."""
    global _SHARED_STREAM
    import threading
    import mlx.core as mx
    if _SHARED_STREAM is not None:
        return _SHARED_STREAM
    _SHARED_STREAM = mx.new_thread_unsafe_stream(mx.gpu)
    mx.set_default_stream(_SHARED_STREAM)
    # The stream is not thread-safe: two threads evaluating on it at once
    # abort the process (LETKF's per-card threads did).  Evaluation is
    # serialised; building lazy graphs stays concurrent.
    lock = threading.RLock()

    def serialised(fn):
        def call(*args, **kwargs):
            with lock:
                return fn(*args, **kwargs)
        call.__name__, call.__doc__ = fn.__name__, fn.__doc__
        return call
    for name in ("eval", "async_eval", "synchronize"):
        setattr(mx, name, serialised(getattr(mx, name)))
    # Reading a value out of a lazy array evaluates it too.
    for name in ("item", "tolist"):
        setattr(mx.array, name, serialised(getattr(mx.array, name)))
    bootstrap = threading.Thread._bootstrap_inner

    def _bootstrap_inner(self):
        mx.set_default_stream(_SHARED_STREAM)
        bootstrap(self)
    threading.Thread._bootstrap_inner = _bootstrap_inner
    return _SHARED_STREAM


#: WOOF_METAL_RESOLVE_TABLES=0: a kernel handed a by-value table of addresses
#: synchronizes before and after, as every indirect kernel did.
_RESOLVE_TABLES = os.environ.get("WOOF_METAL_RESOLVE_TABLES", "1") != "0"

#: WOOF_METAL_RESOLVE_DEVICE_TABLES=0: only kernels with no pointer parameter
#: of their own resolve a by-value table, and none a device table (DEVICE_
#: ADDRESS_TABLES); the rest synchronize, as before 2026-11-16.
_RESOLVE_BESIDE_POINTERS = os.environ.get("WOOF_METAL_RESOLVE_DEVICE_TABLES", "1") != "0"

#: Kernels whose by-value address table is FLAT: every buffer they touch is
#: named by a word of their scalar block, none through an address read from
#: memory (a device-resident table of addresses).  Only for these may the
#: words stand in for a synchronize.  Add a kernel only after reading it.
FLAT_ADDRESS_TABLES = frozenset({
    "rk_copy_words", "rk_zero_words",        # woof/core/kernels/rk_bookkeeping.cu
    "glue_add_arrays",                       # woof/core/kernels/bandwidth_glue.cu
    "glue_accumulate_scaled_arrays", "glue_zero_frames", "glue_update_scalars",
    "diff6_multi",                           # woof/core/kernels/diff6.cu
    "state_relaxation_multi",                # woof/core/kernels/lbc_state.cu
    "finalize_state_multi",                  # woof/core/kernels/lbc_state.cu
    "solve_region_scrub_words_v841",         # woof/hex/cuda_solve_region_v841.py
    # by-value row tables beside const grid pointers (woof/core/kernels/smag2d.cu)
    "wrf_smag_flux_s_multi", "wrf_smag_hd_s_multi",
    # by-value structs of field addresses (woof/core/kernels/scalar_pack.cu, joined_planes.cu)
    "scalar_pack_frame", "scalar_pack_stage", "scalar_pack_fold", "scalar_pack_scale", "scalar_pack_apply",
    "scalar_pack_copy", "joined_copy", "joined_blend", "joined_accumulate", "joined_zero_out",
})

#: Kernels that read their buffers' addresses from a DEVICE table (the named
#: pointer parameter) holding data addresses only -- no address of another
#: table -- and never write the table: the words are read in place from the
#: table's unified memory (_device_table_words) and stand in for a
#: synchronize, as FLAT_ADDRESS_TABLES' by-value words do.  A kernel with
#: several such tables names them all; its words are their union.  Add a
#: kernel only after reading it.
DEVICE_ADDRESS_TABLES = {
    "mp_ring_copy": "table",                 # woof/core/kernels/microphysics_validation.cu
    # rows (address, rows, stride, solve, mode): read-only data addresses
    # beside counts; the launch writes only its bound flag / partials
    # (woof/hex/cuda_solve_region_v841.py)
    "solve_region_validate_v841": "table",
    "solve_region_envelope_v841": "table",
    # per-species / per-field address tables built by the hex physics seam
    # (woof/hex/cuda_physics_prep_v841.py, cuda_physics_v841.py): prep_mass
    # writes through qout's addresses, the rest only read through theirs
    "prep_mass_v841_f32": "qout",
    "validate_prep_v841_f32": "qspecies",
    "couple_cells_v841_f32": "rates",
    "recover_wsm6_v841_f32": ("water", "radius"),
    "validate_wsm6_surface_v841_f32": ("acc_p", "inc_p", "old_p"),
    # MPAS sea ice: F(name) = a[P_name][i], the driver arrays' addresses
    # (and 0 for an absent ocean flux); written through, never the table
    # (woof/hex/mpasphys/seaice_v842.py)
    "seaice_noah": "a",
    "seaice_from_MPAS": "a",
    "seaice_to_MPAS": "a",
}

#: id(storage) -> (the storage, its buffer's values when read, the words): a device
#: table is read once per value it takes, not once per launch.  An
#: unresolved indirect launch empties it (it can write a table through an
#: address without giving the storage a new value).
_TABLE_WORDS: dict = {}


def _device_table_words(view) -> np.ndarray:
    """The 64-bit words of a device address table, read where they lie.

    Unified memory: an evaluated MLX buffer is host memory, so the words
    are read in place, with no copy and no wait once the table's upload
    has run (the first launch after a new value waits for that once).
    """
    import weakref
    import mlx.core as mx
    st = view._st
    # the values of every storage over the table's buffer: a write through
    # an alias (another dtype's view of it) rebinds only the alias
    root = st.buffer_root()
    values = (root.arr,) + tuple(a.arr for a in (root._aliases or {}).values())
    from woof.backend.facade.cuda import _host_blocks
    if any(block is root for _base, (_host, block) in _host_blocks()):
        # page-locked host memory (hostAlloc): the host writes it through
        # its pointer, leaving every value as it was -- read it each time
        mx.eval(*values)
        raw = np.asarray(st.arr).view(np.uint8)[view._offset:view._offset + view.nbytes]
        return np.array(raw[:raw.size // 8 * 8].view(np.uint64))
    cached = _TABLE_WORDS.get(id(st))
    if cached is not None and cached[0]() is st and len(cached[1]) == len(values) \
            and all(x is y for x, y in zip(cached[1], values)) \
            and cached[2] == (view._offset, view.nbytes):
        return cached[3]
    mx.eval(*values)
    raw = np.asarray(st.arr).view(np.uint8)[view._offset:view._offset + view.nbytes]
    words = np.array(raw[:raw.size // 8 * 8].view(np.uint64))
    _TABLE_WORDS[id(st)] = (weakref.ref(st, lambda _r, key=id(st): _TABLE_WORDS.pop(key, None)),
                            values, (view._offset, view.nbytes), words)
    return words


#: C type of a module global's element -> the storage dtype it is held in
#: WOOF_METAL_SERIAL=1: every launch waits for all earlier GPU work and
#: finishes before returning -- a diagnostic for ordering hazards.
_SERIAL_MODE = os.environ.get("WOOF_METAL_SERIAL", "")
_SERIAL = _SERIAL_MODE not in ("", "0")
#: WOOF_METAL_SERIAL_ONLY=a,b: serialise only kernels whose name contains one
_SERIAL_ONLY = tuple(x for x in os.environ.get("WOOF_METAL_SERIAL_ONLY", "").split(",") if x)
#: WOOF_METAL_TRACE=path: append each launched kernel's name
_TRACE = os.environ.get("WOOF_METAL_TRACE", "")

_GLOBAL_DTYPES = {"float": np.float32, "double": np.float64, "int": np.int32,
                  "unsigned int": np.uint32, "long": np.int64, "unsigned long": np.uint64,
                  "long long": np.int64, "unsigned long long": np.uint64, "short": np.int16,
                  "unsigned short": np.uint16, "char": np.int8, "signed char": np.int8,
                  "unsigned char": np.uint8, "bool": np.bool_}


class CompileError(RuntimeError):
    """Metal refused a translated unit; the MSL is saved for inspection."""


class MetalModule:
    """CuPy ``RawModule``'s interface over one translated unit.  The Metal
    library is built when the module is made, so a unit whose MSL does not
    compile fails here, naming its MSL file; each kernel's pipeline (most
    of a cold unit's compile time) is built at its first ``get_function``,
    or for every kernel by :meth:`build_all`."""

    def __init__(self, unit: TranslatedUnit, name: str):
        self.unit = unit
        self.name = name
        self.library_key = f"woof:{name}:{unit.key[:24]}"
        self.code = unit.msl
        self._functions: dict[str, MetalFunction] = {}
        self.max_threads: dict[str, int] = {}
        self._build(())
        # module globals: one buffer each, for the module's lifetime, zeroed
        # or holding the declaration's initialiser
        from woof.backend.facade import asarray
        from woof.backend.facade._array import ndarray
        self.globals = {}
        for gname, g in unit.globals.items():
            dtype = _GLOBAL_DTYPES.get(g["ctype"], np.uint8)
            count = g["nbytes"] // np.dtype(dtype).itemsize
            if g.get("init"):
                self.globals[gname] = asarray(np.frombuffer(g["init"], dtype=dtype).copy())
            else:
                self.globals[gname] = ndarray((count,), dtype)

    def per_thread_slots(self, name, grid, block):
        """A per-thread slot buffer (the translator's slot_locals: bytes per
        thread) holds the launch's every thread: grown, never shrunk."""
        per_thread = int(self.unit.globals[name]["per_thread"])
        threads = int(np.prod(grid)) * int(np.prod(block))
        need = per_thread * max(threads, 1)
        cap = int(os.environ.get("WOOF_METAL_SLOT_BYTES_MAX", str(4 << 30)))
        if need > cap:
            raise MemoryError(
                f"{name}: {threads} threads x {per_thread} bytes of device slot (a kernel-local tape that "
                f"device memory points to) is {need} bytes, over WOOF_METAL_SLOT_BYTES_MAX={cap}; launch "
                "over fewer threads at a time (tile the columns) or raise the cap")
        if self.globals[name].nbytes < need:
            from woof.backend.facade._array import ndarray
            self.globals[name] = ndarray((need,), np.uint8)

    def get_global(self, name):
        """CuPy's RawModule.get_global: the global's MemoryPointer."""
        from woof.backend.facade._array import MemoryPointer
        if name not in self.globals:
            raise KeyError(f"module {self.name!r} has no global {name!r} "
                           f"(globals: {', '.join(sorted(self.globals)) or 'none'})")
        a = self.globals[name]
        return MemoryPointer(a._st, a._offset)

    get_global_var = get_global

    def _build(self, kernels):
        """Build the library and the named kernels' pipelines."""
        from woof.backend.metal import ext
        kernels = [k for k in kernels if k not in self.max_threads]
        if not self.max_threads and ext.library_root() is not None:
            # the unit as a dynamic library and a thin kernel library, when it
            # can be cut and has few kernels (woof.backend.metal.dylib); the
            # extension keeps it
            from woof.backend.metal.dylib import max_kernels, split
            parts = split(self.unit.msl) if len(self.unit.kernels) <= max_kernels() else None
            if parts is not None:
                ext.load().set_library_split(self.library_key, *parts)
        try:
            limits = ext.load().compile(self.library_key, self.unit.msl, kernels, MATH_MODE_SAFE)
        except RuntimeError as exc:
            import os
            import tempfile
            path = os.path.join(tempfile.gettempdir(), f"woof-metal-{self.unit.key[:16]}.metal")
            with open(path, "w", encoding="utf-8") as f:
                f.write(self.unit.msl)
            errors = [line for line in str(exc).splitlines() if "error:" in line][:12] \
                or str(exc).strip().splitlines()[:12]     # a pipeline failure has no `error:` lines
            raise CompileError(f"Metal did not compile the translation of {self.name!r} "
                               f"(MSL saved to {path}):\n" + "\n".join(errors)) from None
        self.max_threads.update(zip(kernels, limits))
        from woof.backend.metal import prefetch
        prefetch.note_kernels(self.library_key, kernels)

    def build_all(self) -> None:
        """Every kernel's pipeline now (tools/metal_translation_census.py)."""
        self._build(sorted(self.unit.kernels))

    def get_function(self, name: str) -> MetalFunction:
        fn = self._functions.get(name)
        if fn is None:
            kernel = getattr(self.unit, "aliases", {}).get(name, name)
            if kernel in self.unit.kernels:
                self._build((kernel,))
            fn = self._functions[name] = MetalFunction(self.unit, kernel, self.library_key, self)
        return fn

    def compile(self, *a, **k):
        return None


#: SHA-256 digests of CUDA sources whose Metal translation never contracts
#: (:func:`uncontracted_source`), and (module, attribute) names of sources
#: still to be read.
_UNCONTRACTED_SOURCES: set[str] = set()
_UNCONTRACTED_PENDING: list[tuple[str, str]] = []


def _source_digest(source: str) -> str:
    import hashlib
    return hashlib.sha256(source.encode("utf-8")).hexdigest()


def uncontracted_source(source: str | None = None, *, module: str | None = None,
                        attribute: str | None = None) -> None:
    """Translate ``source`` without contraction in every mode.

    For a unit whose kernels check each other's words: one kernel recomputes
    what another wrote and compares bits (hex's MPAS_to_physics preparation,
    ``validate_prep_v841_f32``).  NVRTC fuses the same expression the same
    way in both kernels.  Metal's ``fp contract(fast)`` lets the backend
    choose per site, so the producer and the checker can round differently.
    With no contraction both sides round every operation as written.

    ``module``/``attribute`` name the source instead, read at the first
    compile (a caller that runs while that module is still importing)."""
    if source is not None:
        _UNCONTRACTED_SOURCES.add(_source_digest(source))
    if module is not None:
        _UNCONTRACTED_PENDING.append((module, attribute))


def uncontracted_derivative(original: str, derived: str) -> None:
    """Register ``derived`` (a source rewritten from ``original``, e.g. with
    maths headers bound in) as uncontracted exactly when ``original`` is.

    Breakage it prevents: the MPAS v8.4.2 route compiles the MPAS_to_physics
    preparation through math_v842.bind_common_carrier_math, so its text no
    longer matched the registered source, contraction came back, and
    validate_prep_v841_f32 refused every R2 forecast's first step on Metal."""
    if _uncontracted(original):
        _UNCONTRACTED_SOURCES.add(_source_digest(derived))


def _uncontracted(source: str) -> bool:
    for module, attribute in list(_UNCONTRACTED_PENDING):
        import importlib
        text = getattr(importlib.import_module(module), attribute, None)
        if text is not None:            # (None: that module is still importing)
            _UNCONTRACTED_SOURCES.add(_source_digest(text))
            try:
                _UNCONTRACTED_PENDING.remove((module, attribute))
            except ValueError:          # the prefetch thread read it at the same time: the digest is in either way
                pass
    return bool(_UNCONTRACTED_SOURCES) and _source_digest(source) in _UNCONTRACTED_SOURCES


def contracts(options, source: str | None = None) -> bool:
    """Whether a unit's Metal translation may contract multiply-adds.

    ``fast`` numerics: as NVRTC would after woof.numerics' compile boundary
    (contract unless the effective options still say ``--fmad=false``).
    ``strict``: never.  NVRTC's own contraction choices cannot be reproduced
    on Metal, so strict Metal keeps every operation rounded as written --
    the host tier's ``-ffp-contract=off`` and gfortran -O0's arithmetic.
    A source registered with :func:`uncontracted_source`: never.
    """
    from woof import numerics
    if numerics.is_strict():
        return False
    if source is not None and _uncontracted(source):
        return False
    effective = numerics.effective_options(tuple(options or ()))
    return not any(o in ("--fmad=false", "-fmad=false") for o in effective)


def retains_subnormals(name: str, source: str, options) -> bool:
    """Whether CUDA keeps this unit's binary32 subnormals (--ftz=false):
    then its Metal translation must too (woof/backend/metal/f32s.h)."""
    from woof import numerics
    from woof.core import kernels
    from woof.cuda_subnormals import MARKER
    effective = numerics.effective_options(tuple(options or ()))
    if any(o in ("--ftz=false", "-ftz=false") for o in effective):
        return True
    if MARKER.strip() and MARKER.strip() in source:
        return True
    base = name.split("[", 1)[0]
    sets = (kernels._NO_FTZ_MODULES, kernels._SOLAR_NO_FTZ_MODULES,
            kernels._URBAN_NO_FTZ_MODULES, kernels._UNFLUSHED_MODULES)
    return any(base in s for s in sets)


#: units whose fast-numerics translation keeps soft-float binary64 (by the
#: unit's base name, as retains_subnormals reads it).  Empty: no unit has
#: needed it (docs/dev/mlx-backend.md, "Binary64: soft-float and df64").
SOFT_F64_UNITS: frozenset = frozenset()


def f64_mode(name: str, source: str, options) -> str:
    """How a unit's Metal translation computes ``double``: ``soft`` or
    ``df64`` (woof/backend/metal/f64_df64.h).

    ``strict`` numerics: always ``soft``, every word CUDA's.  ``fast``:
    ``df64`` -- binary64 storage and exact + - * fma, conversions and
    comparisons as before; division and square root still the correctly
    rounded words, from a df64 estimate; CUDA's binary64 libm names in
    df64 (about 2^-46 relative).  Kept ``soft`` in fast numerics: a unit
    marked ``-DGPUWM_PREPARATION_IDENTITY=1`` (one arithmetic contract
    across backends), a unit in :data:`SOFT_F64_UNITS`, and every unit
    under ``WOOF_METAL_F64=soft`` (diagnosis: the fast numerics with the
    strict binary64).  The opt-in WOOF_METAL_CUDA_LIBM=1
    (woof.core.metal_cuda_libm): ``soft`` for a woof.ad derivative unit, in
    both numerics modes.  The opt-in WOOF_MAC_NATIVE_LIBM=1
    (woof.core.mac_native_libm): ``df64`` in both numerics modes, except a
    ``-DGPUWM_PREPARATION_IDENTITY=1`` unit.
    """
    from woof import numerics
    from woof.core import mac_native_libm, metal_cuda_libm
    if metal_cuda_libm.applies(source, options):
        return "soft"           # the opt-in CUDA-word libm: IEEE binary64 for the transcription
    if mac_native_libm.active() and "-DGPUWM_PREPARATION_IDENTITY=1" not in tuple(options or ()):
        return "df64"           # the opt-in native macOS maths: df64 in every numerics mode
    if numerics.is_strict():
        return "soft"
    choice = os.environ.get("WOOF_METAL_F64", "df64").strip().lower()
    if choice not in ("df64", "soft"):
        raise ValueError(f"WOOF_METAL_F64 must be df64 or soft, not {choice!r}")
    if choice == "soft":
        return "soft"
    if "-DGPUWM_PREPARATION_IDENTITY=1" in tuple(options or ()):
        return "soft"
    if name.split("[", 1)[0] in SOFT_F64_UNITS:
        return "soft"
    return "df64"


def _translated(source: str, unit: str, contract: bool, retain: bool, defines=(),
                include_dirs=(), f64: str = "soft", gfk: bool = True, name_expressions=(),
                native: bool = False, cuda_libm: str = "") -> TranslatedUnit:
    # ``cuda_libm``: the opt-in transcription's sha256 when it applies (so the key changes with its text), else ""
    from woof.backend.translate import inline_overrides
    return _translated_keyed(source, unit, contract, retain, defines, include_dirs, f64, gfk,
                             name_expressions, native, inline_overrides(), cuda_libm)


@lru_cache(maxsize=None)
def _translated_keyed(source: str, unit: str, contract: bool, retain: bool, defines=(),
                      include_dirs=(), f64: str = "soft", gfk: bool = True, name_expressions=(),
                      native: bool = False, inline=(), cuda_libm: str = "") -> TranslatedUnit:
    # ``inline``: the inline-policy overrides in effect (translate reads them itself); here, the cache key
    return translate(source, unit=unit, contract=contract, retain_subnormals=retain, defines=defines,
                     include_dirs=include_dirs, f64=f64, gfk=gfk, name_expressions=name_expressions,
                     native=native, cuda_libm=bool(cuda_libm))


def native_libm(f64: str) -> bool:
    """Whether a unit translates with the opt-in native macOS maths (WOOF_MAC_NATIVE_LIBM=1,
    woof.core.mac_native_libm): on, and the unit's binary64 is df64.  Refused by name in WRF-exact mode."""
    from woof.core import mac_native_libm
    if not mac_native_libm.active():
        return False
    mac_native_libm.refuse_exact_mode()
    return f64 == "df64"


#: translations run one at a time: the compile prefetch translates on its own thread
_TRANSLATE_LOCK = threading.RLock()


def translate_unit(name: str, source: str, *, options=(), name_expressions=()) -> TranslatedUnit:
    """The MSL ``load_unit`` would compile, without touching a Metal device."""
    from woof import numerics
    from woof.backend.translate import gfk_fast_enabled, option_defines, option_include_dirs, option_pre_includes
    from woof.backend.metal import workarounds
    effective = numerics.effective_options(tuple(options or ()))
    # Metal compiler faults: the same arithmetic, spelled so Metal builds it (woof/backend/metal/workarounds.py)
    source = workarounds.apply(source)
    # NVRTC's pre-included headers (woof.ad's gfs_v17 after-microphysics twin: glibc_flt64.cuh) open the unit
    source = "".join(f'#include "{h}"\n' for h in option_pre_includes(effective)) + source
    with _TRANSLATE_LOCK:
        # WOOF_METAL_GFK_FAST, WOOF_MAC_NATIVE_LIBM, WOOF_METAL_CUDA_LIBM and the inline-policy overrides are
        # read here, so they are part of the cache key
        from woof.core import metal_cuda_libm
        f64 = f64_mode(name, source, options)
        # (refused with WOOF_MAC_NATIVE_LIBM=1); the transcription's digest keys the translation
        cuda_libm = metal_cuda_libm.digest() if metal_cuda_libm.applies(source, options) else ""
        return _translated(source, name, contracts(options, source), retains_subnormals(name, source, options),
                           option_defines(effective), option_include_dirs(effective), f64,
                           gfk_fast_enabled(), tuple(str(e) for e in (name_expressions or ())),
                           native_libm(f64) and not cuda_libm, cuda_libm)


def load_unit(name: str, source: str, *, options=(), name_expressions=()) -> MetalModule:
    """``name_expressions``: CuPy's RawModule argument; ``get_function``
    takes each (a template kernel's ``ns::k<float>``)."""
    from woof.backend.metal import prefetch
    prefetch.start()          # last run's units, built in parallel (once per process)
    names = tuple(str(e) for e in (name_expressions or ()))
    module = MetalModule(_with_nonce(translate_unit(name, source, options=options, name_expressions=names)), name)
    prefetch.note_unit(module.library_key, name, source, options, names)
    return module


#: WOOF_METAL_COMPILE_NONCE=<text>[:source] -- benchmarks only: a comment in
#: every unit's MSL, so Metal finds none of it cached.  ``<text>`` alone
#: also changes the library key (a cold build: no pipeline archive matches);
#: ``<text>:source`` keeps the key, as when macOS has evicted only the
#: compiled libraries.  The compiled code is the same.
NONCE_ENV = "WOOF_METAL_COMPILE_NONCE"


def _with_nonce(unit: TranslatedUnit) -> TranslatedUnit:
    nonce = os.environ.get(NONCE_ENV, "")
    if not nonce:
        return unit
    import dataclasses
    import hashlib
    text, _, scope = nonce.partition(":")
    msl = unit.msl + f"\n// woof compile nonce {text}\n"
    key = unit.key if scope == "source" else hashlib.sha256(msl.encode("utf-8")).hexdigest()
    return dataclasses.replace(unit, msl=msl, key=key)
