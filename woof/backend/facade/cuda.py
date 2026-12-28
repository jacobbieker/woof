"""``cupy.cuda`` for the facade: one device, streams, events, memory.

An Apple-silicon Mac has one GPU and unified memory.  ``Device(0)`` is it;
any other ordinal is refused by name.  Streams map to MLX streams on the GPU
device; ``synchronize`` evaluates every pending value (MLX is lazy, so
"finished" means "evaluated").  A timed event records wall time at the point
the stream has drained, which is what woof's timing code reads them for; an
untimed event (``disable_timing=True``) only marks a point for its waits.
"""

from __future__ import annotations

import functools
import os
import threading
import time
import types

import numpy as np


def _mx():
    import mlx.core as mx
    return mx


def _drain():
    from woof.backend.facade import _capture
    from woof.backend.facade._array import drain_pending
    if _capture.recording() is not None:
        _capture.refuse("a synchronize")
    mx = _mx()
    drain_pending(mx.eval)
    mx.synchronize()


_PCI_BUS_ID = "0000:00:00.0"


class Device:
    def __init__(self, device=None):
        ordinal = 0 if device is None else int(device)
        if ordinal != 0:
            raise RuntimeError(f"the mlx backend has one device; ordinal {ordinal} does not exist")
        self.id = 0

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def use(self):
        return self

    def synchronize(self):
        _drain()

    @property
    def compute_capability(self):
        return "metal"

    @property
    def pci_bus_id(self):
        """The one GPU of an Apple-silicon SoC has no PCI address; CuPy's
        spelling of bus 0, so device identities stay well formed."""
        return _PCI_BUS_ID

    @property
    def mem_info(self):
        return runtime.memGetInfo()

    @property
    def attributes(self):
        return _attributes()

    def __int__(self):
        return 0

    def __eq__(self, other):
        return isinstance(other, Device) and other.id == self.id

    def __hash__(self):
        return 0


def _gpu_core_count() -> int:
    """Apple GPU cores (the IORegistry's gpu-core-count): the unit woof's
    launchers size per-SM tiles against."""
    import re
    import subprocess
    try:
        out = subprocess.run(["ioreg", "-l", "-k", "gpu-core-count"], capture_output=True,
                             timeout=10).stdout.decode("utf-8", "replace")
        m = re.search(r'"gpu-core-count"\s*=\s*(\d+)', out)
        if m:
            return int(m.group(1))
    except (OSError, subprocess.SubprocessError):
        pass
    return 8  # the smallest Apple-silicon GPU


_ATTRIBUTES = None


def _attributes() -> dict:
    """CUDA's device attributes, as an Apple GPU answers them: one GPU core
    per "multiprocessor", SIMD-groups of 32 as warps, the 1024-thread
    threadgroup limit as both the block and the per-core resident bound."""
    global _ATTRIBUTES
    if _ATTRIBUTES is None:
        _ATTRIBUTES = {
            "MultiProcessorCount": _gpu_core_count(),
            "MaxThreadsPerMultiProcessor": 1024,
            "MaxThreadsPerBlock": 1024,
            "WarpSize": 32,
            "MaxRegistersPerMultiprocessor": 65536,
            "MaxRegistersPerBlock": 65536,
            "MaxSharedMemoryPerBlock": 32768,
            "MaxSharedMemoryPerMultiprocessor": 32768,
            # no opt-in above the 32 KiB threadgroup memory a Metal kernel may take
            "MaxSharedMemoryPerBlockOptin": 32768,
            "MaxBlockDimX": 1024, "MaxBlockDimY": 1024, "MaxBlockDimZ": 64,
            "MaxGridDimX": 2**31 - 1, "MaxGridDimY": 65535, "MaxGridDimZ": 65535,
            "ComputeCapabilityMajor": 0, "ComputeCapabilityMinor": 0,
            "UnifiedAddressing": 1, "ManagedMemory": 1, "ConcurrentKernels": 1,
        }
    return _ATTRIBUTES


#: Each thread's current stream and the ones its ``with`` blocks replaced,
#: as CuPy keeps them (thread-local): a worker thread's ``with Stream()``
#: must not change the stream its caller sees.
_STREAMS = threading.local()


class Stream:
    def __init__(self, null=False, non_blocking=False, ptr=0, priority=0):
        self._null = null
        self.ptr = 0 if null else id(self)
        # one Metal queue serves every stream: the priority is recorded only
        self.priority = int(priority)

    def __enter__(self):
        if not hasattr(_STREAMS, "saved"):
            _STREAMS.saved = []
        _STREAMS.saved.append(getattr(_STREAMS, "current", None))
        _STREAMS.current = self
        return self

    def __exit__(self, *exc):
        _STREAMS.current = _STREAMS.saved.pop()
        return False

    def use(self):
        _STREAMS.current = self
        return self

    def synchronize(self):
        _drain()

    def wait_event(self, event):
        # one thread's MLX stream is ordered; another thread's untimed point
        # is waited for here (a timed record has already drained)
        if getattr(event, "_thread", None) not in (None, threading.get_ident()):
            event._wait()

    def record(self, event=None):
        event = event or Event()
        event.record(self)
        return event

    @property
    def done(self):
        return True

    def is_capturing(self):
        from woof.backend.facade import _capture
        return _capture.recording() is not None

    def begin_capture(self, mode=None):
        # the launches until end_capture are recorded, not run (_capture)
        from woof.backend.facade import _capture
        _capture.begin(self)

    def end_capture(self):
        from woof.backend.facade import _capture
        return _Graph(_capture.end(self))

    def launch_host_func(self, callback, arg):
        from woof.backend.facade import _capture
        if _capture.record_host(callback, arg):
            return
        _drain()
        callback(arg)


Stream.null = Stream(null=True)


def get_current_stream(device_id=None):
    return getattr(_STREAMS, "current", None) or Stream.null


@functools.lru_cache(maxsize=1)
def _lazy_events() -> bool:
    """``WOOF_METAL_LAZY_EVENTS=0`` makes an untimed event's record drain the queue again (A/B)."""
    return os.environ.get("WOOF_METAL_LAZY_EVENTS", "1") != "0"


class Event:
    def __init__(self, block=False, disable_timing=False, interprocess=False):
        self.t = None
        self.ptr = id(self)
        # An untimed event marks a point that only its own waits read, so
        # recording it need not drain the queue (WOOF_METAL_LAZY_EVENTS=0
        # restores the drain).  The record queues a one-byte marker behind
        # everything this thread has queued, and a wait evaluates the marker:
        # the point CUDA's event waits for, from any thread (a drain reaches
        # only the waiting thread's own MLX stream).
        self._lazy = bool(disable_timing) and _lazy_events()
        self._marker = None
        self._thread = None

    def record(self, stream=None):
        from woof.backend.facade import _capture
        if _capture.record_event(self):
            return
        if self._lazy:
            from woof.backend.facade._array import flush_pending
            if _capture.recording() is not None:
                _capture.refuse("a synchronize")
            mx = _mx()
            flush_pending()
            marker = mx.zeros((1,), dtype=mx.uint8)
            mx.async_eval(marker)
            self._marker, self._thread = marker, threading.get_ident()
            return
        _drain()
        self.t = time.perf_counter()

    def _wait(self):
        # Every waiter evaluates the marker (several threads may wait on one
        # event; an evaluated array returns at once), and it is dropped only
        # after the wait succeeded.  The marker is queued after the recorded
        # work on the recording thread's stream, and that stream completes in
        # order: the guarantee mx.synchronize(stream) itself rests on.
        marker = self._marker
        if marker is not None:
            _mx().eval(marker)
            self._marker = None

    def synchronize(self):
        if self._lazy:
            from woof.backend.facade import _capture
            if _capture.recording() is not None:
                _capture.refuse("a synchronize")
            self._wait()
            return
        _drain()

    @property
    def done(self):
        self._wait()
        return True


def get_elapsed_time(start: Event, end: Event) -> float:
    if start.t is None or end.t is None:
        raise RuntimeError("both events must be recorded")
    return (end.t - start.t) * 1e3


def _device_info():
    mx = _mx()
    getter = getattr(mx, "device_info", None) or mx.metal.device_info
    return getter()


def _mem_get_info():
    mx = _mx()
    info = _device_info()
    total = int(info.get("max_recommended_working_set_size") or info.get("memory_size"))
    used = int(mx.get_active_memory()) if hasattr(mx, "get_active_memory") else 0
    return max(total - used, 0), total


def _properties(device=0):
    info = _device_info()
    return {
        "name": str(info.get("device_name", "Apple GPU")).encode(),
        "totalGlobalMem": int(info.get("memory_size", 0)),
        "major": 0, "minor": 0,
        "multiProcessorCount": _attributes()["MultiProcessorCount"],
        "maxThreadsPerBlock": 1024,
        # resident threads per GPU core: only local-memory frames are priced
        # with it (woof.core.preflight), and Metal reports no CUDA frame
        "maxThreadsPerMultiProcessor": 1024,
        # registers per GPU core, as CUDA's occupancy arithmetic reads them
        # (MPAS Grell-Freitas sizes its column slab with it): Metal names no
        # register file, so CUDA's 64 Ki leaves the thread bound to decide
        "regsPerMultiprocessor": 65536, "regsPerBlock": 65536,
        "warpSize": 32,
        "sharedMemPerBlock": 32768,
        "architecture": str(info.get("architecture", "")),
    }


#: hostAlloc's blocks by host address: (host view, storage).  Memory is
#: unified, so a block is one Metal buffer seen two ways -- a NumPy view of
#: its bytes, and the facade storage kernels bind -- which is CUDA's mapped
#: page-locked memory (cudaHostAllocMapped) exactly.  It lives until freeHost.
_HOST_BLOCKS: dict = {}
#: Guards the registry. Concurrent ensemble members allocate and free blocks on their own threads, so
#: every reader iterates a snapshot taken under it (:func:`_host_blocks`) and never the live dict. THE BREAKAGE: a
#: Metal 8-member ensemble at ``max_ordinary_members_per_device = 8`` failed a member with "dictionary changed
#: size during iteration" in the launch path's table read while another member allocated (2026-12-13).
#: Re-entrant: ``_free_host`` runs as a finaliser, which Python can deliver to a thread already inside one of these
#: sections. With a plain lock that thread waited for itself: a Metal hex forecast hung while finishing (2026-12-22).
#: So no section may iterate the live dict.
_HOST_BLOCKS_LOCK = threading.RLock()


def _host_blocks():
    """A snapshot of the registry's ``(address, (host view, storage))`` pairs, safe to iterate on any thread."""
    with _HOST_BLOCKS_LOCK:
        # Listing the integer keys allocates nothing a collection could start in once it is reading. dict.copy() and
        # tuple(items()) do on Python 3.11, and a finaliser there broke them. A block freed meanwhile is left out.
        found = [(ptr, _HOST_BLOCKS.get(ptr)) for ptr in list(_HOST_BLOCKS)]
    return tuple(pair for pair in found if pair[1] is not None)


#: cudaMemoryType
_MEMORY_UNREGISTERED, _MEMORY_HOST, _MEMORY_DEVICE = 0, 1, 2


def _host_alloc(nbytes, flags=0):
    import mlx.core as mx
    from woof.backend.facade._array import ndarray
    block = ndarray((max(int(nbytes), 1),), np.uint8)
    st = block._st
    mx.eval(st.arr)
    host = np.asarray(memoryview(st.arr))
    ptr = int(host.ctypes.data)
    st.address()                  # registered, so its GPU address resolves (UnownedMemory)
    with _HOST_BLOCKS_LOCK:
        _HOST_BLOCKS[ptr] = (host, st)
    return ptr


def _free_host(ptr, st=None):
    """cudaFreeHost.  ``st``: free only that block -- a late finaliser of a
    freed block must not drop a new block MLX placed at the same address."""
    with _HOST_BLOCKS_LOCK:
        entry = _HOST_BLOCKS.get(int(ptr))
        if entry is not None and (st is None or entry[1] is st):
            _HOST_BLOCKS.pop(int(ptr), None)     # a finaliser delivered just above may have freed it


def _host_block_at(ptr):
    for base, (host, st) in _host_blocks():
        if base <= ptr < base + host.nbytes:
            return base, st
    return None


def _pointer_attributes(ptr):
    """cudaPointerGetAttributes: a hostAlloc block is page-locked host memory
    with a device address; a storage's GPU address is device memory."""
    from woof.backend.facade._array import storage_at
    ptr = int(ptr)
    found = _host_block_at(ptr)
    if found is not None:
        base, st = found
        return types.SimpleNamespace(type=_MEMORY_HOST, device=0, hostPointer=ptr,
                                     devicePointer=st.address() + (ptr - base))
    if storage_at(ptr) is not None:
        return types.SimpleNamespace(type=_MEMORY_DEVICE, device=0, hostPointer=0, devicePointer=ptr)
    return types.SimpleNamespace(type=_MEMORY_UNREGISTERED, device=-2, hostPointer=0, devicePointer=0)


#: cudaMemcpyKind
_MEMCPY_KINDS = dict(memcpyHostToHost=0, memcpyHostToDevice=1, memcpyDeviceToHost=2,
                     memcpyDeviceToDevice=3, memcpyDefault=4)


def _bytes_view(ptr, nbytes):
    """``nbytes`` at address ``ptr``: a uint8 facade view of the storage that
    handed the address out, or None for host memory."""
    from woof.backend.facade._array import ndarray, storage_at
    found = storage_at(int(ptr))
    if found is None:
        return None
    st, offset = found
    if offset + nbytes > st.nbytes:
        raise ValueError("cudaMemcpy range runs past the end of its device allocation")
    return ndarray((int(nbytes),), np.uint8, _storage=st, _offset=offset)


def _land_host_block(view):
    """A write into a hostAlloc block is complete when the call returns, as a
    cudaMemcpy into page-locked memory is: the host reads the block in place
    (its NumPy view) with no facade read to evaluate it first."""
    root = view._st.buffer_root()
    if any(st.buffer_root() is root for _base, (_host, st) in _host_blocks()):
        _mx().eval(view._st.arr)


def _memcpy(dst, src, size, kind=4):
    """cudaMemcpy over raw addresses: a device side is a facade storage's GPU
    address (``a.data.ptr``), a host side any process address.  Memory is
    unified and the facade orders work itself, so the copy is complete when
    this returns; the kind is implied by the addresses (cudaMemcpyDefault)."""
    import ctypes
    size = int(size)
    if size <= 0:
        return
    source = _bytes_view(src, size)
    data = source.get() if source is not None else \
        np.frombuffer((ctypes.c_char * size).from_address(int(src)), np.uint8).copy()
    target = _bytes_view(dst, size)
    if target is not None:
        target.set(data)
        _land_host_block(target)
    else:
        ctypes.memmove(int(dst), data.ctypes.data, size)


def _memcpy_async(dst, src, size, kind=4, stream=0):
    _memcpy(dst, src, size, kind)


def _read_bytes(ptr, nbytes):
    import ctypes
    view = _bytes_view(ptr, nbytes)
    if view is not None:
        return view.get()
    return np.frombuffer((ctypes.c_char * nbytes).from_address(int(ptr)), np.uint8).copy()


def _write_bytes(ptr, data):
    import ctypes
    view = _bytes_view(ptr, data.size)
    if view is not None:
        view.set(data)
        _land_host_block(view)
    else:
        ctypes.memmove(int(ptr), data.ctypes.data, data.size)


def _copy_boxes(dst, dst_pitch, dst_plane, src, src_pitch, src_plane, width, height, depth):
    """``depth`` planes of ``height`` rows of ``width`` bytes, each side with
    its own row and plane pitch: one read of the source span and one
    read-modify-write of the destination span."""
    if not (width and height and depth):
        return
    span = lambda pitch, plane: plane * (depth - 1) + pitch * (height - 1) + width
    rows = np.lib.stride_tricks.as_strided(
        _read_bytes(src, span(src_pitch, src_plane)), (depth, height, width), (src_plane, src_pitch, 1))
    dspan = span(dst_pitch, dst_plane)
    if dst_pitch == width and dst_plane == width * height:
        target = np.ascontiguousarray(rows).reshape(-1)
    else:
        target = _read_bytes(dst, dspan)
        np.lib.stride_tricks.as_strided(target, (depth, height, width),
                                        (dst_plane, dst_pitch, 1))[...] = rows
    _write_bytes(dst, target)


def _memcpy2d(dst, dpitch, src, spitch, width, height, kind=4, stream=0):
    """cudaMemcpy2D(Async): ``height`` rows of ``width`` bytes."""
    _copy_boxes(dst, int(dpitch), 0, src, int(spitch), 0, int(width), int(height), 1)


def _memcpy3d(params, stream=0):
    """cudaMemcpy3D(Async) from a pointer to cudaMemcpy3DParms (x86-64 layout,
    pitched pointers only): the box ``extent`` at srcPos to dstPos."""
    import ctypes
    words = (ctypes.c_size_t * 20).from_address(int(params))
    if words[0] or words[8]:
        raise AttributeError("cudaMemcpy3D with CUDA arrays is not supported by woof's mlx backend")
    (sx, sy, sz), (sptr, spitch, _sxs, sysize) = words[1:4], words[4:8]
    (dx, dy, dz), (dptr, dpitch, _dxs, dysize) = words[9:12], words[12:16]
    width, height, depth = words[16:19]
    _copy_boxes(dptr + dz * dpitch * dysize + dy * dpitch + dx, dpitch, dpitch * dysize,
                sptr + sz * spitch * sysize + sy * spitch + sx, spitch, spitch * sysize,
                width, height, depth)


def _memset(ptr, value, size):
    view = _bytes_view(ptr, int(size))
    if view is None:
        import ctypes
        ctypes.memset(int(ptr), int(value), int(size))
    else:
        view.fill(np.uint8(int(value) & 0xFF))
        _land_host_block(view)


#: cudaDeviceAttr's numbers for the attributes _attributes answers.
_DEVICE_ATTRIBUTE_IDS = {
    "MaxThreadsPerBlock": 1, "MaxBlockDimX": 2, "MaxBlockDimY": 3, "MaxBlockDimZ": 4,
    "MaxGridDimX": 5, "MaxGridDimY": 6, "MaxGridDimZ": 7, "MaxSharedMemoryPerBlock": 8,
    "WarpSize": 10, "MaxRegistersPerBlock": 12, "MultiProcessorCount": 16, "ConcurrentKernels": 31,
    "MaxThreadsPerMultiProcessor": 39, "UnifiedAddressing": 41, "ComputeCapabilityMajor": 75,
    "ComputeCapabilityMinor": 76, "MaxSharedMemoryPerMultiprocessor": 81,
    "MaxRegistersPerMultiprocessor": 82, "ManagedMemory": 83, "MaxSharedMemoryPerBlockOptin": 97,
}


def _device_get_attribute(attribute, device=0):
    """cudaDeviceGetAttribute: the same answers as Device().attributes."""
    for name, number in _DEVICE_ATTRIBUTE_IDS.items():
        if number == int(attribute):
            return _attributes()[name]
    raise RuntimeError(f"cudaErrorInvalidValue: device attribute {attribute} (woof mlx backend)")


runtime = types.SimpleNamespace(
    memcpy=_memcpy, memcpyAsync=_memcpy_async, memset=_memset,
    memcpy2D=_memcpy2d, memcpy2DAsync=_memcpy2d, memcpy3D=_memcpy3d, memcpy3DAsync=_memcpy3d,
    memsetAsync=lambda ptr, value, size, stream=0: _memset(ptr, value, size),
    **_MEMCPY_KINDS,
    getDevice=lambda: 0,
    setDevice=lambda d: Device(d) and None,
    getDeviceCount=lambda: 1,
    memGetInfo=_mem_get_info,
    deviceSynchronize=_drain,
    hostAlloc=_host_alloc,
    pointerGetAttributes=_pointer_attributes,
    memoryTypeHost=_MEMORY_HOST,
    memoryTypeDevice=_MEMORY_DEVICE,
    # cudaDeviceGetLimit: Metal has no CUDA stack/heap limit to report (0)
    deviceGetLimit=lambda limit: 0,
    # cudaDeviceSetLimit: nothing to raise (the stack is the pipeline's own)
    deviceSetLimit=lambda limit, value: None,
    cudaLimitStackSize=0, cudaLimitPrintfFifoSize=1, cudaLimitMallocHeapSize=2,
    freeHost=_free_host,
    getDeviceProperties=_properties,
    deviceGetAttribute=_device_get_attribute,
    **{f"cudaDevAttr{name}": number for name, number in _DEVICE_ATTRIBUTE_IDS.items()},
    runtimeGetVersion=lambda: 0,
    deviceGetPCIBusId=lambda device=0: _PCI_BUS_ID,
    # one device: a peer copy is a copy
    memcpyPeer=lambda dst, dst_dev, src, src_dev, size: _memcpy(dst, src, size, 3),
    memcpyPeerAsync=lambda dst, dst_dev, src, src_dev, size, stream=0: _memcpy(dst, src, size, 3),
    driverGetVersion=lambda: 0,
    is_hip=False,
    CUDARuntimeError=RuntimeError,
    # cudaStreamCaptureMode: Stream.begin_capture records under any mode (_capture)
    streamCaptureModeGlobal=0, streamCaptureModeThreadLocal=1, streamCaptureModeRelaxed=2,
)


#: the pool limit in force ("size") and MLX's own limit from before it ("default"); empty with no limit
_POOL_LIMIT: dict = {}


class _MemoryPool:
    def __init__(self, allocator=None):
        # CuPy's pool draws on ``allocator``; MLX's allocator is the facade's only one
        self.allocator = allocator

    def used_bytes(self):
        """Bytes in live facade arrays, in CuPy's 512-byte units.

        The pending list holds each new storage until its value is encoded, so
        an array its caller already dropped (a refused snapshot's source) would
        still count: encoding the pending values first lets those go, as CuPy's
        count holds only allocations something still references."""
        from woof.backend.facade._array import LIVE_BYTES, PENDING, flush_pending
        if PENDING:
            flush_pending()
        return LIVE_BYTES[0]

    def total_bytes(self):
        mx = _mx()
        return self.used_bytes() + (int(mx.get_cache_memory()) if hasattr(mx, "get_cache_memory") else 0)

    def free_all_blocks(self, stream=None):
        mx = _mx()
        if hasattr(mx, "clear_cache"):
            mx.clear_cache()

    def set_limit(self, size=None, fraction=None):
        """CuPy's pool limit, in use and cached together (0: none).

        MLX's limit is softer: past it a new allocation first gives the cached
        buffers back and is then served, where CuPy raises.  The limit is the
        default pool's.  MLX has one allocator, so a private pool's limit is
        passed on only while the default pool has none, and is not reported:
        it says nothing about the room the rest of the process has."""
        mx = _mx()
        if size is None or not hasattr(mx, "set_memory_limit"):
            return
        size = int(size)
        if self is not _POOL:
            if size > 0 and not _POOL_LIMIT:
                mx.set_memory_limit(size)
            return
        if size > 0:
            before = mx.set_memory_limit(size)
            if not _POOL_LIMIT:
                _POOL_LIMIT["default"] = int(before)
            _POOL_LIMIT["size"] = size
        elif _POOL_LIMIT:
            mx.set_memory_limit(_POOL_LIMIT["default"])
            _POOL_LIMIT.clear()

    def get_limit(self):
        return _POOL_LIMIT.get("size", 0) if self is _POOL else 0

    def n_free_blocks(self):
        return 0

    def free_bytes(self):
        """Bytes the pool holds but does not lend: MLX's buffer cache."""
        mx = _mx()
        return int(mx.get_cache_memory()) if hasattr(mx, "get_cache_memory") else 0

    def malloc(self, size):
        """A fresh allocation of ``size`` bytes, as a MemoryPointer."""
        from woof.backend.facade._array import MemoryPointer, ndarray
        a = ndarray((max(int(size), 1),), np.uint8)
        return MemoryPointer(a._st, 0, int(size))


_POOL = _MemoryPool()
_PINNED = _MemoryPool()


def get_default_memory_pool():
    return _POOL


def get_default_pinned_memory_pool():
    return _PINNED


class _PinnedOwner:
    """What every array over one ``alloc_pinned_memory`` block ends up
    holding: the block's bytes, exported through ``__array_interface__``."""

    def __init__(self, ptr, nbytes):
        self.host, self.st = _HOST_BLOCKS[ptr]    # keeps the bytes mapped
        self.__array_interface__ = {"data": (ptr, False), "shape": (nbytes,),
                                    "typestr": "|u1", "version": 3}


class PinnedMemoryPointer(np.ndarray):
    """``cupy.cuda.alloc_pinned_memory``'s result: a hostAlloc block (so
    ``pointerGetAttributes`` reports page-locked host memory, as CuPy's
    pinned pool's blocks are), exported through the buffer protocol.

    A one-dimensional uint8 host array over the block, so the buffer protocol
    holds on every supported Python: a Python-level ``__buffer__`` is read
    from 3.12 only, and ``np.frombuffer(p)`` / ``np.ndarray(buffer=p)`` on
    3.11 would refuse it.  ``ptr``, ``size`` (bytes), ``len`` and ``int`` are
    CuPy's."""

    def __new__(cls, nbytes):
        import weakref
        ptr = _host_alloc(max(int(nbytes), 1))
        owner = _PinnedOwner(ptr, int(nbytes))
        self = np.asarray(owner).view(cls)
        self.ptr = ptr
        # freed when the last holder of its bytes goes.  The finaliser is on
        # ``owner``, not on this array: NumPy collapses a base chain past an
        # ndarray, so np.frombuffer(this) holds a plain view of the block and
        # not this object, and the block read as pageable while its bytes
        # were still in use.  A base that is not an ndarray ends the collapse.
        weakref.finalize(owner, _free_host, ptr, owner.st)
        return self

    def __array_finalize__(self, obj):
        if obj is not None and not hasattr(self, "ptr"):
            self.ptr = int(self.ctypes.data)     # a view: its own first byte

    def __int__(self):
        return int(self.ptr)

    def __bool__(self):
        return True

    def __reduce__(self):
        raise TypeError("a page-locked host block cannot be pickled")


class PinnedMemory(PinnedMemoryPointer):
    """``cupy.cuda.PinnedMemory(size, flags)``: a page-locked host block of
    ``size`` bytes (hostAlloc; ``flags`` as CuPy's, unused: the block is
    unified memory the GPU reads either way), held as long as the object.
    The regional adjoint's host checkpoints (``woof.ad.regional.cases``'
    ``_PinnedSlab``) stage the model state through one."""

    def __new__(cls, size, flags=0):
        return super().__new__(cls, size)


def _pinned_pointer(mem, offset=0):
    """``cupy.cuda.pinned_memory.PinnedMemoryPointer(mem, offset)``: the
    bytes of ``mem`` from ``offset``, holding the block."""
    view = mem[int(offset):]
    view.ptr = mem.ptr + int(offset)
    return view


#: ``from cupy.cuda import pinned_memory`` (woof.io.restart.HostBuffer: the
#: restart staging buffer and the streamed relocation's host snapshot).
pinned_memory = types.ModuleType("cupy.cuda.pinned_memory")
pinned_memory.PinnedMemory = PinnedMemory
pinned_memory.PinnedMemoryPointer = _pinned_pointer


def alloc(size):
    """``cupy.cuda.alloc``: a fresh device allocation of ``size`` bytes from
    the pool, untyped (an ndarray over it with ``memptr=`` takes its dtype),
    as CuPy's is.  The regional adjoint reads a spilled tape copy back so."""
    mem = _POOL.malloc(size)
    mem.untyped = True
    return mem


def alloc_pinned_memory(nbytes):
    return PinnedMemoryPointer(nbytes)


def set_allocator(allocator=None):
    return None


def set_pinned_memory_allocator(allocator=None):
    return None


class MemoryHook:
    """CuPy's memory hook: entered with ``with``, told of every device
    allocation (a new facade storage).  Frees are not reported."""
    name = "MemoryHook"

    def __enter__(self):
        from woof.backend.facade._array import MEMORY_HOOKS
        MEMORY_HOOKS.append(self)
        return self

    def __exit__(self, *exc):
        from woof.backend.facade._array import MEMORY_HOOKS
        if self in MEMORY_HOOKS:
            MEMORY_HOOKS.remove(self)
        return False

    def malloc_preprocess(self, **kw):
        pass

    def malloc_postprocess(self, **kw):
        pass

    def alloc_preprocess(self, **kw):
        pass

    def alloc_postprocess(self, **kw):
        pass

    def free_preprocess(self, **kw):
        pass

    def free_postprocess(self, **kw):
        pass


class _Graph:
    """A captured CUDA graph: the recorded launches, run again in order by
    each ``launch`` (woof.backend.facade._capture)."""

    def __init__(self, steps=()):
        self._steps = list(steps)

    def launch(self, stream=None):
        from woof.backend.facade import _capture
        _capture.replay(self._steps)

    def upload(self, stream=None):
        return None


def is_available():
    return True


profiler = types.SimpleNamespace(start=lambda: None, stop=lambda: None)
nvtx = types.SimpleNamespace(RangePush=lambda *a, **k: None, RangePop=lambda: None,
                             Mark=lambda *a, **k: None)
#: ``from cupy.cuda import memory_hook`` (tilestream.vram's DeviceLedger)
memory_hook = types.SimpleNamespace(MemoryHook=MemoryHook)
memory = types.SimpleNamespace(MemoryPool=_MemoryPool, OutOfMemoryError=MemoryError,
                               set_allocator=set_allocator)
MemoryPool = _MemoryPool
PinnedMemoryPool = _MemoryPool


def get_allocator():
    return None


class using_allocator:
    """``with cp.cuda.using_allocator(alloc):`` -- MLX owns allocation; the
    allocator is not consulted."""

    def __init__(self, allocator=None):
        self.allocator = allocator

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False
def _compile_using_nvrtc(source, options=(), arch=None, filename="kern.cu", name_expressions=None,
                         log_stream=None, cache_in_memory=False, jitify=False, method=None):
    """CuPy's direct NVRTC call: a translated image and no name mapping
    (the loaded module's ``get_function`` takes each name expression).
    The unit is translated and its Metal library built here, so a unit that
    does not compile fails at this call, as it does under NVRTC; loading the
    image (``function.Module().load``) then finds the library built."""
    image = translated_image(source, tuple(options or ()), filename, name_expressions)
    _FunctionModule().load(image)
    return image, None


def _compile_with_cache_cuda(source, options, arch=None, cache_dir=None, extra_source=None,
                             backend="nvrtc", enable_cooperative_groups=False, name_expressions=None,
                             log_stream=None, jitify=False, *args, **kwargs):
    """CuPy's cached compile behind every RawModule: the translated module."""
    module = _FunctionModule()
    module.load(translated_image(source, tuple(options or ()), "kern.cu", name_expressions))
    return module


class _NVRTCProgram:
    """Present so woof's NVRTC option hooks (woof.numerics, woof.wrf_exact,
    woof.cuda_subnormals) install; the facade never runs NVRTC."""

    def __init__(self, src, name="kern.cu", *args, **kwargs):
        self.src = src

    def compile(self, options=(), log_stream=None):
        raise AttributeError("NVRTC is not available on woof's mlx backend")


def _get_bool_env_variable(name, default):
    """CuPy's compiler._get_bool_env_variable: an integer 1 is true, an empty
    or unset variable the default, anything else false."""
    import os
    value = os.environ.get(name)
    if not value:
        return default
    try:
        return int(value) == 1
    except ValueError:
        return False


compiler = types.SimpleNamespace(
    CompileException=RuntimeError, compile_using_nvrtc=_compile_using_nvrtc,
    _get_bool_env_variable=_get_bool_env_variable,
    # CuPy's raw route under compile_using_nvrtc (woof.kernel_aot wraps it)
    _compile_using_nvrtc_no_warning=_compile_using_nvrtc,
    _compile_with_cache_cuda=_compile_with_cache_cuda, _NVRTCProgram=_NVRTCProgram,
    _get_arch=lambda: "metal",
    # the architecture translated units are preprocessed for (__CUDA_ARCH__)
    _get_arch_for_options_for_nvrtc=lambda arch=None: _nvrtc_arch())


def _nvrtc_arch():
    from woof.backend.translate import CUDA_ARCH
    return f"-arch=compute_{CUDA_ARCH // 10}", "ptx"


def _func_get_attribute(attribute, function_ptr):
    """CUfunction attributes: Metal has no CUDA local frame, registers or
    PTX version to report; 0 for each (max threads: the pipeline's own
    limit is checked at launch)."""
    return 0


def _occupancy_max_active_blocks(function_ptr, block_size, dynamic_smem_bytes=0):
    """cuOccupancyMaxActiveBlocksPerMultiprocessor: the blocks of
    ``block_size`` threads one core's thread budget holds (no register or
    local-frame limit to report).  Callers size column tiles with it; the
    tile does not change any kernel's words."""
    per_core = int(_attributes()["MaxThreadsPerMultiProcessor"])
    return max(1, per_core // max(1, int(block_size)))


driver = types.SimpleNamespace(
    CUDADriverError=RuntimeError, funcGetAttribute=_func_get_attribute,
    occupancyMaxActiveBlocksPerMultiprocessor=_occupancy_max_active_blocks,
    CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK=0, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES=1,
    CU_FUNC_ATTRIBUTE_CONST_SIZE_BYTES=2, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES=3,
    CU_FUNC_ATTRIBUTE_NUM_REGS=4, CU_FUNC_ATTRIBUTE_PTX_VERSION=5,
    CU_FUNC_ATTRIBUTE_BINARY_VERSION=6,
    # a context exists once the backend is installed (one per process)
    ctxGetCurrent=lambda: 1)

class _NvrtcProgram:
    def __init__(self, source, name, headers=(), include_names=()):
        self.source, self.name = source, name or "kern.cu"
        self.headers = dict(zip(include_names or (), headers or ()))
        self.image, self.log = None, ""


def _compile_program(program, options=()):
    """nvrtcCompileProgram: translate and build the unit (the image is what
    getPTX/getCUBIN hand back; ``function.Module().load`` takes it).  The
    in-memory headers of nvrtcCreateProgram are written to a directory the
    preprocessor searches."""
    options = tuple(str(o) for o in options or ())
    if program.headers:
        import hashlib
        import tempfile
        from pathlib import Path
        digest = hashlib.sha256(repr(sorted(program.headers.items())).encode()).hexdigest()[:16]
        root = Path(tempfile.gettempdir()) / f"woof-nvrtc-headers-{digest}"
        for name, text in program.headers.items():
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text if isinstance(text, str) else text.decode())
        options += (f"-I{root}",)
    try:
        program.image = _compile_using_nvrtc(program.source, options, filename=program.name)[0]
    except Exception as exc:
        program.log = str(exc)
        raise RuntimeError(f"NVRTC_ERROR_COMPILATION (woof mlx backend): {exc}") from exc


#: No NVRTC: version (0, 0) so a receipt header cannot be mistaken for a
#: CUDA build (the facade's cupy.__version__ names the backend).  The
#: program API compiles through the translator.
nvrtc = types.SimpleNamespace(
    getVersion=lambda: (0, 0), NVRTCError=RuntimeError,
    createProgram=_NvrtcProgram, compileProgram=_compile_program,
    getPTX=lambda program: program.image, getCUBIN=lambda program: program.image,
    getProgramLog=lambda program: program.log, destroyProgram=lambda program: None)


# ---------------------------------------------------------------- direct NVRTC route

_MARK = b"// woof-metal-image "


def translated_image(source: str, options: tuple, filename: str = "kern.cu", name_expressions=None) -> bytes:
    """What woof.nvrtc_ptx_cache.compile_using_nvrtc returns on a facade
    backend: PTX-looking (callers test ``startswith(b"//")``) and
    self-contained -- the source and options travel compressed inside it,
    so an image read back from any cache still loads."""
    import hashlib
    import json
    import zlib
    data = {"source": source, "options": list(options), "filename": filename}
    if name_expressions:
        data["name_expressions"] = [str(e) for e in name_expressions]
    payload = zlib.compress(json.dumps(data).encode())
    digest = hashlib.sha256(payload).hexdigest()
    return _MARK + digest.encode() + b"\n" + payload


def _read_image(image: bytes):
    import json
    import zlib
    head, _, payload = image.partition(b"\n")
    if not head.startswith(_MARK):
        raise RuntimeError("the mlx backend loads only images from woof's compile route "
                           "(compiled PTX/cubin cannot run on Metal)")
    data = json.loads(zlib.decompress(payload))
    return (data["source"], tuple(data["options"]), data["filename"], head[len(_MARK):].decode(),
            tuple(data.get("name_expressions") or ()))


class _FunctionModule:
    """``cupy.cuda.function.Module``: load(image) -> a translated module."""

    def __init__(self):
        self._module = None

    def load(self, image):
        if isinstance(image, str):
            image = image.encode()
        source, options, filename, digest, names = _read_image(bytes(image))
        from woof.backend.metal.loader import load_unit
        self._module = load_unit(filename.rsplit(".", 1)[0] + ":" + digest[:12], source, options=options,
                                 name_expressions=names)

    def load_file(self, path):
        with open(path, "rb") as f:
            self.load(f.read())

    def get_function(self, name):
        return self._module.get_function(name)

    def get_global_var(self, name):
        return self._module.get_global(name)

    get_global = get_global_var


function = types.SimpleNamespace(Module=_FunctionModule, Function=object)


def UnownedMemory(ptr, size, owner, device_id=-1):
    """CuPy wraps a raw address.  The facade's module globals are already
    MemoryPointers (loader.get_global_var), so that pointer is the memory;
    an integer must be a GPU address a storage handed out (a hostAlloc
    block's device pointer, or ``a.data.ptr``).  A hostAlloc block is
    untyped bytes, so an ndarray over it takes the dtype it asks for."""
    from woof.backend.facade._array import MemoryPointer, storage_at
    if isinstance(ptr, MemoryPointer):
        return ptr
    found = storage_at(int(ptr))
    if found is None:
        raise AttributeError("cupy.cuda.UnownedMemory over an address no facade storage handed out")
    st, offset = found
    return MemoryPointer(st, offset, int(size),
                         untyped=any(block is st for _base, (_host, block) in _host_blocks()))


def _memory_pointer(mem, offset=0):
    """``cupy.cuda.MemoryPointer(mem, offset)``: over facade storage, or over
    a MemoryPointer standing for its memory (UnownedMemory above)."""
    from woof.backend.facade._array import MemoryPointer
    if isinstance(mem, MemoryPointer):
        return MemoryPointer(mem.storage, mem.offset + int(offset), untyped=mem.untyped)
    return MemoryPointer(mem, offset)


def __getattr__(name):
    if name == "MemoryPointer":
        return _memory_pointer
    if name == "cufft":
        from woof.backend.facade import cufft
        return cufft
    raise AttributeError(f"cupy.cuda.{name} is not implemented by woof's mlx backend")


# `import cupy.cuda.compiler` / `from cupy.cuda.runtime import ...`: Python
# finds a submodule already in sys.modules without asking the parent for a
# package path.
import sys as _sys  # noqa: E402

for _name in ("compiler", "runtime", "driver", "nvrtc", "function", "memory_hook",
              "pinned_memory"):
    _sys.modules.setdefault(f"cupy.cuda.{_name}", globals()[_name])
# CuPy's low-level bindings package, by the names woof imports them
for _name, _value in (("cupy_backends.cuda.api.runtime", runtime), ("cupy_backends.cuda.api.driver", driver),
                      ("cupy_backends.cuda.libs.nvrtc", nvrtc)):
    _sys.modules.setdefault(_name, _value)
