"""Persistent images for the direct NVRTC route, with its options unchanged.

The legacy radiation units bypass RawModule to retain ``--ftz=false``.
That bypass also skips CuPy's disk cache. Store exactly the image returned
by ``compile_using_nvrtc`` (PTX or cubin), keyed by source, options, target
and the resolved compiler build. A missing, corrupt or unwritable cache
falls back to the original compiler call.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import struct
import tempfile
import threading
import time
from functools import lru_cache
from pathlib import Path

_SCHEMA = "gpuwm.direct-nvrtc.v1"
_MAGIC = (_SCHEMA + "\n").encode("ascii")
_MAX_HEADER_BYTES = 1024 * 1024
#: Most GiB the images may take on disk (a number; 0 keeps all). Past it the longest unused go first.
_LIMIT_ENV = "WOOF_NVRTC_CACHE_MAX_GB"
_LIMIT_GB = 4.0
_SCAN_BYTES = 64 * 1024 * 1024
#: Bytes this process wrote per folder since it last added the folder up.
_WRITTEN: dict[str, int] = {}
#: Images this process deleted to stay within the limit (woof.kernel_compile_notice counts files).
_deleted = 0
_EVENT_LOCK = threading.Lock()
_EVENTS: list[dict] = []
_NAMED_UNCACHED: set[str] = set()


def _external_dependencies(source: str, options: tuple[str, ...]) -> bool:
    # Preprocessing splices lines and treats comments as whitespace before
    # reading directives. Match the ordinary and digraph forms of '#'.
    directive_source = re.sub(r"\\\r?\n", "", source)
    directive_source = re.sub(r"/\*.*?\*/", " ", directive_source,
                              flags=re.DOTALL)
    if re.search(r"^\s*(?:#|%:)\s*(?:include|include_next|import)\b",
                 directive_source, flags=re.MULTILINE):
        return True
    # A "/*" inside a line comment pairs with a later "*/" and hides what lies between.
    if any(_INCLUDE_LINE.search(text) for text in _spellings(source)):
        return True
    # Include paths alone do not read a header, but accepting them would
    # make this key depend on unrecorded external search directories.
    return any(re.match(
        r"^(?:-I|-include|-imacros|-isystem|-iquote|-idirafter|"
        r"--(?:include-path|pre-include)(?:=|\s|$))", option)
        for option in options)


def _process_start() -> float:
    """When this process began (Unix seconds); at the latest when this module was read."""
    try:
        stat = Path("/proc/self/stat").read_text().rsplit(")", 1)[1].split()
        boot = next(int(line.split()[1]) for line in Path("/proc/stat").read_text().splitlines()
                    if line.startswith("btime "))
        # A container may count its boot time and the process's ticks from different starts.
        return min(_IMPORTED, boot + int(stat[19]) / os.sysconf("SC_CLK_TCK"))
    except (OSError, ValueError, IndexError, StopIteration, AttributeError):
        return _IMPORTED


_IMPORTED = time.time()
_NO_TRACE = re.compile(r"^(?:-include|--include(?!-path)|--?(?:imacros|isystem|iquote|idirafter|pre-include))")
#: ``#`` or ``%:`` with a comment or a line end before its word: the tracer does not read those.
_ODD_DIRECTIVE = re.compile(r"(?:#|%:)[^\S\n]*(?:/\*|\\?\r?\n)[^#]*?\binclude")
_INCLUDE_LINE = re.compile(r"""^[^\S\n]*(?:\#|%:)[^\S\n]*include[^\S\n]*(?:"([^"\n]+)"|<([^>\n]+)>)""", re.M)


def _spellings(text: str):
    """``text`` as written, with spliced lines joined, and with its comments blanked as well."""
    joined = re.sub(r"\\\r?\n", "", text)
    return text, joined, re.sub(r"/\*.*?\*/", " ", joined, flags=re.DOTALL)


def _conditional_headers(source: str) -> set[str]:
    """The header names ``source`` includes only inside ``#if`` blocks."""
    inside, outside, depth = set(), set(), 0
    # left to right, so a "/*" in a line comment ("see src/*") opens nothing
    text = re.sub(r'"(?:\\.|[^"\\\n])*"|/\*.*?\*/|//[^\n]*', lambda m: m[0] if m[0][0] == '"' else " ",
                  _spellings(source)[1], flags=re.DOTALL)
    for line in text.splitlines():
        word = re.match(r"\s*#\s*(if|endif)", line)
        if word:
            depth += 1 if word.group(1) == "if" else -1
        for name in filter(None, (part for row in _INCLUDE_LINE.findall(line) for part in row)):
            (inside if depth > 0 else outside).add(name)
    return inside - outside


def _untraced(text: str, folders, traced: set[str], skipped=frozenset()):
    """Why the headers ``text`` names may not be the ones traced, or None.  ``skipped``: names no folder holds."""
    from woof.kernel_dependencies import _BUILTIN
    if _ODD_DIRECTIVE.search(text):
        return "an include line is split over lines or comments"
    for quoted, angled in dict.fromkeys(row for form in _spellings(text) for row in _INCLUDE_LINE.findall(form)):
        name = quoted or angled
        found = [folder / name for folder in folders if (folder / name).is_file()]
        if not found and (angled in _BUILTIN or name in skipped):
            continue
        # A link: the compiler looks for nested headers beside the link, the tracer beside its target.
        if any(os.path.normpath(os.path.join(os.path.realpath(folder), name)) != os.path.realpath(folder / name)
               for folder in folders if (folder / name).is_file()):
            return f"{name} is reached through a link"
        if not found or not all(str(path.resolve()) in traced for path in found):
            return f"{name} could not be traced"
    return None


def _bound_headers(source: str, options: tuple[str, ...], filename: str):
    """``(rows, None)``: the path and SHA-256 of every header ``source`` reads, or ``(None, reason)``.

    ``rows`` is ``()`` for a source that includes nothing. FAST_SBM names its headers through ``-I``; its image
    was never stored, and every process without the kernel plan compiled it again (8 to 11 min on a loaded A6000).

    A header inside an ``#if`` block that no folder holds is left out: NVRTC stops at one it cannot open, so an image that was stored came from a
    compile that skipped the line (the Grell-Freitas unit's host-only ``<cstdlib>``; 4 to 8 min at every start).  When a
    folder holds it later it is a row, and the old image is no longer served.
    """
    if not _external_dependencies(source, options):
        return (), None
    from woof.kernel_dependencies import header_dependencies, include_roots
    if any(_NO_TRACE.match(option) for option in options):
        return None, "its options name headers this cache does not trace"
    roots = include_roots(options)
    if not all(root.is_absolute() for root in roots):
        return None, "its include folder depends on the working directory"
    path = Path(str(filename))
    folders = ([path.parent] if path.is_absolute() else []) + [Path.cwd(), *roots]
    try:
        skipped = set()
        rows = tuple((row["path"], row["sha256"])
                     for row in header_dependencies(source, options, filename, skipped=skipped))
        unbound = skipped - _conditional_headers(source)
        if unbound:
            return None, f"external header cannot be bound: {min(unbound)}"
        traced = {row[0] for row in rows}
        reason = _untraced(source, folders, traced, skipped)
        for name, digest in rows:
            data = Path(name).read_bytes()
            if hashlib.sha256(data).hexdigest() != digest:
                return None, f"{Path(name).name} changed while it was read"
            if re.search(rb"__(?:DATE|TIME|TIMESTAMP)__", data):
                return None, f"{Path(name).name} reads the time of the compile"
            reason = reason or _untraced(data.decode("utf-8", "replace"), [Path(name).parent, *folders], traced,
                                          skipped)
    except (OSError, ValueError) as error:
        return None, str(error)
    return (None, reason) if reason else (rows, None)


def _why_not_store(headers, source, options, filename):
    """Why an image just compiled may hold other header text than ``headers``, or None.

    The layers below keep images for the life of the process under keys without the headers' bytes
    (woof.kernel_plan's shared compiles, the shipped pack's folder digests). After an edit they can hand back
    the image of the old text, so nothing is stored when a header changed since the process began, nor when one of
    their folders did (a header deleted or a folder swapped leaves only old files to look at).
    """
    from woof.kernel_dependencies import include_roots
    if not headers:
        return None
    try:
        files = [Path(name) for name, _ in headers]
        for path in dict.fromkeys([*files, *(path.parent for path in files), *include_roots(options)]):
            if any(max(stat.st_ctime, stat.st_mtime) > _process_start() - 2.0
                   for stat in (os.stat(path), os.lstat(path))):
                return f"{path.name} was changed after this run started"
    except OSError as error:
        return str(error)
    return None if _bound_headers(source, options, filename)[0] == headers else "a header changed during the compile"


def _with_headers(identity, headers):
    """``identity`` with the headers' digests; unchanged for a source without headers, so its entries stay valid."""
    return {**identity, "headers": [list(row) for row in headers]} if headers else identity


def _say_uncached(filename, reason, seconds):
    """Name a slow kernel that cannot be kept, once: each start compiles it again."""
    if seconds < 1.0:
        return
    with _EVENT_LOCK:
        if filename in _NAMED_UNCACHED:
            return
        _NAMED_UNCACHED.add(filename)
    import sys
    print(f"woof: the kernel {filename} took {seconds:.0f} s to compile and is not kept on disk, so the next "
          f"start compiles it again ({reason})", file=sys.stderr, flush=True)


def cache_events(*, clear: bool = False) -> list[dict]:
    """Snapshot lookup and compile timings for an external startup receipt."""
    with _EVENT_LOCK:
        result = [dict(row) for row in _EVENTS]
        if clear:
            _EVENTS.clear()
    return result


def _compiler_runtime():
    import cupy
    from cupy.cuda import compiler
    return cupy, compiler


def _cache_directory(compiler):
    """Resolve CuPy's selected storage without inventing a directory default."""
    for name in ("get_cache_dir", "_get_cache_dir"):
        getter = getattr(compiler, name, None)
        if callable(getter):
            return Path(getter())
    # CuPy 14.2 moved directory selection into its pluggable storage backend.
    # The active disk instance also preserves an explicit programmatic path.
    disk_type = getattr(compiler, "_DiskKernelCacheBackend", None)
    backend = getattr(compiler, "_kernel_cache_backend", None)
    if isinstance(disk_type, type) and isinstance(backend, disk_type):
        return Path(backend._cache_dir)
    raise ValueError("CuPy has no resolved disk cache directory")


def _cupy_cache_key(compiler) -> str:
    """CuPy's key over its bundled headers: the private function CuPy up to 14.2 offered, else where 14.3 keeps it
    (woof.kernel_aot.cupy_cache_key; 14.3.0 removed ``_get_cupy_cache_key``)."""
    legacy = getattr(compiler, "_get_cupy_cache_key", None)
    if legacy is not None:
        return str(legacy())
    from woof.kernel_aot import cupy_cache_key
    return cupy_cache_key()


@lru_cache(maxsize=None)
def _compile_environment(compiler, arch: str, options: tuple[str, ...]):
    """CuPy's own full-build discriminator and effective target selector."""
    version = tuple(compiler._get_nvrtc_version())
    target = tuple(compiler._get_arch_for_options_for_nvrtc(arch))
    # CuPy uses this empty translation unit's banner in its own disk key:
    # getVersion alone cannot distinguish two NVRTC patch builds.
    banner = compiler._preprocess("", options, arch, "nvrtc")
    if not banner or "Compiler" not in banner:
        raise ValueError("the full NVRTC build is unresolved")
    compiler_source = Path(compiler.__file__).read_bytes()
    return {
        "nvrtc_version": list(version),
        "nvrtc_banner": banner,
        "target": list(target),
        "cupy_cache_key": _cupy_cache_key(compiler),
        "compiler_sha256": hashlib.sha256(compiler_source).hexdigest(),
    }


def _cache_identity(cupy, compiler, source, options, arch, filename):
    # No driver version: NVRTC's output does not depend on the driver, and keying on it made every box
    # whose driver reported another CUDA version (13030 on the R610 hosts) miss every baked entry,
    # sfclay's 115 s compile among them.  The NVRTC build, target and CuPy identity stay in the key.
    selected_arch = str(compiler._get_arch() if arch is None else arch)
    environment = _compile_environment(compiler, selected_arch, options)
    return {
        "schema": _SCHEMA,
        "source_sha256": hashlib.sha256(source.encode("utf-8")).hexdigest(),
        "options": list(options),
        "arch": selected_arch,
        "filename": filename,
        "cupy_version": str(cupy.__version__),
        **environment,
    }


def plan_probe(arguments, arch):
    """The entry a recorded kernel-plan request is stored under for ``arch`` (woof.kernel_plan replay).

    Normalize recorded options at the same boundary as the direct caller,
    including older plans captured before final WRF controls reached the key.
    """
    cupy, compiler = _compiler_runtime()
    from woof.numerics import effective_options
    options = effective_options(arguments["options"])
    headers, reason = _bound_headers(arguments["source"], options, arguments["filename"])
    if headers is None:
        raise ValueError(reason)
    identity = _with_headers(_cache_identity(cupy, compiler, arguments["source"], options,
                                             str(arch), arguments["filename"]), headers)
    return str(_cache_directory(compiler) / "gpuwm-direct-nvrtc" / (_entry_key(identity) + ".image"))


def _entry_lock(path: Path, identity, filename):
    """One process compiles a missing entry; the others wait and read it.

    The breakage this prevents: ``woof warm-kernels`` workers side by side
    compiled the same shared units at once (408 direct compiles for 60 images
    on a 4090).  No lock (a file system without locks, an unwritable cache)
    keeps the old behaviour.

    THE WAIT HAD NO END (2026-12-15, two processes on one empty cache, the
    radiation unit flg_gases.cu, real NVRTC).  This was a blocking ``flock``,
    which lives until the last copy of its descriptor closes: a run killed in
    its compile with a forked helper, a run that finished while a helper held
    a copy, and a run stopped in its compile each left the second run waiting
    past 60 s, silent.  Now the lock is freed by an explicit unlock, a waiter
    prints one line after 10 s, the lock of a holder that ended or stays
    stopped is taken over, and every wait ends once the entry is on disk or
    after 30 min (:mod:`woof.kernel_cache_lock`).  The entry is one rename,
    read back against its digest: a run never loads part of an image.  A
    holder on another machine, or in another container, meets only the limit.
    """
    from woof.kernel_cache_lock import held
    # Beside the entry directory, not in it: the directory holds entries only.
    locks = path.parent.with_name(path.parent.name + ".locks")
    return held(locks / (path.name + ".lock"), f"the kernel image of {filename}",
                ready=lambda: path.is_file() and _read_entry(path, identity) is not None)


def _entry_key(identity):
    encoded = json.dumps(identity, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _read_entry(path: Path, identity):
    try:
        with path.open("rb") as handle:
            if handle.read(len(_MAGIC)) != _MAGIC:
                return None
            raw_size = handle.read(4)
            if len(raw_size) != 4:
                return None
            size = struct.unpack("<I", raw_size)[0]
            if size > _MAX_HEADER_BYTES:
                return None
            header = json.loads(handle.read(size).decode("utf-8"))
            image = handle.read()
        if (header.get("identity") != identity or not image
                or header.get("image_sha256")
                != hashlib.sha256(image).hexdigest()):
            return None
        mapping = header.get("mapping")
        if mapping is not None and (not isinstance(mapping, dict) or any(
                not isinstance(k, str) or not isinstance(v, str)
                for k, v in mapping.items())):
            return None
        if header.get("image_type") == "str":
            image = image.decode("utf-8")
        elif header.get("image_type") != "bytes":
            return None
        return image, mapping
    except (OSError, ValueError, TypeError, AttributeError):
        return None


def _write_entry(path: Path, identity, image, mapping):
    if not isinstance(image, (bytes, str)) or not image:
        return False
    if mapping is not None and (not isinstance(mapping, dict) or any(
            not isinstance(k, str) or not isinstance(v, str)
            for k, v in mapping.items())):
        return False
    image_bytes = image.encode("utf-8") if isinstance(image, str) else image
    header = json.dumps({
        "identity": identity,
        "image_sha256": hashlib.sha256(image_bytes).hexdigest(),
        "image_type": "str" if isinstance(image, str) else "bytes",
        "mapping": mapping,
    }, sort_keys=True, separators=(",", ":")).encode("utf-8")
    temporary = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(_MAGIC + struct.pack("<I", len(header)) + header)
            handle.write(image_bytes)
        # One replacement publishes header and image together. Readers never
        # observe a partly written entry, including concurrent first starts.
        os.replace(temporary, path)
        temporary = None
        return True
    except OSError:
        return False
    finally:
        if temporary is not None:
            try:
                temporary.unlink()
            except OSError:
                pass


def images_deleted() -> int:
    """How many images this process has deleted to stay within the limit."""
    return _deleted


def _limit_bytes() -> float:
    """The limit in bytes; infinite for 0, below 0 and ``inf``; the default for text that is no number."""
    try:
        size = float(os.environ.get(_LIMIT_ENV, "") or _LIMIT_GB)
    except ValueError:
        size = _LIMIT_GB
    if size != size:
        size = _LIMIT_GB
    return size * 2**30 if size > 0 else float("inf")


def _keep_within_limit(path: Path) -> None:
    """Delete the longest unused images beside ``path`` until the folder is a tenth under its limit.

    Adds the folder up at a process's first write and after each further 64 MiB, not at every write. ``path``
    itself stays. A deleted image is only compiled again; a reader that has it open keeps its bytes.
    Processes that start together trim together: an image another one deleted first counts as freed here too.
    Without that, eight at once emptied the folder.
    """
    global _deleted
    limit, folder = _limit_bytes(), str(path.parent)
    try:
        size = path.stat().st_size
        with _EVENT_LOCK:
            seen = _WRITTEN.get(folder)
            _WRITTEN[folder] = (seen or 0) + size
            if limit == float("inf") or (seen is not None and _WRITTEN[folder] < _SCAN_BYTES):
                return
            _WRITTEN[folder] = 0
        rows = []
        with os.scandir(folder) as entries:
            for entry in entries:
                if entry.name.endswith(".image"):
                    with contextlib.suppress(OSError):
                        stat = entry.stat()
                        rows.append((max(stat.st_atime, stat.st_mtime), stat.st_size, entry.path))
        total = sum(row[1] for row in rows)
        if total <= limit:
            return
        for _, size, name in sorted(rows):
            if total <= 0.9 * limit:
                return
            if name == str(path):
                continue
            try:
                os.unlink(name)
                with _EVENT_LOCK:
                    _deleted += 1
            except FileNotFoundError:
                pass
            except OSError:
                continue
            total -= size
    except OSError:
        return


def _compile_and_store(compiler, source, options, arch, filename, path, identity, event,
                       name_expressions, log_stream, jitify, method, cache_in_memory):
    started = time.perf_counter()
    # Preserve the source, options and four positional arguments exactly.
    # RawModule would inject -ftz=true, which changes subnormal results.
    kwargs = {}
    for name, value in (("name_expressions", name_expressions),
                        ("log_stream", log_stream), ("jitify", jitify),
                        ("method", method)):
        if value is not None:
            kwargs[name] = value
    if cache_in_memory:
        kwargs["cache_in_memory"] = cache_in_memory
    if path is not None:
        # The kernel plan records this entry beside the request, so a later
        # start skips compiling it ahead when the entry is on disk.
        from woof import kernel_plan
        named = kernel_plan.cache_entry("woof.nvrtc_ptx_cache:plan_probe", path)
    else:
        named = contextlib.nullcontext()
    with named:
        result = compiler.compile_using_nvrtc(
            source, options, arch, filename, **kwargs)
    event["compile_seconds"] = time.perf_counter() - started
    if path is not None:
        reason = _why_not_store(tuple(map(tuple, identity.get("headers", ()))), source, options, filename)
        started = time.perf_counter()
        if reason is None:
            event["cache_written"] = _write_entry(path, identity, *result)
            if not event["cache_written"]:
                reason = "its cache file could not be written"
            else:
                _keep_within_limit(path)
        event["write_seconds"] = time.perf_counter() - started
        if reason is not None:
            _say_uncached(filename, reason, event["compile_seconds"])
    return result


def compile_using_nvrtc(source, options=(), arch=None, filename="kern.cu",
                        name_expressions=None, log_stream=None,
                        cache_in_memory=False, jitify=None, method=None):
    """CuPy's direct call with an exact-image persistent cache, default-on.

    A source's literal headers are part of the key by their bytes. Template expressions, other compiler
    modes and headers that cannot be traced take CuPy's original route, and a slow one is named once.
    """
    from woof.local_gpu import NO_LOCAL_GPU_ENV, no_local_gpu
    if no_local_gpu():
        raise RuntimeError(
            f"{NO_LOCAL_GPU_ENV} forbids local NVRTC compilation")
    from woof import backend
    if backend.active() != "cuda":
        # woof's facade backends: an image naming the source, which
        # cupy.cuda.function.Module().load translates (woof.backend.facade.cuda)
        # or builds for the host (woof.backend.hostfacade.cuda)
        if backend.active() == "host":
            from woof.backend.hostfacade.cuda import host_image
            return host_image(source, tuple(options or ()), filename), ""
        from woof.backend.facade.cuda import translated_image
        return translated_image(source, tuple(options or ()), filename, name_expressions), ""
    from woof.hip_backend import active, compile_source
    from woof.fp32 import as_written, source_for
    source = source_for(source, options)
    if active():
        return compile_source(source, options, arch, filename, name_expressions,
                              log_stream, cache_in_memory, jitify, method)
    cupy, compiler = _compiler_runtime()
    # Include every final arithmetic control before lookup, including WRF
    # exact controls otherwise injected only at the NVRTC program boundary.
    from woof.numerics import effective_options
    options = effective_options(options)
    began = time.perf_counter()
    event = {"filename": filename, "status": "bypass", "key": None,
             "identity_seconds": 0.0, "lookup_seconds": 0.0,
             "compile_seconds": 0.0, "write_seconds": 0.0,
             "cache_written": False}
    path = identity = reason = None
    headers = ()
    # asked for by the caller or the user: nothing to report
    wanted = (jitify is None and method is None and not cache_in_memory
              and os.environ.get("CUPY_CACHE_IN_MEMORY", "0") != "1")
    if name_expressions is not None:
        reason = "it is compiled for named template instances"
    elif any(word in source for word in ("__FILE__", "__DATE__", "__TIME__", "__TIMESTAMP__")):
        reason = "its source reads its file name or the time of the compile"
    else:
        headers, reason = _bound_headers(source, options, filename)
    if wanted and reason is None:
        try:
            identity = _with_headers(_cache_identity(
                cupy, compiler, source, options, arch, filename), headers)
            event["key"] = _entry_key(identity)
            path = _cache_directory(compiler) / "gpuwm-direct-nvrtc" / (
                event["key"] + ".image")
        except Exception:
            # Identity is optional; compilation remains the original route
            # when a CuPy release changes identity or storage accessors.
            path = identity = None
            reason = "this CuPy does not name its compiler or its cache folder"
    event["identity_seconds"] = time.perf_counter() - began
    if path is not None:
        lookup = time.perf_counter()
        hit = _read_entry(path, identity)
        event["lookup_seconds"] = time.perf_counter() - lookup
        if hit is not None:
            event["status"] = "hit"
            with contextlib.suppress(OSError):
                os.utime(path)    # last used, also on a disk mounted without access times
            result = hit
        else:
            event["status"] = "miss"
            result = None
    else:
        result = None
    if result is None:
        with (_entry_lock(path, identity, filename) if path is not None else contextlib.nullcontext()):
            if path is not None:
                # Another process may have written the entry while this one waited.
                result = _read_entry(path, identity)
                if result is not None:
                    event["status"] = "hit"
            if result is None:
                try:
                    result = _compile_and_store(compiler, source, options, arch, filename, path,
                                                identity, event, name_expressions, log_stream,
                                                jitify, method, cache_in_memory)
                except Exception as error:
                    given = as_written(source, error)
                    if given is None:
                        raise
    if result is None:       # its binary32 form does not compile: the text it was made from, under its own key
        return compile_using_nvrtc(given, options, arch, filename, name_expressions, log_stream,
                                   cache_in_memory, jitify, method)
    if wanted and reason is not None:
        _say_uncached(filename, reason, event["compile_seconds"])
    event["image_bytes"] = len(result[0])
    event["total_seconds"] = time.perf_counter() - began
    # A static-plan capture that found its image on disk stops here: it adds
    # no event to the run's startup receipt (woof.kernel_plan.ahead).
    from woof.kernel_plan import refuse_while_capturing
    refuse_while_capturing()
    with _EVENT_LOCK:
        _EVENTS.append(event)
    return result


__all__ = ["cache_events", "compile_using_nvrtc"]
