"""Build and load ``_woof_metal_launch``, the in-place Metal launcher.

The extension links against the installed MLX and must share its nanobind
internals ABI, so it is built on the machine that runs it, once per
(source, MLX, nanobind, Python) combination, into a persistent cache:
``$WOOF_METAL_EXT_DIR``, else ``$XDG_CACHE_HOME/woof/metal-ext`` (default
``~/.cache/woof/metal-ext``).  The build needs CMake and the Xcode Command
Line Tools' clang; it does not need the offline ``metal`` compiler, because
every kernel compiles at run time through Metal's own source compiler.
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
import shutil
import subprocess
import sys
import sysconfig
import threading
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCES = (HERE / "launch.cpp", HERE / "CMakeLists.txt")
MODULE = "_woof_metal_launch"

#: Environment override for the build cache directory.
BUILD_DIR_ENV = "WOOF_METAL_EXT_DIR"

#: Environment override for the pipeline archive directory ("off": none).
PIPELINE_DIR_ENV = "WOOF_METAL_PIPELINE_DIR"

#: Environment override for the compiled-library directory ("off": none).
LIBRARY_DIR_ENV = "WOOF_METAL_LIBRARY_DIR"


def cache_root() -> Path:
    env = os.environ.get(BUILD_DIR_ENV)
    if env:
        return Path(env).expanduser()
    base = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return (base / "woof" / "metal-ext").expanduser()


def pipeline_root() -> Path | None:
    """Where built pipelines persist as Metal binary archives (launch.cpp
    ``pipeline_for``): ``$WOOF_METAL_PIPELINE_DIR``, else ``metal-pipelines``
    beside the extension cache.  A cold unit's pipelines are most of its
    compile time (CLM lake's step kernel: about 20 minutes)."""
    env = os.environ.get(PIPELINE_DIR_ENV)
    if env in ("off", "0"):
        return None
    return Path(env).expanduser() if env else cache_root().parent / "metal-pipelines"


def library_root() -> Path | None:
    """Where compiled units persist as serialized Metal dynamic libraries
    (woof.backend.metal.dylib; launch.cpp ``dynamic_library_for``):
    ``$WOOF_METAL_LIBRARY_DIR``, else ``metal-libraries`` beside the
    extension cache.  A unit loaded from here compiles only its thin kernel
    library, whatever the OS shader cache has kept."""
    env = os.environ.get(LIBRARY_DIR_ENV)
    if env in ("off", "0"):
        return None
    return Path(env).expanduser() if env else cache_root().parent / "metal-libraries"


def build_key() -> str:
    """Everything the binary depends on: our sources and the ABI peers."""
    import mlx.core as mx
    import nanobind
    digest = hashlib.sha256()
    for path in SOURCES:
        digest.update(path.name.encode() + b"\0" + path.read_bytes() + b"\0")
    for part in (mx.__version__, nanobind.__version__,
                 sysconfig.get_config_var("EXT_SUFFIX") or "", sys.version):
        digest.update(part.encode() + b"\0")
    return digest.hexdigest()[:20]


def _built_module(directory: Path) -> Path | None:
    suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    candidate = directory / f"{MODULE}{suffix}"
    return candidate if candidate.is_file() else None


def build(directory: Path) -> Path:
    """Configure and build into ``directory``; returns the module path.

    Concurrent first uses (pytest-xdist workers and the subprocesses they
    start) used to configure one shared build tree at once, and CMake's
    compiler check failed.  The build now runs under an exclusive lock on
    ``directory/.lock``, in a tree and staging directory of its own, and the
    module is moved into ``directory`` in one rename: a process waiting on
    the lock finds the finished module, and none loads a half-linked one."""
    import fcntl
    with open(directory / ".lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        built = _built_module(directory)
        if built is not None:
            return built
        stage = directory / f"stage-{os.getpid()}"
        try:
            staged = _build_into(stage)
            built = directory / staged.name
            os.replace(staged, built)
        finally:
            shutil.rmtree(stage, ignore_errors=True)
        return built


def _build_into(directory: Path) -> Path:
    import mlx
    cmake = shutil.which("cmake")
    if cmake is None:
        raise RuntimeError("building woof's Metal launcher needs cmake on PATH")
    mlx_root = Path(mlx.__path__[0])
    work = directory / "build"
    work.mkdir(parents=True, exist_ok=True)
    configure = [
        cmake, "-S", str(HERE), "-B", str(work),
        "-DCMAKE_BUILD_TYPE=Release",
        f"-DPython_EXECUTABLE={sys.executable}",
        f"-DMLX_ROOT={mlx_root}",
        f"-DCMAKE_PREFIX_PATH={mlx_root}",
        f"-DWOOF_EXT_OUTPUT_DIR={directory}",
        "-DCMAKE_OSX_DEPLOYMENT_TARGET=14.0",
    ]
    if shutil.which("ninja"):
        configure += ["-G", "Ninja"]
    for command in (configure, [cmake, "--build", str(work), "--config", "Release"]):
        result = subprocess.run(command, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(
                f"building {MODULE} failed ({' '.join(command[:2])} ...):\n"
                + result.stdout[-4000:] + result.stderr[-4000:])
    built = _built_module(directory)
    if built is None:
        raise RuntimeError(f"{MODULE} build reported success but left no module in {directory}")
    return built


_LOAD_LOCK = threading.RLock()


def load():
    """The ``_woof_metal_launch`` module, building it on first use.

    One loader at a time: ``lru_cache`` alone lets two threads (the kernel
    prewarm pool, or rank threads on a free-threaded interpreter) both run
    the first load, executing the module twice."""
    with _LOAD_LOCK:
        return _load()


@lru_cache(maxsize=1)
def _load():
    if sys.platform != "darwin":
        raise RuntimeError("woof's Metal launcher runs on macOS only")
    import mlx.core  # noqa: F401  -- registers mx.array before our module loads
    directory = cache_root() / build_key()
    path = _built_module(directory)
    if path is None:
        directory.mkdir(parents=True, exist_ok=True)
        path = build(directory)
    spec = importlib.util.spec_from_file_location(MODULE, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    archives = pipeline_root()
    if archives is not None:
        archives.mkdir(parents=True, exist_ok=True)
        module.set_pipeline_archive_dir(str(archives))
    libraries = library_root()
    if libraries is not None:
        libraries.mkdir(parents=True, exist_ok=True)
        module.set_library_dir(str(libraries))
    if GPU_TIMES_ENV in os.environ:
        _install_isolation(module, isolated=gpu_times_isolated())
    times = os.environ.get(GPU_TIMES_ENV, "").strip()
    if times and times not in ("0", "1"):
        import atexit
        atexit.register(write_gpu_times, module, times)
    return module


#: WOOF_METAL_GPU_TIMES: measure each launch's GPU time per kernel (launch.cpp);
#: a path (not 0 or 1) also writes them there as JSON when the process exits.
GPU_TIMES_ENV = "WOOF_METAL_GPU_TIMES"

#: WOOF_METAL_GPU_TIMES_ISOLATE (with WOOF_METAL_GPU_TIMES): each launch runs
#: alone in a command buffer the host waits for, after the lazy MLX work its
#: inputs needed, which is counted apart under "mlx<" + its key; facade writes
#: are keyed by their Python call site (launch.cpp; woof.backend.facade._write).
GPU_TIMES_ISOLATE_ENV = "WOOF_METAL_GPU_TIMES_ISOLATE"


def gpu_times_isolated() -> bool:
    """Whether launches are timed in isolation (keyed per call site)."""
    return (GPU_TIMES_ENV in os.environ
            and os.environ.get(GPU_TIMES_ISOLATE_ENV, "").strip() not in ("", "0"))


_BACKEND_DIR = str(HERE.parent.parent) + "/"     # .../woof/backend/

#: mlx.core's eval and synchronize as they were before _install_isolation
_RAW: dict = {}
_INSTALL_LOCK = threading.Lock()


def call_site(depth: int = 2) -> str:
    """The first caller outside woof.backend, as ``path:line`` from the
    package root: the key a GPU interval is counted under in isolation."""
    frame = sys._getframe(depth)
    while frame is not None and frame.f_code.co_filename.startswith(_BACKEND_DIR):
        frame = frame.f_back
    if frame is None:
        return "?"
    name = frame.f_code.co_filename
    root = name.rfind("/woof/")
    return f"{name[root + 1:] if root >= 0 else name}:{frame.f_lineno}"


def raw(name: str):
    """mlx.core's ``eval`` or ``synchronize`` without the isolation timing."""
    import mlx.core as mx
    return _RAW.get(name) or getattr(mx, name)


def run_launches_apart(module, arrays) -> None:
    """WOOF_METAL_GPU_TIMES_ISOLATE: run each unevaluated launch in the graph
    of ``arrays`` on its own, after the lazy MLX work its inputs need (counted
    under ``"mlx<" + its key``), waiting for each, so no launch is encoded
    inside, and counted with, a later eval's command buffer."""
    evaluate, sync = raw("eval"), raw("synchronize")
    sync()
    for launch in module.pending_launches(list(arrays)):
        key, inputs = module.launch_inputs(launch)
        if module.any_unscheduled(inputs):
            spent = module.time_current_buffer("mlx<" + key)
            evaluate(*inputs)
            sync()
            if spent:
                module.time_finished_buffer("mlx<" + key, spent)
        evaluate(launch)
        sync()


def _install_isolation(module, *, isolated: bool) -> None:
    """WOOF_METAL_GPU_TIMES: every explicit ``mx.eval`` and ``mx.async_eval``
    (the facade's pending values, reads, health checks) is counted under
    ``"mlx@" + its call site`` (its first command buffer), so ``gpu_busy``
    covers lazy MLX work too.  With WOOF_METAL_GPU_TIMES_ISOLATE each also
    waits for earlier work first and is waited for, so it is timed apart from
    the launches."""
    import mlx.core as mx
    with _INSTALL_LOCK:
        # load() is lru_cached, which does not stop two threads (the kernel
        # prewarm pool) building it at once: wrapping twice would make the
        # second wrapper's "raw" eval the first wrapper, and recurse.
        if _RAW:
            return
        _RAW.update(eval=mx.eval, synchronize=mx.synchronize)
        _wrap(module, mx, isolated)


def _wrap(module, mx, isolated: bool) -> None:
    sync = _RAW["synchronize"]

    def arrays(values, out):
        # The arrays of an eval's arguments, or None for a tree this does not walk.
        for value in values:
            if isinstance(value, mx.array):
                out.append(value)
            elif isinstance(value, (list, tuple)):
                if arrays(value, out) is None:
                    return None
            elif isinstance(value, dict):
                if arrays(value.values(), out) is None:
                    return None
            else:
                return None
        return out

    def timed(fn):
        def call(*args, **kwargs):
            found = None if kwargs else arrays(args, [])
            if found is not None and not module.any_unscheduled(found):
                # MLX encodes nothing for this call (every array is scheduled
                # already): no buffer to time, and nothing to wait for.
                return fn(*args, **kwargs)
            if isolated and found is not None:
                run_launches_apart(module, found)
            if isolated:
                sync()
            key = "mlx@" + call_site()
            spent = module.time_current_buffer(key)
            result = fn(*args, **kwargs)
            if isolated:
                sync()
                if spent:
                    module.time_finished_buffer(key, spent)
            return result
        call.__name__, call.__doc__ = fn.__name__, fn.__doc__
        return call

    mx.eval = timed(mx.eval)
    mx.async_eval = timed(mx.async_eval)


def write_gpu_times(module, path) -> None:
    """``{key: {"launches": n, "gpu_seconds": s, "min_ms": a, "max_ms": b}}``,
    slowest first, to ``path`` (``{pid}`` in it is this process's id)."""
    import json
    rows = sorted(module.gpu_times(), key=lambda row: -row[2])
    target = Path(str(path).replace("{pid}", str(os.getpid())))
    target.write_text(json.dumps({k: {"launches": n, "gpu_seconds": round(s, 6),
                                      "min_ms": round(lo * 1e3, 4), "max_ms": round(hi * 1e3, 4)}
                                  for k, n, s, lo, hi in rows}, indent=1), encoding="utf-8")
