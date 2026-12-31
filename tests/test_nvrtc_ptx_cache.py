"""Cache reuse cannot substitute another source, compiler or option set."""
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest

from conftest import requires_gpu
from woof import nvrtc_ptx_cache as cache


class Compiler:
    def __init__(self, directory):
        self.directory = directory
        self.calls = []

    def get_cache_dir(self):
        return str(self.directory)

    def compile_using_nvrtc(self, source, options, arch, filename, **kwargs):
        self.calls.append((source, options, arch, filename, kwargs))
        return (source + repr(options)).encode(), None


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    compiler = Compiler(tmp_path / "cache")
    platform = {"arch": "120", "nvrtc_banner": "V13.4.92 CL-367"}
    monkeypatch.setattr(cache, "_compiler_runtime", lambda: (None, compiler))

    def identity(cupy, owner, source, options, arch, filename):
        return {"source": source, "options": list(options), "filename": filename,
                **platform, "arch": platform["arch"] if arch is None else arch}

    monkeypatch.setattr(cache, "_cache_identity", identity)
    # Runtime, compiler and identity are all host-only test doubles.
    # Keep the actual process ban and CUDA visibility unchanged.
    monkeypatch.setattr("woof.local_gpu.no_local_gpu", lambda: False)
    # This cache is the CUDA route's; a CuPy-less host (cpu backend) or an
    # Apple host (mlx) would otherwise take the facade's translated image
    # before the cache is consulted.
    monkeypatch.setattr("woof.backend.active", lambda: "cuda")
    monkeypatch.delenv("CUPY_CACHE_IN_MEMORY", raising=False)
    cache.cache_events(clear=True)
    return compiler, platform


def compile_unit():
    return cache.compile_using_nvrtc("unit", ("-std=c++17", "--ftz=false"),
                                     None, "unit.cu")


def test_repeat_reuses_exact_image_and_original_arguments(runtime):
    compiler, _ = runtime
    cold = compile_unit()
    warm = compile_unit()
    assert cold == warm
    assert compiler.calls == [("unit", ("-std=c++17", "--ftz=false"),
                               None, "unit.cu", {})]
    events = cache.cache_events()
    assert [row["status"] for row in events] == ["miss", "hit"]
    assert events[0]["cache_written"]
    assert events[1]["compile_seconds"] == 0.0


def test_wrf_exact_cannot_reuse_fast_direct_image(runtime, monkeypatch):
    from woof import numerics, wrf_exact

    compiler, _ = runtime
    monkeypatch.setattr(numerics, "_mode", "fast")
    monkeypatch.setenv("GPUWM_WRF_EXACT", "0")
    fast = compile_unit()
    monkeypatch.setattr(numerics, "_mode", "strict")
    monkeypatch.setenv("GPUWM_WRF_EXACT", "1")
    strict = compile_unit()
    assert strict != fast
    assert compile_unit() == strict
    assert [row["status"] for row in cache.cache_events()] == ["miss", "miss", "hit"]
    assert len(compiler.calls) == 2
    assert compiler.calls[0][1] == ("-std=c++17", "--ftz=false")
    assert compiler.calls[-1][1] == wrf_exact.effective_options(
        ("-std=c++17", "--ftz=false"))


@pytest.mark.parametrize("mode,exact", [("fast", "0"), ("strict", "1")])
def test_plan_probe_uses_final_direct_cache_options(runtime, monkeypatch, mode, exact):
    from pathlib import Path
    from woof import kernel_plan, numerics

    compiler, _ = runtime
    monkeypatch.setattr(numerics, "_mode", mode)
    monkeypatch.setenv("GPUWM_WRF_EXACT", exact)
    options = ("-std=c++17", "--ftz=false", "--fmad=false")
    cache.compile_using_nvrtc("unit", options, "120", "unit.cu")
    arguments = dict(source="unit", options=list(options), arch="device", filename="unit.cu")
    route = "woof.nvrtc_ptx_cache:plan_probe"
    path = Path(cache.plan_probe(arguments, "120"))
    assert path.name == cache.cache_events()[-1]["key"] + ".image"
    assert path.is_file()
    assert kernel_plan._cached(dict(arguments=arguments, route=route), "120", compiler.directory)
    # Already normalized requests remain stable on another replay.
    assert cache.plan_probe(dict(arguments, options=list(compiler.calls[-1][1])), "120") == str(path)


@pytest.mark.parametrize("options", [(), ("-Iexternal",)])
@pytest.mark.parametrize("arch", [None, "120"])
def test_local_gpu_ban_refuses_before_runtime_probe_or_cache(
        options, arch, monkeypatch):
    from woof.local_gpu import NO_LOCAL_GPU_ENV

    monkeypatch.setenv(NO_LOCAL_GPU_ENV, "1")
    before = cache.cache_events()
    def forbidden(*args, **kwargs):
        raise AssertionError("local NVRTC runtime or cache boundary was reached")
    for name in ("_compiler_runtime", "_cache_identity", "_compile_environment",
                 "_cache_directory", "_read_entry", "_write_entry",
                 "_external_dependencies"):
        monkeypatch.setattr(cache, name, forbidden)
    with pytest.raises(RuntimeError, match=NO_LOCAL_GPU_ENV):
        cache.compile_using_nvrtc("unit", options, arch)
    assert cache.cache_events() == before


def test_private_getter_api_reuses_exact_image(runtime, monkeypatch):
    compiler, _ = runtime
    monkeypatch.setattr(compiler, "get_cache_dir", None)
    monkeypatch.setattr(compiler, "_get_cache_dir", lambda: str(compiler.directory), raising=False)
    assert compile_unit() == compile_unit()
    assert len(compiler.calls) == 1
    assert [row["status"] for row in cache.cache_events()] == ["miss", "hit"]


def test_cupy_14_active_disk_backend_reuses_exact_image(runtime, monkeypatch, tmp_path):
    compiler, _ = runtime
    class DiskBackend:
        def __init__(self, directory):
            self._cache_dir = str(directory)
    monkeypatch.setattr(compiler, "get_cache_dir", None)
    monkeypatch.setattr(compiler, "_DiskKernelCacheBackend", DiskBackend, raising=False)
    monkeypatch.setattr(compiler, "_kernel_cache_backend", DiskBackend(compiler.directory), raising=False)
    # An already-selected backend retains its programmatic directory when
    # the environment later changes, exactly as CuPy 14.2 does.
    monkeypatch.setenv("CUPY_CACHE_DIR", str(tmp_path / "later-environment"))
    assert cache._cache_directory(compiler) == compiler.directory
    assert compile_unit() == compile_unit()
    assert len(compiler.calls) == 1
    assert [row["status"] for row in cache.cache_events()] == ["miss", "hit"]
    assert next((compiler.directory / "gpuwm-direct-nvrtc").glob("*.image")).is_file()
    assert not (tmp_path / "later-environment").exists()


def test_unknown_storage_backend_bypasses_without_a_default(runtime, monkeypatch):
    compiler, _ = runtime
    class DiskBackend:
        pass
    monkeypatch.setattr(compiler, "get_cache_dir", None)
    monkeypatch.setattr(compiler, "_DiskKernelCacheBackend", DiskBackend, raising=False)
    monkeypatch.setattr(compiler, "_kernel_cache_backend", SimpleNamespace(_cache_dir=str(compiler.directory)), raising=False)
    assert compile_unit() == compile_unit()
    assert len(compiler.calls) == 2
    assert all(row["status"] == "bypass" for row in cache.cache_events())
    assert not compiler.directory.exists()


@pytest.mark.parametrize("change", ["source", "options", "arch", "compiler",
                                    "filename"])
def test_changed_compile_identity_is_a_miss(runtime, change):
    compiler, platform = runtime
    compile_unit()
    source, options, arch, filename = "unit", ("-std=c++17", "--ftz=false"), None, "unit.cu"
    if change == "source":
        source += " changed"
    elif change == "options":
        options = ("-std=c++17", "--ftz=true")
    elif change == "arch":
        platform["arch"] = "89"
    elif change == "compiler":
        platform["nvrtc_banner"] = "V13.4.93 CL-368"
    elif change == "filename":
        filename = "other.cu"
    cache.compile_using_nvrtc(source, options, arch, filename)
    assert len(compiler.calls) == 2
    assert cache.cache_events()[-1]["status"] == "miss"


@pytest.mark.parametrize("corruption", ["payload", "truncated", "magic", "header"])
def test_corrupt_entry_compiles_and_replaces_it(runtime, corruption):
    compiler, _ = runtime
    expected = compile_unit()
    entry = next((compiler.directory / "gpuwm-direct-nvrtc").glob("*.image"))
    blob = entry.read_bytes()
    if corruption == "payload":
        broken = blob[:-1] + bytes([blob[-1] ^ 1])
    elif corruption == "truncated":
        broken = blob[:len(cache._MAGIC) + 2]
    elif corruption == "magic":
        broken = b"x" + blob[1:]
    else:
        broken = blob.replace(b'"identity"', b'"bad_____"', 1)
    entry.write_bytes(broken)
    assert compile_unit() == expected
    assert len(compiler.calls) == 2
    assert compile_unit() == expected
    assert len(compiler.calls) == 2


def test_unwritable_directory_preserves_original_compile(runtime):
    compiler, _ = runtime
    compiler.directory.write_text("a file blocks the cache directory")
    assert compile_unit() == compile_unit()
    assert len(compiler.calls) == 2
    assert not any(row["cache_written"] for row in cache.cache_events())


def test_unresolved_identity_preserves_original_compile(runtime, monkeypatch):
    compiler, _ = runtime
    def unresolved(*args):
        raise RuntimeError("unavailable compiler identity")
    monkeypatch.setattr(cache, "_cache_identity", unresolved)
    assert compile_unit() == compile_unit()
    assert len(compiler.calls) == 2
    assert all(row["status"] == "bypass" for row in cache.cache_events())


@pytest.mark.parametrize("source", ["#include <external.h>",
                                     "# include <external.h>",
                                     "\t#\tinclude \"external.h\"",
                                     "# \\\n include <external.h>",
                                     "#\n\tinclude <external.h>",
                                     "# /* comment */ include <external.h>",
                                     "%: include <external.h>",
                                     "#include_next <external.h>",
                                     "__FILE__", "__DATE__", "__TIME__"])
def test_external_or_time_dependent_source_bypasses(runtime, source):
    compiler, _ = runtime
    cache.compile_using_nvrtc(source)
    cache.compile_using_nvrtc(source)
    assert len(compiler.calls) == 2
    assert all(row["status"] == "bypass" for row in cache.cache_events())


@pytest.mark.parametrize("options", [("--pre-include=external.h",),
                                      ("--pre-include", "external.h"),
                                      ("-include", "external.h"),
                                      ("-includeexternal.h",),
                                      ("--include-path=headers",),
                                      ("--include-path", "headers"),
                                      ("-Iheaders",), ("-I", "headers"),
                                      ("-imacros", "external.h"),
                                      ("-isystem", "headers")])
def test_external_dependency_options_bypass_cache(runtime, options):
    compiler, _ = runtime
    cache.compile_using_nvrtc("unit", options)
    cache.compile_using_nvrtc("unit", options)
    assert len(compiler.calls) == 2
    assert compiler.calls[0][1] == options
    assert not compiler.directory.exists()
    assert all(row["status"] == "bypass" and row["key"] is None
               for row in cache.cache_events())


def test_explicit_memory_only_cache_is_respected(runtime, monkeypatch):
    compiler, _ = runtime
    monkeypatch.setenv("CUPY_CACHE_IN_MEMORY", "1")
    compile_unit()
    assert not compiler.directory.exists()
    assert cache.cache_events()[-1]["status"] == "bypass"


def test_concurrent_atomic_writes_remain_readable(runtime):
    compiler, _ = runtime
    with ThreadPoolExecutor(max_workers=8) as pool:
        outputs = list(pool.map(lambda _: compile_unit(), range(16)))
    assert all(output == outputs[0] for output in outputs)
    calls = len(compiler.calls)
    assert compile_unit() == outputs[0]
    assert len(compiler.calls) == calls
    directory = compiler.directory / "gpuwm-direct-nvrtc"
    assert len(list(directory.iterdir())) == 1


def test_full_toolchain_identity_keys_patch_build_and_effective_arch(tmp_path,
                                                                  monkeypatch):
    compiler_file = tmp_path / "compiler.py"
    compiler_file.write_text("compiler implementation")
    compiler = SimpleNamespace(
        __file__=str(compiler_file), _get_arch=lambda: "120",
        _get_nvrtc_version=lambda: (13, 4),
        _get_arch_for_options_for_nvrtc=lambda arch: (f"-arch=sm_{arch}", "cubin"),
        _get_cupy_cache_key=lambda: "cupy-key",
        _preprocess=lambda *args: "// Compiler Build ID: CL-367\n// V13.4.92")
    monkeypatch.setattr(cache, "_compile_environment", cache._compile_environment.__wrapped__)
    cupy = SimpleNamespace(__version__="14.2.0", cuda=SimpleNamespace(
        runtime=SimpleNamespace(driverGetVersion=lambda: 13020)))
    first = cache._cache_identity(cupy, compiler, "unit", ("--ftz=false",), None, "unit.cu")
    compiler._preprocess = lambda *args: "// Compiler Build ID: CL-368\n// V13.4.93"
    second = cache._cache_identity(cupy, compiler, "unit", ("--ftz=false",), None, "unit.cu")
    assert first["target"] == ["-arch=sm_120", "cubin"]
    assert first["options"] == ["--ftz=false"]
    assert cache._entry_key(first) != cache._entry_key(second)


@pytest.mark.parametrize("image", [b"\x7fELF\x00\xff\x01", "// PTX text\n"])
def test_image_artifact_preserves_type_bytes_and_symbol_mapping(tmp_path, image):
    entry = tmp_path / "unit.image"
    identity = {"source_sha256": "a" * 64, "target": ["sm_120", "cubin"]}
    mapping = {"function<float>": "_Z8functionIfEvv"}
    assert cache._write_entry(entry, identity, image, mapping)
    assert cache._read_entry(entry, identity) == (image, mapping)
    assert cache._read_entry(entry, {**identity, "target": ["sm_89", "cubin"]}) is None


def test_warm_report_counts_direct_image_artifacts_recursively(runtime):
    from woof.warm_kernels import _direct_cache_inventory, _direct_cache_counts
    compiler, _ = runtime
    compile_unit()
    compile_unit()
    inventory = _direct_cache_inventory(compiler.directory)
    assert inventory["image_files"] == 1
    assert inventory["bytes"] > 0
    nested = compiler.directory / "gpuwm-direct-nvrtc" / "nested"
    nested.mkdir()
    (nested / "another.image").write_bytes(b"artifact")
    assert _direct_cache_inventory(compiler.directory)["image_files"] == 2
    counts = _direct_cache_counts(cache.cache_events())
    assert counts["direct_nvrtc_images_compiled"] == 1
    assert counts["direct_nvrtc_cache_hits"] == 1


@requires_gpu
def test_native_image_cache_retains_subnormal_words_and_recovers_corruption(
        tmp_path, monkeypatch):
    import cupy as cp
    from cupy.cuda import compiler
    import numpy as np
    monkeypatch.setenv("CUPY_CACHE_DIR", str(tmp_path))
    if hasattr(compiler, "_DiskKernelCacheBackend"):
        monkeypatch.setattr(compiler, "_kernel_cache_backend",
                            compiler._DiskKernelCacheBackend(str(tmp_path)))
    monkeypatch.delenv("CUPY_CACHE_IN_MEMORY", raising=False)
    cache.cache_events(clear=True)
    source = '''extern "C" __global__ void product(const float* x, float* y) {
        y[0] = __fmul_rn(x[0], x[1]);
    }'''
    operands = np.asarray([1.e-30, 1.e-10], dtype=np.float32)
    expected = np.asarray([operands[0] * operands[1]], dtype=np.float32)

    def compiled_result():
        image, mapping = cache.compile_using_nvrtc(
            source, ("-std=c++17", "--ftz=false"), None, "product.cu")
        assert mapping is None
        module = cp.cuda.function.Module()
        module.load(image.encode() if isinstance(image, str) else image)
        result = cp.empty(1, dtype=cp.float32)
        module.get_function("product")((1,), (1,), (cp.asarray(operands), result))
        return image, cp.asnumpy(result).view(np.uint32)

    cold_image, cold = compiled_result()
    warm_image, warm = compiled_result()
    assert cold_image == warm_image
    assert np.array_equal(cold, expected.view(np.uint32))
    assert np.array_equal(cold, warm)
    entry = next((tmp_path / "gpuwm-direct-nvrtc").glob("*.image"))
    blob = entry.read_bytes()
    entry.write_bytes(blob[:-1] + bytes([blob[-1] ^ 1]))
    recovered_image, recovered = compiled_result()
    assert recovered_image == cold_image
    assert np.array_equal(recovered, cold)
    events = cache.cache_events()
    assert [row["status"] for row in events] == ["miss", "hit", "miss"]
    assert all(isinstance(row["key"], str) and len(row["key"]) == 64 for row in events)
    assert events[1]["compile_seconds"] == 0.0


# --- sources that include headers ---------------------------------------------------------------------------------

@pytest.fixture
def headers(tmp_path, monkeypatch):
    # The header was there before the run began, as an installed one is.
    monkeypatch.setattr(cache, "_process_start", lambda: cache.time.time() + 60.0)
    folder = tmp_path / "headers"
    folder.mkdir()
    (folder / "outer.cuh").write_text('#include <cstdint>\n#include "inner.cuh"\n')
    (folder / "inner.cuh").write_text("one\n")
    return folder


def _compile_with(folder, source='#include "outer.cuh"\n'):
    return cache.compile_using_nvrtc(source, (f"-I{folder}",), None, "unit.cu")


def _statuses():
    return [row["status"] for row in cache.cache_events()]


def test_a_source_with_headers_is_kept(runtime, headers):
    compiler, _ = runtime
    assert _compile_with(headers) == _compile_with(headers)
    assert _statuses() == ["miss", "hit"]
    assert compiler.calls == [('#include "outer.cuh"\n', (f"-I{headers}",), None, "unit.cu", {})]


@pytest.mark.parametrize("name", ["outer.cuh", "inner.cuh"])
def test_an_edited_header_is_compiled_again(runtime, headers, name):
    _compile_with(headers)
    (headers / name).write_text((headers / name).read_text() + "two\n")
    _compile_with(headers)
    assert _statuses() == ["miss", "miss"]


def test_a_header_written_after_the_run_began_is_not_kept(runtime, headers, monkeypatch):
    began = cache.time.time() - 60.0
    monkeypatch.setattr(cache, "_process_start", lambda: began)
    _compile_with(headers)
    assert not cache.cache_events()[-1]["cache_written"]


def test_the_run_began_before_now_and_not_before_the_machine():
    assert 0.0 <= cache.time.time() - cache._process_start() < 30 * 86400.0


_PLAN_CHILD = """
import sys
from pathlib import Path
import cupy
from cupy.cuda import compiler
from woof import backend, kernel_plan, local_gpu, nvrtc_ptx_cache as cache
folder, edit = Path(sys.argv[1]), sys.argv[2:]
header = folder / "a.cuh"
def compile_(source, options=(), arch=None, filename="kern.cu", *args, **kwargs):
    return ("image of " + header.read_text()).encode(), None
compiler._compile_using_nvrtc_no_warning = compile_
compiler._get_arch = lambda: "120"
compiler._get_arch_for_options_for_nvrtc = lambda arch=None: ("-arch=sm_120", "cubin")
kernel_plan._device_arch = lambda: "120"
cupy.cuda.runtime.getDevice = lambda: 0
assert kernel_plan.install(folder / "plan")
local_gpu.no_local_gpu = lambda: False
backend.active = lambda: "cuda"
cache._compiler_runtime = lambda: (None, compiler)
cache._cache_identity = lambda c, k, source, options, arch, name: {"s": source, "o": list(options), "a": arch}
cache._cache_directory = lambda k: folder / "cache"
def load():
    return cache.compile_using_nvrtc('#include "a.cuh"\\n', (f"-I{folder}",), "120", "u.cu")[0].decode()
load()
for text in edit:
    header.write_text(text)
    load()
print("LOADED", load())
"""


def test_a_shared_compile_of_the_old_header_is_not_kept_for_the_new_one(tmp_path):
    """woof.kernel_plan hands back an earlier image of the process under a key without the header's text: stored
    under the new text's key, that old image was loaded by every later start."""
    pytest.importorskip("cupy")
    import subprocess
    import sys
    (tmp_path / "a.cuh").write_text("one")

    def run(*edit):
        done = subprocess.run([sys.executable, "-c", _PLAN_CHILD, str(tmp_path), *edit],
                              capture_output=True, text=True, timeout=300)
        assert done.returncode == 0, done.stderr[-2000:]
        return done.stdout.rsplit("LOADED ", 1)[1].strip()

    run("two")
    assert run() == "image of two"


def test_a_header_deleted_after_the_run_began_is_noticed(runtime, headers, monkeypatch):
    """Its folder tells: the header of the same name found instead is an old file."""
    import os
    real, began = os.stat, os.stat(headers).st_ctime + 100.0
    monkeypatch.setattr(cache, "_process_start", lambda: began)

    def stat(path, *args, **kwargs):
        row = real(path, *args, **kwargs)
        return SimpleNamespace(st_ctime=began + 5.0, st_mtime=began + 5.0) if str(path) == str(headers) else row

    source, options = '#include "outer.cuh"\n', (f"-I{headers}",)
    rows, _ = cache._bound_headers(source, options, "unit.cu")
    assert cache._why_not_store(rows, source, options, "unit.cu") is None
    monkeypatch.setattr(cache, "os", SimpleNamespace(stat=stat, lstat=stat, path=os.path))
    assert "headers was changed" in cache._why_not_store(rows, source, options, "unit.cu")


def test_an_include_between_comment_marks_is_seen():
    assert cache._external_dependencies('// see src/*\n#include "/abs/x.cuh"\n/* x */\n', ())


@pytest.mark.parametrize("line", ['#/* a\nb */include "inner.cuh"', '#\\\ninclude "inner.cuh"'])
def test_a_split_include_line_is_not_kept(runtime, headers, line):
    (headers / "outer.cuh").write_text(line + "\n")
    _compile_with(headers)
    assert _statuses() == ["bypass"]


@pytest.mark.parametrize("before", ["int n = 1'000;", "// don't"])
def test_a_header_after_an_apostrophe_is_bound_or_refused(runtime, headers, before):
    (headers / "outer.cuh").write_text(before + '\n#include "inner.cuh"\nchar c = \'x\';\n')
    _compile_with(headers)
    (headers / "inner.cuh").write_text("two\n")
    _compile_with(headers)
    assert "hit" not in _statuses()


ROOT = Path(__file__).resolve().parents[1]


def _old_images(folder, count, size):
    folder.mkdir(parents=True, exist_ok=True)
    for day in range(count):
        entry = folder / f"{day}.image"
        entry.write_bytes(b"x" * size)
        os.utime(entry, (1e9 + 86400 * day,) * 2)
    return folder


def test_the_folder_stays_within_its_limit_and_loses_the_longest_unused(runtime, monkeypatch):
    compiler, _ = runtime
    folder = _old_images(compiler.directory / "gpuwm-direct-nvrtc", 10, 1000)
    os.utime(folder / "0.image", (2e9, 1e9))    # old, and read since
    monkeypatch.setattr(cache, "_WRITTEN", {})
    monkeypatch.setenv("WOOF_NVRTC_CACHE_MAX_GB", str(5000 / 2**30))
    compile_unit()
    left = {entry.name for entry in folder.iterdir()}
    assert sum(entry.stat().st_size for entry in folder.iterdir()) <= 5000
    assert "0.image" in left and "9.image" in left and "1.image" not in left
    compile_unit()
    assert _statuses() == ["miss", "hit"]


_TRIM = """
import sys, time
from pathlib import Path
from woof import nvrtc_ptx_cache as cache
path = Path(sys.argv[1]) / (sys.argv[2] + "-new.image")
path.write_bytes(b"x" * 1000)
print("ready", flush=True)
sys.stdin.readline()
cache._keep_within_limit(path)
"""


def test_processes_that_trim_together_do_not_empty_the_folder(tmp_path):
    import subprocess
    import sys

    folder = _old_images(tmp_path / "images", 3000, 1000)
    env = dict(os.environ, WOOF_NVRTC_CACHE_MAX_GB=str(2_500_000 / 2**30),
               PYTHONPATH=os.pathsep.join([str(ROOT), os.environ.get("PYTHONPATH", "")]))
    runs = [subprocess.Popen([sys.executable, "-c", _TRIM, str(folder), str(number)], env=env, text=True,
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE) for number in range(6)]
    for run in runs:
        assert run.stdout.readline() == "ready\n"
    for run in runs:
        run.stdin.write("go\n")
        run.stdin.flush()
    for run in runs:
        run.communicate()
        assert run.returncode == 0
    left = {entry.name for entry in folder.iterdir()}
    # one trimmer leaves 2250; a file seen by only some of them may cost a few more
    assert 2200 <= len(left) <= 2500
    assert {f"{number}-new.image" for number in range(6)} <= left


def test_a_deleted_image_does_not_hide_a_compile(runtime, monkeypatch):
    from woof import kernel_compile_notice as notice
    from woof import progress

    compiler, _ = runtime
    folder = _old_images(compiler.directory / "gpuwm-direct-nvrtc", 10, 1000)
    monkeypatch.setattr(cache, "_WRITTEN", {})
    monkeypatch.setenv("WOOF_NVRTC_CACHE_MAX_GB", str(5000 / 2**30))
    monkeypatch.setattr(notice, "cupy_kernel_cache_dir", lambda: compiler.directory)
    monkeypatch.setattr(notice, "_bridge_counts", lambda: None)
    monkeypatch.setattr(progress, "event_sinks_installed", lambda: True)
    published = []
    monkeypatch.setattr(notice, "_publish_compile", lambda key, seconds, **row: published.append((key, row)))
    with notice.observe_module_compile("unit"):
        compile_unit()
    assert len(list(folder.iterdir())) < 10
    assert published == [("unit", {"written": 1})]


def test_a_used_image_is_marked_as_used(runtime):
    compiler, _ = runtime
    compile_unit()
    entry = next((compiler.directory / "gpuwm-direct-nvrtc").iterdir())
    os.utime(entry, (1e9, 1e9))
    compile_unit()
    assert entry.stat().st_mtime > 1.5e9


@pytest.mark.parametrize("text,limit", [("inf", float("inf")), ("-1", float("inf")), ("0", float("inf")),
                                        ("nan", 4 * 2**30), ("4GB", 4 * 2**30), ("0.5", 2**29)])
def test_the_limit_is_read_from_the_environment(monkeypatch, text, limit):
    monkeypatch.setenv("WOOF_NVRTC_CACHE_MAX_GB", text)
    assert cache._limit_bytes() == limit


@pytest.mark.parametrize("limit", ["0", ""])
def test_nothing_is_deleted_under_the_default_limit_or_without_one(runtime, monkeypatch, limit):
    compiler, _ = runtime
    folder = _old_images(compiler.directory / "gpuwm-direct-nvrtc", 10, 1000)
    monkeypatch.setattr(cache, "_WRITTEN", {})
    monkeypatch.setenv("WOOF_NVRTC_CACHE_MAX_GB", limit)
    compile_unit()
    assert len(list(folder.iterdir())) == 11


def test_the_folder_is_added_up_again_after_enough_new_images(runtime, monkeypatch):
    compiler, _ = runtime
    monkeypatch.setattr(cache, "_WRITTEN", {})
    monkeypatch.setattr(cache, "_SCAN_BYTES", 1)
    monkeypatch.setenv("WOOF_NVRTC_CACHE_MAX_GB", str(2000 / 2**30))
    for number in range(30):
        cache.compile_using_nvrtc(f"unit {number}", (), None, "unit.cu")
    folder = compiler.directory / "gpuwm-direct-nvrtc"
    assert sum(entry.stat().st_size for entry in folder.iterdir()) <= 2000


@pytest.mark.parametrize("option", ["--isystem=", "--include-directory=", "-isystem", "-include"])
def test_an_untraced_include_option_is_not_kept(runtime, headers, option):
    cache.compile_using_nvrtc('#include "outer.cuh"\n', (f"-I{headers}", f"{option}{headers}"), None, "unit.cu")
    assert _statuses() == ["bypass"]


@pytest.mark.parametrize("line", ['#include "outer.cuh"', '/**/#include "outer.cuh"', '#incl\\\nude "outer.cuh"'])
def test_a_header_reached_through_a_link_is_not_kept(runtime, headers, tmp_path, line):
    real = tmp_path / "elsewhere"
    real.mkdir()
    (headers / "outer.cuh").rename(real / "outer.cuh")
    (headers / "outer.cuh").symlink_to(real / "outer.cuh")
    _compile_with(headers, line + "\n")
    assert _statuses() == ["bypass"]


def test_an_image_whose_header_changed_during_the_compile_is_not_stored(runtime, headers, monkeypatch):
    compiler, _ = runtime
    real = compiler.compile_using_nvrtc

    def slow(*args, **kwargs):
        (headers / "inner.cuh").write_text("edited meanwhile\n")
        return real(*args, **kwargs)

    monkeypatch.setattr(compiler, "compile_using_nvrtc", slow)
    _compile_with(headers)
    assert not cache.cache_events()[-1]["cache_written"]


@pytest.mark.parametrize("word", ["__DATE__", "__TIME__", "__TIMESTAMP__"])
def test_a_header_that_reads_the_time_is_not_kept(runtime, headers, word):
    (headers / "inner.cuh").write_text(word)
    _compile_with(headers)
    assert _statuses() == ["bypass"]


def test_a_missing_header_is_not_kept(runtime, headers):
    _compile_with(headers, '#include "absent.cuh"\n')
    assert _statuses() == ["bypass"]


def test_a_missing_header_in_a_block_nvrtc_skipped_is_left_out(runtime, headers):
    """The Grell-Freitas unit's host-only <cstdlib> and <stdexcept>: it compiled again at every start, 4 to 8 min."""
    source = '// see src/*\n#ifdef HOST_WITNESS\n/* a */\n#include <cstdlib>\n#include <stdexcept>\n#endif\nint value;\n'
    _compile_with(headers, source)
    _compile_with(headers, source)
    assert _statuses() == ["miss", "hit"]
    # once a folder holds it, it is part of the entry's name
    (headers / "cstdlib").write_text("#define VALUE 1\n")
    _compile_with(headers, source)
    assert _statuses() == ["miss", "hit", "miss"]
    # and also named outside the block, it is not skipped
    _compile_with(headers, source + '#include <stdexcept>\n')
    assert _statuses()[-1] == "bypass"


def test_the_grell_freitas_unit_can_be_kept():
    from woof.core import gfl_873b414 as gfl
    rows, reason = cache._bound_headers(gfl.cuda_source(), (), "gfl_873b414_lanes.cu")
    assert reason is None and rows == ()


def test_the_kernel_plan_finds_the_entry_of_a_source_with_headers(runtime, headers):
    from pathlib import Path
    _compile_with(headers)
    arguments = dict(source='#include "outer.cuh"\n', options=[f"-I{headers}"], filename="unit.cu")
    assert Path(cache.plan_probe(arguments, "120")).is_file()


def test_a_slow_kernel_that_cannot_be_kept_is_named_once(runtime, monkeypatch, capsys):
    monkeypatch.setattr(cache, "_NAMED_UNCACHED", set())
    ticks = iter(range(0, 100000, 7))
    monkeypatch.setattr(cache.time, "perf_counter", lambda: float(next(ticks)))
    for _ in range(2):
        cache.compile_using_nvrtc("__DATE__", (), None, "slow.cu")
    said = capsys.readouterr().err
    assert said.count("slow.cu") == 1
    assert "not kept on disk" in said


def test_a_quick_or_cached_kernel_says_nothing(runtime, monkeypatch, capsys):
    monkeypatch.setattr(cache, "_NAMED_UNCACHED", set())
    cache.compile_using_nvrtc("__DATE__", (), None, "quick.cu")
    compile_unit()
    assert capsys.readouterr().err == ""


def test_fast_sbm_can_be_kept():
    from woof.core import fast_sbm_cuda as sbm
    rows, reason = cache._bound_headers((sbm.KERNEL_DIR / "fast_sbm.cu").read_text(encoding="utf-8"),
                                        sbm.CUDA_OPTIONS + (f"-I{sbm.KERNEL_DIR}",), "fast_sbm.cu")
    assert reason is None
    assert len(rows) == 9
