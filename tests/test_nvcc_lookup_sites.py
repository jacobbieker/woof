"""The remaining nvcc lookups go through woof.cuda_toolkit (CPU only, fake toolkits)."""
import stat
from pathlib import Path

from woof import cuda_toolkit as ct

ROOT = Path(__file__).resolve().parents[1]


def _fake(path, banner="Cuda compilation tools, release 99.9"):
    path.parent.mkdir(parents=True)
    path.write_text(f"#!/bin/sh\necho '{banner}'\n")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return str(path)


def test_hip_nvidia_identity_binds_the_shared_nvcc(monkeypatch, tmp_path):
    from woof import hip_backend as hb
    seen = []
    monkeypatch.setattr(hb, "requested", lambda: "hip-nvidia")
    monkeypatch.setattr(hb, "toolchain_identity", lambda: ("hipcc", "banner"))
    monkeypatch.setattr(hb, "nvidia_compiler_identity", lambda c: seen.append(c) or {"compiler": c})
    monkeypatch.delenv("WOOF_HIP_NVIDIA_COMPILER", raising=False)
    monkeypatch.setattr(ct, "find_nvcc", lambda env=None: "/x/bin/nvcc")
    assert hb.compiler_runtime_identity()["compiler"] == "/x/bin/nvcc"
    monkeypatch.setattr(ct, "find_nvcc", lambda env=None: None)
    assert hb.compiler_runtime_identity()["compiler"] == "/usr/local/cuda/bin/nvcc"
    assert seen == ["/x/bin/nvcc", "/usr/local/cuda/bin/nvcc"]


def test_recorder_build_looks_in_the_nvcc_toolkit_include_first(monkeypatch, tmp_path):
    from woof.hex.ad.record import build
    nvcc = _fake(tmp_path / "tk" / "bin" / "nvcc")
    monkeypatch.setattr(ct, "find_nvcc", lambda env=None: nvcc)
    assert list(build._toolkit_includes()) == [(tmp_path / "tk" / "include").resolve(), Path("/usr/local/cuda/include")]
    monkeypatch.setattr(ct, "find_nvcc", lambda env=None: None)
    assert list(build._toolkit_includes()) == [Path("/usr/local/cuda/include")]


def test_samf_cache_key_input_is_the_nvcc_banner(tmp_path):
    from woof.ad.gfs_v17.analytical import samf_ad_fast as s
    a = _fake(tmp_path / "a" / "nvcc", "release 1.0")
    b = _fake(tmp_path / "b" / "nvcc", "release 2.0")
    assert s._nvcc_version(a) != s._nvcc_version(b)
    assert "release 1.0" in s._nvcc_version(a)


def test_mynn_port_tools_have_no_hardcoded_nvcc():
    for gen in ("471", "480"):
        for name in ("aot.py", "prewarm.py"):
            text = (ROOT / "tools" / f"mynn_wrf{gen}_port" / name).read_text()
            assert "/usr/local/cuda" not in text and "require_nvcc" in text, (gen, name)
