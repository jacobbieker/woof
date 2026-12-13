"""woof_rda.device: the CUDA/Metal split for device sizing and the multi-card refusals (no GPU needed).

On CUDA the nvidia-smi queries stay exactly as they were; these tests pin the Metal answers with a stand-in
MLX, so they run on any host.
"""
from __future__ import annotations

import sys
import types
from unittest import mock

import pytest

from woof_rda import device as D
from woof_rda.errors import InsufficientVramError, RefusedInputError

GIB = 1024 ** 3

VM_STAT = """Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                               1000.
Pages active:                           500000.
Pages inactive:                           2000.
Pages speculative:                         100.
Pages throttled:                             0.
Pages wired down:                       300000.
Pages purgeable:                            50.
"""


def _fake_mlx(total=96 * GIB, active=4 * GIB, name="Apple M3 Max"):
    mx = types.SimpleNamespace()
    mx.device_info = lambda: {"max_recommended_working_set_size": total, "memory_size": 128 * GIB,
                              "device_name": name}
    mx.get_active_memory = lambda: active
    return mx


@pytest.fixture
def metal(monkeypatch):
    monkeypatch.setattr(D, "backend", lambda: "mlx")
    monkeypatch.setattr(D, "_mlx", lambda: _fake_mlx())
    monkeypatch.setattr(D, "host_available_bytes", lambda: 200 * GIB)


def test_without_woof_backend_the_device_is_cuda(monkeypatch):
    monkeypatch.setitem(sys.modules, "woof.backend", None)
    assert D.backend() == "cuda"
    assert not D.is_metal()


def test_backend_follows_woof_backend_env(monkeypatch):
    pytest.importorskip("woof.backend")
    monkeypatch.setenv("WOOF_BACKEND", "host")
    assert D.backend() == "host" and not D.is_metal()
    monkeypatch.setenv("WOOF_BACKEND", "mlx")
    assert D.is_metal()


def test_vm_stat_available_pages(monkeypatch):
    monkeypatch.setattr(D.subprocess, "check_output", lambda *a, **k: VM_STAT)
    assert D.host_available_bytes() == (1000 + 2000 + 100 + 50) * 16384


def test_vm_stat_missing_is_none(monkeypatch):
    def boom(*a, **k):
        raise FileNotFoundError("vm_stat")
    monkeypatch.setattr(D.subprocess, "check_output", boom)
    assert D.host_available_bytes() is None


def test_metal_gpu_row(metal):
    (row,) = D.metal_gpus()
    assert row == {"index": 0, "name": "Apple M3 Max", "total_gib": 96.0, "free_gib": 92.0, "compute_cap": "metal"}


def test_metal_free_is_capped_by_host_available(metal, monkeypatch):
    monkeypatch.setattr(D, "host_available_bytes", lambda: 30 * GIB)
    assert D.metal_free_gib([0]) == {0: 30.0}


def test_metal_refuses_a_second_gpu_and_a_missing_index(metal):
    with pytest.raises(RefusedInputError, match="REFUSED ON METAL"):
        D.metal_free_gib([0, 1])
    with pytest.raises(InsufficientVramError, match="GPU 1 not present"):
        D.metal_free_gib([1])


def test_refuse_on_metal_is_silent_off_metal(monkeypatch):
    monkeypatch.setattr(D, "backend", lambda: "cuda")
    D.refuse_on_metal("anything")
    D.refuse_multi_gpu_on_metal([0, 1], "anything")


def test_doctor_reports_the_metal_gpu(metal):
    from woof_rda import doctor

    assert doctor.query_nvidia_gpus() == D.metal_gpus()
    rep = doctor.run_doctor(engine="fast")
    assert rep["sku_assessment"]["fast_32gb_ready"] is True
    assert rep["sku_assessment"]["low_fp64_blackwell_guard_needed"] is False
    text = doctor.format_doctor_report(rep)
    assert "Metal GPUs (1):" in text and "| Metal" in text and "NVIDIA" not in text


def test_doctor_on_cuda_still_asks_nvidia_smi(monkeypatch):
    from woof_rda import doctor

    monkeypatch.setattr(D, "backend", lambda: "cuda")
    monkeypatch.setattr(doctor, "is_metal", lambda: False)
    calls = []
    monkeypatch.setattr(doctor.shutil, "which", lambda name: calls.append(name) or None)
    assert doctor.query_nvidia_gpus() == []
    assert calls == ["nvidia-smi"]


def test_fast_driver_sizes_the_metal_gpu(metal, monkeypatch):
    from woof_rda.engines.fast import cycle_driver as W

    monkeypatch.setattr(W, "is_metal", lambda: True)
    monkeypatch.setattr(W.subprocess, "check_output", mock.Mock(side_effect=AssertionError("nvidia-smi on Metal")))
    assert W.query_gpu_free_vram_gib([0]) == {0: 92.0}
    with pytest.raises(RefusedInputError, match="2 GPUs"):
        W.query_gpu_free_vram_gib([0, 1])


def test_monitors_sample_mlx_on_metal(metal, monkeypatch):
    from woof_rda.engines.fast import cycle_driver as W
    from woof_rda.engines.fourdvar import runner as R

    for mod in (W, R):
        monkeypatch.setattr(mod, "is_metal", lambda: True)
        monkeypatch.setattr(mod, "metal_used_mib", lambda: 4096.0)
        monkeypatch.setattr(mod.subprocess, "check_output", mock.Mock(side_effect=AssertionError("nvidia-smi")))
    mon = W.GpuVramMonitor([0], interval_s=0.01)
    mon.start()
    mon._stop.wait(0.05)
    assert mon.stop() == {"gpu0_peak_gib": 4.0}
    smi = R.NvidiaSmiPeakMonitor(0, interval_s=0.01)
    smi.start("da")
    smi._stop.wait(0.05)
    rep = smi.stop()
    assert rep["overall_peak_gib"] == 4.0 and rep["n_samples"] >= 1


def test_multi_card_communicator_is_refused_on_metal(metal):
    try:
        from woof_rda.engines.fourdvar import distributed_4dvar as M
    except ImportError as exc:  # needs cupy (or woof's facade)
        pytest.skip(f"distributed_4dvar does not import here ({exc})")
    with pytest.raises(RefusedInputError, match="ShmComm"):
        M.ShmComm({}, 0)
    with pytest.raises(RefusedInputError, match="distributed 4dvar"):
        M.run_distributed_phase_da(routing={}, obs_win_dir=None, aux_obs_root=None, gpu_ids=[0, 1], cfg={},
                                   run_dir=None)
