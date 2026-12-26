"""woof_rda.device: the CUDA/Metal split for device sizing and the multi-card refusals (no GPU needed).

On CUDA the nvidia-smi queries stay exactly as they were; these tests pin the Metal answers with a stand-in
MLX, so they run on any host.
"""
from __future__ import annotations

import os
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


def _distributed_4dvar():
    try:
        from woof_rda.engines.fourdvar import distributed_4dvar as M
    except ImportError as exc:  # needs cupy (or woof's facade)
        pytest.skip(f"distributed_4dvar does not import here ({exc})")
    return M


def _global_driver():
    _distributed_4dvar()
    from woof_rda.engines.global_4dvar import native_15km_8gpu_4dvar as G

    return G


def test_local_comm_is_a_one_rank_shm_comm():
    import numpy as np

    M = _distributed_4dvar()
    comm = M.LocalComm()
    assert comm.rank == 0 and comm.n_ranks == 1
    comm.barrier()
    assert comm.barrier_count == 1
    assert comm.allreduce_sum_f64(3) == 3.0 and isinstance(comm.allreduce_sum_f64(np.float32(1.5)), float)
    x = np.arange(6, dtype=np.float32).reshape(2, 3)
    y = comm.allreduce_sum_f64(x)
    assert y.dtype == np.float64 and np.array_equal(y, x) and not np.shares_memory(y, x)
    assert comm.gather_obj("a") == ["a"] and comm.broadcast_obj({"k": 1}) == {"k": 1}
    comm.close()


def test_whole_mesh_layout_and_halo_are_the_identity(tmp_path):
    import netCDF4 as nc
    import numpy as np

    M = _distributed_4dvar()
    grid = tmp_path / "g.nc"
    with nc.Dataset(str(grid), "w") as ds:
        ds.createDimension("nCells", 7)
        ds.createDimension("nEdges", 15)
    info = M.whole_mesh_part_info(grid)
    (lay,) = info["layouts"]
    assert info["n_global_cells"] == 7 and info["n_global_edges"] == 15 and info["peers_by_rank"] == [()]
    assert lay.n_owned_cells == lay.n_local_cells == 7 and lay.n_owned_edges == lay.n_local_edges == 15
    assert np.array_equal(lay.cell_l2g, np.arange(7)) and np.array_equal(lay.edge_l2g, np.arange(15))
    arr = np.arange(14, dtype=np.float32).reshape(2, 7)
    halo = M.WholeMeshHaloExchanger()
    halo.exchange_cell_1ring_nzc_fwd(arr)
    halo.exchange_cell_1ring_nzc_ad(arr)
    assert np.array_equal(arr, np.arange(14, dtype=np.float32).reshape(2, 7))


def test_global_driver_refuses_multi_card_on_metal_but_runs_one_rank(metal, monkeypatch, tmp_path):
    G = _global_driver()
    M = _distributed_4dvar()

    class Reached(Exception):
        pass

    def whole_mesh(grid_nc):
        raise Reached(str(grid_nc))

    monkeypatch.setattr(M, "whole_mesh_part_info", whole_mesh)
    monkeypatch.setattr(G.window_steps, "global_step", lambda dt_s, *a, **k: dt_s or 90.0)   # no mesh file here
    monkeypatch.setattr(M, "partition_mpas_mesh_for_da",
                        mock.Mock(side_effect=AssertionError("partitioned a one-rank run")))
    base = ["prog", "--grid-nc", str(tmp_path / "g.nc"), "--init-nc", str(tmp_path / "i.nc"),
            "--out-dir", str(tmp_path / "out")]
    monkeypatch.setattr(sys, "argv", base + ["--gpus", "0,1"])
    with pytest.raises(RefusedInputError, match="ShmComm"):
        G.main()
    monkeypatch.setattr(sys, "argv", base + ["--gpus", "1"])
    with pytest.raises(RefusedInputError, match="one GPU, index 0"):
        G.main()
    monkeypatch.setattr(sys, "argv", base + ["--gpus", "0"])
    with pytest.raises(Reached):
        G.main()


def test_global_monitor_samples_mlx_on_metal(metal, monkeypatch):
    M = _distributed_4dvar()
    monkeypatch.setattr(M, "is_metal", lambda: True)
    monkeypatch.setattr(M, "metal_used_mib", lambda: 2048.0)
    monkeypatch.setattr(M.subprocess, "check_output", mock.Mock(side_effect=AssertionError("nvidia-smi")))
    mon = M.NvidiaSmiMultiMonitor([0], interval_s=0.01)
    mon.start()
    mon._stop.wait(0.05)
    rep = mon.stop()
    assert rep["max_gpu_peak_gib"] == 2.0 and rep["n_samples"] >= 1


# ---- the 4dvar card budget (--max-vram-gib) on Metal -------------------------------------------------------------
def test_the_4dvar_need_counts_no_cuda_kernel_stack_on_metal(metal):
    from woof_rda import vram_need as V

    (row,) = D.metal_gpus()
    threads = V.card_threads(row.get("uuid"), row["compute_cap"])
    assert threads == 0 and V.stack_gib(threads) == 0.0
    assert V.need_gib(0, threads=threads) == V.FIXED_GIB
    assert V.stack_gib(None) > 4.0                       # a card that does not say keeps the largest


def test_the_process_memory_on_metal_is_mlx_active_and_cache(monkeypatch):
    mlx = _fake_mlx()
    mlx.get_cache_memory = lambda: 2 * GIB
    monkeypatch.setattr(D, "_mlx", lambda: mlx)
    assert D.metal_process_bytes() == 6 * GIB


@pytest.mark.skipif(os.environ.get("WOOF_BACKEND") != "mlx", reason="needs the Metal backend")
def test_the_budget_pool_holds_on_the_metal_gpu():
    import cupy as cp
    from woof_rda.engines.fourdvar import hbm_adjoint_engine as H

    cp.get_default_memory_pool().free_all_blocks()
    keeper = H.BudgetPool()
    room = int(keeper.pool.total_bytes()) + (256 << 20)
    try:
        keeper.hold(room)
        assert keeper.pool.get_limit() == room
        for i in range(12):          # 64 to 108 MiB, each larger than any freed before: only the limit bounds the cache
            a = cp.ones((16 + i) << 20, dtype=cp.float32)
            float(a.sum())
            del a
            H.card_bytes_of_this_process()
        cp.cuda.Stream.null.synchronize()
        assert H.card_bytes_of_this_process() <= room + (64 << 20)
    finally:
        keeper.hold(0)
    assert keeper.pool.get_limit() == 0


@pytest.mark.skipif(os.environ.get("WOOF_BACKEND") != "mlx", reason="needs the Metal backend")
def test_a_private_pools_limit_is_not_the_default_pools():
    import cupy as cp

    pool, private = cp.get_default_memory_pool(), cp.cuda.MemoryPool()
    private.set_limit(size=1 << 30)
    assert pool.get_limit() == 0
    try:
        pool.set_limit(size=8 << 30)
        private.set_limit(size=1 << 30)
        assert pool.get_limit() == 8 << 30
    finally:
        pool.set_limit(size=0)
