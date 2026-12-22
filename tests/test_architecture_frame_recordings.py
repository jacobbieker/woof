"""Architecture-scoped local-frame readings price only their own architecture.

User decision 2026-11-28 (PERF-QUEUE L175): the RTX A6000's sm_86 readings,
wider than the cross-platform ceiling for 14 modules, raise admission only on
an sm_86 card.  Every other architecture, a card whose compile platform could
not be read, the absent-card reference profile, Metal and HIP keep the
ceiling, KERNEL_MAX_LOCAL_SIZE_BYTES, unchanged.  An architecture with no
reading anywhere is priced from that ceiling, as before (never refused).
"""
from dataclasses import replace
from datetime import datetime

import pytest

from woof.config import RunConfig
from woof.core import kernel_frame_recordings as kfr
from woof.core import preflight as pf
from woof.core.device_inventory import (DeviceLocalMemoryProfile,
                                        MEASURED_LOCAL_MEMORY_PROFILE)

#: The A6000's census (84 SMs x 1,536 threads, 1,024 B default stack); the
#: compile platform is varied around it so only the architecture differs.
A6000 = DeviceLocalMemoryProfile(
    name="NVIDIA RTX A6000", multiprocessor_count=84,
    max_threads_per_multiprocessor=1536, default_stack_limit_bytes=1024,
    compile_platform=("86", "13.4.92"))


def _experiment(**overrides):
    from woof.experiment import experiment_from_run_config

    values = dict(nx=12, ny=10, nz=40, dx=3000.0, dy=3000.0, ztop=12000.0,
                  dt=18.0, run_seconds=60.0)
    values.update(overrides)
    return experiment_from_run_config(RunConfig(**values), datetime(2026, 8, 6, 18))


def test_the_scoped_readings_are_outside_the_cross_platform_ceiling():
    scoped = kfr.architecture_frame_ceiling("86")
    assert scoped, "the sm_86 readings are recorded"
    assert not {id(r) for r in kfr.ARCHITECTURE_FRAME_RECORDINGS} & {
        id(r) for r in kfr.KERNEL_LOCAL_FRAME_RECORDINGS}
    assert dict(pf.KERNEL_MAX_LOCAL_SIZE_BYTES) == kfr.frame_ceiling()
    # each scoped module is a module the ceiling prices, and the reading is
    # wider than the ceiling (or it would not need scoping).  The exceptions
    # are readings a cross-platform recording has since caught up with: the
    # sm_89 production-image rows (upstream 1.2.0) read cam3_emissivity at the
    # same 19,648 B as this sm_86 row, and upstream 1.2.10 reads snow_papers
    # at the same 1,984 B.
    assert set(scoped) <= set(pf.KERNEL_MAX_LOCAL_SIZE_BYTES)
    assert all(frame >= pf.KERNEL_MAX_LOCAL_SIZE_BYTES[module]
               for module, frame in scoped.items())
    assert {module for module, frame in scoped.items()
            if frame == pf.KERNEL_MAX_LOCAL_SIZE_BYTES[module]
            } == {"cam3_emissivity", "snow_papers"}


@pytest.mark.parametrize("profile", [
    replace(A6000, compile_platform=("120", "13.4.92")),
    replace(A6000, compile_platform=("100", "13.4.92")),
    replace(A6000, compile_platform=("89", "13.4.92")),   # no scoped reading
    replace(A6000, compile_platform=None),                # unread platform
    replace(A6000, backend="mlx", compile_platform=None),
    replace(A6000, backend="mlx"),        # Metal never takes a CUDA reading
    replace(A6000, backend="hip", compile_platform=None),
    MEASURED_LOCAL_MEMORY_PROFILE,                        # absent card
    None,
], ids=["sm_120", "sm_100", "sm_89", "unread", "metal", "metal-claims-86",
        "hip", "reference", "none"])
def test_other_architectures_keep_the_ceiling(profile):
    assert pf.priced_kernel_frames(profile) == pf.KERNEL_MAX_LOCAL_SIZE_BYTES


def test_sm_86_prices_its_own_readings():
    priced = pf.priced_kernel_frames(A6000)
    scoped = kfr.architecture_frame_ceiling("86")
    for module, row in pf.KERNEL_MAX_LOCAL_SIZE_BYTES.items():
        assert priced[module] == max(row, scoped.get(module, row)), module
    # under any NVRTC build of the architecture
    assert pf.priced_kernel_frames(
        replace(A6000, compile_platform=("86", "12.9.86"))) == priced
    # the readings the driver gate measured are no longer under-priced here
    assert pf.under_priced_kernel_frames(scoped, profile=A6000) == {}
    # (the two caught-up readings equal the ceiling, so they are priced on
    # every platform and under-priced on none)
    assert set(pf.under_priced_kernel_frames(
        scoped, profile=replace(A6000, compile_platform=("120", "13.4.92")))
        ) == set(scoped) - {"cam3_emissivity", "snow_papers"}


def test_admission_moves_only_on_sm_86():
    """UDM (mp_physics = 27) is the widest frame of its run: 40,864 B on
    sm_86 against the 38,896 B row, so an sm_86 card reserves 1,968 B more
    per resident thread and every other platform reserves what it did."""
    exp = _experiment(mp_physics=27)
    frames = pf.kernel_local_frame_bytes(exp, profile=A6000)
    assert frames["udm"] == 40864 == max(frames.values())
    capacity = A6000.resident_thread_capacity
    sm86 = pf.kernel_local_memory_bytes(exp, profile=A6000)
    for other in (replace(A6000, compile_platform=("120", "13.4.92")),
                  replace(A6000, compile_platform=("100", "13.4.92")),
                  replace(A6000, compile_platform=None),
                  replace(A6000, backend="mlx")):
        assert pf.kernel_local_frame_bytes(exp, profile=other)["udm"] == 38896
        assert (sm86 - pf.kernel_local_memory_bytes(exp, profile=other)
                == (40864 - 38896) * capacity)
    assert pf.kernel_local_frame_bytes(exp)["udm"] == 38896


def test_the_scoped_recording_is_selected_by_its_platform(monkeypatch):
    import woof.wrf_exact

    fingerprint = {"device_compute_capability": "86", "nvrtc_build": "13.4.92"}
    monkeypatch.setattr(woof.wrf_exact, "ENABLED", False)
    battery = kfr.architecture_recording_for(fingerprint)
    assert battery is kfr.ARCHITECTURE_FRAME_RECORDINGS[0]
    monkeypatch.setattr(woof.wrf_exact, "ENABLED", True)
    assert kfr.architecture_recording_for(fingerprint) is battery.strict_recording
    for other in ({"device_compute_capability": "120", "nvrtc_build": "13.4.92"},
                  {"device_compute_capability": "86", "nvrtc_build": "unavailable"},
                  {}, None):
        assert kfr.architecture_recording_for(other) is None
