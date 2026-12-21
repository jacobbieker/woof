"""exact-cr against exact mode on the gated fixtures: how far each family's outputs move when glibc's trig
becomes correctly rounded.

A family's measure is run twice, one process each (``WOOF_GLIBC239_LIBM64=1``, then ``WOOF_EXACT_CR=1``),
recording every array it compares with its fixture; :func:`compare` grades the second run's arrays against
the first's::

    WOOF_GLIBC239_LIBM64=1 python -m woof.verify.exact_cr_gate <family> exact.npz
    WOOF_EXACT_CR=1        python -m woof.verify.exact_cr_gate <family> cr.npz

Pins: ``tests/data/exact_cr_ulps.json``; gate: ``tests/test_exact_cr.py``.
"""
from __future__ import annotations

import importlib
import sys

import numpy as np

#: family -> (oracle module, measure function, keyword arguments[, the module's comparator]): the RKIND 8
#: fixtures whose exact-mode gates need WOOF_GLIBC239_LIBM64=1
FAMILIES = {
    "e3sm_flux_atmocn": ("e3sm_flux_atmocn_oracle", "measure", {}),
    "e3sm_coupler_interval": ("e3sm_coupler_interval_oracle", "measure", {}),
    "e3sm_ocnalb": ("e3sm_ocnalb_oracle", "measure", {"physics_mode": "exact"}),
    "mpas_ocean_deriv_two": ("mpas_ocean_deriv_two_oracle", "measure", {"precision": "r8"}),
    "mpas_ocean_split_step": ("mpas_ocean_split_step_oracle", "measure", {"precision": "r8"}),
    "mpas_ocean_init": ("mpas_ocean_init_oracle", "measure", {"precision": "r8"}),
    "mpas_ocean_tendency": ("mpas_ocean_tendency_oracle", "measure", {"precision": "r8-glibc239"}, "bit_mismatches"),
    "mpas_ocean_forward_cvmix": ("mpas_ocean_forward_cvmix_oracle", "measure", {"precision": "r8"}),
    "mpas_ocean_split_step_cvmix": ("mpas_ocean_split_step_cvmix_oracle", "measure", {"precision": "r8"}),
    "e3sm_ocean_split_step": ("e3sm_ocean_split_step_oracle", "measure", {"precision": "r8"}),
    "mpas_seaice_mesh_init": ("mpas_seaice_mesh_init_oracle", "_every_case", {}),
    "mpas_seaice_dedd": ("mpas_seaice_column_oracle", "measure_dedd", {}),
    "mpas_seaice_radiation": ("mpas_seaice_column_oracle", "measure_radiation", {}),
    "mpas_seaice_coupling_prep": ("mpas_seaice_coupling_prep_oracle", "measure", {"precision": "r8"}),
    "mali_thermal_solver": ("mali_thermal_solver_oracle", "measure", {"precision": "r8"}),
    "mali_time_integration_fe": ("mali_time_integration_fe_oracle", "measure", {"precision": "r8"}),
    "mpas_ocean_standard_cases": ("mpas_ocean_cases", "_short_runs", {}),
}

#: the standard cases' short run (tests/test_mpas_ocean_standard_cases.py)
CASES = ("baroclinic_channel", "lock_exchange", "overflow", "internal_waves", "sea_mount", "soma", "ziso")
SHORT_STEPS = 10


def _every_case(module) -> None:
    """A fixture module with no measure: each case against its fixture, as its parity test does."""
    want = module.load_fixture()
    for case in module.cases():
        module.word_mismatches(module.run_gpu(case), want[case["name"]])


def _short_runs(module, steps: int = SHORT_STEPS) -> list[np.ndarray]:
    """Each standard case's output stream after ``steps`` exact-mode steps, as its word-exact gate runs it."""
    import tempfile
    from pathlib import Path
    from woof.hex.mpas_ocean import run_v842, stream_io_v842 as sio
    fixture = Path(__file__).resolve().parents[2] / "tests" / "data" / "oracles" / "mpas_ocean_native_cases"
    out = []
    for case in CASES:
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            text = (fixture / case / "namelist.ocean").read_text(encoding="utf-8")
            (tmp / "namelist.ocean").write_text(text + "&woof\n    config_physics_mode = 'exact'\n/\n", encoding="utf-8")
            text = (fixture / case / "streams.ocean").read_text(encoding="utf-8")
            text = text.replace('filename_template="forcing.nc"', f'filename_template="{fixture / case / "forcing.nc"}"')
            (tmp / "streams.ocean").write_text(text, encoding="utf-8")
            run_v842.run(namelist=tmp / "namelist.ocean", input=fixture / case / "init.nc",
                         streams=tmp / "streams.ocean", out=tmp / "out", n_steps=steps)
            got = sio.read_output(tmp / "out" / "output.nc")
            out += [np.array(got[name], copy=True) for name in sorted(got)
                    if isinstance(got[name], np.ndarray) and got[name].dtype.kind in "fiu"]
    return out


def record(family: str) -> list[np.ndarray]:
    """Every array ``family``'s measure compares with its fixture, in order (this process's route)."""
    from woof.verify import mpas_ocean_stream
    module_name, function, kwargs, *comparator = FAMILIES[family]
    comparator = comparator[0] if comparator else "word_mismatches"
    module = importlib.import_module(f"woof.verify.{module_name}")
    seen: list[np.ndarray] = []
    original = mpas_ocean_stream.word_mismatches

    def spy(a, b):
        seen.append(np.array(a, copy=True))
        return original(a, b)

    mpas_ocean_stream.word_mismatches = spy
    own = getattr(module, comparator, None)
    if callable(own) and own is not original and "dict" in str(getattr(own, "__annotations__", {}).get("return")):
        pass                                        # per-field dict over mpas_ocean_stream's: spied through it
    elif callable(own):
        setattr(module, comparator, lambda a, b, own=own: (seen.append(np.array(a, copy=True)), own(a, b))[1])
    try:
        if function == "_short_runs":
            seen += _short_runs(module, **kwargs)
        elif function.startswith("_"):
            globals()[function](module, **kwargs)
        else:
            getattr(module, function)(**kwargs)
    finally:
        mpas_ocean_stream.word_mismatches = original
        if callable(own):
            setattr(module, comparator, own)
    if not seen:
        raise RuntimeError(f"{family}: the measure compared no array through the spied comparator")
    return seen


def compare(exact: list[np.ndarray], cr: list[np.ndarray]) -> dict:
    """Words compared and differing, the largest ulp distance and the largest ``|cr - exact| / max|exact|``
    of any array, of the exact-cr run against the exact-mode one."""
    from woof.verify.trig64_ulp import ulp_distance
    if len(exact) != len(cr):
        raise ValueError(f"the runs compared {len(exact)} and {len(cr)} arrays")
    out = {"words": 0, "differing": 0, "max_ulp": 0, "max_rel": 0.0}
    for a, b in zip(cr, exact):
        if a.shape != b.shape or a.dtype != b.dtype:
            raise ValueError(f"array {a.shape} {a.dtype} against {b.shape} {b.dtype}")
        word = np.dtype(f"u{a.dtype.itemsize}")
        bad = a.view(word) != b.view(word)
        out["words"] += int(a.size)
        out["differing"] += int(np.count_nonzero(bad))
        if bad.any() and a.dtype.kind == "f" and a.dtype.itemsize == 8:
            out["max_ulp"] = max(out["max_ulp"], int(np.max(ulp_distance(a[bad], b[bad]))))
            finite = np.isfinite(b)
            scale = float(np.abs(b[finite]).max()) if finite.any() else 0.0
            both = bad & finite & np.isfinite(a)
            if scale and both.any():
                out["max_rel"] = max(out["max_rel"], float(np.abs(a[both] - b[both]).max()) / scale)
        elif bad.any():
            out["other_differing"] = out.get("other_differing", 0) + int(np.count_nonzero(bad))
    return out


def load(path) -> list[np.ndarray]:
    with np.load(path) as z:
        return [z[f"a{i}"] for i in range(len(z.files))]


if __name__ == "__main__":
    arrays = record(sys.argv[1])
    np.savez(sys.argv[2], **{f"a{i}": a for i, a in enumerate(arrays)})
    print(f"{sys.argv[1]}: {len(arrays)} arrays")
