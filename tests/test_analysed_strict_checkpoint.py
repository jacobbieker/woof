"""An analysed strict checkpoint resumes from the analysis's p/al/alt.

A strict (GPUWM_WRF_EXACT) checkpoint carries WRF's muts, and its first step
reads the stored p/al/alt without diagnosing.  The DA checkpoint writer names
the fields it edited in the header; the restore re-diagnoses from them.  Also:
``woof var --increment`` refuses a path inside the bundle it writes.
"""
import json

import numpy as np
import pytest
from conftest import requires_gpu

from woof.ensemble.increments import apply_increments_to_checkpoint
from woof.io.restart import _HEADER_KEY, _header_member


def _header(path):
    with np.load(path, allow_pickle=False) as data:
        return json.loads(bytes(bytearray(data[_HEADER_KEY])).decode("utf-8"))


def _checkpoint(path, *, strict):
    payload = {"state/u": np.zeros((2, 3, 4), np.float32),
               "state/v": np.zeros((2, 3, 4), np.float32),
               _HEADER_KEY: _header_member({"elapsed_seconds": 60.0, "strict_mass_carriers": {"ready": True}})}
    if strict:
        payload["scratch/wrf_exact_muts"] = np.ones((3, 4), np.float32)
    np.savez(path, **payload)


def test_the_writer_names_edited_fields_on_a_strict_checkpoint(tmp_path):
    _checkpoint(tmp_path / "strict.npz", strict=True)
    apply_increments_to_checkpoint(tmp_path / "strict.npz", {"u": np.full((2, 3, 4), 0.5)}, tmp_path / "a.npz")
    mass = _header(tmp_path / "a.npz")["strict_mass_carriers"]
    assert mass == {"ready": True, "edited_fields": ["u"]}
    # a second analysis of the analysis accumulates
    apply_increments_to_checkpoint(tmp_path / "a.npz", {"v": np.full((2, 3, 4), 0.5)}, tmp_path / "b.npz")
    assert _header(tmp_path / "b.npz")["strict_mass_carriers"]["edited_fields"] == ["u", "v"]


def test_a_default_mode_checkpoint_is_not_marked(tmp_path):
    _checkpoint(tmp_path / "default.npz", strict=False)
    apply_increments_to_checkpoint(tmp_path / "default.npz", {"u": np.full((2, 3, 4), 0.5)}, tmp_path / "a.npz")
    assert "edited_fields" not in _header(tmp_path / "a.npz")["strict_mass_carriers"]


@pytest.mark.parametrize("inside", ["increment.nc", "analysis.nc", "."])
def test_var_refuses_an_increment_inside_its_bundle(tmp_path, inside):
    from woof.da.var.analysis import write_bundle
    with pytest.raises(ValueError, match="inside the bundle"):
        write_bundle(tmp_path / "B", "unused", {}, recipe={}, grid_id="d01",
                     increment_out=tmp_path / "B" / inside)


@requires_gpu
@pytest.mark.gpu
def test_restore_rediagnoses_an_edited_checkpoint():
    import cupy as cp

    from woof.config import RunConfig
    from woof.core.diagnostics import update_diagnostics
    from woof.core.grid import make_base_state, make_vertical_coord
    from woof.core.state import init_at_rest
    from woof.io.restart import _rediagnose_edited_strict

    cfg = RunConfig(nx=8, ny=8, nz=6, dx=1000.0, dy=1000.0, ztop=6000.0, dt=0.05,
                    run_seconds=0.0, time_step_sound=4, moist=True)
    vc = make_vertical_coord(cfg.nz)
    base = make_base_state(vc, lambda z: np.full_like(np.asarray(z, float), 300.0),
                           p_surf=cfg.p_surf, ztop=cfg.ztop)
    state = init_at_rest(cfg, vc, base)
    state.thp += state.thp.dtype.type(0.8)
    state.qv += state.qv.dtype.type(2.0e-3)
    stale = {name: getattr(state, name).copy() for name in ("p", "al", "alt")}
    _rediagnose_edited_strict({"strict_mass_carriers": {"ready": True}}, state, cfg)
    for name, before in stale.items():  # unmarked: untouched
        assert cp.array_equal(getattr(state, name), before), name
    _rediagnose_edited_strict({"strict_mass_carriers": {"edited_fields": ["qv", "thp"]}}, state, cfg)
    restored = {name: getattr(state, name).copy() for name in ("p", "al", "alt")}
    assert not cp.array_equal(restored["p"], stale["p"])
    update_diagnostics(state, cfg.hypsometric_opt)
    for name, value in restored.items():
        np.testing.assert_array_equal(cp.asnumpy(value), cp.asnumpy(getattr(state, name)), err_msg=name)
