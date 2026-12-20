"""Re-admission of a new mesh epoch (in-run AMR): the arm-time reference ladder and pinned far-field rates.

Breakage prevented:
* measured from the epoch's own minimum spacing, the first patch finer than every base cell would halve every
  far-field rate at the adapt (the whole run's class map would change, not the patch's);
* without pins, a re-admission from the current state could move far-field cells to other classes, so cells the
  adapt never touched would step differently after it.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from woof.hex.fullstep_lts_admission import admit_mesh_rates


def _chain(spacings_m):
    """A line of cells; edge i joins cell i and i+1, dcEdge the coarser neighbour's spacing."""
    n = len(spacings_m)
    coe = np.array([[i, i + 1] for i in range(n - 1)], dtype=np.int64)
    dc = np.array([max(spacings_m[i], spacings_m[i + 1]) for i in range(n - 1)], dtype=np.float64)
    levels = 4
    mesh = SimpleNamespace(arrays={"dcEdge": dc, "cellsOnEdge": coe, "dvEdge": dc * 0.6},
                           area_cell=np.array(spacings_m, dtype=np.float64) ** 2)
    state = SimpleNamespace(rho=np.ones((levels, n)), rho_u=np.zeros((levels, n - 1)),
                            rho_w=np.zeros((levels + 1, n)))
    saved = SimpleNamespace(normal_velocity=np.full((levels, n - 1), 1.0),
                            theta_m=np.full((levels, n), 300.0), exner=np.full((levels, n), 1.0))
    vertical = SimpleNamespace(dzw=np.full(levels, 500.0))
    return mesh, state, saved, vertical


def _admit(spacings, **kwargs):
    return admit_mesh_rates(*_chain(spacings), dt=6.0, max_rate=8, acoustic_substeps=6, target_transport=None,
                            convective_spacing_m=0.0, **kwargs)


@pytest.fixture(autouse=True)
def _no_hold_override(monkeypatch):
    monkeypatch.delenv("WOOF_HEX_LTS_CONVECTIVE_SPACING_M", raising=False)


def test_off_is_the_default_admission():
    spacings = [3000.0] * 10 + [6000.0] * 20 + [12000.0] * 30
    default, default_info = _admit(spacings)
    off, off_info = _admit(spacings, reference_spacing_m=None, pinned=None)
    assert np.array_equal(default, off)
    assert default_info == off_info
    assert "pinned" not in off_info and "reference_spacing_m" not in off_info
    # the words main admits on this chain (ladder from the mesh's own 3 km minimum, two buffer rings, graded)
    expected = np.array([1] * 12 + [2] * 20 + [4] * 28, dtype=np.int32)
    assert np.array_equal(default, expected)
    assert default_info["source"] == "cell minimum dcEdge over the mesh minimum, dyadic"


def test_reference_ladder_is_measured_from_the_arm_time_spacing():
    base = [12000.0] * 40                       # a base epoch with no patch yet
    own, _ = _admit(base)
    assert np.all(own == 1)                      # its own minimum: one class
    ref, info = _admit(base, reference_spacing_m=3000.0)
    assert np.all(ref == 4)                      # the ladder of the run's dx_min
    assert info["reference_spacing_m"] == 3000.0


def test_pinning_every_cell_to_its_own_rates_is_the_identity():
    spacings = [3000.0] * 10 + [6000.0] * 20 + [12000.0] * 30
    rates, _ = _admit(spacings, reference_spacing_m=3000.0)
    again, info = _admit(spacings, reference_spacing_m=3000.0, pinned=(np.ones(len(spacings), bool), rates))
    assert np.array_equal(again, rates)
    assert info["pinned"] == {"cells": len(spacings), "widened": 0, "over_current_bound": 0}


def test_unchanged_zone_re_admits_to_the_same_rates():
    spacings = [3000.0] * 10 + [6000.0] * 20 + [12000.0] * 30
    rates, _ = _admit(spacings, reference_spacing_m=3000.0)
    mask = np.ones(len(spacings), bool)
    mask[5:35] = False                           # a zone across both transitions, mesh unchanged
    again, info = _admit(spacings, reference_spacing_m=3000.0, pinned=(mask, rates))
    assert np.array_equal(again, rates)
    assert info["pinned"]["widened"] == 0


def test_a_patch_keeps_the_far_field_and_widens_only_where_it_must():
    before = [12000.0] * 60
    old, _ = _admit(before, reference_spacing_m=3000.0)
    assert np.all(old == 4)
    after = list(before)
    after[28:32] = [3000.0] * 4                  # four cells refined in place (same count, a test chain)
    mask = np.ones(60, bool)
    mask[26:34] = False                          # the patch plus one ring each side
    new, info = _admit(after, reference_spacing_m=3000.0, pinned=(mask, old))
    assert np.all(new[28:32] == 1)
    changed = mask & (new != old)
    assert info["pinned"]["widened"] == int(changed.sum()) > 0
    # widening reaches only the buffer rings plus the factor-2 grade, never the far ends
    assert np.array_equal(new[:20], old[:20]) and np.array_equal(new[40:], old[40:])
    # graded: neighbours differ by at most a factor 2
    assert np.all(np.maximum(new[1:], new[:-1]) <= 2 * np.minimum(new[1:], new[:-1]))


def test_a_pin_below_the_free_rate_stays_and_a_pin_above_the_bound_is_counted():
    spacings = [12000.0] * 30
    free, _ = _admit(spacings, reference_spacing_m=3000.0)
    assert np.all(free == 4)
    mask = np.zeros(30, bool)
    mask[:10] = True
    low = np.where(mask, 2, 0).astype(np.int32)
    rates, info = _admit(spacings, reference_spacing_m=3000.0, pinned=(mask, low))
    assert np.all(rates[:10] == 2) and info["pinned"]["widened"] == 0
    assert np.all(rates[11:] == 4)                # graded up again away from the pin
    # a far-field pin above what the current state now admits keeps its rate, and is counted
    fast = list(spacings)
    rates8, _ = admit_mesh_rates(*_chain(fast), dt=6.0, max_rate=8, acoustic_substeps=6, target_transport=None,
                                 convective_spacing_m=0.0, reference_spacing_m=1500.0)
    assert np.all(rates8 == 8)
    held, info = _admit(spacings, reference_spacing_m=3000.0, pinned=(mask, np.where(mask, 8, 0).astype(np.int32)))
    assert np.all(held[:8] == 8) and info["pinned"]["over_current_bound"] == 10


def test_pinned_rates_must_fit_the_mesh():
    spacings = [12000.0] * 10
    with pytest.raises(ValueError, match="one entry per cell"):
        _admit(spacings, pinned=(np.ones(9, bool), np.ones(9, np.int32)))
    with pytest.raises(ValueError, match="dyadic"):
        _admit(spacings, pinned=(np.ones(10, bool), np.full(10, 3, np.int32)))
    with pytest.raises(ValueError, match="exceeds max_rate"):
        _admit(spacings, pinned=(np.ones(10, bool), np.full(10, 16, np.int32)))
    with pytest.raises(ValueError, match="reference_spacing_m"):
        _admit(spacings, reference_spacing_m=0.0)
