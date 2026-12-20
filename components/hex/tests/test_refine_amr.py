"""[hex_amr] C0: the table, the run-level refusals by name, arm-time capacity and the global-length pins."""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from woof.hex import refine_amr as ra

WHEN = [{"all": [{"field": "refl", "op": ">=", "value": 40, "object_km2": 400}]}]


def _raw(**over):
    raw = {"dx_min_km": 3.0, "max_cells": 400000, "patch": {"dx_km": 3.0, "size_km": 800.0}, "when": WHEN}
    raw.update(over)
    return raw


def test_defaults_and_derived_lengths():
    table = ra.resolve(_raw())
    assert table["schema"] == ra.SCHEMA
    assert table["velocity_remap"] == "cell" and table["remap_order"] == 1
    # the default ramp is the mesh-sizing warn bound: 1.53 %/cell -> 46 cells per doubling
    assert table["transition_cells"] == ra.doubling_cells(1.53) == 46
    ramp = ra.transition_width_km(table)
    assert 3.0 * 46 < ramp < 6.0 * 46               # cells grow from 3 to 6 km across one doubling
    assert table["margin_km"] == pytest.approx(2.0 * ramp)
    assert table["follow_km"] == 400.0
    assert table["area"] == {"kind": "everywhere"} and table["earliest_s"] == 0.0


@pytest.mark.parametrize("kwargs, words", [
    ({"physics_mode": "exact"}, "exact"),
    ({"local_timestep": True}, "config_local_timestep"),
    ({"mpi_hosts": 2}, "MPI"),
    ({"adaptive_dt": True}, "adaptive_dt"),
    ({"nests_armed": True}, "[hex_nests]"),
])
def test_run_level_refusals_by_name(kwargs, words):
    with pytest.raises(ra.AmrRefusal) as caught:
        ra.resolve(_raw(), **kwargs)
    assert words in str(caught.value)
    # refused before any key is read: a broken table says the same
    with pytest.raises(ra.AmrRefusal) as again:
        ra.resolve({"nonsense": 1}, **kwargs)
    assert words in str(again.value)


@pytest.mark.parametrize("over, words", [
    ({"nest": {}}, "[hex_nests]"),
    ({"release": "stay"}, "[hex_refine]"),
    ({"spline": 1}, "does not have key"),
    ({"patch": {"dx_km": 1.5, "size_km": 800.0}}, "finer than dx_min_km"),
    ({"patch": {"dx_km": 3.0}}, "patch takes exactly"),
    ({"transition_cells": 8}, ">= 23"),
    ({"transition_cells": 300}, "does not fit inside"),
    ({"velocity_remap": "spectral"}, "velocity_remap"),
    ({"remap_order": 3}, "remap_order"),
    ({"remap_order": True}, "remap_order"),
    ({"remap_order": 2.0}, "remap_order"),
    ({"release_fraction": 1.0}, "release_fraction"),
    ({"max_cells": 0}, "max_cells"),
    ({"follow": "yes"}, "follow"),
    ({"when": []}, "when"),
])
def test_table_refusals(over, words):
    with pytest.raises(ra.AmrRefusal) as caught:
        ra.resolve(_raw(**over))
    assert words in str(caught.value)


def test_required_keys():
    for key in ("dx_min_km", "max_cells", "patch"):
        raw = _raw()
        raw.pop(key)
        with pytest.raises(ra.AmrRefusal, match=f"needs {key}"):
            ra.resolve(raw)


def test_capacity_counts_and_card_check():
    table = ra.resolve(_raw(max_cells=100000))
    cap = ra.capacity(table)
    assert (cap["edges"], cap["vertices"], cap["card"]) == (299994, 199996, None)
    # a limited-area base keeps its boundary excess: 1000 cells, 3040 edges, 2041 vertices
    regional = ra.capacity(table, base=(1000, 3040, 2041))
    assert (regional["edges"], regional["vertices"]) == (300040, 200041)
    with pytest.raises(ra.AmrRefusal, match="below the base mesh"):
        ra.capacity(table, base=(200000, 600000, 400000))

    from woof.mpas_mesh import load_sizing

    sizing = load_sizing()
    measured = sizing.measured_cards()
    if not measured:
        pytest.skip("no measured card in mesh-sizing.json")
    card = measured[0]
    fits = card.cells_that_fit(card.sizing_budget_mib / ra.ADAPT_RESIDENT_FACTOR)
    ok = ra.capacity(ra.resolve(_raw(max_cells=fits, card=card.key)), sizing=sizing)
    assert ok["footprint_mib"] <= ok["budget_mib"]
    with pytest.raises(ra.AmrRefusal, match="both resident"):
        ra.capacity(ra.resolve(_raw(max_cells=fits + 1000, card=card.key)), sizing=sizing)
    with pytest.raises(ra.AmrRefusal, match="no card named"):
        ra.capacity(ra.resolve(_raw(card="no-such-card")), sizing=sizing)
    # a budget below the card's fixed term is a refusal by name, not a bare MeshRequestError
    with pytest.raises(ra.AmrRefusal, match="no mesh of ANY"):
        ra.capacity(ra.resolve(_raw(max_cells=1000, card=card.key, budget_mib=1.0)), sizing=sizing)


def _mesh(nominal=3000.0, density=(1.0, 0.25, 1.0 / 256.0)):
    density = np.asarray(density, dtype=np.float32)
    area = (3000.0 / density.astype(np.float64) ** 0.25) ** 2 * math.sqrt(3.0) / 2.0
    return SimpleNamespace(arrays={"nominalMinDc": np.float32(nominal), "meshDensity": density, "areaCell": area})


def test_ramp_spans_every_doubling_to_the_background():
    one = ra.resolve(_raw())
    three = ra.resolve(_raw(patch={"dx_km": 3.0, "size_km": 4000.0}), background_km=24.0)
    assert ra.transition_width_km(three, background_km=24.0) > 6.0 * ra.transition_width_km(one)
    assert three["margin_km"] == pytest.approx(2.0 * ra.transition_width_km(three, background_km=24.0))
    with pytest.raises(ra.AmrRefusal, match="24 km background"):
        ra.resolve(_raw(), background_km=24.0)


def test_epoch_lengths_are_pinned_to_dx_min():
    pins = ra.arm_pins(_mesh(), ra.resolve(_raw()))
    assert pins["config_len_disp_m"] == pins["reference_spacing_m"] == pins["admission_spacing_m"] == 3000.0
    assert pins["meshDensity_max"] == 1.0 and pins["mean_spacing_m"] > 3000.0
    # a base epoch with no cell at dx_min yet is fine: density below 1 everywhere
    ra.check_epoch(_mesh(density=(0.25, 1.0 / 256.0)), 3000.0)
    with pytest.raises(ra.AmrRefusal, match="nominalMinDc is 12000"):
        ra.check_epoch(_mesh(nominal=12000.0), 3000.0)
    with pytest.raises(ra.AmrRefusal, match="meshDensity is 16"):
        ra.check_epoch(_mesh(density=(16.0, 1.0)), 3000.0)
    # a unit-sphere grid file: areas in steradians, the mean spacing comes back in metres
    unit = _mesh()
    unit.arrays["areaCell"] = unit.arrays["areaCell"] / 6371229.0 ** 2
    assert ra.arm_pins(unit, ra.resolve(_raw()))["mean_spacing_m"] == pytest.approx(pins["mean_spacing_m"])
    with pytest.raises(ra.AmrRefusal, match="no nominalMinDc"):
        ra.check_epoch({"meshDensity": np.ones(2)}, 3000.0)


def test_load_table_file(tmp_path):
    path = tmp_path / "amr.toml"
    path.write_text('[hex_amr]\ndx_min_km = 3.0\nmax_cells = 1000\npatch = { dx_km = 4.0, size_km = 900 }\n'
                    '[[hex_amr.when]]\nall = [ { field = "refl", op = ">=", value = 40, object_km2 = 400 } ]\n')
    assert ra.load_table_file(path)["patch"] == {"dx_km": 4.0, "size_km": 900.0}
    with pytest.raises(ra.AmrRefusal, match="exact"):
        ra.load_table_file(path, physics_mode="exact")
