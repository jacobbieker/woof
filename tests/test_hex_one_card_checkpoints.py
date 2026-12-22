"""MPAS suite route: a one-card run that checkpoints or resumes is no split, for every option that asks."""
from types import SimpleNamespace

from woof.hex.mpasphys.features_v842 import CyclingExecution, MpiCycling, splits_mesh
from woof.hex.mpasphys.runtime_v842 import chemistry_admitted, nudging_clock

ONE, RANKS = (object.__new__(cls) for cls in (CyclingExecution, MpiCycling))


def test_only_ranks_and_rate_classes_split_the_mesh():
    assert not splits_mesh(None) and not splits_mesh(ONE)
    assert splits_mesh(RANKS) and splits_mesh(object())


def test_chemistry_runs_on_one_card_with_checkpoints():
    plain, fixed = SimpleNamespace(), SimpleNamespace(fixed_mesh=True, control=None)
    assert chemistry_admitted(plain, None, None, None)
    assert chemistry_admitted(plain, ONE, fixed, None)                                      # --checkpoint-hours
    assert not chemistry_admitted(plain, RANKS, fixed, None)
    assert not chemistry_admitted(plain, object(), None, None)                              # ranks, rate classes
    assert not chemistry_admitted(plain, ONE, SimpleNamespace(fixed_mesh=False, control=None), None)   # moving
    assert chemistry_admitted(plain, None, SimpleNamespace(control=None), None)             # one mesh, no controller
    assert not chemistry_admitted(plain, ONE, fixed, object())                              # a remapped resume
    for cycle in (dict(jedi_background=True), dict(da_analysis="a.nc")):
        assert not chemistry_admitted(SimpleNamespace(**cycle), ONE, fixed, None)


def test_a_ranks_wrapper_dates_nudging_from_its_route():
    """The clock is read before the partitioned refusal, on a wrapper that has no origin_time of its own."""
    layout = SimpleNamespace(configs={"config_start_time": "2026-12-20_01:00:00"})
    route = SimpleNamespace(origin_time="2026-12-20_00:00:00", offset_seconds=3600.0)
    wrapper = SimpleNamespace(route=route)
    assert nudging_clock(layout, wrapper, resumed=True, steps=6, dt=600.0) == ("2026-12-20_00:00:00", 7200.0)
