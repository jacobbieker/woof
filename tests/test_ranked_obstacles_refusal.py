"""obstacle_opt = 1 is refused by name on a split grid (no GPU needed)."""
from types import SimpleNamespace

import pytest

from woof.core.devices import DevicesRefused, validate_ranked_physics


@pytest.mark.parametrize("heat", [0, 1])
def test_obstacle_opt_is_refused_on_ranks(heat):
    cfg = SimpleNamespace(grid_id=4, chem_sets="", obstacle_opt=1,
                          obstacle_heat_opt=heat)
    with pytest.raises(DevicesRefused,
                       match=r"grid_id = 4 sets obstacle_opt = 1.*resident"):
        validate_ranked_physics(cfg)


def test_no_obstacles_is_not_refused():
    validate_ranked_physics(SimpleNamespace(grid_id=4, chem_sets="",
                                            obstacle_opt=0))
