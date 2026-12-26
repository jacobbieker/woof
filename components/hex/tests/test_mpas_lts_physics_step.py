"""Local time stepping on the MPAS suite: every physics scheme of a class steps by the class's own step."""
import numpy as np
import pytest

framework = pytest.importorskip("woof.hex.mpasphys.framework_init_v842")


def _configs(**over):
    return dict(config_radtlw_interval="00:30:00", config_radtsw_interval="00:30:00", config_conv_interval="none",
                config_pbl_interval="none", config_microp_scheme="mp_thompson", **over)


@pytest.mark.parametrize("rate", [1, 2, 4, 8])
def test_a_class_steps_its_physics_by_its_own_step(rate):
    step = np.float32(22.5 * rate)
    values = framework.step_scalars(_configs(), step)
    assert values["dt_dyn"] == values["dt_pbl"] == values["dt_cu"] == step and values["n_cu"] == 1
    assert values["dt_microp"] * values["n_microp"] == step      # Thompson splits a step over 90 s, never drops any
    assert values["dt_radtlw"] == values["dt_radtsw"] == 1800.0  # radiation's interval is the run's, not the class's
