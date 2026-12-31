"""Noah's soil, layer by layer, in a default run against the ordinary form.

THE BREAKAGE THIS PREVENTS (1.2.13 on Metal): the default run's form of Noah lost the liquid water of soil layers 2 to 4 on warm
land.  Total soil moisture stayed right, so a look at SMOIS did not show it; the latent heat was 61 W/m2 rms off.
The columns run from the tropics to frozen ground (tests/fast_form_columns.py); every soil output is compared per layer."""
from __future__ import annotations

import numpy as np
import pytest

from conftest import requires_gpu
from test_scheme_fast_columns_gpu import PLAIN, STRICT, YSU, process

pytestmark = [requires_gpu, pytest.mark.gpu]

#: How far a layer may move, rms: rounding is a hundred times smaller, the breakage a hundred times larger.
WITHIN = {"smois": 1e-5, "sh2o": 1e-5, "tslb": 1e-2, "snow": 1e-2, "snowh": 1e-4, "canwat": 1e-4}
LAND = {"Noah": {}, "Noah mosaic": {"sf_surface_mosaic": 1}, "Noah UA snow": {"ua_phys": True}, "Noah with the urban canopy": {"sf_urban_physics": 1}}


@pytest.mark.parametrize("name", LAND)
def test_every_soil_layer_is_the_ordinary_one(tmp_path, name):
    import cupy  # noqa: F401  (device-bound: conftest's detector reads this import)
    options = {**YSU, "cu_physics": 0, "cudt_minutes": 0.0, "kfeta_trigger": 1, **LAND[name]}
    # without 1.2.13's limit on freezing rain, which strict numerics leaves out: no rain falls here, and none should be compared
    ordinary, default = process(tmp_path, options, STRICT), process(tmp_path, options, {**PLAIN, "WOOF_NOAH_RAIN_LIMIT": "0"})
    assert (ordinary["tslb"] < 273.0).any() and (ordinary["tslb"] > 290.0).any()       # frozen and warm soil are both there
    wrong = []
    for field, most in WITHIN.items():
        a, b = (np.asarray(run[field], np.float64) for run in (ordinary, default))
        a, b = (x if x.ndim == 3 else x[None] for x in (a, b))
        for k, (x, y) in enumerate(zip(a, b), 1):
            apart = float(np.sqrt(np.mean((y - x) ** 2)))
            if not apart <= most:
                wrong.append(f"{field} layer {k}: {apart:.3g} apart")
    assert not wrong, f"{name}: " + "; ".join(wrong)
