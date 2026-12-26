"""The shipped WRF-route RRTMG stand-in pair (woof/nn/artefacts/rrtmg-wrf-l49): its config parses and both
artefacts load as substitute artefacts on 49 levels that read the CAM ozone."""
from pathlib import Path

import numpy as np

from woof.nn.launch import read_settings
from woof.nn.manifest import load_manifest
from woof.nn.models import load_column_model
from woof.nn.substitute import LW_OUTPUTS, SW_OUTPUTS, VOCABULARY

ROOT = Path(__file__).resolve().parents[1] / "woof" / "nn" / "artefacts" / "rrtmg-wrf-l49"


def test_config_names_the_shipped_pair():
    settings = read_settings(ROOT / "substitute.toml")
    assert settings.mode == "substitute" and settings.scheme == "radiation"
    assert settings.model_sw == (ROOT / "sw").resolve() and settings.model_lw == (ROOT / "lw").resolve()


def test_artefacts_are_l49_substitute_models_with_ozone():
    for side, outputs in (("sw", SW_OUTPUTS), ("lw", LW_OUTPUTS)):
        man = load_manifest(ROOT / side)
        assert man.training["intended_mode"] == "substitute"
        assert man.training.get("sw_scale") == ("incident" if side == "sw" else None)
        assert {f.name for f in man.inputs} <= set(VOCABULARY) and "o3" in {f.name for f in man.inputs}
        assert {f.name for f in man.outputs} <= set(outputs)
        assert {f.levels for f in man.inputs if f.levels > 1} == {49}
        assert not {"h-den", "h-edi"} & set(man.training["sources"])   # the held-out cases
        x = ((np.asarray(man.input_min) + np.asarray(man.input_max)) / 2).astype(np.float32)[:, None]
        y = load_column_model(ROOT / side, backend="numpy")(np.repeat(x, 3, axis=1))
        assert y.shape == (man.n_outputs, 3) and np.isfinite(y).all()
