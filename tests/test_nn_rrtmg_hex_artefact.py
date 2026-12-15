"""The shipped hex RRTMG stand-in pair (woof/nn/artefacts/rrtmg-hex-l55): its config parses and both artefacts load
as substitute artefacts on 55 levels."""
from pathlib import Path

import numpy as np

from woof.nn.launch import read_settings
from woof.nn.manifest import load_manifest
from woof.nn.models import load_column_model
from woof.nn.substitute import LW_OUTPUTS, SW_OUTPUTS, VOCABULARY

ROOT = Path(__file__).resolve().parents[1] / "woof" / "nn" / "artefacts" / "rrtmg-hex-l55"


def test_config_names_the_shipped_pair():
    settings = read_settings(ROOT / "substitute.toml")
    assert settings.mode == "substitute" and settings.scheme == "radiation"
    assert settings.model_sw == (ROOT / "sw").resolve() and settings.model_lw == (ROOT / "lw").resolve()


def test_artefacts_are_l55_substitute_models():
    for side, outputs in (("sw", SW_OUTPUTS), ("lw", LW_OUTPUTS)):
        man = load_manifest(ROOT / side)
        assert man.training["intended_mode"] == "substitute"
        assert man.training.get("sw_scale") == ("incident" if side == "sw" else None)
        assert {f.name for f in man.inputs} <= set(VOCABULARY)
        assert {f.name for f in man.outputs} <= set(outputs)
        assert {f.levels for f in man.inputs if f.levels > 1} == {55}
        x = ((np.asarray(man.input_min) + np.asarray(man.input_max)) / 2).astype(np.float32)[:, None]
        y = load_column_model(ROOT / side, backend="numpy")(np.repeat(x, 3, axis=1))
        assert y.shape == (man.n_outputs, 3) and np.isfinite(y).all()
