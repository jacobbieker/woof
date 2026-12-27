"""Storm surge needs binary64 atomics and addresses in structures: Metal and the CPU backend refuse it by name, before any work."""
from dataclasses import replace

import pytest

from woof import backend
from woof.config import RunConfig, validate_run_config
from woof.ocean import door
from woof.ocean.surge import _gpu, device, driver


@pytest.mark.parametrize("name, words", [("mlx", "Metal"), ("host", "the CPU backend")])
def test_a_facade_backend_is_refused_by_name(monkeypatch, tmp_path, name, words):
    monkeypatch.setattr(backend, "active", lambda: name)
    with pytest.raises(RuntimeError, match=f"storm surge.*not on {words}"):
        _gpu.kernels("device.cu")
    with pytest.raises(RuntimeError, match=f"storm surge.*not on {words}"):
        driver.run(tmp_path / "missing.toml", tmp_path / "out")
    assert not (tmp_path / "out").exists()
    coupled = tmp_path / "ocean.toml"
    coupled.write_text('prepared = "here"\n')   # waves and surge are the default pair
    with pytest.raises(RuntimeError, match=f"storm surge.*not on {words}"):
        door.read_config(coupled)
    settings = RunConfig(nx=20, ny=20, nz=20, dx=3000.0, dy=3000.0, ztop=20000.0, dt=10.0, run_seconds=60.0,
                         sf_sfclay_physics=1, ocean_config=str(coupled))
    with pytest.raises(RuntimeError, match=f"storm surge.*not on {words}"):
        validate_run_config(settings)               # at the settings check, before any atmosphere work
    validate_run_config(replace(settings, waves="on"))      # woof's own waves: the ocean file is not read
    coupled.write_text('prepared = "here"\nsolvers = ["waves"]\n')
    assert door.read_config(coupled)["solvers"] == ["waves"]
    validate_run_config(settings)
    coupled.write_text('[external_ocean]\nmodel = "nemo"\n')   # another program's ocean: no surge here
    validate_run_config(settings)


def test_cuda_is_not_refused(monkeypatch):
    monkeypatch.setattr(backend, "active", lambda: "cuda")
    device.require_cuda()
