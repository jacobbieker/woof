"""Storm surge is a library nvcc builds: Metal and the CPU backend refuse it by name, before any work."""
import pytest

from woof import backend
from woof.ocean.surge import device, driver


@pytest.mark.parametrize("name, words", [("mlx", "Metal"), ("host", "the CPU backend")])
def test_a_backend_without_nvcc_is_refused_by_name(monkeypatch, tmp_path, name, words):
    monkeypatch.setattr(backend, "active", lambda: name)
    with pytest.raises(RuntimeError, match=f"storm surge.*not on {words}"):
        device._library()
    with pytest.raises(RuntimeError, match=f"storm surge.*not on {words}"):
        driver.run(tmp_path / "missing.toml", tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_cuda_is_not_refused(monkeypatch):
    monkeypatch.setattr(backend, "active", lambda: "cuda")
    device.require_cuda()
