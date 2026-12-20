"""[hex_nests] LTS looks through the Metal facade (woof.hex.nest_look_lts on the Metal GPU, gap matrix A1/H17).

The class scatter, the evaluator's reduce/test/label/sum and the one async copy home run on the Metal GPU through
woof.backend.facade.  A look over classes must give the record of the same look over the whole mesh on Metal word
for word, and the host (NumPy) record to rounding."""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(importlib.util.find_spec("mlx") is None, reason="needs mlx (Apple silicon)")


@pytest.fixture
def cp():
    from woof import backend
    if backend.active() != "mlx":
        pytest.skip("runs under WOOF_BACKEND=mlx")
    import cupy
    assert getattr(cupy, "__woof_facade__", False)
    return cupy


def test_a_class_look_on_metal_is_the_whole_mesh_look(cp, tmp_path):
    from test_nest_look_lts import classes, fields, grid, look_over_classes, look_over_mesh

    la, *_ = grid()
    refl, w = fields(la.size)
    parts = classes(la.size)
    for name in ("metal-classes", "metal-mesh", "host"):
        (tmp_path / name).mkdir()
    record, look = look_over_classes(cp, tmp_path / "metal-classes", refl, w, parts)
    assert isinstance(look.buffers.arrays["w"], cp.ndarray), "the global buffers live on the Metal GPU"
    reference = look_over_mesh(cp, tmp_path / "metal-mesh", refl, w)
    assert np.array_equal(record, reference)
    host = look_over_mesh(np, tmp_path / "host", refl, w)
    assert np.array_equal(record[:, :5], host[:, :5])
    np.testing.assert_allclose(record, host, rtol=1e-9, atol=1e-9)
