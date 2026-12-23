"""FLG (ra 7) launches its columns in chunks whose workspace stays near 2 GiB.

The kernel forms a column's workspace offset in 32-bit int.  One launch over
the domain passed 2**31 words above 8 GiB of workspace (88,384 columns at 80
layers) and wrote outside the arena.
"""
from __future__ import annotations

import numpy as np
import pytest


@pytest.mark.parametrize("nz", [50, 80, 100, 256, 1024])
def test_no_launch_passes_the_kernels_int_offset(nz):
    from woof.core.flg_levels import WORKSPACE_BUDGET_BYTES, launch_columns

    words = 300 * (nz + 1) + 1
    for columns in (1, 33, 90_000, 1_000_000):
        chunk = launch_columns(columns, words)
        assert chunk % 32 == 0 and chunk * words * 4 <= WORKSPACE_BUDGET_BYTES < 2**31 * 4
    # A small domain is still one launch.
    assert launch_columns(48, words) == 64


def test_the_price_holds_one_launch_of_workspace():
    from woof.core.flg_levels import WORKSPACE_BUDGET_BYTES
    from woof.core.flg_radiation import flg_radiation_vram_bytes

    # 90,000 columns of 80 layers: 8.1 GiB of arena in one launch before.
    assert flg_radiation_vram_bytes(90_000, 80) < WORKSPACE_BUDGET_BYTES + 90_016 * 4 * 6000


@pytest.mark.gpu
def test_chunks_give_the_words_of_one_launch(monkeypatch):
    import cupy as cp
    from tools.flg_wrf461_oracle.make_nvx_fixture import deck
    from woof.core import flg_levels
    from woof.core.flg import FLGColumn

    fields = {k: np.concatenate([v] * 15) for k, v in deck(40).items()}  # 90 columns
    # Every input differs from column to column, so a chunk given the wrong columns of any of them changes words.
    scale = np.linspace(0.98, 1.0, 90, dtype=np.float32)
    fields = {k: v * scale.reshape(-1, *[1] * (v.ndim - 1)) for k, v in fields.items()}
    fields["coszen"] = np.linspace(-0.5, 1.0, 90, dtype=np.float32)

    def run():
        column = FLGColumn(90, 40)
        out = column(**{k: cp.ascontiguousarray(cp.asarray(v, dtype=cp.float32))
                        for k, v in fields.items()})
        column.check_errors()
        return column.launch_columns, {k: cp.asnumpy(v) for k, v in out.items()}

    whole, one = run()
    monkeypatch.setattr(flg_levels, "WORKSPACE_BUDGET_BYTES", 1)
    chunk, parts = run()
    assert (whole, chunk) == (96, 32)
    assert [k for k in one if one[k].tobytes() != parts[k].tobytes()] == []
