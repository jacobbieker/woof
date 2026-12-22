"""A nest born mid-run that streams: built window by window into a host store."""
from types import SimpleNamespace

import numpy as np
import pytest

import test_nest_spawn_init as micro

pytestmark = pytest.mark.gpu


def _gpu_parent(exp):
    import cupy as cp
    from woof.core.state import DomainState
    from woof.ingest.nest_init import ParentInitView

    host, _ = micro._live_parent(exp)
    state = DomainState(exp.root.run)
    for name, value in vars(host.state).items():
        if isinstance(value, np.ndarray):
            setattr(state, name, cp.asarray(value) if value.ndim else value)
        elif isinstance(value, (bool, int, float, str, np.generic)):
            setattr(state, name, value)
    return ParentInitView(cfg=exp.root, grid=host.grid, state=state)


class _Preparer:
    def __init__(self):
        self.prepared_by_grid_id, self.windows = {}, []

    def prepare(self, initialized, child_dc, parent_node, **kwargs):
        self.windows.append(kwargs["window"])
        return {}

    def publish(self, initialized, child_dc, parent_node):
        self.prepared_by_grid_id[child_dc.grid_id] = SimpleNamespace()


def test_the_store_holds_the_resident_newborns_words(monkeypatch):
    import cupy as cp
    from woof.core import streaming
    from woof.ingest.nest_spawn_init import spawn_child_from_parent
    from woof.ingest.tiled_spawn import materialize_tiled_spawn

    monkeypatch.setattr(micro, "NZ", 10)  # a store needs more levels than Noah-MP's 7 layers
    exp = micro._experiment()
    child_dc = exp.domains[1]
    cfg = child_dc.run
    parent = _gpu_parent(exp)
    y, x = np.mgrid[0:cfg.ny, 0:cfg.nx]
    hill = 300.0 * np.exp(-((x - 15.0) ** 2 + (y - 27.0) ** 2) / 60.0)
    statics = {"static_fields": {"HGT_M": hill}}

    resident = spawn_child_from_parent(child_dc, parent, static_fields=statics)
    want = resident["child_result"].state
    streaming.prime_lazy_carriers(want, cfg)

    preparer = _Preparer()
    decision = SimpleNamespace(tile_nx=30, tile_ny=30, halo=6, stream=True)
    receipt = materialize_tiled_spawn(
        child_dc, parent, static_fields=statics, preparer=preparer,
        blend_width=5, trigger_receipt=None, vertical=exp.vertical,
        decision=decision)
    assert receipt["tiles"]["count"] > 1 and len(preparer.windows) == receipt["tiles"]["count"]
    bundle, chosen = preparer.prepared_by_grid_id[child_dc.grid_id].tiled_birth
    assert chosen is decision

    have = streaming.streamed_store_inventory()(want)
    assert have.keys() == bundle.store.keys()
    differ = [name for name, value in have.items()
              if cp.asnumpy(value).tobytes() != bundle.store[name].tobytes()]
    assert differ == []
