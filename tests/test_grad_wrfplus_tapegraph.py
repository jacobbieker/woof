"""CUDA-graph replay of the simplified-physics composites (4D-Var L0;
woof.grad.wrfplus._tapegraph, physics.start_tl/start_ad/mp_tl/mp_ad).

Breakage this prevents:
- a replayed composite whose words differ from the eager call's (a graph
  that reads stale inputs, a static buffer not copied back, a shared-pool
  temporary clobbered between replays): the steps' TL and AD words are
  compared against the same run with WOOF_WRFPLUS_TAPE_GRAPH=0 over enough
  calls that every composite runs eager, warm, captured and replayed, each
  call on new inputs;
- a graph that never engages (a capture refused, e.g. a host transfer such
  as CuPy's pointer table for a join of more than eight arrays, or the
  Kessler substep count read inside the capture);
- a join that is not concatenate's / stack's words.
"""
import numpy as np
import pytest

from test_grad_wrfplus_fullphys_step import _LOOP
from test_grad_wrfplus_spec_step import BACKENDS, _run

CUDA = [b for b in BACKENDS if b.values[0] == "cuda"]

_BODY = _LOOP + '''
import hashlib
from woof.grad.wrfplus import _tapegraph as TG
seen = {}
_run0 = TG.run
def counted(name, key, io, written, body):
    how = _run0(name, key, io, written, body)
    seen.setdefault(name, []).append(how)
    return how
TG.run = counted
for key, cfg, state, phys, geoms, IN, PAR, PROG in cases():
    if not phys or key not in ("case2", "case4"):
        continue
    x0 = M.run_state(state, cfg, np.float64, physics=phys)
    ALL = IN + PAR
    h = hashlib.sha256()
    for rep in range(5):
        p, q = pert(x0, ALL, 50 + rep), pert(x0, IN, 70 + rep)
        x, d = run_tl(x0, ALL, p, geoms)
        a = run_ad(x0, ALL, IN, q, geoms)
        for m in (x, d, a):
            for n in sorted(m):
                h.update(n.encode())
                h.update(cp.asnumpy(m[n]).tobytes())
        out[f"{key}/{rep}"] = h.hexdigest()
out["seen"] = seen
'''


@pytest.mark.parametrize("backend", CUDA)
def test_replayed_composites_keep_the_eager_words(backend, tmp_path, monkeypatch):
    monkeypatch.setenv("WOOF_WRFPLUS_TAPE_GRAPH", "1")
    on = _run(backend, _BODY, tmp_path / "on")
    monkeypatch.setenv("WOOF_WRFPLUS_TAPE_GRAPH", "0")
    off = _run(backend, _BODY, tmp_path / "off")
    seen_on, seen_off = on.pop("seen"), off.pop("seen")
    assert on == off
    assert set(seen_on) == {"start_tl", "start_ad", "mp_tl", "mp_ad"}, seen_on
    for name, hows in seen_on.items():
        assert "refused" not in hows, (name, hows)
        assert "captured" in hows and "replayed" in hows, (name, hows)
    assert {h for hows in seen_off.values() for h in hows} == {"eager"}


def test_join_is_concatenate_and_stack(monkeypatch):
    from woof.grad.wrfplus import _lintape as L
    from woof.grad.wrfplus import _tapegraph as TG
    rng = np.random.default_rng(0)
    parts = [rng.standard_normal((3, 4)) for _ in range(11)]
    for capturing in (False, True):
        monkeypatch.setattr(TG, "capturing", lambda c=capturing: c)
        for axis in (0, 1):
            got = L.join(np, parts, axis=axis)
            assert np.array_equal(got, np.concatenate(parts, axis=axis))
            got = L.join(np, parts, axis=axis, stack=True)
            assert np.array_equal(got, np.stack(parts, axis=axis))
