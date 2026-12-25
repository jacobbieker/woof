"""The RRFS route's PV output adapter (woof.hex.mpasphys.rrfs.pv_output_rrfs): host checks of its plumbing.

The words are graded against the native fork in the forecast gate (FORK.md, RRFS PV output); these checks hold the
adapter's contract: which fields it serves, where the budget's Euler tendencies come from, and what it refuses.
"""
from types import SimpleNamespace

import numpy as np
import pytest

from woof.hex.mpasdiag.pv_v842 import BUDGET_FIELDS, PV_FIELDS
from woof.hex.mpasphys.rrfs import pv_output_rrfs
from woof.hex.mpasphys.rrfs.pv_output_rrfs import ForkPVOutput


class _Native:
    def __init__(self, fields):
        self.fields = fields

    def get_field(self, pool, name, level=1):
        return self.fields[pool, name]


class _Utils:
    def __init__(self, written):
        self.written = set(written)

    def field_will_be_written(self, name):
        return name in self.written


def _owner(written=(), *, halo=None, lbcs=False):
    nz, nc, ne = 3, 4, 5
    fields = {('tend', 'u_euler'): np.full((nz, ne + 1), 7.0, np.float32, order='F'),
              ('tend', 'w_euler'): np.full((nz + 1, nc + 1), 7.0, np.float32, order='F'),
              ('tend', 'theta_euler'): np.full((nz, nc + 1), 7.0, np.float32, order='F')}
    layout = SimpleNamespace(dimensions=dict(nCells=nc, nEdges=ne, nVertLevels=nz), fields=[],
                             configs={'config_apply_lbcs': lbcs})
    session = SimpleNamespace(native=_Native(fields), layout=layout)
    return SimpleNamespace(cp=np, session=session, halo=halo, utils=_Utils(written))


def test_the_adapter_serves_the_fork_registry_pv_block_and_its_budget():
    assert pv_output_rrfs.FIELDS == PV_FIELDS + BUDGET_FIELDS
    assert len(pv_output_rrfs.FIELDS) == 17
    from woof.hex.mpasphys.rrfs.output_diagnostics_rrfs import ForkOutputDiagnostics
    assert set(pv_output_rrfs.FIELDS) <= ForkOutputDiagnostics.produced


def test_the_budget_asks_the_dycore_only_when_a_budget_field_is_due():
    assert not ForkPVOutput(_owner(PV_FIELDS)).budget_due()
    assert ForkPVOutput(_owner(('depv_dt_fric',))).budget_due()
    assert ForkPVOutput(_owner(('ertel_pv', 'dtheta_dt_mp'))).requested() == ('ertel_pv', 'dtheta_dt_mp')


def test_the_euler_tendencies_are_the_dycore_words_at_the_registry_extent():
    """Native's tend pool holds the last substep's rk_step==1 words; the extra (garbage) entity keeps its initial words."""
    adapter = ForkPVOutput(_owner())
    # The initial instant reads the tend pool's initial words.
    assert all((adapter._tend_pool(0)[name] == 7.0).all() for name in pv_output_rrfs.EULER)
    with pytest.raises(RuntimeError, match='did not hand over its Euler tendencies'):
        adapter._tend_pool(3)
    adapter.capture_euler(u_euler=np.ones((3, 5), np.float32), w_euler=np.full((4, 4), 2.0, np.float32),
                          theta_euler=None)
    adapter.capture_euler(u_euler=np.full((3, 5), 3.0, np.float32), w_euler=np.full((4, 4), 4.0, np.float32),
                          theta_euler=np.full((3, 4), 5.0, np.float32))
    tend = adapter._tend_pool(3)
    assert tend['u_euler'].flags.f_contiguous and tend['u_euler'].shape == (3, 6)
    assert (tend['u_euler'][:, :5] == 3.0).all() and (tend['u_euler'][:, 5] == 7.0).all()
    assert (tend['w_euler'][:, :4] == 4.0).all() and (tend['w_euler'][:, 4] == 7.0).all()
    assert (tend['theta_euler'][:, :4] == 5.0).all()
    adapter.capture_euler(u_euler=np.ones((3, 5), np.float32), w_euler=np.ones((4, 4), np.float32), theta_euler=None)
    assert (adapter._tend_pool(3)['theta_euler'][:, :4] == 0.0).all()


def test_ranks_and_limited_area_cuts_are_refused_by_name():
    with pytest.raises(ValueError, match='same-host rank is not carried'):
        ForkPVOutput(_owner(halo=object())).check()
    with pytest.raises(ValueError, match='limited-area mesh is not carried'):
        ForkPVOutput(_owner(lbcs=True)).check()
    ForkPVOutput(_owner()).check()


def test_the_rrfs_dycore_offers_the_euler_hand_over():
    from woof.hex.cuda_driver_rrfs import CudaRRFSDycoreDriver
    assert CudaRRFSDycoreDriver.euler_output_callback is None


def test_default_streams_leave_the_pv_block_out_where_the_adapter_refuses():
    """A regional or multi-card suite-named run keeps completing: the hex-written default output stream drops the
    PV block there (the row's default_streams_omit_unsupported), and keeps it on one rank of a closed mesh."""
    import json
    from pathlib import Path
    from woof.hex.mpasphys.forecast_v842 import _default_streams_omit
    table = json.loads((Path(__file__).resolve().parents[1] / '../../woof/hex/data/profiles/'
                        'mpas-physics-suites.v1.json').read_text(encoding='utf-8'))
    row = table['mpasphys_rrfs']
    closed = SimpleNamespace(configs={'config_apply_lbcs': False})
    regional = SimpleNamespace(configs={'config_apply_lbcs': True})
    assert _default_streams_omit(row, closed, SimpleNamespace()) is None
    assert sorted(_default_streams_omit(row, regional, SimpleNamespace())['output']['fields']) == sorted(
        pv_output_rrfs.FIELDS)
    other = table['mpasphys_rrfs_44c0849']
    assert _default_streams_omit(other, regional, SimpleNamespace()) == other['default_streams_omit']
