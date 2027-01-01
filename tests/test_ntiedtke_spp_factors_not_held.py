"""New Tiedtke's unperturbed IFS SPP factors are never held on the adapter.

THE BREAKAGE THIS PREVENTS (2027-01-01, after #2019): the adapter cached its ones array on itself
(``_spp_ones``), and the restart manifest's callable-state check, which every forecast runs, refused it as an
unclassified array -- every cu_physics = 16 forecast stopped at its first step.  The ones are made per call.
"""
from conftest import requires_gpu


@requires_gpu
def test_unperturbed_factors_leave_no_array_on_the_adapter():
    from woof.core.ntiedtke import NewTiedtke
    from woof.io.restart import (CUMULUS_CALLABLE_ARRAYS, CUMULUS_CALLABLE_CONTAINERS, CUMULUS_REBUILT_ARRAYS,
                                 _callable_state_check, _stock_cumulus_rebuild_arrays)
    adapter = NewTiedtke()
    ones = adapter._ones((4, 5))
    assert ones.shape == (4, 5) and float(ones.min()) == 1.0 == float(ones.max())
    _callable_state_check(adapter, CUMULUS_CALLABLE_ARRAYS | CUMULUS_REBUILT_ARRAYS, CUMULUS_CALLABLE_CONTAINERS,
                          "cumulus", rebuild_arrays=_stock_cumulus_rebuild_arrays(adapter))
