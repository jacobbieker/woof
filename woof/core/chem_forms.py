"""Which form of a WRF-Chem process a launch takes: WRF's own, or the one with its fault repaired.

Strict numerics, exact mode and a run with the regional adjoint attached keep WRF's words,
the first two by their promise and the last because the derivative kernels were
taken from them.  Every other run takes the repaired form.
"""
from __future__ import annotations


def wrf_form() -> bool:
    """Whether this launch keeps WRF-Chem's own form."""
    from woof.core import regional_speed
    from woof.physics_repairs import exact_words

    return regional_speed.strict_requested() or exact_words() or regional_speed._adjoint_attached()


def chem_kernel(name: str, func: str, repaired: str):
    """``func`` of ``kernels/<name>.cu``, compiled with ``repaired`` defined unless WRF's form holds."""
    from woof.core.kernels import get_kernel, get_kernel_int_defines

    if wrf_form():
        return get_kernel(name, func)
    return get_kernel_int_defines(name, func, ((repaired, 1),))
