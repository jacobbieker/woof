"""Solar farms: PV power conversion (non-WRF, opt-in).

:mod:`woof.solarfarm.pv` transcribes pvlib 0.13.1's NumPy code paths
(float64, bit-exact against pvlib; pvlib is not a dependency) and
:mod:`woof.solarfarm.system` composes them into the per-site chain
(:class:`PVSystem`, :func:`read_sites`, :func:`simulate`).  Nothing in a
forecast calls these unless a caller does.
"""
from woof.solarfarm.system import PVSystem, read_sites, simulate

__all__ = ["PVSystem", "read_sites", "simulate"]
