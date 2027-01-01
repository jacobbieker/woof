"""The anelastic LES leaf (woof's own, opt-in research tier; not WRF).

An incompressible-in-the-mean-density (anelastic) equation set for
building-resolving and boundary-layer LES: the flow keeps
``div(rho0 u) = 0`` with ``rho0(z)`` the base state's density, and the
pressure is the Lagrange multiplier a Poisson equation returns every stage
(:mod:`woof.core.anelastic.poisson`).  Exact mode refuses it by name: WRF has
no such equations.
"""
