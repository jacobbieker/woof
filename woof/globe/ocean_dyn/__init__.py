# SPDX-License-Identifier: Apache-2.0
"""Exchange-only subset of gpuwm-global's ``ocean_dyn``: grid, tripolar, exchange, eos.

Needs: numpy, scipy. Not here: the dynamic ocean (model, driver, init, sea_ice_mevp), which stays in gpuwm-global;
``COMPLETE`` is False so a door that steps the ocean can refuse by name. ``Exchange.to_ocean_vector``,
``route_runoff``, ``build_weights`` and ``coupling_books`` (without the ocean's own books) work here.
"""
COMPLETE = False
