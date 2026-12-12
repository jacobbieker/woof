"""The E3SM v3.2.0 MPAS-Ocean port (Lane B of the MPAS-Ocean plan).

E3SM's ``components/mpas-ocean`` at v3.2.0 (648b167b7f) is a refactor of the
MPAS-Ocean v8.4.2 core this repository ports in :mod:`woof.hex.mpas_ocean`:
module-global configs (``ocn_config``) and mesh (``ocn_mesh``), diagnostics
kept in ``ocn_diagnostics_variables``, minimum-level loop bounds, its own
integrators and mixing schemes, and the framework constants E3SM builds
with.  The lane reuses the v8.4.2 kernels where the arithmetic is the same
and makes each E3SM divergence the forward step reaches selectable.  Its
oracle is ``tools/e3sm_ocean_oracle`` (E3SM's sources compiled verbatim);
``data/registry-defaults.json`` is E3SM's namelist defaults.
"""
