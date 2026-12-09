"""Variational data assimilation on hex meshes (the hex 3D-Var/4D-Var program, item H1).

The mesh-specific pieces between the variational solver (``woof.da.var``) and a hex state, ported
from MPAS-JEDI 4.0.1 (Apache-2.0, ``licenses/LICENSE-MPAS-JEDI-Apache-2.0.txt``) and MPAS-Model v8.4.1 (BSD-3):

``geometry``
    the mesh tables MPAS-JEDI's geometry holds, the run-time vectors and reconstruction
    coefficients MPAS recomputes at start-up (``atm_mpas_init_block``), cell and dual areas and
    the vertical grid.
``psichi``
    stream function and velocity potential to edge-normal wind to cell-centre zonal/meridional
    wind (``mpasjedi_linvarcha_c2a_mod`` ``psichi_to_uv_edge_step1..3``), cell winds to edges
    (``mpas4da_mod`` ``uv_cell_to_edges``), each with its adjoint.
``varchange``
    MPAS-JEDI's ``Control2Analysis`` linear variable change (psi/chi, pseudo relative humidity)
    and the analysis-to-model change of ``mpas_state_mod`` ``add_incr`` (T, specific humidity,
    surface pressure and cell winds to theta, dry density, edge wind and mixing ratio), tangent
    linear and adjoint, plus the full update of a background by an increment.
``increment_io``
    the analysis and its ``increment.nc`` in the form an MPAS analysis bundle carries
    (``woof.hex.analysis_bundle``).

All arithmetic is binary64 NumPy (the oracle tier).  Arrays are ``(entity, level)``, the layout
of MPAS files.  ``docs/var.md`` ("hex") describes the gates.
"""
