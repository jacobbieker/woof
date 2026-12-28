"""The RRFS route's Ertel PV, dynamic tropopause and PV tendency budget output (ForkOutputDiagnostics).

MPAS-Model-rrfs@1d6e370e src/core_atmosphere/diagnostics/mpas_pv_diagnostics.F is byte-identical to MPAS-A v8.4.2's,
so the module is woof.hex.mpasdiag.pv_v842 (PVDiagnostics); the fork's diagnostics manager calls it last in
mpas_atm_diag_compute (mpas_atm_diagnostics_manager.F:105-124), before the output streams are written, for the
fields a due stream writes (pv_diagnostics_compute, mpas_pv_diagnostics.F:82-152).

This adapter hands the module native's pool words in native's layout. pv_v842's kernels read Fortran-ordered
arrays at the host Registry extent (entity dimension + 1) with one-based connectivity:

- mesh: the host Registry words (static; read once).
- state theta_m, rho_zz, w, u and the moisture slot; diag vorticity, dtheta_dt_mp, tend_u_phys and tend_physics
  rthratenlw/sw, rthblten, rthcuten: the current resident authority at output time.
- diag rho_edge: native's last atm_compute_solve_diagnostics (after the final RK stage; at the initial instant
  atm_mpas_init_block's), h_edge = 0.5*(rho_zz(cell1)+rho_zz(cell2)) on every edge
  (mpas_atm_time_integration.F:1450,6603), formed here from the state rho_zz. The suite route's resident rho_edge
  pool is the in-step publication the physics coupling reads, and holds the Registry's initial zeros at the
  initial instant (the budget's friction then divided by zero: every depv_dt_fric word NaN at f000).
- diag uReconstructX/Y/Z: native's end-of-step mpas_reconstruct of the state u (atm_srk3; at the initial instant
  atm_mpas_init_block's), formed with the module's own reconstruct kernel (the loop order of
  mpas_vector_reconstruction.F). The suite route keeps only the zonal and meridional winds.
- tend u_euler/w_euler/theta_euler: the dycore's last substep rk_step==1 words, captured for a step whose output
  writes a budget field (CudaRRFSDycoreDriver.euler_output_callback); the initial instant reads the tend pool's
  initial words, as native's first write does.

The module's own diag storage (ertel_pv ... depv_dt_fric_pv, iLev_DT, inTropo, dtheta_dt_mix) persists across
outputs as native's diag pool does. Its theta and rho (mpas_pv_diagnostics.F:1253-1270) are its own: the run's
theta and rho output words are not touched. Native side effects on later steps are carried: the budget adds
u_euler/rho_edge into diag tend_u_phys in place (F:1512-1516), which the fork's coupling overwrites at the next
step's rk_step 1 when a PBL scheme runs and accumulates into otherwise (mpas_atmphys_todynamics.F:330-336,422-428),
so the sum is written back to the resident tend_u_phys. w_euler's in-place uncoupling (F:1525-1535) needs no
write-back: native recomputes every word of it at the next rk_step 1.

Closed single-rank meshes need no halo exchange (the module's exchange callback is None); a same-host rank or a
limited-area cut is refused by name (ForkPVOutput.check).
"""
from __future__ import annotations

from ...mpasdiag.pv_v842 import BUDGET_FIELDS, PV_FIELDS, PVDiagnostics

FIELDS = PV_FIELDS + BUDGET_FIELDS
#: Inputs the budget reads from tend_physics (pv_v842.calc_pv_budget); None (absent package) reads as zero there.
PHYSICS_RATES = ('rthratenlw', 'rthratensw', 'rthblten', 'rthcuten')
EULER = ('u_euler', 'w_euler', 'theta_euler')
#: Mesh fields the module reads (pv_v842._mesh_args, vertical_curl, reconstruct, flood fill, interpolation).
MESH_FIELDS = ('nEdgesOnCell', 'cellsOnCell', 'edgesOnCell', 'cellsOnEdge', 'verticesOnCell', 'cellsOnVertex',
               'verticesOnEdge', 'kiteAreasOnVertex', 'areaCell', 'dvEdge', 'dcEdge', 'areaTriangle',
               'edgeNormalVectors', 'cellTangentPlane', 'localVerticalUnitVectors', 'zgrid', 'zz', 'latCell',
               'coeffs_reconstruct')
#: The module's own diag storage, persistent across outputs (native diag pool members).
OWNED = FIELDS + ('inTropo', 'dtheta_dt_mix', 'theta', 'rho', 'uReconstructX', 'uReconstructY', 'uReconstructZ')


class _Pool(dict):
    """A pool view the module reads: ``pool[name]`` and ``pool.get(name)`` (None for an absent member)."""


class ForkPVOutput:
    """Bind pv_v842.PVDiagnostics to one RRFS session's output diagnostics (``owner``)."""

    def __init__(self, owner):
        self.owner = owner
        self.cp = owner.cp
        self.native = owner.session.native
        self.layout = owner.session.layout
        self.module = PVDiagnostics()
        self._mesh = None
        self._owned = {}
        self._euler = None
        self.computes = 0
        self.budget_computes = 0

    def check(self):
        """Refuse what this adapter does not carry, by name (before any word is written)."""
        if self.owner.halo is not None:
            raise ValueError('RRFS PV output (ertel_pv ... depv_dt_fric_pv) on a same-host rank is not carried: '
                             'the PV module needs its halo exchanges (mpas_pv_diagnostics.F:1253-1324,1575-1648) '
                             'and the tropopause flood fill\'s global reduction; run one rank or leave the PV '
                             'fields out of the streams')
        if self.layout.configs.get('config_apply_lbcs', False):
            raise ValueError('RRFS PV output (ertel_pv ... depv_dt_fric_pv) on a limited-area mesh is not carried: '
                             'the module reads every cell\'s neighbours and the outer ring\'s are the garbage cell; '
                             'leave the PV fields out of the streams')

    # -- storage ---------------------------------------------------------------------------------------------------
    def _host(self, pool, name):
        return self.native.get_field(pool, name, level=1)

    def _fortran(self, words):
        # Always a copy: the module writes its arrays in place, and an F-ordered source would otherwise be aliased.
        return self.cp.array(words, order='F', copy=True)

    def _current(self, pool, name):
        """The current authority at the host Registry extent, in Fortran order."""
        if pool == 'state' and name == 'qv':
            return self._fortran(self.owner.current_qv())
        return self._fortran(self.owner.current(pool, name))

    def _mesh_pool(self):
        if self._mesh is None:
            mesh = _Pool(self.layout.dimensions)
            for name in MESH_FIELDS:
                mesh[name] = self._fortran(self._host('mesh', name))
            self._mesh = mesh
        return self._mesh

    def _registered(self, pool, name):
        return any(row['pool'] == pool and name in (row['name'], row['pool_name']) for row in self.layout.fields)

    def _owned_field(self, name):
        if name not in self._owned:
            self._owned[name] = self._fortran(self._host('diag', name))
        return self._owned[name]

    def _rho_edge(self, mesh, rho_zz):
        """mpas_atm_time_integration.F:6603: h_edge(k,iEdge) = 0.5*(h(k,cell1)+h(k,cell2)), binary32 add then multiply."""
        cp = self.cp
        ne = int(mesh['nEdges'])
        edge = self._owned_field('rho_edge')
        cells = mesh['cellsOnEdge'][:, :ne].astype(cp.int64) - 1
        edge[:, :ne] = (rho_zz[:, cells[0]] + rho_zz[:, cells[1]]) * cp.float32(0.5)
        return edge

    # -- the dycore's Euler tendencies -----------------------------------------------------------------------------
    def capture_euler(self, *, u_euler, w_euler, theta_euler):
        """CudaRRFSDycoreDriver.euler_output_callback: keep the substep's rk_step==1 words (the last call wins)."""
        self._euler = dict(u_euler=u_euler, w_euler=w_euler, theta_euler=theta_euler)

    def _tend_pool(self, step):
        tend = _Pool()
        for name in EULER:
            target = self._fortran(self._host('tend', name))
            if step != 0:
                if self._euler is None:
                    raise RuntimeError(f'{name}: the dycore did not hand over its Euler tendencies for the PV budget '
                                       f'at step {step}')
                value = self._euler[name]
                if value is None:
                    # No horizontal-mixing tendencies (the dycore ran without them): native's rk_step==1 zero fill.
                    target[...] = 0
                else:
                    target[tuple(slice(0, n) for n in value.shape)] = value
            tend[name] = target
        return tend

    # -- compute ---------------------------------------------------------------------------------------------------
    def requested(self):
        """mpas_pv_diagnostics.F:93-142: the PV/budget fields a due stream writes."""
        return tuple(name for name in FIELDS if self.owner.utils.field_will_be_written(name))

    def budget_due(self):
        return any(self.owner.utils.field_will_be_written(name) for name in BUDGET_FIELDS)

    def compute(self, step):
        requested = self.requested()
        if not requested:
            self._euler = None
            return
        self.check()
        cp = self.cp
        mesh = self._mesh_pool()
        state = _Pool((name, self._current('state', name)) for name in ('theta_m', 'rho_zz', 'w', 'qv'))
        diag = _Pool((name, self._owned_field(name)) for name in OWNED)
        # The output's own vorticity (ResidentOutputDiagnostics._solve_primary, before this): a produced field.
        diag['vorticity'] = self._fortran(self.owner.buffer('diag', 'vorticity'))
        for name in ('dtheta_dt_mp', 'tend_u_phys', 'uReconstructZonal', 'uReconstructMeridional'):
            diag[name] = self._current('diag', name)
        diag['rho_edge'] = self._rho_edge(mesh, state['rho_zz'])
        # atm_srk3's end-of-step (and the initial) mpas_reconstruct of the state u into uReconstructX/Y/Z.
        module = self.module
        module.setup(dict(mesh=mesh, state=state, diag=diag), None, self.owner.utils)
        if module.edge_order is None:
            # Native's single block holds its edges in first-appearance order over the cells' edgesOnCell
            # (mpas_block_decomp.F:633-685), not file order; the budget's vertical curl adds each vertex's edge terms
            # in that local order (mpas_pv_diagnostics.F:1148-1172). THE BREAKAGE THIS PREVENTS (x1.2562 1 h, native
            # fork inputs replayed): in file order depv_dt_fric differed in about 98,000 of 141,000 words at 30 min.
            module.set_global_edge_order()
        nc, nz, me = module._sizes()
        ns = cp.int32(mesh['nCellsSolve'])
        u = self._current('state', 'u')
        module._kernel('reconstruct', int(ns * nz), (ns, nz, me, module._int('nEdgesOnCell', 1),
                       module._int('edgesOnCell', 2), module._real(mesh, 'coeffs_reconstruct', 3), u,
                       diag['uReconstructX'], diag['uReconstructY'], diag['uReconstructZ']))
        budget = bool(set(requested).intersection(BUDGET_FIELDS))
        tend = tend_physics = None
        if budget:
            tend = self._tend_pool(step)
            tend_physics = _Pool()
            for name in PHYSICS_RATES:
                if self._registered('tend_physics', name):
                    tend_physics[name] = self._current('tend_physics', name)
        module.setup(dict(mesh=mesh, state=state, diag=diag, tend=tend, tend_physics=tend_physics),
                     None, self.owner.utils)
        module.compute(requested)
        self.computes += 1
        for name in FIELDS:
            target = self.owner.buffer('diag', name)
            target[...] = diag[name]
        if budget:
            self.budget_computes += 1
            # mpas_pv_diagnostics.F:1512-1516 leaves tend_u_phys + u_euler/rho_edge in the diag pool.
            if self.owner.session.device_pools.resident:
                authority = self.owner.authority('diag', 'tend_u_phys')
                authority[...] = diag['tend_u_phys'][tuple(slice(0, n) for n in authority.shape)]
            else:
                self.native.put('diag', 'tend_u_phys', self.cp.asnumpy(diag['tend_u_phys']))
        self._euler = None

    def receipt(self):
        return dict(computes=self.computes, budget_computes=self.budget_computes)
