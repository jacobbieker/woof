"""SMS-3DTKE (``km_opt=5``) in the resident LES frame: a woof extension.

MPAS-A v8.4.2 has no SMS-3DTKE; ``config_les_model = 'sms_3dtke'`` is
woof's own value, correct mode only, labelled non-MPAS in the receipt.
Design: docs/hex-km5.md. Operators: :mod:`woof.hex.sms3dtke_hex`.

At RK stage 1 of each dynamics substep (held for stages 2 and 3):

* ``begin``: the frame fields, ``calculate_n2``, TKE clamped to
  ``[0, tke_upper_bound]``, the closure (K, L_DISS, PBLH/KPBL, the TKE
  source added to ``tend_scalars``), ``eddy_visc_horz = Kmh`` and
  ``eddy_visc_vert = 0``.
* ``tendencies``: MPAS ``u_dissipation_3d`` and ``w_dissipation_3d`` with
  the 3-D Smagorinsky branch, no surface option and no vertical K (the
  horizontal stress); WRF's implicit vertical solves for u, w, theta_m,
  vapour, the mixed species and TKE; horizontal scalar diffusion with
  ``3 Kmh`` (``2 Kmh`` for TKE).
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from .cuda_les_v842 import ResidentLesV842
from .sms3dtke_hex import Sms3dtkeHex, Sms3dtkeSettings, UNMIXED_SCALARS

LES_MODEL_SMS3DTKE = "sms_3dtke"
#: Surface fields the closure reads (WRF nonlocal_flux / meso_length_scale).
SURFACE_FIELDS = ("ust", "hfx", "qfx", "br", "rmol", "wspd")
LABEL = "sms_3dtke (WRF 4.8.1 km_opt=5 on the MPAS mesh; woof extension, not MPAS-A)"


def active(config) -> bool:
    return getattr(config, "config_les_model", "none") == LES_MODEL_SMS3DTKE


def settings_from(config) -> Sms3dtkeSettings:
    defaults = Sms3dtkeSettings()
    return Sms3dtkeSettings(**{
        name: type(getattr(defaults, name))(getattr(config, "config_sms3dtke_" + name, getattr(defaults, name)))
        for name in ("c_s", "c_k", "isfflx", "tke_heat_flux", "tke_drag_coefficient",
                     "tke_upper_bound", "gen481")})


def refusal(config, physics_mode: str) -> str | None:
    """Why this configuration cannot run SMS-3DTKE, or ``None``.

    ``physics_mode`` is the run's mode ("correct" or "exact"); the dycore
    config does not carry it, so every caller passes it.
    """
    if str(physics_mode) != "correct":
        return ("config_les_model = 'sms_3dtke' (km_opt=5) is a woof extension: MPAS-A v8.4.2 has no "
                "SMS-3DTKE, so exact mode has nothing to be word-exact against; use correct mode")
    if str(getattr(config, "config_pbl_scheme", "off")) not in ("off", "none"):
        return "SMS-3DTKE replaces the PBL scheme (WRF module_check_a_mundo.F): config_pbl_scheme must be off"
    surface = str(getattr(config, "config_les_surface", "none"))
    if surface not in ("none", "varying"):
        return (f"config_les_surface = '{surface}' is not read by SMS-3DTKE: the closure takes ust, hfx, qfx, "
                "br, rmol and wspd from the run's surface layer; use 'none' or 'varying'")
    return None


class Sms3dtkeLesV842(ResidentLesV842):
    """The resident frame with WRF's SMS-3DTKE closure in place of MPAS LES."""

    closure_model = LES_MODEL_SMS3DTKE

    def __init__(self, mesh, vertical, profiles, config, scalar_names, t_init, *, physics_mode):
        problem = refusal(config, physics_mode)
        if problem is not None:
            raise ValueError(problem)
        if "tke" not in tuple(scalar_names):
            raise ValueError("SMS-3DTKE requires a transported TKE scalar carrier")
        # The MPAS routines run in their 3-D Smagorinsky branch with no surface option:
        # u/w horizontal stress from eddy_visc_horz, zero vertical K.
        native = replace(config, config_les_model="3d_smagorinsky", config_les_surface="none")
        super().__init__(mesh, vertical, profiles, native, scalar_names, t_init)
        self.config = config
        self.sms = settings_from(config)
        a = mesh.arrays
        w = self.deformation_weights
        self.closure = Sms3dtkeHex(
            cells_on_edge=a["cellsOnEdge"], edges_on_cell=a["edgesOnCell"],
            n_edges_on_cell=a["nEdgesOnCell"], dc_edge=a["dcEdge"], dv_edge=a["dvEdge"],
            area_cell=a["areaCell"], angle_edge=a["angleEdge"], coef_c2=w.coef_c2,
            coef_s2=w.coef_s2, coef_cs=w.coef_cs, coef_c=w.coef_c, coef_s=w.coef_s,
            scale_del2=self.cp.asnumpy(self.frame["meshscalingdel2"][:mesh.n_edges]),
            nz=vertical.n_vert_levels, settings=self.sms)
        cp, nc = self.cp, mesh.n_cells
        self.surface = {name: cp.zeros(nc, dtype=cp.float32) for name in SURFACE_FIELDS}
        self.surface["wspd"].fill(1)  # WRF's floor before the first surface call
        f = self.frame
        f["h_mom_eddy_visc4"].fill(0)
        f["h_theta_eddy_visc4"].fill(0)
        self.vertical1d = {name: cp.asarray(np.asarray(getattr(vertical, name), np.float32)[:n])
                           for name, n in (("rdzw", f["nvertlevels"]), ("rdzu", f["nvertlevels"] + 1),
                                           ("fzm", f["nvertlevels"] + 1), ("fzp", f["nvertlevels"] + 1))}
        self.zz = cp.ascontiguousarray(f["zz"][:, :-1])
        self.zgrid = cp.ascontiguousarray(f["zgrid"][:, :-1])
        self.mixed = tuple(i for i, name in enumerate(self.names) if name not in UNMIXED_SCALARS)
        self.held = None
        self.tend_scalars = None
        self.scalars_due = True

    def bind_halo(self, halo, owned_cells):
        raise ValueError("SMS-3DTKE on hex runs on one closed mesh: a partitioned (halo) run is not wired; "
                         "its implicit and scalar tendencies are not exchanged")

    def set_closure_surface(self, fields):
        """Bind the surface layer's ust, hfx, qfx, br, rmol, wspd (``(nCells,)``)."""
        for name, value in fields.items():
            self.surface[name][...] = self.cp.asarray(value, dtype=self.cp.float32).reshape(-1)[:self.surface[name].size]
        self.counts["closure_surface_bindings"] += 1

    def set_surface_fluxes(self, fields):
        self.set_closure_surface({"ust" if k == "ustm" else k: v for k, v in fields.items()})

    def begin(self, driver, state, saved, diagnostics, moist, sources, substep, winds):
        cp, f = self.cp, self.frame
        f["dynamics_substep"] = substep
        for key, value in (
                ("u", saved.normal_velocity), ("v", diagnostics.tangential_velocity),
                ("w", saved.vertical_velocity), ("theta_m", saved.theta_m), ("exner", saved.exner),
                ("pressure_b", driver.atmosphere.reference.pressure_base),
                ("pp", saved.pressure_perturbation), ("rho_zz", state.rho),
                ("rho_edge", diagnostics.h_edge), ("divergence", diagnostics.divergence),
                ("vorticity", diagnostics.vorticity), ("scalars", state.scalars),
                ("qtot", moist.qtot), ("ucell", winds.u_p), ("vcell", winds.v_p)):
            self.set(key, value)
        self.initialized.update(("bv_freq2", "ureconstructzonal", "ureconstructmeridional"))
        # As MPAS LES (les_models, scalar_dissipation_3d_les act at dynamics_substep 1 only):
        # the scalar and TKE tendencies are formed at substep 1 and held through the step.
        self.scalars_due = substep == 1 or self.tend_scalars is None
        if self.scalars_due:
            self.tend_scalars = cp.array(sources.scalars, copy=True)
        f["tend_u_euler"].fill(0)
        self.dispatch("calculate_n2")
        it = self.names.index("tke")
        nc, ne = f["ncells"], f["nedges"]
        # tke_upper_bound and the non-negative floor at RK1 of each dynamics substep (docs/hex-km5.md).
        state.scalars[it, :, :nc] = cp.clip(state.scalars[it, :, :nc], 0, self.sms.tke_upper_bound)
        iq = self.names.index("qv") if "qv" in self.names else None

        def cells(x):
            return cp.ascontiguousarray(cp.asarray(x, dtype=cp.float32)[..., :nc])

        def edges(x):
            return cp.ascontiguousarray(cp.asarray(x, dtype=cp.float32)[..., :ne])

        held = dict(
            u=edges(saved.normal_velocity), vt=edges(diagnostics.tangential_velocity),
            w=cells(saved.vertical_velocity), theta_m=cells(saved.theta_m), rho_zz=cells(state.rho),
            rho_edge=edges(diagnostics.h_edge), scalars=cells(state.scalars),
            qv=None if iq is None else cells(state.scalars[iq]),
            ucell=cells(winds.u_p), vcell=cells(winds.v_p), bn2=cells(f["bn2"]))
        held["tke"] = cp.ascontiguousarray(held["scalars"][it])
        tke_tend = cp.zeros_like(held["tke"])
        self.closure.closure(
            theta_m=held["theta_m"], qv=held["qv"], rho_zz=held["rho_zz"], zz=self.zz,
            zgrid=self.zgrid, ucell=held["ucell"], vcell=held["vcell"], u=held["u"], v=held["vt"],
            w=held["w"], tke=held["tke"], bn2=held["bn2"], ust=self.surface["ust"],
            hfx=self.surface["hfx"], br=self.surface["br"], rmol=self.surface["rmol"],
            wspd=self.surface["wspd"], tke_tend=tke_tend,
            dt=float(f["dt"]))
        held["tke_tend"] = tke_tend
        self.held = held
        ws = self.closure.ws
        f["eddy_visc_horz"][:, :-1] = ws["kmh"]
        f["eddy_visc_vert"].fill(0)
        self.exchange("eddy_viscosity", [("eddy_visc_horz", "cell"), ("eddy_visc_vert", "cell")])
        self.counts["sms3dtke_closure"] += 1

    def tendencies(self, seed_u, sources):
        cp, f, h = self.cp, self.frame, self.held
        self.set("tend_u_euler", seed_u)
        for routine in ("u_dissipation_3d", "w_dissipation_3d"):
            self.dispatch(routine)
        nc, ne = f["ncells"], f["nedges"]
        tu = cp.ascontiguousarray(f["tend_u_euler"][:, :ne])
        tw = cp.ascontiguousarray(f["tend_w_euler"][:, :nc])
        tt = cp.zeros_like(h["theta_m"])
        v, k, dt = self.vertical1d, self.closure, float(f["dt"])
        common = dict(rho_zz=h["rho_zz"], rdzw_zeta=v["rdzw"], fzm=v["fzm"], fzp=v["fzp"],
                      qfx=self.surface["qfx"], dt=dt)
        k.implicit_u(h["u"], h["vt"], tu, rho_edge=h["rho_edge"], rdzw_zeta=v["rdzw"], fzm=v["fzm"],
                     fzp=v["fzp"], ust=self.surface["ust"], dt=dt)
        k.implicit_w(h["w"], tw, rho_zz=h["rho_zz"], rdzu_zeta=v["rdzu"], fzm=v["fzm"], fzp=v["fzp"], dt=dt)
        k.horizontal_scalar(h["theta_m"], tt, rho_edge=h["rho_edge"], factor=3.0)
        k.implicit_scalar(h["theta_m"], tt, kind=2, **common)
        it = self.names.index("tke")
        target = self.tend_scalars
        for i in (self.mixed if self.scalars_due else ()):
            var = h["tke"] if i == it else cp.ascontiguousarray(h["scalars"][i])
            tend = cp.ascontiguousarray(target[i, :, :nc])
            if i == it:
                tend += h["tke_tend"]
            k.horizontal_scalar(var, tend, rho_edge=h["rho_edge"], factor=2.0 if i == it else 3.0)
            kind = 3 if i == it else 1 if self.names[i] == "qv" else 0
            k.implicit_scalar(var, tend, kind=kind, **common)
            target[i, :, :nc] = tend
        sources.scalars[...] = target
        self.counts["sms3dtke_tendencies"] += 1
        if seed_u.shape[-1] == ne + 1:
            pad = lambda x: cp.concatenate([x, cp.zeros_like(x[:, :1])], axis=1)  # noqa: E731
            return pad(tu), pad(tw), pad(tt)
        return tu, tw, tt

    def boundary_layer(self):
        """PBLH (m) and KPBL (zero-based level) from nonlocal_flux, ``(nCells,)``."""
        ws = self.closure.ws
        return ws["hpbl"], ws["kpbl"]

    def receipt(self, completed_steps):
        return dict(backend="hex-cuda", model=LES_MODEL_SMS3DTKE, label=LABEL, mpas_option=False,
                    completed_steps=completed_steps, routine_call_counts=dict(self.counts))


def history_boundary_layer(les):
    """PBLH (m, float32) and KPBL (one-based level, int32) of an SMS-3DTKE frame, ``(nCells,)``, on the device.

    The frame holds the WRF km_opt = 5 ``nonlocal_flux`` kernel's zero-based top level; history carries the
    Fortran level every PBL scheme writes (MPAS and WRF history ``kpbl`` is one-based), so one is added.
    """
    hpbl, kpbl = les.boundary_layer()
    return hpbl, kpbl + les.cp.int32(1)


def write_history_boundary_layer(les, put, has) -> None:
    """Copy the frame's PBLH and KPBL into the history fields that exist (``has(name)``), through ``put(name, value)``."""
    hpbl, kpbl = history_boundary_layer(les)
    for name, value in (("hpbl", hpbl), ("kpbl", kpbl)):
        if has(name):
            put(name, value)


def resident_les_v842(mesh, vertical, profiles, config, scalar_names, t_init, *, physics_mode):
    """The resident frame for this configuration (``physics_mode``: the run's mode)."""
    if active(config):
        return Sms3dtkeLesV842(mesh, vertical, profiles, config, scalar_names, t_init,
                               physics_mode=physics_mode)
    return ResidentLesV842(mesh, vertical, profiles, config, scalar_names, t_init)


__all__ = ["LES_MODEL_SMS3DTKE", "LABEL", "SURFACE_FIELDS", "Sms3dtkeLesV842", "active",
           "history_boundary_layer", "refusal", "resident_les_v842", "settings_from",
           "write_history_boundary_layer"]
