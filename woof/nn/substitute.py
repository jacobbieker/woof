"""``mode = "substitute"``: a column model stands in for a scheme's CALL.

The ``residual`` and ``replace`` seats (:mod:`woof.nn.wrf_seat`,
:mod:`woof.nn.hex_seat`) act on the tendencies a step holds after the
schemes have run, so the schemes' cost is paid either way.  A substitute
sits at the scheme's call site instead (:mod:`woof.core.emulator_seam`):
on a substituted call the scheme does not run, and its outputs are the
model's.  That is where an emulator saves time.

One scheme so far: radiation (``scheme = "radiation"``), at the call
sites both model families share in substance:

* WRF route: :meth:`woof.core.physics.PhysicsDriver._run_radiation`, the
  one LW+SW call, which returns a :class:`woof.core.physics.RadiationResult`
  (needs ``model_sw`` and ``model_lw``);
* hex (MPAS suite): the ``rrtmg_sw`` and ``rrtmg_lw`` slot calls
  (:func:`woof.hex.mpasphys.rrtmg_sw_v842.shortwave_slot`,
  :func:`woof.hex.mpasphys.rrtmg_lw_v842.radiation_lw_slot`), either or
  both.

The two families hand the model the same columns: ``[feature, column]``
in the manifest's order, levels bottom-up, every 3-D field on the run's
own model layers (an artefact is trained for one layer count), from the
same physical quantities (:data:`VOCABULARY`).  WRF columns are the mass
grid's ``j * nx + i``; hex columns are the solve cells.  One artefact pair
can serve both routes when they share a layer set.

Cadence.  The scheme's own (``radt``; ``config_radtsw_interval`` /
``config_radtlw_interval``): the call site decides when radiation is due,
exactly as without ``--nn``.

Safety.  :class:`woof.nn.safety.SafetyPolicy` screens the inputs against
the trained range.  ``out_of_range = "fallback"`` (the default) runs the
scheme itself on a call that has any out-of-range column and keeps the
scheme's outputs in those columns (the ledger counts those scheme calls);
``"clip"`` clamps the inputs; ``"refuse"`` stops the run.  Outputs are
limited to the manifest's ``output_limit``.  Shortwave outputs are zero
where the sun is down (``coszen <= 0``).

Outputs a scheme writes that an artefact does not provide (clear-sky
fluxes, the direct/diffuse split, ...) are written as zero on the hex
route and named in the receipt (``not_emulated``).  On the WRF route the
declared top/bottom boundary fluxes (``swupt`` ... ``lwdnbc``) are the
artefacts' outputs of the same names, zero (and named) where missing;
other optional outputs stay unset (``None``), which the radiation driver
handles as for any scheme that does not compute them.  A configuration
that reads a product the stand-in cannot make (spectral output, aerosol
optical depth, the column land surface's spectral shortwave, OLR without
``lwupt``) is refused at attach.  The clear-sky surface shortwave history
(SWDOWNC/SWDDIRC) is ``swdnbc``/``swddirc``, zero and named where missing.

Refused: exact mode (``GPUWM_WRF_EXACT=1``; hex ``--physics-mode exact``),
an artefact whose fields are not in :data:`VOCABULARY` or whose layer
count differs from the run's, the WRF route without both artefacts, sparse
or rank-split radiation, and hex suites whose radiation slots are not the
MPAS-suite RRTMG ones (RRFS: not yet).

A run with a substitute is NOT WRF-identical
(:data:`woof.nn.NOT_WRF_IDENTICAL`); its receipt (``nn_column_seat``)
names the artefacts (name, weights and manifest SHA-256), the mode, the
scheme and seats, the call and fallback counts and ``not_emulated``.
"""

from __future__ import annotations

import sys
from typing import Any, Callable, Mapping

import numpy as np

from woof.nn import NOT_WRF_IDENTICAL
from woof.nn.launch import NNConfigError, NNSettings, check_intended_mode, refuse_identity_door

#: name -> (units, kind); "3d" spans the model layers, "2d" one value per column.
VOCABULARY: dict[str, tuple[str, str]] = {
    "p": ("Pa", "3d"), "t": ("K", "3d"), "dz": ("m", "3d"),
    "qv": ("kg kg-1", "3d"), "qc": ("kg kg-1", "3d"), "qi": ("kg kg-1", "3d"), "qs": ("kg kg-1", "3d"),
    "cldfra": ("1", "3d"),
    "tsk": ("K", "2d"), "albedo": ("1", "2d"), "emiss": ("1", "2d"), "xland": ("1", "2d"),
    "coszen": ("1", "2d"),
}
FLUX = "W m-2"
SW_OUTPUTS: dict[str, tuple[str, str]] = {
    "rthratensw": ("K s-1", "3d"),
    **{name: (FLUX, "2d") for name in ("swdnb", "swupb", "swdnt", "swupt", "swdnbc", "swupbc", "swdntc",
                                       "swuptc", "swddir", "swddif", "swddirc")},
}
LW_OUTPUTS: dict[str, tuple[str, str]] = {
    "rthratenlw": ("K s-1", "3d"),
    **{name: (FLUX, "2d") for name in ("lwdnb", "lwupb", "lwdnt", "lwupt", "lwdnbc", "lwupbc", "lwdntc",
                                       "lwuptc")},
}
SW_REQUIRED = ("rthratensw", "swdnb", "swupb")
LW_REQUIRED = ("rthratenlw", "lwdnb")


def _xp(array):
    from woof.nn.bridge import array_module
    return array_module(array)


class _Once:
    """The scheme's own call, made at most once (both sides of a fallback share it)."""

    def __init__(self, real):
        self.real, self.called, self.value = real, False, None

    def __call__(self):
        if not self.called:
            self.value, self.called = self.real(), True
        return self.value


class ColumnEmulator:
    """One artefact (``sw`` or ``lw``): the columns in, the named outputs out."""

    def __init__(self, path, side: str, settings: NNSettings):
        from woof.nn.models import load_column_model
        from woof.nn.safety import SafetyPolicy

        self.side = side
        outputs, required = (SW_OUTPUTS, SW_REQUIRED) if side == "sw" else (LW_OUTPUTS, LW_REQUIRED)
        self.model = load_column_model(path, backend=settings.backend, device=settings.device)
        m = self.manifest = self.model.manifest
        check_intended_mode(m, settings)
        bad = [(f.name, f.units) for f in m.inputs if VOCABULARY.get(f.name, (None,))[0] != f.units]
        bad += [(f.name, f.units) for f in m.outputs if outputs.get(f.name, (None,))[0] != f.units]
        if bad:
            raise NNConfigError(
                f"--nn model_{side} {m.name}: fields {bad} are not in the radiation substitute's vocabulary "
                f"{ {k: v[0] for k, v in VOCABULARY.items()} } -> { {k: v[0] for k, v in outputs.items()} }")
        missing = [n for n in required if n not in {f.name for f in m.outputs}]
        if missing:
            raise NNConfigError(f"--nn model_{side} {m.name}: a {side.upper()} stand-in must output {missing}")
        if side == "sw" and "coszen" not in {f.name for f in m.inputs}:
            raise NNConfigError(f"--nn model_sw {m.name}: a shortwave stand-in takes coszen")
        kinds = dict(VOCABULARY, **outputs)
        depths = {f.levels for f in (*m.inputs, *m.outputs) if kinds[f.name][1] == "3d"}
        flat = [f.name for f in (*m.inputs, *m.outputs) if kinds[f.name][1] == "2d" and f.levels != 1]
        if len(depths) != 1 or flat:
            raise NNConfigError(f"--nn model_{side} {m.name}: every 3-D field must span one layer count "
                                f"(got {sorted(depths)}) and every 2-D field one value (got {flat})")
        self.levels = depths.pop()
        self.kinds = kinds
        self.input_names = tuple(f.name for f in m.inputs)
        self.output_names = tuple(f.name for f in m.outputs)
        self.policy = SafetyPolicy(out_of_range=settings.out_of_range, margin=settings.margin,
                                   limit_outputs=settings.limit_outputs, positivity=False, fixer="none")
        self.calls = 0
        self.scheme_calls = 0

    def check_levels(self, levels: int, where: str) -> None:
        if int(levels) != self.levels:
            raise NNConfigError(f"--nn model_{self.side} {self.manifest.name} spans {self.levels} layers; "
                                f"{where} has {int(levels)}")

    def __call__(self, columns: Mapping[str, Any], real: Callable[[], Mapping[str, Any]] | None = None):
        """``columns`` maps every input name to ``[level, column]`` or
        ``[column]``; returns ``(outputs, fallback_mask)`` -- ``outputs``
        maps every output name likewise, and ``real`` (the scheme's own
        call, returning the same names) is called only when a column fell
        back, whose values then come from it."""
        m = self.manifest
        first = columns[self.input_names[0]]
        xp = _xp(first)
        f32 = np.float32
        rows = []
        for name in self.input_names:
            value = columns[name]
            if self.kinds[name][1] == "3d":
                if value.shape[0] != self.levels:
                    raise RuntimeError(f"--nn substitute: input {name} has {value.shape[0]} layers, the model "
                                       f"{self.levels}")
                rows.append(value.astype(f32, copy=False))
            else:
                rows.append(value.reshape(1, -1).astype(f32, copy=False))
        x = xp.ascontiguousarray(xp.concatenate(rows, axis=0))
        names = [f.name for f in m.inputs for _ in range(f.levels)]
        x, fallback = self.policy.screen(x, m, feature_names=names)
        y = self.policy.constrain(self.model(x), m, dt=0.0)
        self.calls += 1
        out = {}
        for spec, sl in m.output_slices().items():
            value = y[sl]
            out[spec] = value if self.kinds[spec][1] == "3d" else value[0]
        if self.side == "sw":
            day = columns["coszen"].reshape(-1) > f32(0)
            for name, value in out.items():
                out[name] = xp.where(day[None, :] if value.ndim == 2 else day, value, f32(0))
        if fallback is not None and bool(fallback.any()):
            if real is None:
                raise RuntimeError("--nn substitute: columns fell back and the call site lent no scheme")
            self.scheme_calls += 1
            scheme = real()
            for name, value in out.items():
                if name in scheme and scheme[name] is not None:
                    keep = fallback[None, :] if value.ndim == 2 else fallback
                    out[name] = xp.where(keep, xp.asarray(scheme[name], dtype=f32).reshape(value.shape), value)
        return out

    def identity(self) -> dict:
        return self.manifest.identity()

    def summary(self) -> dict:
        return {"model": self.manifest.name, "identity": self.identity(), "runner": self.model.backend,
                "levels": self.levels, "calls": self.calls, "scheme_calls": self.scheme_calls,
                **self.policy.ledger.summary()}


class RadiationSubstitute:
    """The seat object a substituting launch attaches.  It quacks like the
    column seats where the routes' lifecycle reads them (``identity``,
    ``receipt``/``close``; WRF ``after_nonmicrophysics``; hex ``stage`` and
    the nudging hooks), changes no held tendency, and installs its stand-ins
    in :mod:`woof.core.emulator_seam`."""

    #: Not a writer of the held sources (woof.hex.mpasphys.runtime_v842.forcing_writes_scalar_sources).
    applies = False
    substitutes = True

    def __init__(self, settings: NNSettings, route: str):
        if settings.mode != "substitute" or settings.scheme != "radiation":
            raise NNConfigError(f"--nn {settings.source}: a radiation substitute needs mode = \"substitute\" "
                                "and scheme = \"radiation\"")
        refuse_identity_door(f"--nn {settings.source}: mode = \"substitute\"")
        self.settings = settings
        self.scheme = settings.scheme
        self.route = route
        self.sw = None if settings.model_sw is None else ColumnEmulator(settings.model_sw, "sw", settings)
        self.lw = None if settings.model_lw is None else ColumnEmulator(settings.model_lw, "lw", settings)
        self.seats: list[str] = []
        self.not_emulated: set[str] = set()
        self.closed = False
        self._wrf_cloud: str | None = None
        self._wrf_boundary: tuple[str, ...] = ()
        self._wrf_clearsky = False
        self._wrf_direct = False

    # -------------------------------------------------- lifecycle (both routes)
    def identity(self) -> dict:
        return identity(self.settings, None if self.sw is None else self.sw.manifest,
                        None if self.lw is None else self.lw.manifest)

    def install(self, seat: str, stand_in, owner=None) -> None:
        from woof.core import emulator_seam
        emulator_seam.install(seat, stand_in, owner=owner)
        self.seats.append(seat)

    def receipt(self) -> dict:
        return {"mode": "substitute", "scheme": self.scheme, "route": self.route, "seats": list(self.seats),
                "wrf_identical": False, "mpas_identical": False, "note": NOT_WRF_IDENTICAL,
                "identity": self.identity(), "out_of_range": self.settings.out_of_range,
                "sw": None if self.sw is None else self.sw.summary(),
                "lw": None if self.lw is None else self.lw.summary(),
                "not_emulated": sorted(self.not_emulated)}

    def close(self) -> dict:
        from woof.core import emulator_seam
        summary = self.receipt()
        if not self.closed:
            for seat in self.seats:
                emulator_seam.remove(seat)
            self.closed = True
            parts = [f"{side} by {e.manifest.name} ({e.model.backend}): {e.calls} calls, {e.scheme_calls} "
                     f"fell back to the scheme" for side, e in (("SW", self.sw), ("LW", self.lw)) if e is not None]
            print(f"nn: substitute of {self.scheme} on {self.route}; " + "; ".join(parts)
                  + f"; {NOT_WRF_IDENTICAL}", file=sys.stderr, flush=True)
        return summary

    # WRF route: the column seat's per-step call; a substitute holds nothing there.
    def after_nonmicrophysics(self, state, cfg, tendencies):
        return tendencies

    # hex route: the held-source hooks; a substitute writes none.
    def stage(self, sources, **_):
        return None

    def before_nudging(self, sources):
        return None

    def after_nudging(self, sources, **_):
        return None

    # -------------------------------------------------- WRF route
    def attach_wrf(self, state, cfg) -> None:
        from woof.config import radiation_enabled
        from woof.core.physics_inventory import radiation_boundary_flux_names, radiation_spectral_fields
        from woof.core.sparse_radiation import sparse_radiation_enabled

        if self.sw is None or self.lw is None:
            raise NNConfigError(f"--nn {self.settings.source}: the WRF route's radiation is one LW+SW call; "
                                "a substitute needs both model_sw and model_lw")
        if not radiation_enabled(cfg) or int(cfg.ra_sw_physics) == 0 or int(cfg.ra_lw_physics) == 0:
            raise NNConfigError("--nn substitute of radiation: this configuration runs no LW+SW radiation pair")
        if getattr(state, "_ensemble_stochastic", None) is not None:
            raise NotImplementedError("--nn mode = \"substitute\" with SPPT/SKEBS is not supported")
        if radiation_spectral_fields(cfg):
            raise NNConfigError("--nn substitute of radiation: rrtmg_spectral_output is not produced by the stand-in")
        # WRF's top/bottom all-sky and clear-sky fluxes (RRTMG and RTE+RRTMGP declare them): the artefacts'
        # outputs of the same names; any they lack are written as zero and named in not_emulated.
        self._wrf_boundary = tuple(radiation_boundary_flux_names(cfg))
        if sparse_radiation_enabled():
            raise NotImplementedError("--nn substitute of radiation with sparse radiation columns")
        driver = getattr(state, "physics", None)
        if driver is None:
            raise NNConfigError("--nn substitute of radiation attaches after the physics driver is built")
        # Products the driver reads from the radiation call that the stand-in does not make: refused here,
        # at launch, rather than at the first radiation call.
        needs = [label for label, wanted in (
            ("OLR (publishes_olr) without an lwupt output", getattr(driver, "olr", None) is not None
             and "lwupt" not in self.lw.output_names),
            ("aerosol optical depth (aer_opt 1/2)", getattr(driver, "aodtot", None) is not None
             or getattr(driver, "aod5503d", None) is not None),
            ("the urban canopy's direct/diffuse surface shortwave without swddir and swddif outputs",
             getattr(driver, "urban_coupler", None) is not None and getattr(driver, "surface_dni", None) is not None
             and not {"swddir", "swddif"} <= set(self.sw.output_names)),
            ("the swint_opt = 1 interpolation's surface direct shortwave without a swddir output",
             int(getattr(cfg, "swint_opt", 0) or 0) == 1 and "swddir" not in self.sw.output_names),
            ("the column land surface's spectral surface shortwave",
             getattr(driver, "column_surface_params", None) is not None and int(cfg.ra_sw_physics) == 4),
        ) if wanted]
        if needs:
            raise NNConfigError(f"--nn substitute of radiation: this configuration reads {', '.join(needs)} from "
                                "radiation, which the stand-in does not produce")
        self._wrf_cloud = self._wrf_cloud_source(cfg) if (
            "cldfra" in self.sw.input_names + self.lw.input_names
            or getattr(driver, "cldfra", None) is not None) else None
        nz = int(state.p.shape[0])
        for e in (self.sw, self.lw):
            e.check_levels(nz, "this domain")
        # The clear-sky surface shortwave history (SWDOWNC/SWDDIRC) when the driver publishes it.
        self._wrf_clearsky = getattr(driver, "surface_swdownc", None) is not None
        # The surface direct/diffuse history (SWDDNI/SWDDIF) when the driver publishes it.
        self._wrf_direct = getattr(driver, "surface_dni", None) is not None
        self.not_emulated = {n for n in ("swddir", "swddif", "olr", *self._wrf_boundary)
                             if n not in self.sw.output_names + self.lw.output_names
                             and not (n == "olr" and "lwupt" in self.lw.output_names)}
        # The scheme's own flux diagnostics (history) are not made: they keep their last scheme values.
        self.not_emulated |= set(getattr(getattr(driver, "radiation_callable", None), "diagnostics", ()) or ())
        if self._wrf_direct:
            self.not_emulated |= {n for n in ("swddir", "swddif") if n not in self.sw.output_names}
        if self._wrf_clearsky:
            self.not_emulated |= {wrf for wrf, own in (("swdownc", "swdnbc"), ("swddirc", "swddirc"))
                                  if own not in self.sw.output_names}
        # Owned by this run's physics driver: the call site asks with its own driver.
        self.install("wrf.radiation", self.wrf_radiation, owner=driver)

    @staticmethod
    def _wrf_cloud_source(cfg) -> str:
        """Where the WRF route's radiation cloud fraction comes from: the
        driver's own view (icloud = 3 or cumulus feedback), WRF's icloud = 1
        Xu-Randall fraction (what the scheme computes itself), or none."""
        if int(cfg.icloud) == 3 or cfg.cu_rad_feedback:
            return "view"
        if int(cfg.icloud) == 1:
            return "cal_cldfra1"
        if int(cfg.icloud) == 0:
            return "clear"
        raise NNConfigError(f"--nn substitute of radiation: a cloud-fraction input with icloud = {cfg.icloud} "
                            "is not supported (icloud 0, 1 or 3)")

    def _wrf_cldfra(self, atmosphere, fields, state, cfg, nz, n, xp):
        """[nz, column] radiation cloud fraction (see :meth:`_wrf_cloud_source`)."""
        if self._wrf_cloud == "view":
            fraction = fields.get("radiation_cldfra3")
            if fraction is None:
                raise NNConfigError("--nn substitute of radiation: the radiation cloud view carries no fraction")
            return xp.ascontiguousarray(fraction[:nz]).reshape(nz, n)
        if self._wrf_cloud == "clear":
            return xp.zeros((nz, n), dtype=np.float32)
        from woof.core.rrtmg_legacy import legacy_cloud_fraction_flags
        from woof.core.rrtmgp import cal_cldfra1
        fqi, fqs = legacy_cloud_fraction_flags(int(cfg.mp_physics))
        cols = lambda a: xp.ascontiguousarray(a[:nz].reshape(nz, n).T)
        zero = xp.zeros((n, nz), dtype=np.float32)
        species = [zero if atmosphere.get(k) is None else cols(atmosphere[k]) for k in ("qv", "qc", "qi", "qs")]
        fraction = cal_cldfra1(*species, cols(atmosphere["temperature"]), cols(atmosphere["pressure"]),
                               f_qc=int(cfg.mp_physics) != 0, f_qi=fqi, f_qs=fqs, mp_physics=int(cfg.mp_physics),
                               f_ice_phy=cols(state.f_ice_phy) if int(cfg.mp_physics) == 95 else None)
        return xp.ascontiguousarray(fraction.T)

    def _wrf_coszen(self, geometry, state, cfg):
        """The interval-midpoint zenith cosine on the radiation callable's
        geometry (the alb_sol=1 path of PhysicsDriver._run_radiation)."""
        from woof.core.solar import solar_geometry_device
        from woof.core.swint import calendar_scalars

        missing = [n for n in ("start_time", "latitude_deg", "longitude_deg") if not hasattr(geometry, n)]
        if missing:
            raise NNConfigError(f"--nn substitute of radiation needs the radiation callable's {missing} for the sun")
        generation = getattr(cfg, "solar_generation", "wrf_480")
        julian, xtime, gmt = calendar_scalars(geometry.start_time, state.elapsed_seconds, generation=generation)
        minutes = np.float32(cfg.radt if cfg.radt > 0.0 else cfg.radt_minutes)
        if generation == "wrf_480":
            _ds, cosine, _ha = solar_geometry_device(julian, xtime + minutes * np.float32(0.5), gmt,
                                                     geometry.latitude_deg, geometry.longitude_deg)
            return cosine
        # The older generation's radconst + calc_coszen, as the driver's alb_sol branch evaluates it.
        from woof.core.rrtmg_legacy import calc_coszen, radconst
        host = lambda v: v.get() if hasattr(v, "get") and not isinstance(v, np.ndarray) else v
        declin, _ = radconst(julian)
        return _xp(state.p).asarray(calc_coszen(
            julian, xtime + minutes * np.float32(0.5), gmt,
            np.asarray(host(geometry.latitude_deg), np.float32).reshape(-1),
            np.asarray(host(geometry.longitude_deg), np.float32).reshape(-1), declin, generation="wrf_461"))

    def wrf_radiation(self, *, real, atmosphere, fields, state, cfg, geometry):
        """Stand-in for one WRF-route radiation call: a RadiationResult."""
        from woof.core.physics import RadiationResult

        nz, ny, nx = state.p.shape
        n = ny * nx
        xp = _xp(state.p)
        f32 = np.float32
        zero3 = None

        def layer(value):
            nonlocal zero3
            if value is None:
                if zero3 is None:
                    zero3 = xp.zeros((nz, n), dtype=f32)
                return zero3
            return xp.ascontiguousarray(value[:nz]).reshape(nz, n)

        def surface(name):
            if name not in fields:
                raise NNConfigError(f"--nn substitute of radiation: input {name!r} is not a physics field here")
            return xp.ascontiguousarray(fields[name]).reshape(n)

        coszen = self._wrf_coszen(geometry, state, cfg).reshape(ny, nx)
        columns = {"p": layer(atmosphere["pressure"]), "t": layer(atmosphere["temperature"]),
                   "dz": layer(atmosphere["dz"]), "coszen": coszen.reshape(n)}
        for name in ("qv", "qc", "qi", "qs"):
            columns[name] = layer(atmosphere.get(name))
        wanted = set(self.sw.input_names) | set(self.lw.input_names)
        if self._wrf_cloud is not None:
            columns["cldfra"] = self._wrf_cldfra(atmosphere, fields, state, cfg, nz, n, xp)
        for name in ("tsk", "albedo", "emiss", "xland"):
            if name in wanted:
                columns[name] = surface(name)
        held: dict = {}

        def scheme():
            if "result" not in held:
                held["result"] = real()
            r = held["result"]
            if r.gsw is None:
                raise NNConfigError("--nn substitute of radiation: the fallback scheme returned no GSW, so its "
                                    "surface upward shortwave is unknown; use out_of_range = \"clip\"")
            flat = {"rthratensw": r.rthratensw, "rthratenlw": r.rthratenlw, "swdnb": r.swdown, "lwdnb": r.glw,
                    "lwupt": r.olr, "swddir": r.swddir, "swddif": r.swddif, "swddirc": r.swddirc,
                    "swdnbc": r.swdownc, "swupb": r.swdown - r.gsw}
            # The scheme's own boundary fluxes, where it declares them, win over the derived names.
            flat.update({k: v for k, v in dict(r.boundary_fluxes or {}).items() if v is not None})
            return {k: (None if v is None else xp.asarray(v).reshape((nz, n) if v.ndim == 3 else (n,)))
                    for k, v in flat.items()}

        sw = self.sw(columns, scheme)
        lw = self.lw(columns, scheme)
        shape3, shape2 = (nz, ny, nx), (ny, nx)
        as3 = lambda v: xp.ascontiguousarray(v.reshape(shape3))
        as2 = lambda v: xp.ascontiguousarray(v.reshape(shape2))
        out = dict(rthratensw=as3(sw["rthratensw"]), rthratenlw=as3(lw["rthratenlw"]),
                   swdown=as2(sw["swdnb"]), glw=as2(lw["lwdnb"]), gsw=as2(sw["swdnb"] - sw["swupb"]),
                   coszen=xp.ascontiguousarray(coszen))
        if "lwupt" in lw:
            out["olr"] = as2(lw["lwupt"])
        for name in ("swddir", "swddif"):
            if name in sw:
                out[name] = as2(sw[name])
            elif self._wrf_direct:
                out[name] = xp.zeros(shape2, dtype=f32)   # history only (urban refused at attach); named
        if self._wrf_cloud is not None:
            out["cldfra"] = as3(columns["cldfra"])
        if self._wrf_clearsky:
            zero2 = xp.zeros(shape2, dtype=f32)
            out["swdownc"] = as2(sw["swdnbc"]) if "swdnbc" in sw else zero2
            out["swddirc"] = as2(sw["swddirc"]) if "swddirc" in sw else zero2
        if self._wrf_boundary:
            emulated = {**sw, **lw}
            out["boundary_fluxes"] = {name: as2(emulated[name]) if name in emulated
                                      else xp.zeros(shape2, dtype=f32) for name in self._wrf_boundary}
        if "result" in held:
            # A call that fell back: the scheme's own result, carrying the merged fields.  Its
            # pre-subtraction total heating covers every column with the scheme's own rates, so it goes.
            result = held["result"]
            for wrf, own in (("swdownc", "swdnbc"), ("swddirc", "swddirc"), ("swddir", "swddir"),
                             ("swddif", "swddif")):
                if own not in sw:
                    out.pop(wrf, None)   # the scheme's own
            if "boundary_fluxes" in out and result.boundary_fluxes is not None:
                # The scheme's own value of any flux the artefacts do not emulate.
                emulated = {**sw, **lw}
                out["boundary_fluxes"] = {name: value if name in emulated else result.boundary_fluxes[name]
                                          for name, value in out["boundary_fluxes"].items()}
            for name, value in out.items():
                setattr(result, name, value)
            result.rthraten_total = None
            return result
        return RadiationResult(**out)

    # -------------------------------------------------- hex route (MPAS suite)
    def attach_hex(self, session, *, mode: str, n_levels: int, owner=None) -> None:
        from woof.hex.mpasphys.driver_v842 import Backend

        if str(mode) == "exact":
            raise NNConfigError(
                f"--nn {self.settings.source}: mode = \"substitute\" stands a neural network in for a scheme, "
                "which is not MPAS-identical; --physics-mode exact runs native MPAS v8.4.2 only")
        driver_config = getattr(getattr(session, "driver", None), "config", None)
        if getattr(driver_config, "mode", None) == "exact":
            raise NNConfigError(
                f"--nn {self.settings.source}: mode = \"substitute\" stands a neural network in for a scheme, "
                "which is not MPAS-identical; this run's physics mode is exact")
        if self.sw is not None and (getattr(driver_config, "options", None) or {}).get(
                "config_microp_scheme") == "mp_thompson_aerosols":
            raise NNConfigError("--nn substitute of radiation: the aerosol-aware MPAS shortwave call "
                                "(mp_thompson_aerosols) is not produced by the stand-in")
        registry = getattr(getattr(session, "driver", None), "registry", None)
        callbacks = getattr(registry, "_callbacks", {})
        from woof.hex.mpasphys import rrtmg_lw_v842, rrtmg_sw_v842
        spectral = getattr(getattr(getattr(session, "driver", None), "config", None), "spectral_output", "none")
        if spectral not in (None, "none"):
            raise NNConfigError(f"--nn substitute of radiation: spectral radiation output ({spectral!r}) is not "
                                "produced by the stand-in")
        plan = (("sw", self.sw, ("radiation_sw", "rrtmg_sw"), rrtmg_sw_v842.shortwave_slot, "hex.radiation_sw",
                 self.hex_sw, rrtmg_sw_v842.SCALAR_OUTPUTS),
                ("lw", self.lw, ("radiation_lw", "rrtmg_lw"), rrtmg_lw_v842.radiation_lw_slot, "hex.radiation_lw",
                 self.hex_lw, rrtmg_lw_v842.FLUX_FIELDS))
        chosen = []
        for side, emulator, (slot, scheme), native, seat, stand_in, written in plan:
            if emulator is None:
                continue
            emulator.check_levels(n_levels, "this mesh")
            registered = callbacks.get((slot, scheme, Backend.HEX_CUDA))
            # The CUDA pools route registers a copy-transaction wrapper (device_pools_v842.register_cuda_slots
            # ``invoke``) that holds the slot's callback as its first default argument.
            wrapped = (getattr(registered, "__defaults__", None) or (None,))[0]
            if registered is not native and wrapped is not native:
                raise NotImplementedError(
                    f"--nn substitute of radiation ({side.upper()}) stands in at the MPAS-suite RRTMG slot "
                    f"({slot}/{scheme} hex-cuda); this run's {slot} is "
                    f"{getattr(registered, '__module__', None)}.{getattr(registered, '__name__', registered)}"
                    " (RRFS suites and native-CPU radiation are not yet supported)")
            outs = emulator.output_names
            derived = {"gsw", "coszr", "glw"}
            derived |= {"olr"} if "lwupt" in outs else set()
            derived |= {"swcf"} if {"swdnbc", "swupbc"} <= set(outs) else set()
            derived |= {"lwcf"} if {"lwuptc", "lwupt"} <= set(outs) else set()
            self.not_emulated |= {n for n in written if n not in outs and n not in derived}
            chosen.append((seat, stand_in))
        # Every check passed before any seat is installed: a refused attach leaves the seam empty.
        for seat, stand_in in chosen:
            self.install(seat, stand_in, owner=owner)

    @staticmethod
    def _hex_coszen(xp, lat_cell, lon_cell, options):
        """MPAS's interval-midpoint zenith cosine (module_ra_rrtmg_sw.F
        radiation sounding preparation, the mpas_sw_prep kernel), from the
        slot's own resolved controls."""
        f32 = np.float32
        degrad = f32(options["degrad"])
        xt24 = f32(np.fmod(f32(options["xtime"]) + f32(options["radt"]) * f32(0.5), f32(1440.0)))
        lon_deg = lon_cell.astype(f32) / degrad
        local = f32(options["gmt"]) + xt24 / f32(60.0) + lon_deg / f32(15.0)
        angle = f32(15.0) * (local - f32(12.0)) * degrad
        lat = lat_cell.astype(f32)
        declin = f32(options["declin"])
        return xp.sin(lat) * f32(np.sin(declin)) + xp.cos(lat) * f32(np.cos(declin)) * xp.cos(angle)

    def hex_sw(self, *, fields, surface, lat_cell, lon_cell, options, real, aerosols=None):
        """Stand-in for the MPAS shortwave engine call: the slot's ``out``."""
        if aerosols:
            raise NNConfigError("--nn substitute of radiation: the aerosol-aware MPAS shortwave call (its aerosol "
                                "optical depth and the aerosols' effect on the fluxes) is not produced by the "
                                "stand-in")
        xp = _xp(fields["p3d"])
        f32 = np.float32
        nc = int(lat_cell.size)
        coszen = self._hex_coszen(xp, lat_cell, lon_cell, options)
        columns = {"p": fields["p3d"], "t": fields["t3d"], "dz": fields["dz8w"], "qv": fields["qv3d"],
                   "qc": fields["qc3d"], "qi": fields["qi3d"], "qs": fields["qs3d"], "cldfra": fields["cldfra3d"],
                   "tsk": surface["tsk"], "albedo": surface["albedo"], "xland": surface["xland"], "coszen": coszen}
        if "emiss" in self.sw.input_names:
            raise NNConfigError("--nn model_sw takes emiss, which the MPAS shortwave call does not carry")
        held = _Once(real)
        out = self.sw(columns, held)
        zero = xp.zeros(nc, dtype=f32)
        from woof.hex.mpasphys.rrtmg_sw_v842 import SCALAR_OUTPUTS
        # Outputs the artefact does not make are zero on every call (named in not_emulated), never the
        # scheme's on the calls where a column fell back and zero on the rest.
        result = {name: out.get(name, zero) for name in SCALAR_OUTPUTS}
        result.update(coszr=coszen, gsw=out["swdnb"] - out["swupb"], rthratensw=out["rthratensw"])
        if "swdnbc" in out and "swupbc" in out:
            result["swcf"] = (out["swdnb"] - out["swupb"]) - (out["swdnbc"] - out["swupbc"])
        return result

    def hex_lw(self, *, state, real):
        """Stand-in for the MPAS longwave engine call: the slot's ``out``."""
        xp = _xp(state["p3d"])
        f32 = np.float32
        columns = {"p": state["p3d"], "t": state["t3d"], "dz": state["dz8w"], "qv": state["qv3d"],
                   "qc": state["qc3d"], "qi": state["qi3d"], "qs": state["qs3d"], "cldfra": state["cldfra3d"],
                   "tsk": state["tsk"], "emiss": state["emiss"], "xland": state["xland"]}
        if "coszen" in self.lw.input_names or "albedo" in self.lw.input_names:
            raise NNConfigError("--nn model_lw takes coszen or albedo, which the MPAS longwave call does not carry")
        held = _Once(real)
        out = self.lw(columns, held)
        nc = int(state["tsk"].size)
        zero = xp.zeros(nc, dtype=f32)
        from woof.hex.mpasphys.rrtmg_lw_v842 import FLUX_FIELDS
        result = {name: out.get(name, zero) for name in FLUX_FIELDS}
        result.update(glw=out["lwdnb"], rthratenlw=out["rthratenlw"])
        if "lwupt" in out:
            result["olr"] = out["lwupt"]
        if "lwuptc" in out and "lwupt" in out:
            result["lwcf"] = out["lwuptc"] - out["lwupt"]
        # The radiated radii pass through (RRTMG's rre_* are its inputs after its own bounds).
        for name, source in (("rre_cloud", "re_cloud"), ("rre_ice", "re_ice"), ("rre_snow", "re_snow")):
            result[name] = state[source]
        return result


def identity(settings: NNSettings, sw=None, lw=None) -> dict:
    """What a checkpoint binds for a substituting run: the settings and both
    artefacts' hashes.  ``sw``/``lw`` are loaded manifests; omitted, they are
    read from the settings (a restart's check, before any seat attaches)."""
    from woof.nn.manifest import load_manifest
    if sw is None and settings.model_sw is not None:
        sw = load_manifest(settings.model_sw)
    if lw is None and settings.model_lw is not None:
        lw = load_manifest(settings.model_lw)
    names = "+".join(f"{side}:{m.name}" for side, m in (("sw", sw), ("lw", lw)) if m is not None)
    return {**settings.identity(), "model": {"name": names},
            "model_sw": None if sw is None else sw.identity(),
            "model_lw": None if lw is None else lw.identity()}


def attach_wrf(state, cfg, settings: NNSettings) -> RadiationSubstitute:
    seat = RadiationSubstitute(settings, "wrf")
    seat.attach_wrf(state, cfg)
    state._nn_column_seat = seat
    return seat


def attach_hex(coupling, *, config, settings: NNSettings, n_levels: int) -> RadiationSubstitute:
    seat = RadiationSubstitute(settings, "hex")
    seat.attach_hex(coupling.session, mode=getattr(config, "mode", "exact"), n_levels=n_levels, owner=coupling)
    coupling.nn_seat = seat
    coupling.dycore.nn_seat = seat
    return seat
