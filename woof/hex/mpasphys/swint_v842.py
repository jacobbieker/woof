"""WRF's ``swint_opt = 1`` and ``couple_farms`` on the MPAS-A v8.4.2 physics path (WOOF-only services).

MPAS v8.4.2 holds the radiation call's surface shortwave until the next call.  WRF can move it with the sun on every
step; these are WRF's two ways, as glue services of the physics-suite profile, both off by default.

``swint_sw`` (``config_swint_backend``)
    WRF's ``swint_opt = 1`` (woof.core.swint, phys/module_radiation_driver.F): on a radiation step each column's
    direct and global flux are fitted as powers of the zenith cosine, and on EVERY step, radiation steps included,
    the fit at the step's own sun rewrites the surface shortwave::

        swdnb <- SWDOWN   swddir <- SWDDIR   swddni <- SWDDNI   swddif <- SWDDIF
        gsw   <- GSW = SWDOWN * (1 - sfc_albedo), the step's live albedo

    ``gsw`` is what MPAS's Noah, sea ice, ocean mixed layer and skin SST read, so the interpolation is prognostic,
    as in WRF.  The heating rates stay the radiation call's.  The kernels are WRF's (woof/core/kernels/swint.cu);
    the cosines are MPAS's: ``coszr`` of the radiation call, and MPAS's radiation geometry at the step's time
    (farms_mpas_coszen, the one FARMS uses).  With buckets on (``config_bucket_update``), MPAS's ``acswdnb`` is
    summed before this service, so between radiation steps it adds the previous step's ``swdnb``.

``farms_couple`` (``config_couple_farms_backend``)
    WRF's ``couple_farms = .true.``: SWDOWN <- FARMS's SWDOWN2, which the land and sea-ice surface schemes read;
    WRF leaves GSW, which its ocean mixed layer and skin SST read, at the radiation call's.  MPAS's Noah and sea
    ice, and the CLM lake service, form it as ``gsw / (1 - sfc_albedo)``, so around each of them ``gsw`` is
    ``swdnb * (1 - sfc_albedo)`` of FARMS's ``swdnb``, and the radiation call's ``gsw`` returns after them.  The
    schemes' SWDOWN is therefore FARMS's to the rounding of that product and quotient (at most a few units in the
    last place).
"""
from __future__ import annotations

from typing import Any

import numpy as np

F = np.float32
#: Default-off services a receipt names only when they are on (PhysicsConfig.receipt).
LATE_SERVICES = ("swint_sw", "farms_couple", "solar_albedo")
#: woof.core.swint field -> the MPAS diag_physics field it overwrites.
OVERWRITES = (("swdown", "swdnb"), ("swddir", "swddir"), ("swddni", "swddni"), ("swddif", "swddif"), ("gsw", "gsw"))
#: ``--physics`` spelling of WRF's options -> the services they select here.
KEYS = ("swint_opt", "couple_farms")
_ON = "hex-cuda"
PACKAGE = "swint"
#: WRF's restart-carried state (Registry misc swddir_ref, swdown_ref, coszen_ref and Bx, bb, Gx, gg), as
#: woof.core.swint names it: diag_physics fields the ``swint`` package allocates, in the restart stream as WRF's are.
STATE = {"swddir_ref": ("W m-2", "SWDDIR of the last shortwave call"),
         "swdown_ref": ("W m-2", "SWDOWN of the last shortwave call"),
         "coszen_ref": ("1", "cosine of the solar zenith angle of the last shortwave call"),
         "swint_bx": ("W m-2", "coefficient of the direct-beam fit SWDDIR = Bx * coszen**bb"),
         "swint_bb": ("1", "exponent of the direct-beam fit"),
         "swint_gx": ("W m-2", "coefficient of the global fit SWDOWN = Gx * coszen**gg"),
         "swint_gg": ("1", "exponent of the global fit")}


def field_definition(name: str) -> dict[str, Any]:
    units, description = STATE[name]
    return {"type": "real", "dimensions": ["nCells", "Time"], "attrs": {"units": units, "long_name": description},
            "gates": [PACKAGE]}


def packages(config) -> set[str]:
    return {PACKAGE} if str(getattr(config, "service_backends", {}).get("swint_sw", "off")) != "off" else set()


def add_restart_fields(root, fields, package: str) -> None:
    """Add ``fields`` (name -> units, description), [nCells] and gated on ``package``, to the diag_physics struct and
    the restart stream of a parsed Registry."""
    import xml.etree.ElementTree as ET
    struct = root.find("./var_struct[@name='diag_physics']")
    stream = root.find("./streams/stream[@name='restart']")
    for name, (units, description) in fields.items():
        if struct.find(f"./var[@name='{name}']") is None:
            ET.SubElement(struct, "var", {"name": name, "type": "real", "dimensions": "nCells Time", "units": units,
                                          "description": description, "default_value": "0.0", "packages": package})
        if stream is not None and stream.find(f"./var[@name='{name}']") is None:
            ET.SubElement(stream, "var", {"name": name, "packages": package})


def extend_registry(root, active: set[str]) -> None:
    """Add :data:`STATE` when the package is active."""
    if PACKAGE in active:
        add_restart_fields(root, STATE, PACKAGE)


def enabled(config, service: str) -> bool:
    """Whether a WOOF-only shortwave service is selected, with a shortwave to sit beside."""
    backend = getattr(config, "service_backends", {}).get(service, "off")
    return str(backend) != "off" and config.active("radiation_sw")


def turn_on(key: str, asked: str, explicit) -> dict[str, str]:
    """``{key: on}`` for the option ``asked``, refused when the run's own ``key`` says otherwise."""
    if explicit.get(key, _ON).strip().strip("\"'") != _ON:
        raise ValueError(f"--physics {asked} turns {key} on and this run sets it to {explicit[key]}: give one of them")
    return {key: _ON}


def wrf_options(given, explicit={}) -> dict[str, str]:
    """WRF's ``swint_opt`` / ``couple_farms`` (KEY -> the text after ``=``) as backend selectors of
    ``&hex_mpasphys``; ``swint_opt=0`` and ``couple_farms=.false.`` select nothing.
    ``explicit``: the run's other ``--physics`` keys, which must not turn those services off."""
    out = {}

    def select(key, asked):
        out.update(turn_on(key, asked, explicit))

    if "swint_opt" in given:
        value = str(given["swint_opt"]).strip().strip("\"'")
        if value not in ("0", "1", "2"):
            raise ValueError(f"--physics swint_opt={value}: 0 (held between radiation calls), 1 (interpolated with the "
                             "sun) or 2 (FARMS)")
        if value != "0":
            select({"1": "config_swint_backend", "2": "config_farms_sw_backend"}[value], f"swint_opt={value}")
    if "couple_farms" in given:
        value = str(given["couple_farms"]).strip().strip("\"'").strip(".").casefold()
        if value not in ("true", "t", "1", "false", "f", "0"):
            raise ValueError(f"--physics couple_farms={given['couple_farms']}: a logical (.true. or .false.)")
        if value in ("true", "t", "1"):
            select("config_couple_farms_backend", "couple_farms")
    return out


def check(config) -> None:
    """The services' preconditions, by name (WRF's own: one swint_opt, couple_farms only under FARMS)."""
    services = getattr(config, "service_backends", {})
    on = lambda name: str(services.get(name, "off")) != "off"
    if not (on("swint_sw") or on("farms_couple")):
        return
    name = "swint_opt=1 (config_swint_backend)" if on("swint_sw") else "couple_farms (config_couple_farms_backend)"
    if config.selectors.get("radiation_sw") != "rrtmg_sw":
        raise ValueError(f"{name} needs the RRTMG shortwave (config_radt_sw_scheme='rrtmg_sw'), which computes the "
                         f"direct beam; this run has radiation_sw={config.selectors.get('radiation_sw')!r}")
    if on("swint_sw") and (on("farms_sw") or on("farms_couple")):
        raise ValueError("swint_opt=1 (config_swint_backend) and FARMS (config_farms_sw_backend, "
                         "config_couple_farms_backend) are WRF's swint_opt 1 and 2: choose one")
    if on("farms_couple"):
        if not on("farms_sw"):
            raise ValueError("couple_farms needs FARMS: swint_opt=2 (config_farms_sw_backend='hex-cuda')")
        if config.selectors.get("land_surface") != "sf_noah":
            raise ValueError("couple_farms hands FARMS's shortwave to MPAS's Noah land surface and its sea ice "
                             "(config_lsm_scheme='sf_noah'); this run has "
                             f"land_surface={config.selectors.get('land_surface')!r}")


def _carrier(cp, *, nc, lat_cell, lon_cell):
    """woof.core.swint's carrier with MPAS's zenith cosine in place of WRF's."""
    from datetime import datetime

    from woof.core.swint import STATE_FIELDS, ShortwaveInterpolation

    class MpasShortwaveInterpolation(ShortwaveInterpolation):
        def coszen_loc(self, clock):
            from .farms_v842 import mpas_coszen
            self._coszen_loc[...] = mpas_coszen(cp, lat_cell=lat_cell, lon_cell=lon_cell, **clock).reshape(self.shape)
            return self._coszen_loc.reshape(-1)

    # The base class's start time and degrees feed only the WRF cosine this one replaces.
    zero = np.zeros((1, nc), dtype=F)
    carrier = MpasShortwaveInterpolation(start_time=datetime(2000, 1, 1), latitude_deg=zero, longitude_deg=zero,
                                         shape=(1, nc))
    fields = {name: cp.zeros((1, nc), dtype=F) for name in (*STATE_FIELDS, "swdown", "gsw", "albedo")}
    return carrier, fields


class SwintService:
    """``swint_sw``: WRF's every-step shortwave on a physics session's device pool views.

    The fit and its references live in the package-gated pool fields :data:`STATE`, so whatever carries the pools
    (a checkpoint, an LTS class, a moving region, a native restart file) carries them.
    """

    def __init__(self, session):
        self.session = session
        self.carrier = self.fields = None

    def __call__(self, call):
        provider = self.session.device_pools
        provider.begin(call, {})
        try:
            return self._step(provider, call, int(provider.session.layout.dimensions["nCellsSolve"]))
        finally:
            provider.commit()

    def _step(self, provider, call, nc):
        cp, diag, constants = provider.cp, provider["diag_physics"], provider["constants"]
        row = lambda pool, name: cp.array(provider[pool][name][:nc], dtype=cp.float32, copy=True)
        if self.carrier is None:
            self.carrier, self.fields = _carrier(cp, nc=nc, lat_cell=row("mesh", "latCell"),
                                                 lon_cell=row("mesh", "lonCell"))
        fields = self.fields
        table = lambda name: provider.native.get_table("mpas_atmphys_manager." + name)[0][()]
        clock = dict(julian=table("curr_julday"), gmt=table("gmt"), xtime_min=F(call.time_seconds) / F(60.0),
                     degrad=F(constants["degrad"]), dpd=F(constants["dpd"]))
        for name in STATE:
            fields[name][0] = diag[name][:nc]
        fields["albedo"][0] = diag["sfc_albedo"][:nc]
        if call.flags.radiation_sw:
            fields["swdown"][0] = diag["swdnb"][:nc]
            self.carrier.radiation_step(fields, coszen=row("diag_physics", "coszr").reshape(1, nc),
                                        swddir=row("diag_physics", "swddir").reshape(1, nc), elapsed_seconds=clock)
            for name in STATE:
                diag[name][:nc] = fields[name][0]
        else:
            self.carrier.between_calls(fields, elapsed_seconds=clock)
        for source, target in OVERWRITES:
            diag[target][:nc] = fields[source][0]
        return fields

    def callbacks(self):
        return {"swint_sw": self}


class FarmsCoupling:
    """``farms_couple`` / ``farms_uncouple``: FARMS's shortwave in ``gsw`` for the land-surface and sea-ice slots."""

    def __init__(self, session):
        self.session, self.held = session, None

    def _pools(self, call, body):
        provider = self.session.device_pools
        provider.begin(call, {})
        try:
            nc = int(provider.session.layout.dimensions["nCellsSolve"])
            return body(provider.cp, provider["diag_physics"], nc)
        finally:
            provider.commit()

    def couple(self, call):
        def body(cp, diag, nc):
            self.held = cp.array(diag["gsw"][:nc], dtype=cp.float32, copy=True)
            net = cp.subtract(F(1.0), diag["sfc_albedo"][:nc])
            diag["gsw"][:nc] = cp.multiply(diag["swdnb"][:nc], net)
        return self._pools(call, body)

    def uncouple(self, call):
        def body(cp, diag, nc):
            held, self.held = self.held, None
            diag["gsw"][:nc] = held
        return self._pools(call, body)

    def callbacks(self):
        return {"farms_couple": self.couple, "farms_uncouple": self.uncouple}
