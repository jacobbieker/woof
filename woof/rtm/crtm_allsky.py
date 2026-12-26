"""All-sky (cloudy) infrared brightness temperatures from JCSDA CRTM's CloudCoeff tables (opt-in).

    from woof.rtm.crtm_allsky import AllSkyOperator
    from woof.rtm.profiles import clouds_from_hex_state, profiles_from_hex_state, take_columns
    columns = take_columns(state, cells)          # gathered on the GPU, only these columns copied
    profiles = profiles_from_hex_state(columns)
    clouds = clouds_from_hex_state(columns, profiles)
    with AllSkyOperator(["abi_g16"]) as crtm:
        sim = crtm.simulate_allsky("abi_g16", profiles, clouds, geometry, when, channels=[8, 13])

:class:`AllSkyOperator` is :class:`~woof.rtm.crtm.ClearSkyOperator` with CRTM's
cloud optics loaded: ``CRTM_Init`` also reads ``CloudCoeff.bin`` (CRTM v2.4.1's
coefficient package; ``python -m woof.rtm.crtm_build --add-cloudcoeff`` fetches
it, sha256-pinned, and never redistributes it).  Its clear-sky ``simulate`` is
unchanged.  ``simulate_allsky`` hands CRTM the clouds of :class:`~woof.rtm.profiles.Clouds`
(water path, effective radius, cloud fraction, per species) and returns the
all-sky and clear-sky brightness temperatures, CRTM's total cloud cover and, with
``jacobian=True``, the K-matrix including dBT/d(water path), dBT/d(effective
radius) and dBT/d(cloud fraction).  Infrared and visible sensors only: CRTM's
microwave cloud optics are not covered and are refused.

The radiative transfer is CRTM itself, on the host, as for clear sky.  On CUDA or
Metal the model state stays on the GPU: :func:`~woof.rtm.profiles.take_columns`
gathers the observed columns there and copies only those, so the words CRTM sees,
and so its results, are the same on every backend.

**Corrections and exact mode.**  Two CRTM v2.4.1 findings are corrected by
default (``mode="correct"``):

``CS1``  ``CRTM_Forward``/``CRTM_K_Matrix`` clear a layer's clouds when its cloud
    fraction is below 1e-12, but ``CRTM_Atmosphere_Coverage`` calls a profile
    fractional only when a cloudy layer's fraction exceeds 1e-6.  A profile whose
    cloudy layers all have fractions in [1e-12, 1e-6] is therefore run as overcast,
    with its whole water path: a near-zero cloud fraction gives the cloudiest
    radiance.  The correction clears those layers' clouds, as CRTM does below 1e-12.
``CS2``  ``Get_Cloud_Opt_IR`` clamps the effective radius to the CloudCoeff
    table's infrared range, so beyond it the forward model does not depend on the
    radius.  Its tangent linear and adjoint pass the radius perturbation to the
    interpolating polynomial at the table's edge, and their out-of-range branch never
    runs (the bounds are tested on the already clamped radius), so K reports a radius
    sensitivity the forward model does not have.  The correction zeroes
    dBT/d(effective radius) where the radius lies outside the table.

``mode="exact"`` applies neither: every input reaches CRTM unchanged and every
output is CRTM's word.  An unnamed mode is exact in a strict process
(``GPUWM_WRF_EXACT=1``) or after a run named exact mode (``WOOF_PHYSICS_EXACT=1``,
:func:`woof.correct_mode.exact_run`), and correct otherwise; a strict process
refuses ``mode="correct"``.  ``skip=("CS1",)`` drops one correction (an A/B arm).
Each result records the mode and the corrections it applied.
"""
from __future__ import annotations

import ctypes
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

from woof.rtm.crtm import ClearSkyOperator, CrtmError, _LOCK, _pointer
from woof.rtm.profiles import CLOUD_TYPES, Clouds, Profiles

CLOUDCOEFF_FILE = "CloudCoeff.bin"
ADD_COMMAND = "python -m woof.rtm.crtm_build --add-cloudcoeff"
#: CRTM's overlap assumptions (CRTM_CloudCover_Define); "default" calls CRTM without Options.
OVERLAPS = {"default": 0, "maximum": 1, "random": 2, "maximum_random": 3, "average": 4, "overcast": 5}
#: CRTM sensor types (SpcCoeff Sensor_Type) the all-sky operator covers.
INFRARED_SENSOR, VISIBLE_SENSOR = 2, 3
#: CRTM_Parameters MIN_COVERAGE_THRESHOLD (the forward/K-matrix clearing) and
#: CRTM_Atmosphere_Coverage's own MIN_COVERAGE_THRESHOLD (fractional or not).
CLEARING_THRESHOLD = 1.0e-12
COVERAGE_THRESHOLD = 1.0e-6
#: CRTM_Parameters WATER_CONTENT_THRESHOLD (kg m-2): thinner layers carry no cloud.
WATER_CONTENT_THRESHOLD = 1.0e-6
_MAX_RADII = 4096

#: The corrections, by finding id.
CORRECTIONS = {
    "CS1": "a profile whose cloudy layers all have cloud fractions in [1e-12, 1e-6] is run overcast "
           "with its whole water path; correct mode clears those layers' clouds",
    "CS2": "dBT/d(effective radius) is nonzero beyond the CloudCoeff table's infrared radii, where the "
           "forward model is flat; correct mode zeroes it there",
}
MODE_CORRECT, MODE_EXACT = "correct", "exact"


class AllSkyRefused(CrtmError):
    """The all-sky operator cannot make this call faithfully (mode, sensor or install)."""


def resolve_mode(mode: str | None = None, skip=()) -> tuple[str, tuple[str, ...]]:
    """The mode a call runs in and the corrections it applies."""

    from woof import correct_mode  # noqa: PLC0415

    unknown = sorted(set(skip) - set(CORRECTIONS))
    if unknown:
        raise AllSkyRefused(f"unknown corrections {unknown}; known: {sorted(CORRECTIONS)}")
    if mode is None:
        mode = MODE_EXACT if (correct_mode.STRICT or correct_mode.exact_run()) else MODE_CORRECT
    if mode not in (MODE_CORRECT, MODE_EXACT):
        raise AllSkyRefused(f"mode must be {MODE_CORRECT!r} or {MODE_EXACT!r}, not {mode!r}")
    if mode == MODE_CORRECT and correct_mode.STRICT:
        raise AllSkyRefused(f"{correct_mode.STRICT_FORCED_BY} runs CRTM's own arithmetic: mode='correct' is "
                            "refused in a strict process")
    if mode == MODE_EXACT:
        return mode, ()
    return mode, tuple(c for c in CORRECTIONS if c not in set(skip))


@dataclass
class AllSkySimulation:
    """One sensor's all-sky result for ``n`` columns and the chosen channels."""

    sensor: str
    channels: np.ndarray                      # (nchan,)
    brightness_temperature: np.ndarray        # (n, nchan) K, all sky
    clear_brightness_temperature: np.ndarray  # (n, nchan) K (CRTM's Tb_Clear)
    total_cloud_cover: np.ndarray             # (n, nchan) CRTM's, 0 unless the profile is fractional
    mode: str = MODE_CORRECT
    corrections: tuple = ()
    #: per correction, the number of columns it changed
    corrected_columns: dict = field(default_factory=dict)
    #: With ``jacobian=True``: as :class:`~woof.rtm.crtm.Simulation` (``(n, nchan, nlay)``,
    #: ``(n, nchan)`` for the skin), plus dBT/d(water path) (K per kg m-2) and dBT/d(effective
    #: radius) (K per micron), ``(n, nchan, ncloud, nlay)``, and dBT/d(cloud fraction) ``(n, nchan, nlay)``.
    k_temperature: np.ndarray | None = None
    k_water_vapour: np.ndarray | None = None
    k_ozone: np.ndarray | None = None
    k_skin_temperature: np.ndarray | None = None
    k_water_content: np.ndarray | None = None
    k_effective_radius: np.ndarray | None = None
    k_cloud_fraction: np.ndarray | None = None


def near_zero_overcast_columns(clouds: Clouds) -> np.ndarray:
    """The columns CRTM v2.4.1 runs overcast though no cloudy layer's fraction exceeds 1e-6 (CS1)."""

    cloudy = (clouds.water_content_kgm2 > WATER_CONTENT_THRESHOLD).any(axis=1)          # (n, nlay)
    fraction = clouds.cloud_fraction
    kept = cloudy & (fraction >= CLEARING_THRESHOLD)
    fractional = (cloudy & (fraction > COVERAGE_THRESHOLD)).any(axis=1)
    return np.flatnonzero(kept.any(axis=1) & ~fractional)


def correct_near_zero_overcast(clouds: Clouds) -> tuple[Clouds, np.ndarray]:
    """CS1: the clouds with those columns' sub-1e-6 layers cleared, and the columns changed."""

    columns = near_zero_overcast_columns(clouds)
    if columns.size == 0:
        return clouds, columns
    water = clouds.water_content_kgm2.copy()
    radius = clouds.effective_radius_um.copy()
    fraction = clouds.cloud_fraction.copy()
    layers = np.zeros(fraction.shape, bool)
    layers[columns] = fraction[columns] <= COVERAGE_THRESHOLD
    fraction[layers] = 0.0
    water[np.broadcast_to(layers[:, None, :], water.shape)] = 0.0
    radius[np.broadcast_to(layers[:, None, :], radius.shape)] = 0.0
    return Clouds(types=clouds.types, water_content_kgm2=water, effective_radius_um=radius,
                  cloud_fraction=fraction), columns


class AllSkyOperator(ClearSkyOperator):
    """An open CRTM with clouds; use as a context manager or ``close()``.

    ``cloud_coefficients`` names the CloudCoeff file (default ``CloudCoeff.bin`` in the
    coefficient directory).
    """

    def __init__(self, sensors, *, library=None, coefficients=None, cloud_coefficients=None):
        from woof.rtm.crtm import _coefficient_path  # noqa: PLC0415

        coeff = _coefficient_path(coefficients)
        cloud = Path(cloud_coefficients) if cloud_coefficients else coeff / CLOUDCOEFF_FILE
        if not cloud.is_file():
            raise AllSkyRefused(f"{cloud}: no CRTM CloudCoeff table; run `{ADD_COMMAND}`")
        if cloud.parent.resolve() != coeff.resolve():
            raise AllSkyRefused(f"{cloud}: the CloudCoeff file must sit in the coefficient directory {coeff}")
        self.cloud_coefficients = cloud
        super().__init__(sensors, library=library, coefficients=coeff)
        lib = self._lib
        missing = [name for name in ("woof_crtm_allsky", "woof_crtm_sensor_type", "woof_crtm_cloud_radii")
                   if not hasattr(lib, name)]
        if missing:
            self.close()
            raise AllSkyRefused(f"{self.library_path} predates the all-sky shim (no {missing}); rebuild it: "
                                f"{ADD_COMMAND}")
        for name in ("woof_crtm_allsky", "woof_crtm_sensor_type", "woof_crtm_cloud_radii"):
            getattr(lib, name).restype = ctypes.c_int
        n = ctypes.c_int()
        radii = np.zeros(_MAX_RADII)
        if lib.woof_crtm_cloud_radii(ctypes.c_int(_MAX_RADII), ctypes.byref(n), _pointer(radii)) != 0:
            self.close()
            raise AllSkyRefused("CRTM loaded no CloudCoeff table")
        self.infrared_radii_um = radii[:n.value].copy()
        self._sensor_types = {s: int(lib.woof_crtm_sensor_type(ctypes.c_int(k))) for k, s in enumerate(self.sensors, 1)}

    def _init_library(self, lib, sensors, coeff: Path, count) -> int:
        if not hasattr(lib, "woof_crtm_init_clouds"):
            raise AllSkyRefused(f"{self.library_path} predates the all-sky shim; rebuild it: {ADD_COMMAND}")
        lib.woof_crtm_init_clouds.restype = ctypes.c_int
        return lib.woof_crtm_init_clouds(",".join(sensors).encode(), str(coeff).encode(),
                                         self.cloud_coefficients.name.encode(), ctypes.byref(count))

    def simulate_allsky(self, sensor: str, profiles: Profiles, clouds: Clouds, geometry, when: datetime, *,
                        channels=None, jacobian: bool = False, overlap: str = "default", mode: str | None = None,
                        skip=()) -> AllSkySimulation:
        """All-sky brightness temperatures (and Jacobians) for every column."""

        mode, applied = resolve_mode(mode, skip)
        if self._sensor_types.get(sensor) not in (INFRARED_SENSOR, VISIBLE_SENSOR) and sensor in self.sensors:
            raise AllSkyRefused(f"{sensor} is not an infrared or visible sensor; CRTM's microwave cloud "
                                "optics are not covered by the all-sky operator")
        if overlap not in OVERLAPS:
            raise AllSkyRefused(f"overlap must be one of {sorted(OVERLAPS)}, not {overlap!r}")
        if clouds.count != profiles.count or clouds.layers != profiles.layers:
            raise CrtmError(f"clouds ({clouds.count} x {clouds.layers}) and profiles "
                            f"({profiles.count} x {profiles.layers}) differ in columns or layers")
        available, pick, ymd, arrays = self._columns(sensor, profiles, geometry, when, channels)
        changed = {}
        if "CS1" in applied:
            clouds, columns = correct_near_zero_overcast(clouds)
            changed["CS1"] = int(columns.size)
        n, nlay, ncloud = profiles.count, profiles.layers, len(clouds.types)
        nchan = available.size
        bt, bt_clear, cover = (np.zeros((n, nchan)) for _ in range(3))
        shape = (n, nchan, nlay) if jacobian else (1,)
        cloud_shape = (n, nchan, ncloud, nlay) if jacobian else (1,)
        kt, kq, ko, kf = (np.zeros(shape) for _ in range(4))
        kw, kr = (np.zeros(cloud_shape) for _ in range(2))
        ks = np.zeros((n, nchan) if jacobian else (1,))
        kinds = np.array([CLOUD_TYPES[t] for t in clouds.types], np.int32)
        water = np.ascontiguousarray(clouds.water_content_kgm2)
        radius = np.ascontiguousarray(clouds.effective_radius_um)
        fraction = np.ascontiguousarray(clouds.cloud_fraction)
        from woof.rtm import crtm as _crtm  # noqa: PLC0415 - _OPEN is that module's

        with _LOCK:
            if _crtm._OPEN is not self:
                raise CrtmError("this CRTM operator is closed")
            status = self._lib.woof_crtm_allsky(
                ctypes.c_int(self.sensors.index(sensor) + 1), ctypes.c_int(n), ctypes.c_int(nlay),
                ctypes.c_int(ncloud), *[_pointer(a) for a in arrays], _pointer(ymd), _pointer(kinds),
                _pointer(water), _pointer(radius), _pointer(fraction), ctypes.c_int(OVERLAPS[overlap]),
                ctypes.c_int(1 if jacobian else 0),
                *[_pointer(a) for a in (bt, bt_clear, cover, kt, kq, ko, ks, kw, kr, kf)])
        if status != 0:
            raise CrtmError(f"CRTM all-sky {'K-matrix' if jacobian else 'forward'} call for {sensor} failed "
                            f"with status {status}")
        result = AllSkySimulation(sensor=sensor, channels=available[pick], brightness_temperature=bt[:, pick],
                                  clear_brightness_temperature=bt_clear[:, pick], total_cloud_cover=cover[:, pick],
                                  mode=mode, corrections=applied, corrected_columns=changed)
        if jacobian:
            kr = kr[:, pick]
            if "CS2" in applied:
                outside = ((radius < self.infrared_radii_um[0]) | (radius > self.infrared_radii_um[-1]))
                hit = outside & (water > WATER_CONTENT_THRESHOLD)
                changed["CS2"] = int(hit.any(axis=(1, 2)).sum())
                kr = np.where(outside[:, None], 0.0, kr)
            result.k_temperature = kt[:, pick]
            result.k_water_vapour = kq[:, pick]
            result.k_ozone = ko[:, pick]
            result.k_skin_temperature = ks[:, pick]
            result.k_water_content = kw[:, pick]
            result.k_effective_radius = kr
            result.k_cloud_fraction = kf[:, pick]
        return result


__all__ = ["ADD_COMMAND", "CLOUDCOEFF_FILE", "CORRECTIONS", "OVERLAPS", "AllSkyOperator", "AllSkyRefused",
           "AllSkySimulation", "correct_near_zero_overcast", "near_zero_overcast_columns", "resolve_mode"]
