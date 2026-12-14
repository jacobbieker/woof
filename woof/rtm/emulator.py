"""An opt-in emulator of CRTM's clear-sky forward model and K-matrix, in observation space.

    from woof.rtm.crtm import ClearSkyOperator
    from woof.rtm.emulator import EmulatedOperator
    with ClearSkyOperator(["abi_g16"]) as crtm, EmulatedOperator("abi-g16-l40", crtm=crtm) as op:
        sim = op.simulate("abi_g16", profiles, geometry, when, channels=[8, 9, 10, 14], jacobian=True)

:class:`EmulatedOperator` has :class:`~woof.rtm.crtm.ClearSkyOperator`'s
``simulate`` and ``channels``, so every caller of CRTM takes it unchanged:
the WRF route's 3D-Var/FGAT/4D-Var radiance term
(:mod:`woof.da.var.radiance`, ``woof var --rtm-emulator``), the LETKF
radiance adapters (:mod:`woof.da.obs_radiance`) and, since it works on
:class:`~woof.rtm.profiles.Profiles` at observation locations, any hex or RDA
radiance operator that builds them (:func:`~woof.rtm.profiles.profiles_from_hex_state`).

**The artefact** is a :mod:`woof.nn.manifest` ``mlp-npz`` column model (it
runs on CUDA through CuPy or torch, on Metal through MLX, and on the host)
whose ``training.crtm_emulator`` table names what it emulates: one
``sensor``, its ``channels`` and the ``layers`` of its level grid (top
first; ``ptop_hpa``, ``sigma_half`` and ``sigma_full`` describe the grid it
was trained on).  Its inputs are, per column, :data:`INPUTS`: temperature,
log layer pressure and log water-vapour mixing ratio on every layer, the
surface pressure, skin temperature, the four surface fractions, the 10 m
wind speed, the secant of the sensor zenith angle and the surface altitude.
Its outputs, per channel, are the brightness temperature, dBT/dT on every
layer, dBT/d(ln w) on every layer (the water-vapour Jacobian times the
mixing ratio: this is dBT/dq scaled to a relative change, which has a far
smaller dynamic range than dBT/dq itself), and dBT/dTskin.  The K-matrix is
predicted directly (``training.crtm_emulator.jacobian = "direct"``):
``tools/crtm_emulator.py score`` measures it against the emulator's own
autodiff Jacobian, and the direct one was the more accurate (docs/var.md).
The linearised operator built from it is CRTM's K-matrix form, so the 3D-Var
TL and adjoint stay exactly consistent whatever K holds.

**Ozone and the sun.**  The ozone Jacobian is returned as zeros (woof's
columns carry the standard ozone profile, :func:`~woof.rtm.profiles.standard_ozone_ppmv`,
and no woof operator uses dBT/dO3).  Only infrared channels without a solar
term are emulated; the date, latitude, longitude and solar angles are not
inputs.

**Fallback.**  A column outside the artefact's trained input range (its
``bounds``, widened by ``margin``; :func:`woof.nn.safety.out_of_range_columns`),
or with a non-finite input, is simulated by the real CRTM.  A call for
another sensor, a channel the artefact lacks or another layer count goes to
the real CRTM whole.  Both are counted in :meth:`EmulatedOperator.emulator_receipt`.

**Spot check.**  On every call, ``spot_fraction`` of the emulated columns
(at least one when it is positive; chosen by a seeded generator, so a rerun
picks the same) is re-run through the real CRTM with the K-matrix, and the
brightness-temperature and K errors are recorded (:func:`k_errors`).  The
emulator's values are kept for those columns: the check is a measurement,
not a correction.

**Exact mode.**  The emulator is not CRTM: under ``GPUWM_WRF_EXACT=1`` it is
refused (:class:`EmulatorRefused`).
"""
from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass, field

import numpy as np

from woof.rtm.crtm import Simulation
from woof.rtm.profiles import Profiles

SCHEMA = "woof.rtm.crtm-emulator/v1"
#: The per-column inputs, in manifest order: (name, units, per layer?).
INPUTS = (("t", "K", True), ("log_p", "ln hPa", True), ("log_w", "ln g/kg", True),
          ("psfc", "hPa", False), ("tskin", "K", False), ("land", "1", False), ("water", "1", False),
          ("snow", "1", False), ("ice", "1", False), ("wind", "m s-1", False), ("sec_zenith", "1", False),
          ("altitude", "m", False))
#: The per-column outputs: (name, units, per layer?), each for every channel (channel-major).
OUTPUTS = (("bt", "K", False), ("kt", "K K-1", True), ("kq_lnw", "K", True), ("kts", "K K-1", False))
#: A K level is "dominant" where its magnitude is at least this fraction of the column's largest.
DOMINANT_FRACTION = 0.1
#: The smallest mixing ratio (g/kg) the log takes; WRFDA's columns hold 0.001 above 75 hPa.
W_FLOOR_GKG = 1.0e-6


class EmulatorRefused(RuntimeError):
    """The emulator cannot be used here (exact mode, or a malformed artefact)."""


def exact_mode() -> bool:
    return os.environ.get("GPUWM_WRF_EXACT", "0") == "1"


def refuse_in_exact_mode() -> None:
    if exact_mode():
        raise EmulatorRefused("GPUWM_WRF_EXACT=1 runs only the real CRTM: the CRTM emulator (rtm_emulator) "
                              "is an approximation and is refused in exact mode")


def field_specs(layers: int, nchan: int):
    """The manifest's input and output :class:`~woof.nn.manifest.FieldSpec` lists."""
    from woof.nn.manifest import FieldSpec

    inputs = [FieldSpec(n, u, layers if per else 1) for n, u, per in INPUTS]
    outputs = [FieldSpec(n, u, nchan * (layers if per else 1)) for n, u, per in OUTPUTS]
    return inputs, outputs


def features(profiles: Profiles, sensor_zenith) -> np.ndarray:
    """``[n_inputs, n]`` float32 inputs (:data:`INPUTS`) for ``profiles`` (top first)."""
    n = profiles.count
    zen = np.broadcast_to(np.asarray(sensor_zenith, dtype=np.float64), (n,))
    w = np.maximum(profiles.water_vapour_gkg, W_FLOOR_GKG)
    rows = [profiles.temperature_k.T, np.log(profiles.pressure_hpa).T, np.log(w).T,
            profiles.level_pressure_hpa[:, -1][None], profiles.skin_temperature_k[None],
            profiles.land_fraction[None], profiles.water_fraction[None], profiles.snow_fraction[None],
            profiles.ice_fraction[None], profiles.wind_speed_ms[None], (1.0 / np.cos(np.radians(zen)))[None],
            profiles.surface_altitude_m[None]]
    return np.ascontiguousarray(np.concatenate(rows, axis=0), dtype=np.float32)


def targets(sim: Simulation, profiles: Profiles) -> np.ndarray:
    """``[n_outputs, n]`` training targets (:data:`OUTPUTS`) from a CRTM K-matrix simulation."""
    n = profiles.count
    w = np.maximum(profiles.water_vapour_gkg, W_FLOOR_GKG)
    kq = sim.k_water_vapour * w[:, None, :]
    rows = [sim.brightness_temperature, sim.k_temperature.reshape(n, -1), kq.reshape(n, -1),
            sim.k_skin_temperature]
    return np.ascontiguousarray(np.concatenate(rows, axis=1).T, dtype=np.float32)


def unpack(y: np.ndarray, profiles: Profiles, nchan: int) -> dict:
    """``[n_outputs, n]`` model outputs to ``bt`` ``(n, nchan)``, ``kt``/``kq`` ``(n, nchan, nlay)``
    (``kq`` in K per g/kg) and ``kts`` ``(n, nchan)``."""
    y = np.asarray(y, dtype=np.float64)
    n, nlay = profiles.count, profiles.layers
    a = nchan
    b = a + nchan * nlay
    c = b + nchan * nlay
    w = np.maximum(profiles.water_vapour_gkg, W_FLOOR_GKG)
    return {"bt": y[:a].T.copy(), "kt": y[a:b].T.reshape(n, nchan, nlay),
            "kq": y[b:c].T.reshape(n, nchan, nlay) / w[:, None, :], "kts": y[c:].T.copy()}


def k_errors(k_model, k_true, fraction: float = DOMINANT_FRACTION) -> dict:
    """K's error on its dominant levels, per channel, for ``(n, nchan, nlay)`` Jacobians.

    A level is dominant in a (column, channel) where ``|K_true|`` is at
    least ``fraction`` of that column's largest.  Returned per channel:
    ``rel_rms`` (the error's root sum of squares over every dominant level
    of every column, over the truth's) and ``median_rel`` (the median of
    the same ratio taken column by column)."""
    k_model, k_true = np.asarray(k_model, float), np.asarray(k_true, float)
    peak = np.abs(k_true).max(axis=2, keepdims=True)
    dom = (np.abs(k_true) >= fraction * peak) & (peak > 0)
    e2 = np.where(dom, (k_model - k_true) ** 2, 0.0)
    t2 = np.where(dom, k_true ** 2, 0.0)
    per_col = np.sqrt(e2.sum(axis=2) / np.maximum(t2.sum(axis=2), 1e-300))
    return {"rel_rms": np.sqrt(e2.sum(axis=(0, 2)) / np.maximum(t2.sum(axis=(0, 2)), 1e-300)).tolist(),
            "median_rel": (np.median(per_col, axis=0).tolist() if per_col.shape[0] else [])}


def tb_errors(bt_model, bt_true) -> dict:
    d = np.asarray(bt_model, float) - np.asarray(bt_true, float)
    if d.shape[0] == 0:
        return {"rmse_k": [], "bias_k": [], "max_abs_k": []}
    return {"rmse_k": np.sqrt((d ** 2).mean(axis=0)).tolist(), "bias_k": d.mean(axis=0).tolist(),
            "max_abs_k": np.abs(d).max(axis=0).tolist()}


def regrid_profiles(profiles: Profiles, *, ptop_hpa: float, sigma_half, sigma_full) -> Profiles:
    """``profiles`` (any layer count) on an emulator's level grid.

    The target layers sit at ``ptop + sigma (psfc - ptop)`` with each
    column's own surface pressure (the last interface); temperature and
    log mixing ratio are interpolated in log pressure (held constant
    beyond the source column's ends); ozone is the standard profile.  This
    is the adapter that puts a hex or another WRF grid's columns on the
    grid an artefact was trained for (``training.crtm_emulator``)."""
    from woof.rtm.profiles import standard_ozone_ppmv

    sh, sf = np.asarray(sigma_half, float), np.asarray(sigma_full, float)
    if sf.size != sh.size + 1:
        raise ValueError("sigma_full needs one more entry than sigma_half")
    ps = profiles.level_pressure_hpa[:, -1]
    lev = ptop_hpa + sf[None, :] * (ps[:, None] - ptop_hpa)
    lay = ptop_hpa + sh[None, :] * (ps[:, None] - ptop_hpa)
    n = profiles.count
    t = np.empty_like(lay)
    lw = np.empty_like(lay)
    src_lp = np.log(profiles.pressure_hpa)
    src_lw = np.log(np.maximum(profiles.water_vapour_gkg, W_FLOOR_GKG))
    target = np.log(lay)
    for i in range(n):
        t[i] = np.interp(target[i], src_lp[i], profiles.temperature_k[i])
        lw[i] = np.interp(target[i], src_lp[i], src_lw[i])
    return Profiles(level_pressure_hpa=lev, pressure_hpa=lay, temperature_k=t, water_vapour_gkg=np.exp(lw),
                    ozone_ppmv=standard_ozone_ppmv(lay), land_fraction=profiles.land_fraction,
                    water_fraction=profiles.water_fraction, snow_fraction=profiles.snow_fraction,
                    ice_fraction=profiles.ice_fraction, skin_temperature_k=profiles.skin_temperature_k,
                    wind_speed_ms=profiles.wind_speed_ms, wind_direction_deg=profiles.wind_direction_deg,
                    surface_altitude_m=profiles.surface_altitude_m)


@dataclass
class EmulatorSpec:
    """What ``training.crtm_emulator`` declares."""

    sensor: str
    channels: tuple
    layers: int
    jacobian: str = "direct"
    grid: dict = field(default_factory=dict)

    @classmethod
    def from_manifest(cls, manifest) -> "EmulatorSpec":
        raw = (manifest.training or {}).get("crtm_emulator")
        if not isinstance(raw, dict) or raw.get("schema") != SCHEMA:
            raise EmulatorRefused(f"{manifest.path}: not a CRTM emulator (training.crtm_emulator.schema "
                                  f"must be {SCHEMA!r})")
        spec = cls(sensor=str(raw["sensor"]), channels=tuple(int(c) for c in raw["channels"]),
                   layers=int(raw["layers"]), jacobian=str(raw.get("jacobian", "direct")),
                   grid={k: raw[k] for k in ("ptop_hpa", "sigma_half", "sigma_full") if k in raw})
        if spec.jacobian != "direct":
            raise EmulatorRefused(f"{manifest.path}: jacobian = {spec.jacobian!r}; this woof runs \"direct\" only")
        want_in, want_out = field_specs(spec.layers, len(spec.channels))
        if list(manifest.inputs) != want_in or list(manifest.outputs) != want_out:
            raise EmulatorRefused(f"{manifest.path}: inputs/outputs are not the CRTM emulator's for "
                                  f"{spec.layers} layers and {len(spec.channels)} channels (woof.rtm.emulator.INPUTS/OUTPUTS)")
        return spec


def _backend(requested: str) -> str:
    if requested != "auto":
        return requested
    from woof.nn.models import default_backend

    name = default_backend()
    if name == "torch":
        try:
            import torch  # noqa: F401
        except ImportError:
            return "cupy"
    return name


class EmulatedOperator:
    """A CRTM emulator with :class:`~woof.rtm.crtm.ClearSkyOperator`'s interface.

    ``artefact`` is the model directory (or its manifest, or a loaded
    :class:`~woof.nn.manifest.ColumnModelManifest`).  ``crtm`` is the real
    operator for fallbacks and spot checks; when None, one is opened with
    ``sensors`` (default: the artefact's) the first time it is needed and
    closed by :meth:`close`.  ``backend`` is :func:`woof.nn.models.load_column_model`'s
    (``auto``: MLX on Metal, torch or else CuPy on CUDA, NumPy on the host).
    ``spot_fraction`` in [0, 1]; ``margin`` widens the trained range by that
    fraction of it; ``seed`` seeds the spot-check choice.  ``simulate`` with
    ``channels=None`` on the artefact's sensor emulates the artefact's
    channels only (callers in woof pass their channels explicitly)."""

    def __init__(self, artefact, *, crtm=None, sensors=None, backend: str = "auto",
                 spot_fraction: float = 0.01, margin: float = 0.0, seed: int = 0):
        refuse_in_exact_mode()
        from woof.nn.manifest import ColumnModelManifest, load_manifest
        from woof.nn.models import load_column_model

        if not (0.0 <= float(spot_fraction) <= 1.0):
            raise ValueError(f"spot_fraction must lie in [0, 1]; got {spot_fraction!r}")
        if not (0.0 <= float(margin) <= 1.0):
            raise ValueError(f"margin must lie in [0, 1]; got {margin!r}")
        self.manifest = artefact if isinstance(artefact, ColumnModelManifest) else load_manifest(artefact)
        self.spec = EmulatorSpec.from_manifest(self.manifest)
        self.model = load_column_model(self.manifest, backend=_backend(backend))
        self.backend = self.model.backend
        self._crtm = crtm
        self._owned = False
        self._sensors = list(sensors) if sensors else [self.spec.sensor]
        self.spot_fraction = float(spot_fraction)
        self.margin = float(margin)
        self._rng = np.random.default_rng(seed)
        self.seed = int(seed)
        self._counts = {"calls": 0, "columns": 0, "emulated": 0, "fallback_out_of_range": 0,
                        "fallback_not_emulated": 0, "spot_checked": 0}
        self._spot = {"bt": [], "bt_true": [], "kt": [], "kt_true": [], "kq": [], "kq_true": [], "kts": [],
                      "kts_true": []}
        self._seconds = {"emulator": 0.0, "crtm_not_emulated": 0.0, "crtm_fallback_and_spot_check": 0.0}

    # -- ClearSkyOperator's interface

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self) -> None:
        if self._owned and self._crtm is not None:
            self._crtm.close()
            self._crtm = None
            self._owned = False

    @property
    def sensors(self):
        return tuple(self._sensors)

    def _real(self):
        if self._crtm is None:
            from woof.rtm.crtm import ClearSkyOperator

            self._crtm = ClearSkyOperator(self._sensors)
            self._owned = True
        return self._crtm

    def channels(self, sensor: str) -> np.ndarray:
        """CRTM's channels for ``sensor`` (opens the real operator if needed)."""
        return self._real().channels(sensor)

    def simulate(self, sensor: str, profiles: Profiles, geometry, when, *, channels=None,
                 jacobian: bool = False) -> Simulation:
        refuse_in_exact_mode()
        n = profiles.count
        self._counts["calls"] += 1
        self._counts["columns"] += n
        wanted = list(self.spec.channels) if channels is None else [int(c) for c in channels]
        if (sensor != self.spec.sensor or profiles.layers != self.spec.layers
                or not set(wanted) <= set(self.spec.channels)):
            self._counts["fallback_not_emulated"] += n
            t = time.perf_counter()
            sim = self._real().simulate(sensor, profiles, geometry, when, channels=channels, jacobian=jacobian)
            self._seconds["crtm_not_emulated"] += time.perf_counter() - t
            return sim
        pick = [self.spec.channels.index(c) for c in wanted]
        nchan = len(self.spec.channels)
        nlay = profiles.layers
        zen = np.broadcast_to(np.asarray(geometry["sensor_zenith"], dtype=float), (n,))
        t = time.perf_counter()
        x = features(profiles, zen)
        from woof.nn.safety import out_of_range_columns

        bad = np.asarray(out_of_range_columns(x, self.manifest.input_min, self.manifest.input_max, self.margin))
        good = np.flatnonzero(~bad)
        bt = np.zeros((n, nchan))
        kt = np.zeros((n, nchan, nlay))
        kq = np.zeros((n, nchan, nlay))
        kts = np.zeros((n, nchan))
        if good.size:
            sub = profiles.subset(good)
            y = self.model(np.ascontiguousarray(x[:, good]))
            out = unpack(y, sub, nchan)
            bt[good], kt[good], kq[good], kts[good] = out["bt"], out["kt"], out["kq"], out["kts"]
        self._seconds["emulator"] += time.perf_counter() - t
        self._counts["emulated"] += int(good.size)
        bad_idx = np.flatnonzero(bad)
        spot = np.zeros(0, dtype=np.int64)
        if good.size and self.spot_fraction > 0:
            m = min(good.size, max(1, int(math.ceil(self.spot_fraction * good.size))))
            spot = np.sort(self._rng.choice(good, size=m, replace=False))
        if bad_idx.size or spot.size:
            # one CRTM call for the fallback and the spot check: its per-call cost dominates at these sizes
            both = np.concatenate([bad_idx, spot])
            t = time.perf_counter()
            sim = self._real().simulate(sensor, profiles.subset(both), _take(geometry, both, n), when,
                                        channels=list(self.spec.channels), jacobian=True)
            self._seconds["crtm_fallback_and_spot_check"] += time.perf_counter() - t
            nb = bad_idx.size
            if nb:
                self._counts["fallback_out_of_range"] += int(nb)
                bt[bad_idx], kt[bad_idx] = sim.brightness_temperature[:nb], sim.k_temperature[:nb]
                kq[bad_idx], kts[bad_idx] = sim.k_water_vapour[:nb], sim.k_skin_temperature[:nb]
            if spot.size:
                self._counts["spot_checked"] += int(spot.size)
                w = np.maximum(profiles.water_vapour_gkg[spot], W_FLOOR_GKG)[:, None, :]
                for key, mine, true in (("bt", bt[spot], sim.brightness_temperature[nb:]),
                                        ("kt", kt[spot], sim.k_temperature[nb:]),
                                        ("kq", kq[spot] * w, sim.k_water_vapour[nb:] * w),
                                        ("kts", kts[spot], sim.k_skin_temperature[nb:])):
                    self._spot[key].append(mine)
                    self._spot[key + "_true"].append(true)
        result = Simulation(sensor=sensor, channels=np.asarray(wanted, dtype=np.int32),
                            brightness_temperature=bt[:, pick])
        if jacobian:
            result.k_temperature = kt[:, pick]
            result.k_water_vapour = kq[:, pick]
            result.k_ozone = np.zeros_like(kt[:, pick])
            result.k_skin_temperature = kts[:, pick]
        return result

    # -- provenance

    def identity(self) -> dict:
        """What a recipe digests: the artefact's identity and the settings that change results."""
        return {**self.manifest.identity(), "sensor": self.spec.sensor, "channels": list(self.spec.channels),
                "layers": self.spec.layers, "margin": self.margin}

    def emulator_receipt(self) -> dict:
        """The receipt: the artefact, the counts (fallbacks included) and the spot check's errors."""
        from woof.nn import NOT_WRF_IDENTICAL

        spot = {"fraction": self.spot_fraction, "seed": self.seed, "columns": self._counts["spot_checked"]}
        if self._spot["bt"]:
            cat = {k: np.concatenate(v) for k, v in self._spot.items()}
            spot["channels"] = list(self.spec.channels)
            spot["tb"] = tb_errors(cat["bt"], cat["bt_true"])
            spot["k_temperature"] = k_errors(cat["kt"], cat["kt_true"])
            spot["k_water_vapour_lnw"] = k_errors(cat["kq"], cat["kq_true"])
            spot["k_skin_temperature_rel_rms"] = (
                np.sqrt(((cat["kts"] - cat["kts_true"]) ** 2).sum(axis=0)
                        / np.maximum((cat["kts_true"] ** 2).sum(axis=0), 1e-300)).tolist())
        return {"label": NOT_WRF_IDENTICAL.replace("neural-network column physics (woof.nn)",
                                                   "CRTM emulator (woof.rtm.emulator)"),
                "artefact": {**self.manifest.identity(), "path": str(self.manifest.path)},
                "sensor": self.spec.sensor, "channels": list(self.spec.channels), "layers": self.spec.layers,
                "backend": self.backend, "margin": self.margin, "counts": dict(self._counts),
                "seconds": {k: round(v, 6) for k, v in self._seconds.items()}, "spot_check": spot}


def _take(geometry, index, n):
    return {k: np.broadcast_to(np.asarray(v, dtype=float), (n,))[index] for k, v in geometry.items()}


def wrap(crtm, artefact, *, sensors=None, **options):
    """``crtm`` (None, an operator, or a list of them, one per 4D-Var outer loop) wrapped in
    :class:`EmulatedOperator` s sharing one artefact.  Returns ``(wrapped, operators)``."""
    if isinstance(crtm, (list, tuple)):
        ops = [EmulatedOperator(artefact, crtm=c, sensors=sensors, **options) for c in crtm]
        return type(crtm)(ops), ops
    op = EmulatedOperator(artefact, crtm=crtm, sensors=sensors, **options)
    return op, [op]
