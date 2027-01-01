"""IFS stochastically perturbed parametrizations (SPP), OpenIFS CY48R1.1: the perturbation table and law.

Transcribed from OpenIFS CY48R1.1 (Apache-2.0, ECMWF; licenses/LICENSE-OpenIFS-Apache-2.0.txt) ``spp_def_mod``
``DEFINE_SPP_IFS`` and ``spp_gen_mod`` ``UPDATE_MU_SPP_PERTN``.  Each perturbed parameter ``p`` is multiplied, column
by column, by ``exp(mu + xmag * psi)`` (callpar.F90's HSDT: ``PHSTD * EXP(MU + XMAG * PGP2DSPP)``), where ``psi``
is a random pattern of standard deviation ``sdev`` (1), decorrelation time ``tau`` (72 h) and correlation length
``xlcor`` (1000 km), independent per perturbation (its seed offset) unless it ``shares`` another's field; ``xmag``
is per surface type where two are given (land, ocean).  ``ln1`` (log-normal, ``idistr`` 1) sets
``mu = -(xmag sdev)^2 / 2``, so the factor's mean is 1; otherwise ``mu = 0`` (median 1).  ``idistr`` 0 rows
(CUDUDV, CUDUDVS) perturb additively in the IFS and are refused here by name until a consumer defines them.

This module is the law and the table only: which WOOF parameters take which row, the pattern generator and the
spread calibration the ensemble doors ask for are separate steps (docs in the module that consumes them).
``tests/test_ifs_spp_table.py`` holds the table and every ``mu`` to OpenIFS's own words
(tools/ifs_spp_oracle, tests/data/ifs_spp_oracle/define_spp_ifs.txt).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

#: DEFINE_SPP_IFS's pattern characteristics: decorrelation time (s), standard deviation, correlation length (m).
TAU_S = 259.2e3
SDEV = 1.0
XLCOR_M = 1000.0e3


@dataclass(frozen=True)
class SppParameter:
    label: str
    xmag: tuple[float, ...]
    ln1: bool = True
    idistr: int = 1
    seed_offsets: tuple[int, ...] = (0,)
    nrf: int = 1
    radgrid: bool = False
    shares: str | None = None

    @property
    def mu(self) -> tuple[float, ...]:
        """UPDATE_MU_SPP_PERTN: the Gaussian mean that makes a log-normal factor's mean 1 (``ln1``), else 0."""
        if self.ln1 and self.idistr == 1:
            return tuple(-0.5 * (x * SDEV) ** 2 for x in self.xmag)
        return tuple(0.0 for _ in self.xmag)


#: DEFINE_SPP_IFS, in its order.
IFS_SPP_PARAMETERS = (
    SppParameter('CFM', (0.78, 0.33), ln1=True, idistr=1, seed_offsets=(0,), nrf=1, radgrid=False, shares=None),
    SppParameter('CFM1', (0.65, 0.26), ln1=True, idistr=1, seed_offsets=(0,), nrf=0, radgrid=False, shares='CFM'),
    SppParameter('CFM2', (0.78, 0.33), ln1=False, idistr=1, seed_offsets=(0,), nrf=0, radgrid=False, shares='CFM'),
    SppParameter('CFM3', (0.78, 0.33), ln1=False, idistr=1, seed_offsets=(0,), nrf=0, radgrid=False, shares='CFM'),
    SppParameter('RKAP', (0.26,), ln1=False, idistr=1, seed_offsets=(1073774592,), nrf=1, radgrid=False, shares=None),
    SppParameter('RKAP1', (0.065,), ln1=True, idistr=1, seed_offsets=(0,), nrf=0, radgrid=False, shares='RKAP'),
    SppParameter('RKAP2', (0.26,), ln1=False, idistr=1, seed_offsets=(0,), nrf=0, radgrid=False, shares='RKAP'),
    SppParameter('RKAP3', (0.26,), ln1=False, idistr=1, seed_offsets=(0,), nrf=0, radgrid=False, shares='RKAP'),
    SppParameter('TOFDC', (0.78,), ln1=True, idistr=1, seed_offsets=(256,), nrf=1, radgrid=False, shares=None),
    SppParameter('HSDT', (0.52,), ln1=True, idistr=1, seed_offsets=(512,), nrf=1, radgrid=False, shares=None),
    SppParameter('VDEXC', (1.04,), ln1=True, idistr=1, seed_offsets=(1024,), nrf=1, radgrid=False, shares=None),
    SppParameter('ENTRORG', (0.39,), ln1=True, idistr=1, seed_offsets=(2048,), nrf=1, radgrid=False, shares=None),
    SppParameter('ENTSHALP', (0.39,), ln1=True, idistr=1, seed_offsets=(4096,), nrf=1, radgrid=False, shares=None),
    SppParameter('ENTSTPC1', (0.39,), ln1=True, idistr=1, seed_offsets=(1073745920,), nrf=1, radgrid=False, shares=None),
    SppParameter('DETRPEN', (0.39,), ln1=True, idistr=1, seed_offsets=(8192,), nrf=1, radgrid=False, shares=None),
    SppParameter('RPRCON', (0.52,), ln1=True, idistr=1, seed_offsets=(16384,), nrf=1, radgrid=False, shares=None),
    SppParameter('RTAU', (0.78,), ln1=True, idistr=1, seed_offsets=(32768,), nrf=1, radgrid=False, shares=None),
    SppParameter('CUDUDV', (0.122, 0.122), ln1=True, idistr=0, seed_offsets=(8388608,), nrf=1, radgrid=False, shares=None),
    SppParameter('CUDUDVS', (0.133, 0.133), ln1=True, idistr=0, seed_offsets=(16777216,), nrf=1, radgrid=False, shares=None),
    SppParameter('RAMID', (0.13,), ln1=True, idistr=1, seed_offsets=(65536,), nrf=1, radgrid=False, shares=None),
    SppParameter('RCLDIFF', (1.04,), ln1=True, idistr=1, seed_offsets=(131072,), nrf=1, radgrid=False, shares=None),
    SppParameter('RCLCRIT', (1.04, 1.04), ln1=True, idistr=1, seed_offsets=(262144,), nrf=1, radgrid=False, shares=None),
    SppParameter('RLCRITSNOW', (0.78,), ln1=True, idistr=1, seed_offsets=(524288,), nrf=1, radgrid=False, shares=None),
    SppParameter('RAINEVAP', (0.65,), ln1=True, idistr=1, seed_offsets=(1073741824,), nrf=1, radgrid=False, shares=None),
    SppParameter('SNOWSUBLIM', (0.65,), ln1=True, idistr=1, seed_offsets=(1073742080,), nrf=1, radgrid=False, shares=None),
    SppParameter('CLOUDINHOM', (0.3, 0.3), ln1=True, idistr=1, seed_offsets=(1073742848, 1073743872), nrf=2, radgrid=False, shares=None),
    SppParameter('QSATVERVEL', (0.39,), ln1=True, idistr=1, seed_offsets=(1073742336,), nrf=1, radgrid=False, shares=None),
    SppParameter('ZDECORR', (0.78,), ln1=True, idistr=1, seed_offsets=(1048576,), nrf=1, radgrid=True, shares=None),
    SppParameter('ZSIGQCW', (0.52,), ln1=True, idistr=1, seed_offsets=(2097152,), nrf=1, radgrid=True, shares=None),
    SppParameter('ZRADEFFL', (0.78,), ln1=True, idistr=1, seed_offsets=(4194304,), nrf=1, radgrid=True, shares=None),
    SppParameter('ZRADEFFI', (0.78,), ln1=True, idistr=1, seed_offsets=(0,), nrf=0, radgrid=True, shares='ZRADEFFL'),
    SppParameter('PHR', (0.044, 0.064, 0.064, 0.034), ln1=False, idistr=1, seed_offsets=(268435456, 536870912), nrf=2, radgrid=False, shares=None),
    SppParameter('ZHS_VDAERO', (1.04,), ln1=True, idistr=1, seed_offsets=(33554432,), nrf=1, radgrid=True, shares=None),
    SppParameter('DELTA_AERO', (0.78,), ln1=True, idistr=1, seed_offsets=(67108864,), nrf=1, radgrid=True, shares=None),
)
BY_LABEL = {p.label: p for p in IFS_SPP_PARAMETERS}


def factor(label: str, pattern, *, magnitude: int = 0, scale: float = 1.0, xp=np):
    """The multiplicative perturbation ``exp(mu + xmag * pattern)`` of parameter ``label`` (``magnitude``: which of
    its amplitudes, e.g. 0 land, 1 ocean).  Refused for the additive (``idistr`` 0) rows."""
    p = BY_LABEL.get(label)
    if p is None:
        raise ValueError(f"no IFS SPP parameter {label!r}; defined: {', '.join(BY_LABEL)}")
    if p.idistr != 1:
        raise ValueError(f"IFS SPP {label} is perturbed additively (idistr = {p.idistr}) in the IFS; no WOOF consumer "
                         "defines that form yet")
    if not 0 <= magnitude < len(p.xmag):
        raise ValueError(f"IFS SPP {label} has {len(p.xmag)} amplitude(s); asked for {magnitude}")
    if scale == 1.0:
        return xp.exp(p.mu[magnitude] + p.xmag[magnitude] * pattern)
    # ifs_spp_scale: every amplitude times ``scale``, the mean kept at 1 (ln1) as UPDATE_MU_SPP_PERTN keeps it
    xmag = scale * p.xmag[magnitude]
    mu = -0.5 * (xmag * SDEV) ** 2 if (p.ln1 and p.idistr == 1) else 0.0
    return xp.exp(mu + xmag * pattern)


#: WOOF consumers of the table so far (``RunConfig.ifs_spp``, comma-separated labels): HSDT on the IFS
#: orographic drag (ifs_gwd = 1, woof.core.ifs_gwd_route); ENTRORG, RPRCON and RTAU on New Tiedtke
#: (cu_physics = 16, the IFS-derived scheme: its organized entrainment 1.75e-3 in the test parcel and the ascent,
#: its conversion coefficient 1.4e-3 and its CAPE adjustment time, the IFS's own parameters).
CONSUMERS = ("HSDT", "ENTRORG", "RPRCON", "RTAU")
#: The New Tiedtke consumers and the kernel factor array each fills (woof.core.ntiedtke NT_SPP_FACTORS).
NTIEDTKE = {"ENTRORG": "spp_entrorg", "RPRCON": "spp_rprcon", "RTAU": "spp_rtau"}
#: The pattern is clipped at this many standard deviations (WOOF's spectral generator clips; the IFS's does not
#: say so in the definition): a factor of exp(3 * 0.52) at most for HSDT.
CUTOFF_SIGMA = 3.0


def labels(value: str) -> tuple[str, ...]:
    """``RunConfig.ifs_spp`` as labels ('' -> none), each refused by name unless a WOOF consumer takes it."""
    names = tuple(s.strip().upper() for s in str(value or "").split(",") if s.strip())
    for name in names:
        if name not in BY_LABEL:
            raise ValueError(f"ifs_spp names {name!r}, which is no IFS SPP parameter; defined: {', '.join(BY_LABEL)}")
        if name not in CONSUMERS:
            raise ValueError(f"ifs_spp = {name!r}: no WOOF scheme takes that IFS parameter yet; available: "
                             f"{', '.join(CONSUMERS)}")
    if len(set(names)) != len(names):
        raise ValueError(f"ifs_spp names a parameter twice: {value!r}")
    return names


def pattern_config():
    """The IFS pattern's statistics on WOOF's spectral AR(1) generator (woof.ensemble.stochastic): DEFINE_SPP_IFS's
    decorrelation time, standard deviation and correlation length.  The generator is WOOF's (the IFS uses its own
    spectral pattern generator); the statistics are the IFS's."""
    from woof.ensemble.stochastic import StochasticConfig
    return StochasticConfig(kind="ifs_spp", stddev=SDEV, cutoff_sigma=CUTOFF_SIGMA, lengthscale_m=XLCOR_M,
                            timescale_s=TAU_S)


class IfsSppPattern:
    """One perturbation's pattern for one run: stream 2**31 + its IFS seed offset, seeded by ``seed``.  Its first
    draw starts in the stationary state (the pattern's full variance), as the IFS starts a forecast, not from
    WRF's zero state, which with a 72 h decorrelation time would leave a short forecast unperturbed."""

    def __init__(self, label: str, shape_yx, *, dx: float, dy: float, dt: float, seed: int):
        from woof.ensemble.stochastic import WrfStochasticPattern
        p = BY_LABEL[label]
        self.label = label
        self.pattern = WrfStochasticPattern(pattern_config(), tuple(shape_yx), dx=dx, dy=dy, dt=dt,
                                            member_seed=int(seed), stream_id=(1 << 31) + int(p.seed_offsets[0]))
        self.step = -1

    def advance(self):
        """The next draw (float32 (ny, nx)): consecutive calls, one per consumer call."""
        import math
        pat = self.pattern
        if self.step < 0:
            # stationary start: the innovation of a first draw scaled to the stationary variance
            held = pat.amplitude
            pat.amplitude = held * (1.0 / math.sqrt(-math.expm1(-2.0 * pat.dt / pat.config.timescale_s)))
            try:
                field = pat.advance(0)
            finally:
                pat.amplitude = held
        else:
            field = pat.advance(self.step + 1)
        self.step += 1
        return field


class IfsSppFactors:
    """A run's New Tiedtke factors: one pattern per label, advanced once per cumulus call, land magnitudes
    (these labels have one).  ``factors(shape)`` returns {kernel array name: float32 (ny, nx)}."""

    def __init__(self, labels, *, dx: float, dt: float, seed: int, scale: float = 1.0):
        self.labels = tuple(name for name in labels if name in NTIEDTKE)
        self.dx, self.dt, self.seed, self.scale = float(dx), float(dt), int(seed), float(scale)
        self.patterns = {}

    def factors(self, shape):
        import cupy as cp
        out = {}
        for name in self.labels:
            pattern = self.patterns.get(name)
            if pattern is None:
                pattern = self.patterns[name] = IfsSppPattern(name, tuple(shape), dx=self.dx, dy=self.dx,
                                                              dt=self.dt, seed=self.seed)
            psi = pattern.advance()
            out[NTIEDTKE[name]] = cp.ascontiguousarray(factor(name, psi, scale=self.scale, xp=cp).astype(cp.float32))
        return out
