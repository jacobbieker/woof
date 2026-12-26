"""Rain and ice falling through a partial-depth band's interface.

The band (:mod:`woof.core.partial_nest_run`) is the lower part of its
parent's column.  What the parent's microphysics drops through the interface
lands in the parent's levels below, where the band never sees it, and a
two-way band then overwrites those levels: a Thompson band under a supercell
lost 22% of the storm's rain that way.  With ``carry_fallout`` that water
enters the band's top level instead (on by default in correct mode for the pairs
:func:`refuse` admits, :func:`default_choice`; off in exact mode).

* The parent's fallout through full level ``k_top`` is what its fallout pass
  took out of the levels above (the schemes are column-wise), per species,
  with the layers' dry mass.  Kessler has no separate pass: only its rain
  falls, so the flux is what qv + qc + qr lost there.
  Thompson 28 and 38 and Morrison drop rain and ice through tendencies, so
  there it is what the pass took out of those.  The WSM and WDM schemes, Lin,
  Goddard and SBU-YLin drop them inside one column kernel, which sums the loss
  itself in a unit compiled for a parent with such a band only
  (``WSM6_FALL_LEVEL``, ``BAND_FALL_LEVEL``).  The band's own call may run a
  unit of its own too (``WSM6_OPEN_TOP``, ``BAND_OPEN_TOP``): WSM6's, WDM5's,
  WDM6's and WDM7's remap deletes what falls in the top two levels, and Lin,
  Goddard, SBU-YLin and Milbrandt-Yau never let the top level fall, which a
  column that reaches the model top never notices.
* The parent steps first, so the flux of its step is known before the band's
  steps over the same interval: each of the ``parent_time_step_ratio`` steps
  starts by adding an equal part.  A parent cell's flux enters its child cells
  uniformly, which conserves it (SINT would not).  Nothing is left at the end
  of the parent's step, so a checkpoint has nothing to store.
* Rain and ice numbers go with their mass.  Thompson 8's fallout launches also bound
  the mean size, which changes number without moving it, so the number flux is
  held between 1/4 and 1 of the mass flux times the number per mass at the
  interface: the limits for an exponential size distribution whose fall speed
  grows no faster than the diameter.
* Falling water carries no sensible heat in these schemes.  A band without
  the parent's ice (Kessler under Thompson) takes everything as rain, and its
  top level gives up the heat of fusion.

The cells of the band's outermost ring run no microphysics (WRF's clipped
tiles) and take their values from the lateral frame: nothing enters there.
"""

from __future__ import annotations

import numpy as np

from woof.core.constants import CP, P0, RCP, RVOVRD
from woof.core.partial_nest import PartialNestRefused, two_way_kept_ice_note
from woof.core.state import DTYPE

#: The parent-state attribute the microphysics adapters read.
ATTR = "_mp_fall_through"

#: Species that fall, per scheme that can be measured, and their numbers.
_ALL = ("qc", "qi", "qs", "qg", "qr")
FALLING = {1: ("qr",), 2: ("qr", "qs", "qg", "qi"), 13: ("qr", "qs", "qi"),
           7: ("qr", "qs", "qg", "qh", "qi"), 97: ("qr", "qs", "qg", "qi"), 3: ("qr", "qc"), 4: ("qr", "qs", "qi"), 14: ("qr", "qs", "qi"),
           6: ("qr", "qs", "qg", "qi"), 16: ("qr", "qs", "qg", "qi"),
           24: ("qr", "qs", "qg", "qh", "qi"), 26: ("qr", "qs", "qg", "qh", "qi"),
           8: _ALL, 10: _ALL, 28: _ALL, 38: _ALL,
           9: ("qi", "qs", "qg", "qh", "qr"), 18: _ALL + ("qh",),
           **{mp: ("qc", "qi", "qr") for mp in (50, 51, 53)}, 52: ("qc", "qi", "qi2", "qr")}
#: Morrison's droplet number is a constant of the scheme and does not fall.
NUMBER_OF = {**{mp: {} for mp in (1, 2, 3, 4, 6, 7, 13, 24, 97)}, **{mp: {"qr": "nr"} for mp in (14, 16, 26)},
             8: {"qi": "ni", "qr": "nr"},
             10: {"qi": "ni", "qs": "ns", "qg": "ng", "qr": "nr"},
             28: {"qc": "nc", "qi": "ni", "qr": "nr"},
             38: {"qc": "nc", "qi": "ni", "qg": "ng", "qr": "nr"},
             9: {"qi": "ni", "qs": "ns", "qg": "ng", "qh": "nh", "qr": "nr"},
             18: {"qc": "qndrop", "qi": "qni", "qs": "qns", "qg": "qng", "qh": "qnh", "qr": "qnr"},
             50: {"qi": "ni", "qr": "nr"},
             **{mp: {"qc": "nc", "qi": "ni", "qr": "nr"} for mp in (51, 53)},
             52: {"qc": "nc", "qi": "ni", "qi2": "ni2", "qr": "nr"}}
#: What else is carried by the falling mass: graupel and hail volume; P3's rime
#: mass and volume, and its sixth moment, which falls faster than the mass.
CARRIED = {38: ("qvolg",), 18: ("qvolg", "qvolh"), 50: ("qir", "qib"), 51: ("qir", "qib"),
           52: ("qir", "qib", "qir2", "qib2"), 53: ("qir", "qib", "qzi")}
#: Schemes whose fallout pass holds numbers and volumes per m3.
PER_VOLUME = (9, 18)


def fields_of(mp: int) -> tuple:
    """What falls in scheme ``mp``: masses, numbers and the graupel volume."""
    return FALLING[mp] + tuple(NUMBER_OF[mp].values()) + CARRIED.get(mp, ())


#: Schemes whose own column kernel sums the fallout, in :func:`fields_of`'s order.
INLINE = (2, 3, 4, 6, 7, 13, 14, 16, 24, 26, 97)
#: Carried when the key is set, and not by default: a storm's water budget does
#: not close with them.
NOT_BY_DEFAULT = (3, 4, 9, 13, 14, 18, 50, 51, 52, 53)
#: Measured and taken, and refused all the same, with the reason.
UNSTABLE = {
    9: ("Milbrandt-Yau's hail and graupel can grow without limit at the band's top: a two-way "
        "test supercell stopped after 18 minutes with 1.2 kg of hail per kg of air"),
}
#: The parent-state attribute that holds that kernel's arrays.
INLINE_ATTR = "_mp_fall_inline"
#: Set on a band's state: its scheme must keep, and drop, what is in its top levels.
OPEN_TOP_ATTR = "_mp_fall_open_top"

#: Measured without the fallout, as a share of the rain at the ground: a 2 h
#: supercell and a second storm (two-way, 1 km / 333 m, interface at 8.6 km).
LOST_IN_STORMS = {
    3: ("WSM3", "9% and 355%"), 4: ("WSM5", "6% and 191%"), 6: ("WSM6", "77% and 185%"),
    14: ("WDM5", "a gain of 16% and a loss of 1052%"),
    16: ("WDM6", "19% and 196%"), 24: ("WSM7", "24% and 61%"), 26: ("WDM7", "23% and 111%"),
    2: ("Lin", "29% and 67%"), 7: ("Goddard", "29% and 82%"), 97: ("Goddard (97)", "20% and 188%"),
    9: ("Milbrandt-Yau", "a gain of 16% and a loss of 78%"), 13: ("SBU-YLin", "13% and 297%"),
    18: ("NSSL two-moment", "14% and 46%"),
    50: ("P3", "11% and 155%"), 51: ("P3", "9% and 150%"), 52: ("P3", "27% and 109%"),
    53: ("P3", "14% and 199%")}

_TWO_LEVELS = ("carry_fallout with mp_physics {}: two bands with different k_top share columns "
               "of one parent, and its kernel measures at one level per column")

_FROZEN = ("qi", "qs", "qg")
#: Thompson's heat of fusion, lsub - lvap0 (J/kg).
LFUS = 2.834e6 - 2.5e6


def refuse(pcfg, ccfg) -> None:
    """Refuse, by name, a pair whose fallout is not measured or not taken."""
    pair = (int(pcfg.mp_physics), int(ccfg.mp_physics))
    if pair != (8, 1) and (pair[0] != pair[1] or pair[0] not in FALLING):
        raise PartialNestRefused(
            f"carry_fallout with mp_physics {pair[1]} in the band under {pair[0]}: "
            "carried for Thompson (8, 28, 38), Morrison (10), NSSL (18), P3 (50 to 53), "
            "WSM (3, 4, 6, 24), WDM (14, 16, 26), Lin (2), Goddard (7, 97), SBU-YLin (13) or Kessler (1) in both, and for Kessler under Thompson (8)")
    if pair[0] in UNSTABLE:
        raise PartialNestRefused(f"carry_fallout with mp_physics {pair[0]}: {UNSTABLE[pair[0]]}.  "
                                 "Leave the key out, or use a full-depth nest")
    if pair[0] in (28, 38) and getattr(pcfg, "thompson_version", "wrf_461") == "wrf_39_noaa":
        raise PartialNestRefused(
            "carry_fallout with thompson_version = 'wrf_39_noaa' and mp_physics 28: its "
            "rain and ice fall in place and are not measured")
    if pair[0] in (50, 51, 52, 53) and getattr(pcfg, "p3_backend", "cuda") == "reference":
        raise PartialNestRefused(
            "carry_fallout with p3_backend = 'reference': the host path's fallout is not measured")
    if (pair[0] == 26 and getattr(pcfg, "wdm7_version", None) == "wrf_481"
            and getattr(pcfg, "wdm7_rain_fall_conserves_water", True) is not True):
        raise PartialNestRefused(
            "carry_fallout with wdm7_rain_fall_conserves_water = false: WRF 4.8.1's WDM7 "
            "destroys rain as it falls, and the band would get it as fallout")
    if pair[0] == 8:
        from woof.thompson_generations import CLASSIC_GENERATIONS
        version = getattr(pcfg, "thompson_version", "wrf_461")
        if CLASSIC_GENERATIONS[version].backend == "column":
            raise PartialNestRefused(
                f"carry_fallout with thompson_version = {version!r}: its fallout is "
                "inside one generated kernel and is not measured")


def _shares_columns(band, other) -> bool:
    """Whether two bands of one parent lie over a common parent column."""
    def span(b, start, n):
        first = int(getattr(b, start))
        return first, first + int(getattr(b, n)) // int(b.parent_grid_ratio)
    return all(max(a[0], b[0]) < min(a[1], b[1]) for a, b in (
        (span(band, s, n), span(other, s, n))
        for s, n in (("i_parent_start", "nx"), ("j_parent_start", "ny"))))


def default_choice(band, pcfg, ccfg, siblings=()):
    """``(on, note)`` for a configured band that does not set the key: on in
    correct mode where the pair is carried; ``note`` says that the water is
    lost where it is not, or is ``None``.  ``siblings``: the parent's other
    bands so far."""
    from woof import correct_mode
    from woof.quirk_corrections import CORRECTIONS
    # woof_quirk_corrections = 'none' reaches a run as its keys, all off.
    corrected = any(getattr(ccfg, c.key) == c.corrected
                    for c in CORRECTIONS if c.route == "wrf")
    if (correct_mode.STRICT or correct_mode.exact_run() or not corrected
            or not getattr(pcfg, "moist", False) or not int(pcfg.mp_physics)):
        return False, None
    pair = (int(pcfg.mp_physics), int(ccfg.mp_physics))
    two_way = bool(int(band.feedback)) and "t" in tuple(band.feedback_fields)
    why = None
    if pair == (8, 1) and two_way and not getattr(ccfg, "nest_keeps_parent_ice", False):
        # The parent's own ice would stay below as well (two_way_kept_ice_note).
        why = "carry_fallout is off with nest_keeps_parent_ice = false"
    try:
        refuse(pcfg, ccfg)
    except PartialNestRefused as error:
        why = str(error)
    if pair[0] in UNSTABLE and pair[0] == pair[1]:
        why = f"carry_fallout is refused with mp_physics {pair[0]}: {UNSTABLE[pair[0]]}"
    if why is None and pair[0] in NOT_BY_DEFAULT:
        why = (f"carry_fallout is not on by default with mp_physics {pair[0]}; "
               "carry_fallout = true turns it on")
    if why is None and pair[0] in INLINE and any(
            other.carry_fallout and int(other.k_top) != int(band.k_top)
            and _shares_columns(band, other) for other in siblings):
        why = _TWO_LEVELS.format(pair[0])
    if why is not None:
        return False, (
            f"rain and ice that fall through the top of this partial-depth band are lost "
            f"to it ({why})."
            + (" The band's feedback removes that water from the parent too"
               + _measured_loss(pair[1]) + "." if two_way else "")
            + " A full-depth nest (no partial_nest table) does not lose it.")
    return True, None


def _measured_loss(mp) -> str:
    name, share = LOST_IN_STORMS.get(mp, LOST_IN_STORMS[6])
    unmeasured = "" if mp in LOST_IN_STORMS else f"; not measured for mp_physics {mp}"
    return f" ({name}: {share} of the rain in two test storms{unmeasured})"


def keep_checkpoint_fallout(experiment, restart):
    """The experiment a resume runs: each band keeps the ``carry_fallout`` its
    checkpoint was written with (a checkpoint without the key ran without it).
    A configuration that sets the other value itself is refused."""
    if restart is None or not any(dc.partial_nest is not None for dc in experiment.domains):
        return experiment
    from dataclasses import replace
    from pathlib import Path

    from woof.io.restart import read_restart_header
    try:
        parts = read_restart_header(Path(restart))["experiment_fingerprint_components"]
        # A sealed-extension leg stores its experiment under another name.
        identity = parts.get("experiment_identity") or parts["experiment"]
        stored = {int(d["grid_id"]): d["partial_nest"] for d in identity["domains"]
                  if d.get("partial_nest") is not None}
    except (OSError, ValueError, KeyError, TypeError):
        # The restart guard reads the same file and names what is wrong.
        return experiment
    domains = []
    for dc in experiment.domains:
        band, was = dc.partial_nest, stored.get(int(dc.grid_id))
        if band is not None and was is not None:
            kept = bool(was.get("carry_fallout", False))
            if kept and int(dc.run.mp_physics) in UNSTABLE:
                raise PartialNestRefused(
                    f"domain grid_id = {dc.grid_id}: {restart} was written with carry_fallout = true, "
                    f"which is now refused with mp_physics {int(dc.run.mp_physics)}: "
                    f"{UNSTABLE[int(dc.run.mp_physics)]}.  It cannot be resumed; start a new forecast")
            if kept != bool(band.carry_fallout):
                said = (f"domain grid_id = {dc.grid_id}: {restart} was written with "
                        f"carry_fallout = {str(kept).lower()}")
                if band.fallout_set:
                    raise PartialNestRefused(
                        f"{said} and this configuration sets carry_fallout = "
                        f"{str(bool(band.carry_fallout)).lower()}; set the checkpoint's "
                        "value, leave the key out, or start a new forecast")
                from woof.explain import warn
                warn(f"{said} and the resumed run keeps it.")
                dc = replace(dc, partial_nest=replace(band, carry_fallout=kept))
                parent = next(d for d in experiment.domains if d.grid_id == dc.parent_id)
                # The loader asked this of the other setting.
                note = two_way_kept_ice_note(dc.partial_nest, parent.run, dc.run)
                if note is not None and experiment.feedback:
                    warn(f"domain grid_id = {dc.grid_id}: {'; '.join(note)}")
        domains.append(dc)
    return replace(experiment, domains=tuple(domains))


class FallThrough:
    """One band's interface fallout: measured in the parent's microphysics,
    given to the band's top level."""

    def __init__(self, nest):
        import cupy as cp
        refuse(nest.pcfg, nest.ccfg)
        band, k = nest.band, nest.k
        r = int(band.parent_grid_ratio)
        self.nest, self.ratio = nest, int(band.parent_time_step_ratio)
        j0, i0 = band.j_parent_start - 1, band.i_parent_start - 1
        self.window = (slice(k, None), slice(j0, j0 + band.ny // r),
                       slice(i0, i0 + band.nx // r))
        self.kessler = int(nest.pcfg.mp_physics) == 1
        mp = int(nest.pcfg.mp_physics)
        self.falling, self.numbers = FALLING[mp], NUMBER_OF[mp]
        self.carried = CARRIED.get(mp, ())
        #: What is saved ahead of the pass.
        self.fields = (() if mp in INLINE else
                       ("qv", "qc", "qr") if self.kessler else fields_of(mp))
        shape = (nest.pcfg.nz - k, band.ny // r, band.nx // r)
        self.saved = cp.zeros((len(self.fields),) + shape, dtype=DTYPE)
        #: Pa kg/kg (numbers: Pa /kg) per parent step, on the parent's cells.
        self.flux = {n: cp.zeros(shape[1:], dtype=DTYPE)
                     for n in fields_of(mp)}
        #: Child steps that still take their part: none on a parent step whose
        #: scheme did not run (a multirate run).
        self.left = 0
        # The levels above a pure-pressure interface have a constant dry mass.
        c2h, dnw = (np.asarray(cp.asnumpy(v)) for v in (nest.parent.c2h, nest.parent.dnw))
        self.mass = cp.asarray((c2h * np.abs(dnw))[k:nest.pcfg.nz, None, None], dtype=DTYPE)

        #: The footprint's columns in the parent's flat (ny*nx) order.
        jj, ii = np.arange(int(nest.pcfg.ny)), np.arange(int(nest.pcfg.nx))
        self.columns = (jj[self.window[1]][:, None] * int(nest.pcfg.nx)
                        + ii[self.window[2]][None, :]).ravel()
        self._picked = {}

    def _pick(self, col0, count):
        """The footprint's columns among ``col0 .. col0 + count``: their place
        in that run of columns and in the footprint, or ``None``."""
        import cupy as cp
        if (col0, count) not in self._picked:
            at = np.flatnonzero((self.columns >= col0) & (self.columns < col0 + count))
            self._picked[col0, count] = None if at.size == 0 else (
                cp.asarray(self.columns[at] - col0), cp.asarray(at))
        return self._picked[col0, count]

    def _tendency(self, plane, src):
        return plane.reshape(self.nest.pcfg.nz, -1)[self.nest.k:][:, src]

    def before_tendencies(self, planes, col0) -> None:
        """Save the pass's tendencies (``name -> (nz, columns)``), for schemes
        whose fallout adds to a tendency applied later."""
        count = next(iter(planes.values())).size // self.nest.pcfg.nz
        pick = self._pick(col0, count)
        if pick is None:
            return
        src, at = pick
        nz = self.saved.shape[1]
        for name, plane in planes.items():
            row = self.saved[self.fields.index(name)].reshape(nz, -1)
            row[:, at] = self._tendency(plane, src)

    def after_tendencies(self, planes, col0, dt, active=None) -> None:
        """The flux of those tendencies over ``dt``; ``active``: the columns
        (flat, the parent's) whose planes the scheme wrote."""
        import cupy as cp
        count = next(iter(planes.values())).size // self.nest.pcfg.nz
        pick = self._pick(col0, count)
        if pick is None:
            return
        self.left = self.ratio
        src, at = pick
        nz, zero = self.saved.shape[1], DTYPE(0.0)
        for name, plane in planes.items():
            was = self.saved[self.fields.index(name)].reshape(nz, -1)[:, at]
            weight = self.mass[:, :, 0]
            if name == "qvolg":
                # Its fallout has no 1/rho (thompson_aerosol_sed.cu): what adds
                # up over the levels is dz, taken at the interface's density.
                alt = self._tendency(self.nest.parent.alt, src + col0)
                weight = weight * alt / alt[0]
            lost = (weight * (was - self._tendency(plane, src))).sum(axis=0)
            if active is not None:
                lost = cp.where(active.reshape(-1)[src + col0] != 0, lost, zero)
            self.flux[name].reshape(-1)[at] = cp.maximum(lost * DTYPE(dt), zero)

    def after_inline(self, fell) -> None:
        """The flux from the kernel's sums, ``(species, ny, nx)``."""
        import cupy as cp
        self.left = self.ratio
        for name, plane in zip(self.flux, fell):
            self.flux[name][...] = cp.maximum(plane[self.window[1:]], DTYPE(0.0))

    def before(self, planes=None) -> None:
        """``planes``: the pass's own arrays by name, else the parent's."""
        for n, name in enumerate(self.fields):
            self.saved[n] = self._now(planes, name)

    def _now(self, planes, name):
        return (getattr(self.nest.parent, name) if planes is None else planes[name])[self.window]

    def _lost(self, name, planes=None, weight=None):
        weight = self.mass if weight is None else weight
        return (weight * (self.saved[self.fields.index(name)] - self._now(planes, name))).sum(axis=0)

    def after(self, planes=None) -> None:
        import cupy as cp
        parent, zero = self.nest.parent, DTYPE(0.0)
        self.left = self.ratio
        if self.kessler:
            lost = self._lost("qv") + self._lost("qc") + self._lost("qr")
            # Round-off of a column whose interface holds no rain is no flux.
            here = cp.maximum(self.saved[2, 0], parent.qr[self.window][0]) > zero
            self.flux["qr"][...] = cp.maximum(cp.where(here, lost, zero), zero)
            return
        weight, per_volume = self.mass, int(self.nest.pcfg.mp_physics) in PER_VOLUME
        if per_volume:                                        # per m3 to per kg
            weight = weight * parent.alt[self.window]
        for name in self.falling:
            lost = self._lost(name, planes)
            if per_volume:
                # Milbrandt-Yau divides by the next level's depth, so a little
                # is lost between levels: no flux where the interface has none.
                here = self.saved[self.fields.index(name), 0] + self._now(planes, name)[0]
                lost = cp.where(here > zero, lost, zero)
            self.flux[name][...] = cp.maximum(lost, zero)
        for name in self.carried:
            self.flux[name][...] = cp.maximum(self._lost(name, planes, weight), zero)
        for name, number in self.numbers.items():
            q = self.saved[self.fields.index(name), 0] + self._now(planes, name)[0]
            n = self.saved[self.fields.index(number), 0] + self._now(planes, number)[0]
            if weight is not self.mass:
                n = n * parent.alt[self.window][0]
            top = self.flux[name] * cp.where(q > zero, n / cp.maximum(q, DTYPE(1e-20)), zero)
            self.flux[number][...] = cp.minimum(
                cp.maximum(self._lost(number, planes, weight), DTYPE(0.25) * top), top)

    def enter(self) -> None:
        """Add one child step's part to the band's top level."""
        if self.left == 0:
            return
        self.left -= 1
        import cupy as cp
        nest = self.nest
        c, r, top = nest.child, int(nest.band.parent_grid_ratio), nest.k - 1
        ring = max(int(nest.ccfg.spec_zone), 1)
        inner = (slice(ring, nest.ccfg.ny - ring), slice(ring, nest.ccfg.nx - ring))
        at = (top,) + inner
        mass = (c.c1h[top] * (c.mub2d + c.mup) + c.c2h[top]) * cp.abs(c.dnw[top])
        share = (DTYPE(1.0 / self.ratio) / mass)[inner]

        def part(name):
            return cp.repeat(cp.repeat(self.flux[name], r, axis=0), r, axis=1)[inner] * share

        if int(nest.ccfg.mp_physics) == int(nest.pcfg.mp_physics):
            # P3's state holds (N Z)**0.5; what fell is Z (module_mp_p3.F:826-838).
            sixth = None
            if "qzi" in self.flux:
                sixth = part("qzi") + cp.where(
                    c.ni[at] > DTYPE(0.0), c.qzi[at] ** 2 / cp.maximum(c.ni[at], DTYPE(1e-14)), DTYPE(0.0))
            for name in self.flux:
                if name != "qzi":
                    getattr(c, name)[at] += part(name)
            if sixth is not None:
                c.qzi[at] = cp.sqrt(sixth * c.ni[at])
            return
        frozen = sum(part(name) for name in _FROZEN)
        c.qr[at] += part("qr") + part("qc") + frozen
        # d(theta) = -LFUS/(cp*exner) per kg of ice; theta_m carries 1 + rvovrd*qv.
        cooling = DTYPE(LFUS / CP) * frozen / (c.p[at] / DTYPE(P0)) ** DTYPE(RCP)
        if getattr(c, "use_theta_m", 0):
            cooling = cooling * (DTYPE(1.0) + DTYPE(RVOVRD) * c.qv[at])
        c.thp[at] -= cooling
        from woof.core.diagnostics import update_diagnostics
        update_diagnostics(c, nest.ccfg.hypsometric_opt)


def before(state, planes=None) -> None:
    """The adapters' call ahead of a parent's fallout pass; ``planes``: the
    arrays it works on, by name, where they are not the state's own."""
    for fall in getattr(state, ATTR, ()):
        fall.before(planes)


def after(state, planes=None) -> None:
    """The adapters' call behind it."""
    for fall in getattr(state, ATTR, ()):
        fall.after(planes)


def before_tendencies(state, planes, col0=0) -> None:
    """:func:`before` for a fallout pass that adds to tendencies."""
    for fall in getattr(state, ATTR, ()) if planes else ():
        fall.before_tendencies(planes, col0)


def after_tendencies(state, planes, dt, col0=0, active=None) -> None:
    """The call behind :func:`before_tendencies`."""
    for fall in getattr(state, ATTR, ()) if planes else ():
        fall.after_tendencies(planes, col0, dt, active)


def inline_arrays(state):
    """The arrays a scheme of :data:`INLINE` measures with, or ``None``: each
    column's lowest level, the layers' dry mass (Pa) and the sums."""
    return getattr(state, INLINE_ATTR, None)


def band_arguments(state) -> dict:
    """``fallout`` and ``open_top`` for a launcher of :data:`INLINE`."""
    return {"fallout": inline_arrays(state), "open_top": getattr(state, OPEN_TOP_ATTR, False)}


def after_inline(state) -> None:
    """The adapters' call behind a scheme of :data:`INLINE`."""
    arrays = inline_arrays(state)
    if arrays is not None:
        for fall in getattr(state, ATTR, ()):
            fall.after_inline(arrays[2])


def _bind_inline(nest, fall) -> None:
    import cupy as cp
    parent, cfg = nest.parent, nest.pcfg
    nz, ny, nx = int(cfg.nz), int(cfg.ny), int(cfg.nx)
    if inline_arrays(parent) is None:
        c2h, dnw = (np.asarray(cp.asnumpy(v)) for v in (parent.c2h, parent.dnw))
        setattr(parent, INLINE_ATTR, (
            cp.full((ny, nx), nz, dtype=cp.int32),
            cp.asarray((c2h * np.abs(dnw))[:nz], dtype=DTYPE),
            cp.zeros((len(fall.flux), ny, nx), dtype=DTYPE)))
    level = inline_arrays(parent)[0]
    under = cp.asnumpy(level[fall.window[1:]])
    if ((under != nz) & (under != nest.k)).any():
        raise PartialNestRefused(
            _TWO_LEVELS.format(int(cfg.mp_physics))
            + "; set carry_fallout = false on one of them")
    level[fall.window[1:]] = nest.k


def attach(nest) -> FallThrough:
    """Measure ``nest``'s fallout in its parent's microphysics from now on."""
    fall = FallThrough(nest)
    if int(nest.pcfg.mp_physics) in INLINE:
        _bind_inline(nest, fall)
    setattr(nest.child, OPEN_TOP_ATTR, True)
    setattr(nest.parent, ATTR, getattr(nest.parent, ATTR, ()) + (fall,))
    return fall
