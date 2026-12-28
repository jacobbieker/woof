"""Whether this process compiles and runs the repairs of WRF's and MPAS's physics: decided by the physics mode.

Upstream switches many of its repairs (the table ``_FAST_FIX_DEFINES`` of woof.core.kernels, the closed Thompson
limiter, the start and boundary repairs) by the numerics mode alone, so ``physics.mode = "exact"`` under fast
numerics ran them.  Exact mode promises WRF's words, so here

* exact mode never takes a repair, under fast and under strict numerics;
* correct mode takes them under fast numerics;
* correct mode under strict numerics keeps the original words, as upstream does.  The fork's own corrections, which
  are keys of the run configuration, still apply there.

A choice of *how* to calculate (fused forms, fast functions, compiler options) is not a repair and stays with
woof.numerics.

A kernel is compiled for the whole process, and the unit's text does not know the configuration, so the mode is a
state of the process.  There is one marker of it, :data:`woof.correct_mode.EXACT_RUN_ENV`, which child processes
inherit; the run-configuration battery and the hex forecast door set it (``mark_exact_run``).  :func:`running` holds
it for one forecast, so that a default configuration checked on the way cannot switch an exact forecast's repairs on.
"""

from __future__ import annotations

import contextlib
import functools

from woof.correct_mode import EXACT_RUN_ENV as ENV, PHYSICS_MODES as MODES, exact_run, held_mode, hold_mode, mark_exact_run


def _checked(mode: str) -> str:
    word = str(mode).strip().lower()
    if word not in MODES:
        raise ValueError(f"physics mode {mode!r} is not one of {', '.join(MODES)}")
    return word


def process_mode() -> str:
    """The physics mode of this process: ``exact`` in a WRF-exact process whatever else is set, or once a run named
    it, else ``correct``."""

    from woof.core import regional_speed

    return "exact" if regional_speed.wrf_exact_requested() or exact_run() else "correct"


def repairs_on() -> bool:
    """True where a repair may be compiled or applied (the rule above)."""

    from woof.numerics import is_strict

    return process_mode() != "exact" and not is_strict()


#: Units of :data:`woof.core.kernels._REPAIRED_UNITS` by the start of their name, and what a user calls them.
_NAMES = (("thompson", "Thompson microphysics"), ("morrison", "Morrison microphysics"), ("milbrandt", "Milbrandt-Yau microphysics"),
          ("nssl2", "NSSL microphysics"), ("fast_sbm", "spectral-bin microphysics"), ("cammgmp", "CAM microphysics"),
          ("fer_hires", "Ferrier microphysics"), ("etanew", "Ferrier microphysics"), ("gsfcgce", "Goddard microphysics"),
          ("ishmael", "ISHMAEL microphysics"), ("sbu_ylin", "Stony Brook microphysics"), ("rcon", "RCON microphysics"),
          ("mynn_surface", "MYNN surface layer"), ("mynn", "MYNN boundary layer"), ("temf", "TEMF surface layer"),
          ("noah", "Noah land surface"), ("ruc", "RUC land surface"), ("deng", "Deng shallow convection"),
          ("kf", "Kain-Fritsch cumulus"), ("mskf", "multi-scale Kain-Fritsch cumulus"),
          ("lbc_state", ""))     # a nest's edge, which no continued run of an older build has


def changed_schemes(cfg) -> list[str]:
    """The schemes of ``cfg`` whose kernels carry a repair without a setting: a forecast that goes on from the checkpoint
    of a build before 1.2.13 takes them in their new form."""

    if not repairs_on():
        return []
    from woof.core.kernels import _REPAIRED_UNITS
    from woof.core.preflight import physics_kernel_modules
    from woof.kernel_prewarm import single_domain_experiment

    units = sorted(_REPAIRED_UNITS.intersection(physics_kernel_modules(single_domain_experiment(cfg))))
    names = [next((name for start, name in _NAMES if unit.startswith(start)), unit.split("_")[0].upper() + " microphysics")
             for unit in units]
    return list(dict.fromkeys(filter(None, names)))


def changed_line(cfg) -> str:
    """:func:`changed_schemes` as the sentence a continued forecast prints, or an empty text."""

    if exact_words():
        from woof.boundary_fields import vapour_only_ring
        return ("In exact mode its edges now take water vapour alone from the boundary files, as wrf.exe does: cloud and rain "
                "the files hold no longer enter there.") if vapour_only_ring(cfg) else ""
    names = changed_schemes(cfg)
    return (f"It goes on with 1.2.13's {', '.join(names)}: repairs without a setting of their own, so showers may fall "
            "elsewhere than in the run that wrote it.") if names else ""


def exact_words() -> bool:
    """True where the reference's own words are asked for: for the repairs that strict numerics keeps on."""

    return process_mode() == "exact"


def bind(mode: str) -> None:
    """Set the process's mode where a model is built.  Refused inside a forecast of the other mode."""

    word = _checked(mode)
    held = held_mode()
    if held is not None and held != word:
        raise RuntimeError(f"a forecast in physics mode {held!r} is running in this process, and one in {word!r} "
                           "cannot start beside it: the kernels are compiled for the whole process. Run it in its own.")
    mark_exact_run(word)


def environment(mode: str) -> dict[str, str]:
    """What a child process of a run in ``mode`` is given."""

    return {ENV: "1"} if _checked(mode) == "exact" else {}


@contextlib.contextmanager
def running(mode: str):
    """Hold ``mode`` for the length of one forecast, and put back what was set before."""

    before = exact_run()
    bind(mode)
    try:
        with hold_mode(_checked(mode)):
            yield
    finally:
        if held_mode() is None:
            mark_exact_run("exact" if before else "correct")


def of_the_run(forecast):
    """``forecast(inputs, ...)`` with the physics mode of ``inputs.experiment`` held (:func:`running`)."""

    @functools.wraps(forecast)
    def held(inputs, *args, **kwargs):
        from woof.correct_mode import resolution_of

        with running(resolution_of(inputs.experiment.root.run).mode):
            return forecast(inputs, *args, **kwargs)

    return held
