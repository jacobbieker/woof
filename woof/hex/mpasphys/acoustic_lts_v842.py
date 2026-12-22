"""``--local-timestep`` on the MPAS suite route: coarse columns on fewer, longer acoustic sub-steps (opt-in).

The rate classes, their kernels and the flux reflux are the WOOF-ArWen route's (``cuda_driver_lts``); this route's dycore
is the same driver, so they attach to it as they do there.  The physics and the transport keep the run's one time step.

The classes need RK3 with six acoustic sub-steps and no flux limiter, where this route's default is MPAS-A's RK2 with
monotonic transport; the flag selects that schedule unless the run names another, which is refused when the classes
cannot run on it.
"""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

#: What the rate ladder (1, 3) needs, as config_lts: the RK3 stage counts (1, 3, 6), and no flux limiter.
SCHEDULE = {"config_time_integration_order": 3, "config_number_of_sub_steps": 6, "config_monotonic": False}


def requested(arguments: Any) -> bool:
    return bool(getattr(arguments, "local_timestep", False))


def options(arguments: Any) -> SimpleNamespace:
    """The option's block of the dycore configuration, validated as there."""

    from ..config_lts import DEFAULT_LOCAL_TIMESTEP_RATES, _validate_local_timestep_block

    rates = getattr(arguments, "local_timestep_rates", None) or DEFAULT_LOCAL_TIMESTEP_RATES
    if isinstance(rates, str):
        try:
            rates = [int(rate) for rate in rates.split(",")]
        except ValueError:
            raise ValueError(f"--local-timestep-rates {rates!r} is not a comma-separated list of integers") from None
    block = SimpleNamespace(
        config_local_timestep=True, config_local_timestep_rates=tuple(rates),
        config_local_timestep_buffer_rings=int(getattr(arguments, "local_timestep_buffer_rings", None) or 1),
        config_local_timestep_safety_factor=1.0)
    _validate_local_timestep_block(block)
    return block


def door_refusal(arguments: Any, config: Any, *, library: bool) -> str | None:
    """The first thing the option cannot run with on this route, as a sentence; ``None`` when none."""

    if not requested(arguments):
        return None
    from ..fullstep_lts_admission import moving_launch_switches
    from ..turbo_controls import fwd_speed_enabled
    from .adaptive_v842 import TABLE_KEY

    lead = "--local-timestep on the MPAS suite route"
    table = getattr(config, "table_key", TABLE_KEY)
    if table != TABLE_KEY:
        return f"{lead} with the {table} physics table: its dycore was not run with acoustic rate classes"
    if library:
        return f"{lead} with a named native MPAS library: MPAS has no local time stepping to compare with"
    if getattr(arguments, "fullstep_local_timestep", False):
        return f"{lead} with --fullstep-local-timestep: the two class the cells for different schedules"
    if (getattr(arguments, "adaptive_timestep", None) or "off") != "off":
        return f"{lead} with --adaptive-timestep: the two are not run together"
    if getattr(arguments, "samehost_devices", None) is not None:
        return f"{lead} with --samehost-devices: the ranks exchange halos on one acoustic rate"
    if getattr(arguments, "hosts", None) is not None or os.environ.get("WOOF_HEX_HOSTS"):
        return f"{lead} with --hosts: the ranks exchange halos on one acoustic rate"
    moving = moving_launch_switches(os.environ)
    if moving:
        return f"{lead} with a moving region ({', '.join(moving)}): its segments run on the full-step classes"
    if getattr(arguments, "nudging", None) is not None or getattr(arguments, "obs_nudging", None) is not None:
        return f"{lead} with nudging, which runs on fixed-step hex runs"
    if fwd_speed_enabled():
        return f"{lead} with GPUWM_FWD_SPEED: the fast dycore calls the acoustic step directly, not by class"
    classing = getattr(arguments, "local_timestep_classing", None)
    if classing is not None and not Path(classing).is_file():
        return f"--local-timestep-classing {classing} is not a file"
    options(arguments)
    return None


def attach(arguments: Any, dycore: Any, *, execution: Any = None) -> Any:
    """Class the run's cells and bind the class launches to ``dycore``."""

    from ..cuda_driver_lts import attach_local_timestep
    from ..lts_v841 import classify_from_grid_file_with_rates

    if execution is not None:
        raise ValueError("--local-timestep on the MPAS suite route with a rank or cycling execution: it classes one "
                         "card's whole mesh")
    block, classing = options(arguments), None
    grid = str(getattr(arguments, "grid", None) or arguments.init)
    if getattr(arguments, "local_timestep_classing", None) is not None:
        classing = classify_from_grid_file_with_rates(
            grid, str(arguments.local_timestep_classing), rates=block.config_local_timestep_rates,
            buffer_rings=block.config_local_timestep_buffer_rings)
    return attach_local_timestep(dycore, grid_path=grid, classing=classing, options=block)
