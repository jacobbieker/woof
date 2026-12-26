"""ML-DA analysis-ensemble member construction as a public callable (opt-in; numpy and pandas only).

The pieces ``woof fetch --source earth2-aida`` (or ``earth2-healda-v2``) with ``--member``, ``--da-obs-thin``,
``--da-obs-perturb``, ``--da-background-members`` and ``--da-inflate`` use, without the Earth2Studio runtime:
:func:`plan` (SeedSequence member seeds), :func:`member_observations` (the keyed obs_thin / obs_perturb streams),
:func:`aida_background_member` (IFS ENS member k + 1) and :func:`inflate` (``x0 + alpha (x - x0)``). Same seed, same
members. Weights and the net stay with the caller; nothing here is imported by a default path.
"""
from __future__ import annotations

from woof.obs import e2s_da_ensemble as _ens

ENS_PERTURBED_MEMBERS = _ens.ENS_PERTURBED_MEMBERS


def plan(base_seed: int, members) -> list[dict]:
    """Each member's record: member, spawn_key, 32-bit seed, noise_ids, control (member 0).

    Args: base_seed (int >= 0), members (ids; member k's noise does not depend on which others run)."""
    if int(base_seed) < 0:
        raise ValueError("base_seed must be a non-negative integer (numpy SeedSequence)")
    return _ens.member_plan(base_seed, members)


def default_seed(model_id: str, cycle) -> int:
    """The base seed woof derives from the row id and the cycle when ``--seed`` is absent."""
    return _ens.default_seed(model_id, cycle)


def member_observations(frames, streams, member: int, *, base_seed: int, thin=None, perturb=None, deny=(),
                        obs_error_table=None):
    """One member's observation set: ``(frames, record)``.

    Args: frames (pandas frames, one per stream), streams (their names), member, base_seed, thin (fraction kept in
    (0, 1], members past 0), perturb (multiple of OBSPROC sigma_o, members past 0), deny (tokens, every member),
    obs_error_table (default :func:`woof.obs.e2s_da_ensemble.obs_error_table`, read only when perturbing).
    Member 0 is the control: deny only, frames returned unchanged otherwise. Deterministic in the arguments and
    independent of row order."""
    if thin is not None and not 0.0 < float(thin) <= 1.0:
        raise ValueError(f"thin {thin}: give the fraction each member keeps, in (0, 1]")
    if perturb is not None and not float(perturb) > 0.0:
        raise ValueError(f"perturb {perturb}: give a positive multiple of the observation error")
    spec = {"base_seed": int(base_seed), "thin": thin, "perturb": perturb, "deny": list(deny or ())}
    if perturb and int(member):
        spec["obs_error_table"] = obs_error_table if obs_error_table is not None else _ens.obs_error_table()
    return _ens.apply_member(frames, list(streams), spec, int(member))


def aida_background_member(member: int) -> int:
    """The IFS ENS member AIDA reads as member ``member``'s background (``--da-background-members``): member + 1.

    Member 0 keeps AIDA's default background (ENS member 1)."""
    member = int(member)
    if not 0 <= member < ENS_PERTURBED_MEMBERS:
        raise ValueError(f"member {member}: IFS ENS has {ENS_PERTURBED_MEMBERS} perturbed members; "
                         f"name members in [0, {ENS_PERTURBED_MEMBERS})")
    return member + 1


def inflate(analysis, control, alpha: float, member: int):
    """``--da-inflate``: ``control + alpha (analysis - control)`` for member past 0; member 0 is returned as is.

    Args: analysis and control (same-shape arrays or tensors, the source grid, before any regrid), alpha (finite,
    > 0, != 1), member. Elementwise, so numpy and torch both work."""
    import math
    if not (math.isfinite(float(alpha)) and float(alpha) > 0.0) or float(alpha) == 1.0:
        raise ValueError(f"alpha {alpha}: give a finite positive factor other than 1 (1 changes nothing)")
    if int(member) == 0:
        return analysis
    if control is None or tuple(control.shape) != tuple(analysis.shape):
        raise ValueError(f"member {member} has no control analysis of its shape to scale about")
    return control + float(alpha) * (analysis - control)
