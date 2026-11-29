"""WRF-Solar EPS members: one seeded STOCHPERT pattern set per member.

WRF labels each run's multi_perturb patterns with ``nens`` (&stoch, one
value for every domain): ``SETUP_RAND_PERTURB`` seeds field k of the table
from ``nens`` and the table's ``iseed`` (module_stoch.F), so WRF-Solar EPS
members are separate wrf.exe runs that differ only in ``nens``.  woof keys
each field's Philox stream on the same labels
(:func:`woof.core.wrfsolar_eps.field_seed`; WRF's date term is not
reproduced).

An N-member session binds member ``m`` (0-based position in the session's
member order) to ``nens = cfg.nens + m`` on every domain.  Member 0 keeps
the configured ``nens``, so it is the single-member run of the same TOML
word for word, and member ``m`` is the single-member run with
``nens = cfg.nens + m``.  A session with ``multi_perturb = 0`` is
unchanged.
"""
from __future__ import annotations

from dataclasses import is_dataclass, replace


def eps_active(experiment) -> bool:
    return any(int(getattr(domain.run, "multi_perturb", 0) or 0) == 1
               for domain in getattr(experiment, "domains", ()) or ())


def member_nens(base: int, position: int) -> int:
    """The ``nens`` label of the member at ``position`` (0-based)."""
    if isinstance(position, bool) or not isinstance(position, int) or position < 0:
        raise ValueError("member position must be a non-negative integer")
    return int(base) + position


def bind_member_inputs(inputs, position: int):
    """``inputs`` with every domain's ``nens`` moved to the member's label
    (the same object when EPS is off or ``position`` is 0)."""
    experiment = getattr(inputs, "experiment", None)
    if position == 0 or experiment is None or not eps_active(experiment):
        return inputs
    if not is_dataclass(inputs) or not is_dataclass(experiment):
        raise TypeError("WRF-Solar EPS members need typed prepared inputs and experiment")
    domains = tuple(replace(domain, run=replace(domain.run, nens=member_nens(domain.run.nens, position)))
                    for domain in experiment.domains)
    return replace(inputs, experiment=replace(experiment, domains=domains))
