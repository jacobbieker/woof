"""IFS SPP in an ensemble: one seeded pattern set per member (woof.ensemble.ifs_spp).

As the WRF-Solar EPS members are (woof.ensemble.wrfsolar_eps_members), an N-member session binds member ``m``
(0-based position in its member order) to ``ifs_spp_seed = cfg.ifs_spp_seed + m`` (mod 2**64) on every domain, so
member 0 is the single-member run of the same TOML word for word and every other member draws its own patterns.
A session whose members carry no ``ifs_spp`` is unchanged.
"""
from __future__ import annotations

from dataclasses import is_dataclass, replace


def spp_active(experiment) -> bool:
    return any(str(getattr(domain.run, "ifs_spp", "") or "") for domain in getattr(experiment, "domains", ()) or ())


def member_seed(base: int, position: int) -> int:
    if isinstance(position, bool) or not isinstance(position, int) or position < 0:
        raise ValueError("member position must be a non-negative integer")
    return (int(base) + position) % (1 << 64)


def bind_member_inputs(inputs, position: int):
    """``inputs`` with every domain's ``ifs_spp_seed`` moved to the member's (the same object when IFS SPP is off or
    ``position`` is 0)."""
    experiment = getattr(inputs, "experiment", None)
    if position == 0 or experiment is None or not spp_active(experiment):
        return inputs
    if not is_dataclass(inputs) or not is_dataclass(experiment):
        raise TypeError("IFS SPP members need typed prepared inputs and experiment")
    domains = tuple(replace(domain, run=replace(domain.run, ifs_spp_seed=member_seed(domain.run.ifs_spp_seed,
                                                                                     position)))
                    for domain in experiment.domains)
    return replace(inputs, experiment=replace(experiment, domains=domains))
