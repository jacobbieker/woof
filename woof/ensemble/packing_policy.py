"""Measured ordinary-member concurrency, below the live memory ceiling."""
from __future__ import annotations


# Selected from the regional throughput sweep documented in
# docs/dev/ensemble-packing-benchmark.md. This bounds ordinary models and
# component cohorts; qualified native member batches keep their own policy.
DEFAULT_ORDINARY_MEMBER_CAP = 2
#: Under the interpreter lock (the sweep above) two members at once were the most that paid. On free-threaded
#: CPython 3.14t, the installer's interpreter, the default physics measured faster with every member the card held.
FREE_THREADED_MEASUREMENT = (
    "21 Dec 2026, one RTX PRO 6000 Blackwell card held still (b4timed), the 300 x 240 3 km Vienna start of 21 Dec 00 UTC on "
    "thompson-mp28-mynn-gsd41-mynn-ruc-rrtmg-legacy-v1 with the adaptive clock, 1800 model seconds: one member "
    "18.0 s and 24.5 s of forecast (first and last arm), two at once 22.3 s each, four at once 32.1 s each")
POLICY = "gpuwm-ordinary-member-packing-policy-v1"

#: Small domains leave a CUDA card idle between one member's launches, so more members share it. Upper bounds on
#: the horizontal columns of every domain of one member (sum of nx * ny), with the default cap for each band;
#: larger domains keep DEFAULT_ORDINARY_MEMBER_CAP. MEASURED on an RTX A6000 (pb, 2026-12-13), 8 surface-state
#: members of the default ``woof domain`` suite, 1 h, forecast phase: 2,880 columns 101 s at cap 2, 84.5 s at 4,
#: 65.3 s at 8; 8,000 columns 123 s at cap 2, 99 s at 4, 100 s at 8; 32,000 columns (4 members) 70 s at cap 2,
#: 73 s at 4. Member outputs were word-identical across caps 2, 4 and 8 (products, member columns, restart
#: fields). Live per-card memory admission still bounds every wave.
SMALL_DOMAIN_CAPS = ((4_000, 8), (12_000, 4))
SIZE_AWARE_BACKENDS = ("cuda",)


def member_columns(experiments):
    """The largest member's horizontal columns, summed over its domains; None when any is unreadable."""
    try:
        return max((sum(int(domain.run.nx) * int(domain.run.ny) for domain in experiment.domains)
                    for experiment in experiments), default=None) or None
    except (AttributeError, TypeError, ValueError):
        return None


def size_aware_cap(columns, backend):
    """The default cap for a member of ``columns`` horizontal columns on ``backend``, or None for the flat default."""
    if columns is None or backend not in SIZE_AWARE_BACKENDS:
        return None
    for ceiling, cap in SMALL_DOMAIN_CAPS:
        if int(columns) <= ceiling:
            return cap
    return None


def ordinary_member_policy(request, *, concurrent, columns=None, backend=None):
    """Resolve an explicit cap or the default without changing the request.

    Admission still prices the complete selected physics on each sampled
    card. A small card can execute fewer members, including a streamed
    member. Sequential checkpoint/radar/binding routes keep their policy.

    ``columns`` (the largest member's horizontal columns over all its domains)
    and ``backend`` (``woof.backend.active()``) select :data:`SMALL_DOMAIN_CAPS`
    on CUDA; without them, or on any other backend, the flat default applies.
    """
    explicit = request.max_ordinary_members_per_device
    selected = explicit
    source = "explicit_request" if explicit is not None else "existing_memory_admission"
    if explicit is None and concurrent and request.members > 1 and request.recipe != "wofs":
        from woof.free_threading import gil_enabled
        if gil_enabled():
            sized = size_aware_cap(columns, backend)
            selected = DEFAULT_ORDINARY_MEMBER_CAP if sized is None else sized
            source = "measured_default" if sized is None else "measured_small_domain_default"
        else:
            # On free-threaded Python the members' host threads run at once, so members past two still add
            # speed: the card's free memory decides (FREE_THREADED_MEASUREMENT).
            source = "live_memory_admission_free_threaded"
    elif explicit is None and concurrent and request.recipe == "wofs":
        source = "live_memory_admission"
    return selected, {"schema": POLICY, "source": source,
        **({} if columns is None else {"member_columns": int(columns)}),
        "max_ordinary_members_per_device": selected,
        "physical_memory_ceiling": "unchanged_per_card_admission",
        "numerics": "original_member_physics_and_clocks"}
