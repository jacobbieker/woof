"""Which members of an ensemble start row a run takes: the ``--member`` and ``--members`` words of the doors.

Grammar (spaces and case ignored)::

    SPEC   := ITEM ("," ITEM)*
    ITEM   := "all" | MEMBER | MEMBER "-" MEMBER | ROWID | ROW ":" MEMBERS
    MEMBERS:= "all" | MEMBER | MEMBER "-" MEMBER
    MEMBER := "m" DIGITS | DIGITS | a declared member tag     (m3 = m003 = 3 = 003 = member 3)
            | "n" DIGITS                                      (generated rows only: the noise id, below)
    ROWID  := id or alias of a deterministic init-sources row whose map holds the region ("rrfs", "hrrr")
    ROW    := id or alias of another ensemble or generated row ("earth2-aifs-ens:n0333-n0336", "gefs:1-4")

GENERATED ROWS (Earth-2 ML models, ``earth2_init_rows.json``) name a member by its noise id ``n<seed>``, the word the
WRF side uses (:func:`woof.earth2_members.noise_id`): member ``k`` of the row is seed ``first_seed + k`` of the
engine's model row (``earth2-models.v1.json``), so ``n0333`` is member 0 of a row whose first seed is 333 and the same
ML member can be named on both engines.  Their tag is the noise id and their key carries the model
(``fcn3-n0333``), so members of two generated rows never share a folder.  ``all`` on a generated row (a population of
1,000 seeds) is refused: name a range.

A deterministic start row (``hrrr``, ``rrfs``, ``gfs``, ``ifs``: no members of its own) takes numbers too on a door that
asks for them (``generated=True``, the regional door): ``1-8`` is eight members from the row's one start, each with its
own SPPT and SKEB stream, as the global door's ``--members`` on a deterministic source; the row's own name in the spec
is one more member from the same start.

``all`` is the start row's declared members (the control first when one is declared, then the perturbed members in
order). Ranges are inclusive and ascending. The spec's order is kept and each member appears once. A deterministic
row named in a spec is one more member of the ensemble: its own start, its own boundaries.

THE BREAKAGE THIS PREVENTS: each door spelled members its own way (GEFS an int on the regional door, a list on the
global door, NOAA's ``m003`` tags nowhere), so a REFS member could not be named on the door a user already calls, and
an ensemble spec had no single reading the regional ensemble, its products and the site could share.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import re
from typing import Any, Iterable

from .init_sources import InitSourceRefusal, _norm

_MEMBER = re.compile(r"m?(\d+)")
_NOISE = re.compile(r"n(\d+)")
#: ``all`` expands a row's declared members; past this many (a generated row declares a population of 1,000 seeds)
#: the spec must name a range.  THE BREAKAGE THIS PREVENTS (B9 design survey, 2026-12-13): ``--members all`` on an
#: earth2 row planned a thousand members.
ALL_LIMIT = 100


class MemberSpecRefusal(InitSourceRefusal):
    """A member word names no member of the row, names one twice, or runs backwards; the sentence says which."""


@dataclass(frozen=True)
class MemberRef:
    """One member of an ensemble run: a member of the start row, or a deterministic row taken as a member."""

    row: str                 # resolved init-sources row id: "rrfs-ens", "rrfs", "hrrr", "gefs", ...
    number: int | None       # GRIB member number; None for a deterministic row
    tag: str                 # "m003" (the row's tag format applied) or the row id for a deterministic row
    lag_hours: int = 0
    prefix: str | None = None  # a generated row's model ("fcn3"): its noise ids repeat across models
    generated: int | None = None    # the identity of a member generated from a deterministic row's one start

    @property
    def key(self) -> str:
        """The member's folder and record name: ``m003``, ``m003-l06``, ``rrfs``, ``rrfs-l06``, ``fcn3-n0333``
        (lower case)."""
        base = self.tag.lower() if self.prefix is None else f"{self.prefix}-{self.tag}".lower()
        return f"{base}-l{int(self.lag_hours):02d}" if self.lag_hours else base


def generated_seed_base(row: dict[str, Any]) -> int | None:
    """A generated row's first seed (its member 0), from the engine's model row; None for any other row."""
    model = (row.get("generation") or {}).get("model")
    if not model or row.get("members") is None:
        return None
    from woof.earth2_licensing import model_row

    found = model_row(model)
    first = ((found or (None, {}))[1].get("members") or {}).get("first_seed")
    return None if first is None else int(first)


def analysis_members(row: dict[str, Any]) -> bool:
    """Whether ``row`` is an Earth-2 analysis row (``earth2-aida``, ``earth2-healda-v2``) whose members are an analysis
    ensemble's: member 0 the deterministic control, member k the k-th analysis of a ``woof fetch --member 0,1,...
    --da-obs-thin/--da-obs-perturb/--da-background-members`` folder handed in with ``--earth2-input``. Their words are
    the row's tags (``m0003``, or ``3``), not noise ids: an analysis member has no generation seed of its own."""
    return bool((row.get("generation") or {}).get("analysis")) and row.get("members") is not None


def generated_prefix(row: dict[str, Any]) -> str | None:
    """The key prefix of a generated row's members: its model (``fcn3``, ``aifs-ens``, ``aida``); None for any other
    row."""
    if generated_seed_base(row) is not None or analysis_members(row):
        return str(row["generation"]["model"]).lower()
    return None


def _blocks(row: dict[str, Any]) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    members = row.get("members") or {}
    return members.get("control"), members.get("perturbed")


def _tag(block: dict[str, Any] | None, number: int) -> str:
    template = str((block or {}).get("tag") or "")
    return template.format(member=number) if template else str(number)


def _word(block: dict[str, Any], number: int) -> str:
    """A perturbed member as a user writes it: the row's tag, numbered when the tag carries no number of its own
    (aifs-ens publishes every perturbed member as ``pf``: ``pf3``).  THE BREAKAGE THIS PREVENTS (2026-12-07): an aifs-ens refusal read "published: pf..pf, control cf" and ``pf3`` was
    refused."""
    tag = _tag(block, number)
    return tag if any(ch.isdigit() for ch in tag) else f"{tag}{number}"


def published_words(row: dict[str, Any]) -> str:
    """The row's declared members in words: ``published: m001..m005, no control``."""
    control, perturbed = _blocks(row)
    if perturbed is None and control is None:
        return "it declares no members"
    base = generated_seed_base(row)
    if base is not None:
        numbers = declared_numbers(row)
        return f"generated: noise ids {member_tag(row, min(numbers))}..{member_tag(row, max(numbers))}"
    parts = []
    if perturbed is not None:
        first, last = int(perturbed["first"]), int(perturbed["last"])
        parts.append(_word(perturbed, first) + (f"..{_word(perturbed, last)}" if last != first else ""))
    parts.append(f"control {_tag(control, int(control['number']))}" if control is not None else "no control")
    return "published: " + ", ".join(parts)


def declared_numbers(row: dict[str, Any]) -> list[int]:
    """Every member number the row declares: the control first, then the perturbed members in order."""
    control, perturbed = _blocks(row)
    numbers = [int(control["number"])] if control is not None else []
    if perturbed is not None:
        numbers += [n for n in range(int(perturbed["first"]), int(perturbed["last"]) + 1) if n not in numbers]
    return numbers


def member_tag(row: dict[str, Any], number: int) -> str:
    """NOAA's (or the publisher's) name for member ``number`` of ``row``: ``m003``, ``gep03``, ``gec00``; a generated
    row's noise id ``n0333``."""
    base = generated_seed_base(row)
    if base is not None:
        from woof.earth2_members import noise_id
        return noise_id(base + int(number))
    control, perturbed = _blocks(row)
    if control is not None and int(control["number"]) == int(number):
        return _tag(control, int(number))
    return _tag(perturbed, int(number))


def _number(token: str, row: dict[str, Any]) -> int | None:
    """The member number a normalised token spells (``m3``, ``003``, or one of the row's own tags), else None."""
    match = _MEMBER.fullmatch(token)
    if match:
        return int(match.group(1))
    match = _NOISE.fullmatch(token)
    base = generated_seed_base(row) if match else None
    if base is not None:
        return int(match.group(1)) - base if int(match.group(1)) >= base else -1
    for number in declared_numbers(row):
        if member_tag(row, number).lower() == token:
            return number
    _, perturbed = _blocks(row)
    template = str((perturbed or {}).get("tag") or "")
    if template and "{" not in template and token.startswith(template.lower()) and token[len(template):].isdigit():
        return int(token[len(template):])        # pf3, pf03: a numbered word of an unnumbered tag
    return None


def _is_member(row: dict[str, Any], number: int) -> bool:
    return number in declared_numbers(row)


#: A generated member as a user writes it: ``3``, ``003``, ``m003`` or its folder's own name, ``mem003``.
_GENERATED = re.compile(r"(?:mem|m)?(\d+)")


def generated_tag(number: int) -> str:
    """The folder and record name of generated member ``number``: ``mem003``, the global door's own run id."""
    return f"mem{int(number):03d}"


def _generated_numbers(item: str) -> list[int] | None:
    """The identities ``3``, ``mem003`` or ``1-8`` spells on a row with no members of its own; None for other words."""
    ends = [_GENERATED.fullmatch(end) for end in item.split("-")]
    if len(ends) > 2 or None in ends:
        return None
    first, last = int(ends[0].group(1)), int(ends[-1].group(1))
    return list(range(first, last + 1)) if first <= last else []


def parse_one_member(token: "str | int", row: dict[str, Any]) -> int:
    """The ``--member`` value: ``m003``, ``3``, ``003`` or the row's own tag, as the GRIB member number.

    An int keeps working as before (GEFS 0..30). When ``row`` declares members the number must be one of them; a row
    that declares none takes the number as written (the door then says the member would be ignored)."""
    if isinstance(token, bool):
        raise MemberSpecRefusal(f"--member {token!r} is not a member number")
    text = str(token)
    norm = re.sub(r"\s+", "", text).lower()
    number = _number(norm, row) if not isinstance(token, int) else int(token)
    declares = (row.get("members") or None) is not None
    if number is None or (declares and not _is_member(row, number)):
        raise MemberSpecRefusal(f"--member '{norm}' is not a member of {row['id']} ({published_words(row)})")
    return number


def _deterministic(table: dict[str, Any], token: str, start_row: dict[str, Any],
                   region: "tuple[float, float, float] | None") -> dict[str, Any] | None:
    """The deterministic row ``token`` names, when its map holds the region; else None."""
    found = next((row for row in table.get("sources", ())
                  if token in {_norm(name) for name in (row["id"], *row.get("aliases", ()))}), None)
    if (found is None or found.get("members") is not None or found.get("status") == "refused"
            or found["id"] == start_row["id"]):
        return None
    if region is not None:
        lat, lon, reach = region
        from .packaged_intermediate import coverage_refusal
        if found.get("coverage", "global") != "global":
            try:
                refusal = coverage_refusal(found, (float(lat), float(lon)), float(reach))
                if refusal is None and found.get("coverage_window") is None:
                    from .hrrr_intermediate import SOURCE_ROWS, cap_coverage_refusal
                    projected = (found.get("intermediate") or {}).get("row")
                    if projected in SOURCE_ROWS:
                        refusal = cap_coverage_refusal(SOURCE_ROWS[projected], (float(lat), float(lon)), float(reach))
            except InitSourceRefusal:
                raise
            except Exception:  # a map that cannot be read here holds nothing we can vouch for
                return None
            if refusal:
                return None
    return found


def parse_member_spec(spec: str, start_row: dict[str, Any], table: dict[str, Any] | None = None, *,
                      region: "tuple[float, float, float] | None" = None,
                      generated: bool = False) -> list[MemberRef]:
    """``--members SPEC`` against the start row, as :class:`MemberRef` in the spec's order, each once.

    ``table``: the init-sources table (default: the installed one) the deterministic row ids resolve in.
    ``region`` (keyword, optional): ``(lat, lon, reach_km)``; when given, a deterministic row is admitted only if its
    map holds that circle (the regional door checks every member's map again before its mesh either way).
    ``generated`` (keyword): a start row that declares no members takes plain numbers as members generated from its one
    start (:attr:`MemberRef.generated`), and its own name as one more member from that start.

    THE BREAKAGE THIS PREVENTS (20 Dec 2026): ``regional --source hrrr --members 1-8`` was refused with "it declares no
    members", though the help offers generated members on a deterministic source and ``global --members`` runs them."""
    if table is None:
        from .init_sources import load_table
        table = load_table()
    row_id = start_row["id"]
    shown = str(spec).strip()
    members: list[MemberRef] = []
    seen: set[str] = set()

    def add(ref: MemberRef) -> None:
        if ref.key in seen:
            raise MemberSpecRefusal(f"--members '{shown}' names {ref.key} twice")
        seen.add(ref.key)
        members.append(ref)

    items = re.sub(r"\s+", "", shown).lower().split(",")
    generates = generated and not declared_numbers(start_row)
    own_names = {_norm(name) for name in (row_id, *start_row.get("aliases", ()))}
    for item in items:
        if ":" in item:
            # ROW:MEMBERS -- members of another ensemble or generated row (B9: ML members of several models in one
            # regional ensemble, "earth2-fcn3:n0333-n0336,earth2-aifs-ens:n0333-n0336,gfs").
            name, words = item.split(":", 1)
            row = _ensemble_row(table, name, shown)
            for ref in _row_members(words, row, shown, item):
                add(ref)
            continue
        if generates and item:
            if item == "all":
                raise MemberSpecRefusal(f"--members '{shown}': {row_id} publishes one forecast, so 'all' names no "
                                        "number of members; give how many to generate from it, as 1-8")
            numbers = _generated_numbers(item)
            if numbers == []:
                raise MemberSpecRefusal(f"--members '{shown}': range '{item}' runs backwards")
            for number in numbers or ():
                add(MemberRef(row=row_id, number=None, tag=generated_tag(number), generated=number))
            if numbers:
                continue
            if _norm(item) in own_names:
                add(MemberRef(row=row_id, number=None, tag=row_id))
                continue
        found = None
        try:
            refs = _row_members(item, start_row, shown, item)
        except MemberSpecRefusal:
            found = _deterministic(table, _norm(item), start_row, region) if item else None
            if found is None:
                if item == "all" or _NOISE.fullmatch(item) or _MEMBER.fullmatch(item) or item.count("-") == 1 and all(
                        _number(end, start_row) is not None for end in item.split("-")):
                    raise
                raise MemberSpecRefusal(f"--members '{shown}': '{item}' is neither a member of {start_row['id']} "
                                        "nor a deterministic start whose map holds this region") from None
            refs = [MemberRef(row=found["id"], number=None, tag=found["id"])]
        for ref in refs:
            add(ref)
    return members


def _ensemble_row(table: dict[str, Any], name: str, shown: str) -> dict[str, Any]:
    """The ensemble or generated row ``ROW`` of a ``ROW:MEMBERS`` item names."""
    found = next((row for row in table.get("sources", ())
                  if _norm(name) in {_norm(n) for n in (row["id"], *row.get("aliases", ()))}), None)
    if found is None or found.get("members") is None or found.get("status") == "refused":
        raise MemberSpecRefusal(f"--members '{shown}': '{name}' names no ensemble or generated row (ROW:MEMBERS takes "
                                "a row that declares members, e.g. earth2-fcn3:n0333-n0336 or gefs:1-4)")
    return found


def _row_members(item: str, row: dict[str, Any], shown: str, word: str) -> list[MemberRef]:
    """One item's members of ``row``: ``all``, a member or an inclusive ascending range; refused in words."""
    row_id = row["id"]
    prefix = generated_prefix(row)

    def refuse_member(token: str) -> None:
        raise MemberSpecRefusal(f"--members '{shown}': '{token}' is not a member of {row_id} ({published_words(row)})")

    def member_ref(number: int) -> MemberRef:
        if prefix is not None:
            return MemberRef(row=row_id, number=number, tag=member_tag(row, number), prefix=prefix)
        # THE BREAKAGE THIS PREVENTS (0.7.15): AIFS ENS tags every perturbed member "pf", so 0-3 "names pf twice" and no
        # region or zoom globe could run that ensemble.
        control, perturbed = _blocks(row)
        own = control is not None and int(control["number"]) == int(number)
        return MemberRef(row=row_id, number=number, tag=_tag(control, number) if own else _word(perturbed, number))

    if item == "all":
        numbers = declared_numbers(row)
        if not numbers:
            refuse_member(word)
        if prefix is not None and len(numbers) > ALL_LIMIT:
            raise MemberSpecRefusal(
                f"--members '{shown}': 'all' would be {len(numbers)} members of {row_id} ({published_words(row)}); "
                f"name a range, e.g. {member_tag(row, numbers[0])}-{member_tag(row, numbers[min(7, len(numbers) - 1)])}")
        return [member_ref(number) for number in numbers]
    number = _number(item, row) if item else None
    if number is not None:
        if not _is_member(row, number):
            refuse_member(word)
        return [member_ref(number)]
    pair = item.split("-", 1) if item.count("-") == 1 else None
    ends = [_number(end, row) if end else None for end in pair] if pair else None
    if ends and None not in ends:
        first, last = ends
        if first > last:
            raise MemberSpecRefusal(f"--members '{shown}': range '{word}' runs backwards")
        for end, number in zip(pair, ends):
            if not _is_member(row, number):
                refuse_member(end)
        refs = []
        for number in range(first, last + 1):
            if not _is_member(row, number):
                refuse_member(member_tag(row, number))
            refs.append(member_ref(number))
        return refs
    refuse_member(word)
    raise AssertionError("unreachable")


def with_lags(members: Iterable[MemberRef], lags: Iterable[int]) -> list[MemberRef]:
    """Every member at every lag, lag-major: all members at the first lag, then all at the next (``--lagged 0,6``)."""
    members = list(members)
    result = []
    for lag in lags:
        if type(lag) is not int or lag < 0:
            raise MemberSpecRefusal(f"--lagged {lag!r}: a lag is a nonnegative whole number of hours")
        result.extend(replace(member, lag_hours=lag) for member in members)
    return result


__all__ = ["ALL_LIMIT", "MemberRef", "MemberSpecRefusal", "analysis_members", "declared_numbers", "generated_prefix",
           "generated_seed_base", "generated_tag", "member_tag", "parse_member_spec",
           "parse_one_member", "published_words", "with_lags"]
