"""Which builder's file each observation family comes from, as a recipe key (fork; "RDA anywhere" item A4).

Two builders now write the 4dvar engine's conventional observations: ``woof rda build-wis2`` (WIS2 archive,
``*_wis2_<t0>.npz``) and ``woof rda build-prepbufr`` (NCEP GDAS, ``*_prepbufr_<t0>.npz`` and ``ro_gdas_<t0>.npz``).
They hold the same reports, so the engine reads one per family, never both::

    observations:
      sources:
        surface: [wis2, prepbufr]   # surface_dense_<source>_*.npz, the first source with a file
        upper: [wis2, prepbufr]     # raob_<source>_*.npz and acars_<source>_*.npz
        ro: [wis2, gdas]            # ro_<source>_*.npz

Without ``observations.sources`` (every recipe before the A4 any-area recipes) a family takes the first file of
its glob in name order, as upstream does.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

from .errors import RefusedInputError

#: Family -> (file stems, the sources a recipe may name).
FAMILIES: Dict[str, Tuple[Tuple[str, ...], Tuple[str, ...]]] = {
    "surface": (("surface_dense",), ("wis2", "prepbufr")),
    "upper": (("raob", "acars"), ("wis2", "prepbufr")),
    "ro": (("ro",), ("wis2", "gdas")),
}


def sources(o_cfg: Mapping[str, Any]) -> Optional[Dict[str, Tuple[str, ...]]]:
    """``observations.sources`` checked, or None when the recipe has none."""
    spec = (o_cfg or {}).get("sources")
    if spec is None:
        return None
    if not isinstance(spec, Mapping):
        raise RefusedInputError(f"INVALID observations.sources {spec!r}: expected a mapping of family to sources")
    bad = sorted(set(spec) - set(FAMILIES))
    if bad:
        raise RefusedInputError(f"INVALID observations.sources families {bad}: expected some of {sorted(FAMILIES)}")
    out = {}
    for fam, names in spec.items():
        names = (names,) if isinstance(names, str) else tuple(str(n) for n in (names or ()))
        allowed = FAMILIES[fam][1]
        if not names or any(n not in allowed for n in names):
            raise RefusedInputError(f"INVALID observations.sources.{fam} {list(names)}: expected some of "
                                    f"{list(allowed)}")
        out[fam] = names
    return out


def _first(root: Path, pattern: str) -> Optional[Path]:
    hits = [p for p in sorted(root.glob(pattern)) if "verif" not in p.name.lower()]
    return hits[0] if hits else None


def pick(root: Optional[Path], stem: str, o_cfg: Mapping[str, Any]) -> Optional[Path]:
    """The file of one stem (``surface_dense``, ``raob``, ``acars``, ``ro``) the recipe's sources name; with no
    ``observations.sources``, upstream's first ``<stem>_*.npz``."""
    if root is None or not Path(root).is_dir():
        return None
    root = Path(root)
    fam = next(f for f, (stems, _) in FAMILIES.items() if stem in stems)
    spec = sources(o_cfg)
    if spec is None or fam not in spec:
        return _first(root, f"{stem}_*.npz")
    for src in spec[fam]:
        hit = _first(root, f"{stem}_{src}_*.npz")
        if hit is not None:
            return hit
    return None


def chosen(root: Optional[Path], o_cfg: Mapping[str, Any], stems: Sequence[str] = ("surface_dense", "raob", "acars",
                                                                                     "ro")) -> Dict[str, Any]:
    """The file each stem resolves to, for the cycle receipt."""
    return {s: (p.name if (p := pick(root, s, o_cfg)) is not None else None) for s in stems}
