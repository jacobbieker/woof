"""The per-routine source diff between MPAS-Ocean v8.4.2 (core_ocean) and E3SM v3.2.0 (components/mpas-ocean).

The manifest is what lets the two lanes share kernels: a file or a routine whose text is byte-identical in
both trees needs one port, not two (plan decision D1). It lists every source file of either tree
(``.F``, ``.F90``, ``.inc``, ``.c``, ``.h``, ``.xml``) as ``identical``, ``comments_only`` (the same words, the
text differs only in comments, blank lines, spacing or case), ``different``, ``only_v842`` or ``only_e3sm``,
with both SHA-256s, and, for a ``.F`` file in both trees that is not identical, each subroutine and function
with the same four statuses. Third-party code E3SM vendors under src/ (cvmix, gotm, MARBL, ...) is named, not diffed.

Usage:
    python tools/mpas_ocean_source_diff.py \
        --v842 /path/to/MPAS-Model/src/core_ocean --v842-pin f34984b2c89353cf31c235b08d3b4acd96b37bb3 \
        --e3sm /path/to/E3SM/components/mpas-ocean/src --e3sm-pin 648b167b7f95267a159a9fdee25faf604c2bfc4f \
        --out woof/hex/mpas_ocean/data/source-diff-v842-e3sm.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

SUFFIXES = (".F", ".F90", ".inc", ".c", ".h", ".xml")
#: what E3SM vendors under components/mpas-ocean/src (v8.4.2 fetches them with get_*.sh)
VENDORED = ("BGC", "cvmix", "FFTW", "gotm", "MARBL", "ppr", "SHTNS")
_ROUTINE = re.compile(r"^\s*(?:(?:recursive|pure|elemental|integer|real|logical|character|type)\b[^!\n]*?)?"
                      r"\b(subroutine|function)\s+(\w+)\s*\(", re.IGNORECASE)
_END = re.compile(r"^\s*end\s*(subroutine|function)\b", re.IGNORECASE)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _code(line: str) -> str:
    """One line without its comment, outside quotes lowercased and unspaced; quoted text is kept as written."""
    out, quote, i = [], None, 0
    while i < len(line):
        ch = line[i]
        if quote:
            out.append(ch)
            if ch == quote:
                quote = None
        elif ch in "'\"":
            quote = ch
            out.append(ch)
        elif ch == "!" or line.startswith("//", i):
            break
        elif not ch.isspace():
            out.append(ch.lower())
        i += 1
    return "".join(out)


def words(text: str) -> str:
    """The text with comments, blank lines, spacing and case removed outside string literals
    (Fortran ``!`` comments; C ``//`` and ``/* */``). Quoted text is compared as written."""
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    return "\n".join(line for line in map(_code, text.splitlines()) if line)


def routines(text: str) -> dict[str, str]:
    """Each subroutine/function's text, by name (a procedure's first line to its end line)."""
    out: dict[str, str] = {}
    lines = text.splitlines(keepends=True)
    name, start, depth = None, 0, 0
    for i, line in enumerate(lines):
        code = line.split("!", 1)[0]
        if _END.match(code):
            if name is not None and depth == 1:
                out[name] = "".join(lines[start:i + 1])
                name = None
            depth = max(0, depth - 1)
            continue
        m = _ROUTINE.match(code)
        if m and not re.match(r"^\s*(end|call)\b", code, re.IGNORECASE):
            depth += 1
            if depth == 1:
                name, start = m.group(2).lower(), i
    return out


def classify(a: bytes | str | None, b: bytes | str | None) -> str:
    if a is None:
        return "only_e3sm"
    if b is None:
        return "only_v842"
    if a == b:
        return "identical"
    ta = a.decode("utf-8", "replace") if isinstance(a, bytes) else a
    tb = b.decode("utf-8", "replace") if isinstance(b, bytes) else b
    return "comments_only" if words(ta) == words(tb) else "different"


def scan(root: Path) -> dict[str, bytes]:
    return {str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*"))
            if p.is_file() and p.suffix in SUFFIXES and p.relative_to(root).parts[0] not in VENDORED}


def manifest(v842: Path, e3sm: Path, v842_pin: str, e3sm_pin: str) -> dict:
    a, b = scan(v842), scan(e3sm)
    files = []
    counts = {"identical": 0, "comments_only": 0, "different": 0, "only_v842": 0, "only_e3sm": 0}
    routine_counts = dict(counts)
    for path in sorted(set(a) | set(b)):
        status = classify(a.get(path), b.get(path))
        counts[status] += 1
        row = {"path": path, "status": status,
               "v842_sha256": sha(a[path]) if path in a else None,
               "e3sm_sha256": sha(b[path]) if path in b else None}
        if status in ("comments_only", "different") and path.endswith((".F", ".F90")):
            ra, rb = routines(a[path].decode("utf-8", "replace")), routines(b[path].decode("utf-8", "replace"))
            row["routines"] = []
            for name in sorted(set(ra) | set(rb)):
                st = classify(ra.get(name), rb.get(name))
                routine_counts[st] += 1
                row["routines"].append({"name": name, "status": st})
        elif status == "identical" and path.endswith((".F", ".F90")):
            for name in routines(a[path].decode("utf-8", "replace")):
                routine_counts["identical"] += 1
        files.append(row)
    return {
        "schema": "gpuwm-hex.mpas-ocean-source-diff/v1",
        "v842": {"repo": "MPAS-Dev/MPAS-Model", "tag": "v8.4.2", "pin": v842_pin, "root": "src/core_ocean"},
        "e3sm": {"repo": "E3SM-Project/E3SM", "tag": "v3.2.0", "pin": e3sm_pin, "root": "components/mpas-ocean/src"},
        "vendored_in_e3sm_not_diffed": list(VENDORED),
        "file_counts": counts,
        "routine_counts": routine_counts,
        "files": files,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--v842", type=Path, required=True)
    ap.add_argument("--e3sm", type=Path, required=True)
    ap.add_argument("--v842-pin", required=True)
    ap.add_argument("--e3sm-pin", required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    m = manifest(args.v842, args.e3sm, args.v842_pin, args.e3sm_pin)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(m, indent=1) + "\n", encoding="utf-8")
    print(f"mpas_ocean_source_diff: files {m['file_counts']}; routines {m['routine_counts']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
