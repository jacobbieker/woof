"""The licence texts of an archive of programs: of what they link, and nothing else.

    python tools/archive_licences.py tools/rustwx     # what goes along with that folder's programs

tools/metal_parts.py puts them in each archive for a Mac, tools/build_bridge_bundle.py
in the bundles for Linux and Windows.  Three files: LICENSE; NOTICE, with the repository NOTICE's entries that name a
crate, a folder or a program in the archive, and the texts in licenses/ they
point at; THIRD-PARTY.txt, with every crate linked for that system (``cargo
metadata``, normal dependencies from the programs' own packages) and its
licence texts, each text once.  A crate without a text stops the build unless
its declared grant is covered below, so an archive cannot go out without one.
An archive's files change only when one of these does, not with every change of
NOTICE or licenses/.
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGETS = {"macos-arm64": "aarch64-apple-darwin", "linux-x86_64": "x86_64-unknown-linux-gnu",
           "win-x86_64": "x86_64-pc-windows-msvc"}
TEXT_NAME = re.compile(r"(?i)^(un)?licen[cs]e|^copying|^copyright|^notice|^patents|^third.party.notices"
                       r"|[-_.](licen[cs]e|notice)(\.\w+)?$|^(ofl|ufl)\.txt$|^hack-regular\.txt$")
NOT_TEXT = {".rs", ".py", ".c", ".h", ".go", ".sh", ".pl", ".cmake", ".toml", ".json", ".ttf"}
#: NOTICE entries about the distribution as a whole: they count or list every
#: artifact, and what they say of a crate THIRD-PARTY.txt says in full.
GENERAL = ("Compiled artifacts", "Vendored Rust crates", "12. Compiled helpers", "16. Generated kernel packs",
           "19. Fixes brought", "Data services", "Optional NVIDIA", "Material removed")
#: Collections of all crate texts, which THIRD-PARTY.txt replaces.
COLLECTED = re.compile(r"THIRD-PARTY|RUST-REGISTRY")
#: Crates whose NOTICE entry doesn't name their folder.  (Not every vendored
#: crate's name: one is called "settings".)
CALLED = {"hydro-proj": ("PROJ 9.7.1",), "grib-core": ("grib-core",)}
#: No text of their own in the crate; the grant they declare is in this file.
#: Crates that declare Apache-2.0 as one choice are taken under LICENSE.
DECLARED = ((re.compile(r"^(block2?|dispatch|objc.*)$"), "licenses/soundings/LICENSE-objc2-MIT.txt"),
            (re.compile(r"^blosc-src$"), "licenses/LICENSE-c-blosc-BSD-3-Clause.txt"),
            (re.compile(r"^clipboard-win$"), "tools/rustwx/vendor/crates-io/error-code-3.4.0/LICENSE"),   # BSL-1.0, same author
            (re.compile(r"^hexf-parse$"), "licenses/soundings/LICENSE-CC0-1.0.txt"),
            (re.compile(r"^(metrust|wx-(core|field|math|radar)|grib-core|wrf-core)$"), "tools/rustwx/LICENSE"))


def linked(crate: str, programs: list[str], platform: str = "macos-arm64") -> list[dict]:
    """The packages linked into ``programs`` of the workspace ``crate``."""
    done = subprocess.run(["cargo", "metadata", "--offline", "--locked", "--format-version", "1",
                           "--filter-platform", TARGETS[platform]], cwd=ROOT / crate, capture_output=True, encoding="utf-8")
    if done.returncode:
        raise SystemExit(f"archive_licences: {crate}: {done.stderr.strip()[-600:]}")
    found = json.loads(done.stdout)
    packages = {row["id"]: row for row in found["packages"]}
    needs = {node["id"]: [dep["pkg"] for dep in node["deps"] if any(kind["kind"] is None for kind in dep["dep_kinds"])]
             for node in found["resolve"]["nodes"]}
    builds = {target["name"].replace("-", "_"): member for member in found["workspace_members"]
              for target in packages[member]["targets"] if {"bin", "cdylib"} & set(target["kind"])}
    missing = [name for name in programs if name.replace("-", "_") not in builds]
    if missing:
        raise SystemExit(f"archive_licences: {crate} has no target for {', '.join(missing)}")
    todo, seen = [builds[name.replace("-", "_")] for name in programs], set()
    while todo:
        one = todo.pop()
        if one not in seen:
            seen.add(one)
            todo += needs[one]
    return sorted((packages[one] for one in seen), key=lambda row: (row["name"], row["version"]))


def folder(package: dict) -> Path:
    return Path(package["manifest_path"]).resolve().parent


def ours(package: dict) -> bool:
    return "vendor" not in folder(package).relative_to(ROOT).parts


def crate_texts(package: dict) -> list[Path]:
    """The licence files of a vendored crate, with those of the C sources in it, or of the project it is part of."""
    place = folder(package)
    while place.name not in ("vendor", "crates-io") and place != ROOT:
        texts = sorted((path for path in place.rglob("*") if path.is_file() and TEXT_NAME.search(path.name)
                        and path.suffix.lower() not in NOT_TEXT), key=lambda path: path.parts)
        if texts:
            return texts
        place = place.parent
        if (place / "Cargo.toml").is_file() or place.name == "crates":
            continue
        break
    for name, text in DECLARED:
        if name.search(package["name"]):
            return [ROOT / text]
    return []


def own_texts(package: dict) -> list[Path]:
    """The licence and notice files in the folder of a crate of ours: of code ported into it, fonts and data."""
    place = folder(package)
    held = subprocess.run(["git", "-C", str(place), "ls-files"], capture_output=True, encoding="utf-8", check=True).stdout.split("\n")
    found = []
    for path in (place / name for name in held if name):
        inside = path.relative_to(place).parts
        if (TEXT_NAME.search(path.name) and path.suffix.lower() not in NOT_TEXT and not {"vendor", "tests"} & set(inside)
                and not path.name.startswith("THIRD-PARTY-LICENSES")     # the collections beside the maps
                and not any((place.joinpath(*inside[:depth]) / "Cargo.toml").is_file() for depth in range(1, len(inside)))):
            found.append(path)
    return sorted(found, key=lambda path: path.parts)


def notice_entries(text: str) -> list[str]:
    """NOTICE by its ruled lines, a heading between two of them with what follows it."""
    parts = [part.strip("\n") for part in re.split(r"(?m)^(?:-{20,}|={20,})$", text)]
    entries, heading = [], ""
    for part in parts:
        if not part.strip():
            continue
        if len(part.strip()) < 200 and "\n\n" not in part.strip():
            heading += part.strip() + "\n\n"
            continue
        entries.append(heading + part)
        heading = ""
    return entries + ([heading] if heading else [])


def called(packages: list[dict], programs: list[str]) -> set[str]:
    """What a NOTICE entry about these packages names."""
    names = set(programs)
    for package in packages:
        place = folder(package).relative_to(ROOT)
        if ours(package):
            names |= {place.as_posix(), package["name"], *CALLED.get(package["name"], ())}
        elif "crates-io" not in place.parts:
            # tools/rustwx/vendor/<project>
            names |= set(CALLED.get(package["name"], ()))
            names.add("/".join(place.parts[:place.parts.index("vendor") + 2]))
    return names


def notice(text: str, names: set[str]) -> str:
    """The head of NOTICE and the entries that name something in the archive."""
    sought = re.compile("|".join(rf"(?<![\w-]){re.escape(name)}(?![\w-])" for name in sorted(names)))
    head, *entries = notice_entries(text)
    kept = [entry for entry in entries if sought.search(entry) and not entry.lstrip().startswith(GENERAL)]
    if sought.search(head):
        # The first entries have no rules between them: paragraphs.
        kept[:0] = [part for part in head.split("\n\n")[2:] if sought.search(part)]
    kept[:0] = ["\n\n".join(head.split("\n\n")[:2])]
    return ("\n\n" + "-" * 74 + "\n\n").join(part.strip("\n") for part in kept) + "\n"


def with_texts(names: set[str]) -> str:
    """:func:`notice` of this tree, and the texts in licenses/ it points at."""
    entries = notice((ROOT / "NOTICE").read_text(encoding="utf-8"), names)
    pointed = sorted({path for path in re.findall(r"licenses/[\w./+-]*\w", entries)
                      if (ROOT / path).is_file() and not COLLECTED.search(path)})
    entries += "".join(f"\n{'=' * 74}\n{path}\n{'=' * 74}\n\n{(ROOT / path).read_text(encoding='utf-8')}"
                       for path in pointed)
    return entries


def map_texts() -> dict[str, bytes]:
    """Of the map data."""
    return {"LICENSE": (ROOT / "LICENSE").read_bytes(), "NOTICE": with_texts({"basemap", "Map and boundary data"}).encode()}


def texts(crate: str, programs: list[str]) -> dict[str, bytes]:
    """Of ``programs`` from the workspace ``crate``, for a Mac."""
    return texts_of({crate: programs})


def texts_of(programs: dict[str, list[str]], platform: str = "macos-arm64") -> dict[str, bytes]:
    """Of the programs of each workspace, together."""
    packages, seen = [], set()
    with ThreadPoolExecutor(4) as pool:
        found = list(pool.map(lambda row: linked(*row, platform), programs.items()))
    for rows in found:
        for package in rows:
            # one crate is vendored by several workspaces
            key = folder(package) if ours(package) else (package["name"], package["version"], package["source"])
            if key not in seen:
                seen.add(key)
                packages.append(package)
    packages.sort(key=lambda row: (row["name"], row["version"]))
    names = set().union(*(called(packages, wanted) for wanted in programs.values()))
    listed, bodies = [], {}
    for package in packages:
        found, numbers = own_texts(package) if ours(package) else crate_texts(package), []
        for path in found:
            body = path.read_bytes().decode("utf-8", "replace").replace("\r\n", "\n").strip("\n")
            digest = hashlib.sha256(body.encode()).hexdigest()
            numbers.append(bodies.setdefault(digest, (len(bodies) + 1, body))[0])
        if ours(package):
            also = f", text {', '.join(map(str, sorted(set(numbers))))}" if numbers else ""
            listed.append(f"{package['name']} {package['version']}: WOOF's own; LICENSE and NOTICE{also}")
            continue
        grant = package["license"] or "see the text"
        if not numbers and "Apache-2.0" not in grant:
            mit = grant == "MIT" and package.get("repository")
            if not mit:
                raise SystemExit(f"archive_licences: no licence text for {package['name']} {package['version']} "
                                 f"({grant}); add one to DECLARED in {Path(__file__).name}")
            body = f"{package['name']}, {package['repository']}, declares MIT and carries no text of it:\n\n{mit_text()}"
            numbers.append(bodies.setdefault(body, (len(bodies) + 1, body))[0])
        shown = ", ".join(map(str, sorted(set(numbers)))) if numbers else "LICENSE (taken under Apache-2.0)"
        listed.append(f"{package['name']} {package['version']}: {grant}; text {shown}")
    third = ("The programs of this archive are linked from these packages and the Rust standard library\n"
             "(Apache-2.0 OR MIT, taken under Apache-2.0: LICENSE).  The numbers name the texts below.\n\n"
             + "\n".join(listed) + "\n")
    third += "".join(f"\n{'=' * 74}\ntext {number}\n{'=' * 74}\n\n{body}\n" for number, body in bodies.values())
    return {"LICENSE": (ROOT / "LICENSE").read_bytes(), "NOTICE": with_texts(names).encode(),
            "THIRD-PARTY.txt": third.encode()}


def mit_text() -> str:
    """The MIT grant without a copyright line, from the renderer workspace's licence."""
    text = (ROOT / "tools/rustwx/LICENSE").read_text(encoding="utf-8")
    start = text.index("Permission is hereby granted")
    if "Software" not in text[start:]:
        raise SystemExit("archive_licences: tools/rustwx/LICENSE is no MIT text any more")
    return text[start:].strip("\n")


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    from woof import bridge_assets
    for name in sys.argv[1:]:
        held = [row.name for row in bridge_assets.metal_artifacts() if row.crate == name]
        for member, data in texts(name, held).items():
            print(f"{name}: {member} {len(data):,} B")
