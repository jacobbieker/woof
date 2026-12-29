"""metal-woof-data: the data sets of metal-woof that rarely change, as a PyPI package of their own.

Each metal-woof release uploads its whole wheel again, and PyPI refuses a wheel
above 104,857,600 bytes.  The files stay where they are in this tree; this tool
copies them into the package, and ``woof.shared_data`` reads either place.

The metal-woof wheel leaves a set out only when ``metal-woof-data/published.json``
says that PyPI has the same bytes (tools/metal_woof_project.py).  A set that
changed goes back into the wheel by itself, until a new version of the package
is published and recorded here.

    python tools/metal_woof_data.py stage DIR      the package's project, ready for `python -m build --wheel DIR`
    python tools/metal_woof_data.py record WHEEL   write published.json from the wheel PyPI serves
"""
from __future__ import annotations

import argparse
import hashlib
import json
import lzma
import shutil
import sys
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DISTRIBUTION = "metal-woof-data"
PACKAGE = "metal_woof_data"
MANIFEST = "MANIFEST.json"

#: Each set: the files, as patterns under ``woof``.  A set is in the wheel or in the package, never half.  Every one has
#: its source and licence in metal-woof-data/NOTICE.  Not here: data/fast_sbm, data/soil/ruc-soil-class-hrrr-conus-v4.npz,
#: hex/data/albedo-places and hex/data/published-plant-cover (their sources state no terms this tree records), and
#: data/wrf_radiation (its readers are part of recorded source identities).
SETS = {
    "tempo": ("data/tempo/*",),
    "udm": ("data/udm/*",),
    "p3": ("data/p3/**/*",),
    "snow_papers": ("data/snow_papers/*",),
    "modal_optics": ("data/chem/modal_optics/*",),
    "gem15_index": ("data/gem15_index.v1.json.gz",),
    "gfdleta": ("data/gfdleta/*",),
    "soil": ("data/soil/land-state.v1.json", "data/soil/htessel-soil-class-*.npz", "data/soil/terra-soil-class-*.npz"),
    "geog_tiles": ("data/geog_tiles/*",),
    "kf_lutab": ("data/kf_lutab/*",),
    "grims": ("data/grims/*",),
    "deng": ("data/deng_tables.bin",),
    "qnse": ("data/qnse/*",),
    "stations": ("data/stations/*",),
    "adjoint_states": ("ad/fixtures/selftest_states.npz",),
}
#: Stored as ``<name>.xz``, as in woof's wheel (woof.packed_data).
XZ = ("data/udm/udm-tables.bin",)
LICENSES = ("LICENSE-WRF-public-domain.txt", "LICENSE-refractiveindex-CC0.txt", "LICENSE-mineral-ri-CC-BY-4.0.html",
            "LICENSE-NLR-solar.txt")


def files(root: Path = REPO) -> dict[str, dict[str, dict]]:
    """Of each set its files under ``root/woof``, with size and SHA-256."""
    out: dict[str, dict[str, dict]] = {}
    for name, patterns in SETS.items():
        rows = {}
        for pattern in patterns:
            found = [path for path in sorted((root / "woof").glob(pattern)) if path.is_file()]
            if not found:
                raise SystemExit(f"nothing in {root / 'woof'} matches {pattern}: bring SETS up to date")
            for path in found:
                data = path.read_bytes()
                rows[path.relative_to(root / "woof").as_posix()] = {"bytes": len(data),
                                                                    "sha256": hashlib.sha256(data).hexdigest()}
        out[name] = rows
    return out


def published(root: Path = REPO) -> dict:
    """``{"version": ..., "sets": ...}`` of the package on PyPI; version null until the first one is there."""
    return json.loads((root / DISTRIBUTION / "published.json").read_text(encoding="utf-8"))


def take_out(root: Path) -> tuple[list[str], str | None]:
    """Delete from ``root``, an exported copy, each set the published package holds: (the sets, the requirement)."""
    record = published(root)
    if record["version"] is None:
        return [], None
    gone = [name for name, rows in files(root).items() if record["sets"].get(name) == rows]
    for name in gone:
        for relative in record["sets"][name]:
            (root / "woof" / relative).unlink()
    return gone, f"{DISTRIBUTION}=={record['version']}" if gone else None


def stage(out: Path, root: Path = REPO) -> dict:
    """Write the package's project to ``out``, a new folder; its manifest."""
    shutil.copytree(root / DISTRIBUTION, out, ignore=shutil.ignore_patterns("published.json", "__pycache__"))
    package = out / PACKAGE
    sets = files(root)
    for rows in sets.values():
        for relative in rows:
            target = package / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            data = (root / "woof" / relative).read_bytes()
            if relative in XZ:
                target.with_name(target.name + ".xz").write_bytes(lzma.compress(data, preset=9 | lzma.PRESET_EXTREME))
            else:
                target.write_bytes(data)
    manifest = {"version": (package / "VERSION").read_text(encoding="utf-8").strip(), "sets": sets}
    (package / MANIFEST).write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    shutil.copy(root / "LICENSE", out / "LICENSE")
    (out / "licenses").mkdir()
    for name in LICENSES:
        shutil.copy(root / "licenses" / name, out / "licenses" / name)
    return manifest


def read_wheel(wheel: Path) -> dict:
    """The manifest of a built wheel, each file checked against it."""
    with zipfile.ZipFile(wheel) as archive:
        manifest = json.loads(archive.read(f"{PACKAGE}/{MANIFEST}"))
        names = set(archive.namelist())
        for rows in manifest["sets"].values():
            for relative, row in rows.items():
                member = f"{PACKAGE}/{relative}"
                data = archive.read(member) if member in names else lzma.decompress(archive.read(member + ".xz"))
                if hashlib.sha256(data).hexdigest() != row["sha256"]:
                    raise SystemExit(f"{wheel.name}: {relative} is not what its manifest says")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("stage").add_argument("out", type=Path)
    for name in ("check", "record"):
        commands.add_parser(name).add_argument("wheel", type=Path)
    args = parser.parse_args(argv)
    if args.command == "stage":
        manifest = stage(args.out)
    else:
        manifest = read_wheel(args.wheel)
        if args.command == "check" and manifest["sets"] != files():
            raise SystemExit(f"{args.wheel.name} does not hold this tree's files")
        if args.command == "record":
            (REPO / DISTRIBUTION / "published.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n",
                                                                encoding="utf-8")
    rows = [row for each in manifest["sets"].values() for row in each.values()]
    print(f"{DISTRIBUTION} {manifest['version']}: {len(manifest['sets'])} sets, {len(rows)} files, "
          f"{sum(row['bytes'] for row in rows):,} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
