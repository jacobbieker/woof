"""metal-woof's programs in parts, each attached to one GitHub release and named by every version that uses it.

    python tools/metal_parts.py pack --out DIR
    python tools/metal_parts.py pin --version X.Y.Z.N --parts DIR --out PINS.json [--no-reuse]

The parts are the map data and the on-demand programs of each native
workspace, each with the licence texts of what is in it
(tools/archive_licences.py).  ``pack`` writes one archive per part from this
checkout's release builds.  A part is named by its content: the names and
SHA-256 of the files in it.

``pin`` writes the pins document of the wheel (woof.bridge_assets) and
``DIR/parts.json``, what .github/ci/attach_bundle.py works from.  A part that
an earlier version's release already holds is pinned there and not attached
again.  That release must be of a version PyPI has, the file must have been put
there by GitHub Actions, and a fresh download of it must have GitHub's recorded
size and SHA-256 and hold exactly this build's files.  In any doubt, and when
GitHub or PyPI does not answer, this version attaches its own copy.

Reuse needs unchanged programs to come out of the build byte for byte the same.
They carry the commit they were built from, so ``build_native.py build
--input-stamps`` stamps the last commit that changed what the workspace is
built from (:func:`input_commit`), not HEAD: its folder with Cargo.lock and
.cargo/config.toml, the shared crates and data it reads
(``NATIVE_BUILD_INPUTS``), and the compiler and flags (:data:`BUILD`).  Apple's
C compiler and SDK come with GitHub's machine and are in no commit; if they
change the programs, the parts are new by their content.
"""
from __future__ import annotations

import argparse
import functools
import hashlib
import http.client
import json
import os
import subprocess
import sys
import time
import tomllib
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import archive_licences  # noqa: E402
from woof import bridge_assets, bridges  # noqa: E402

PLATFORM = bridge_assets.METAL_PLATFORM
PREFIX = "woof-macos-arm64-"
UPLOADER = "github-actions[bot]"
PYPI = "https://pypi.org/pypi/metal-woof/json"
#: The compiler and the flags of the published build.
BUILD = "tools/metal_build.toml"
NO_ANSWER = (OSError, ValueError, KeyError, TypeError, http.client.HTTPException, subprocess.CalledProcessError)


def build_settings() -> dict[str, str]:
    """The environment of the build, from :data:`BUILD`; refuses another compiler than the one named there."""
    named = tomllib.loads((ROOT / BUILD).read_text(encoding="utf-8"))
    said = subprocess.run(["rustc", "--version"], capture_output=True, text=True, check=True).stdout
    if said.split()[1] != named["rust"]:
        raise SystemExit(f"metal_parts: this is {said.strip()}, {BUILD} names {named['rust']}; if pixi.lock has a new "
                         "one, name it there: the commit then marks every program as changed")
    return named["env"]


@functools.lru_cache(maxsize=None)
def input_commit(crate: str) -> str:
    """The last commit that changed what ``crate`` is built from; HEAD where that is not provably the same build."""
    head = _git("rev-parse", "HEAD")
    inputs = bridge_assets.NATIVE_BUILD_INPUTS.get(crate)
    if inputs is None or _git("status", "--porcelain", "--untracked-files=no"):
        return head
    excluded = [f":(exclude){path}" for path in bridge_assets.NATIVE_BUILD_INPUT_EXCLUSIONS.get(crate, ())]
    found = _git("log", "-1", "--format=%H", "HEAD", "--", BUILD, *inputs, *excluded)
    same = found and bridge_assets.native_input_difference(ROOT, crate, found, head) is None
    return found if same else head


def _git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True, check=True).stdout.strip()


# --- pack ------------------------------------------------------------------

def contents() -> dict[str, list[tuple[str, Path, str | None]]]:
    """Part name to its ``(member, file, artifact or None)``."""
    from tools.build_bridge_bundle import collect_assets
    from tools.stage_wheel_bridges import source_path
    parts = {"maps": [(member, path, None) for member, path in collect_assets()
                      if not path.name.startswith("THIRD-PARTY-LICENSES")]}   # of the programs, not of the maps
    for artifact in bridge_assets.metal_artifacts():
        parts.setdefault(_part(artifact.crate), []).append(
            (bridge_assets.artifact_filename(artifact, PLATFORM), source_path(artifact, PLATFORM), artifact.name))
    return parts


def _part(crate: str) -> str:
    return Path(crate).name.replace("_", "-")


def licence_members(part: str) -> dict[str, bytes]:
    """The part's licence texts, under a folder of its own in the staging folder."""
    programs: dict[str, list[str]] = {}
    for artifact in bridge_assets.metal_artifacts():
        if _part(artifact.crate) == part:
            programs.setdefault(artifact.crate, []).append(artifact.name)
    texts = archive_licences.map_texts() if part == "maps" else archive_licences.texts(*next(iter(programs.items())))
    return {f"{bridge_assets.ASSET_ROOT}/{bridge_assets.LICENCE_ROOT}/{part}/{name}": data for name, data in texts.items()}


def content_name(name: str, files: dict[str, str]) -> str:
    """The part's file name: its content's checksum, whatever compressed it."""
    listed = "".join(f"{digest}  {member}\n" for member, digest in sorted(files.items()))
    return f"{PREFIX}{name}-{hashlib.sha256(listed.encode()).hexdigest()[:16]}.zip"


def pack(out: Path) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    made = []
    for name, members in contents().items():
        payloads = {member: path.read_bytes() for member, path, _ in members}
        for member, _, artifact in members:
            if artifact is not None:
                verify_build(artifact, member, payloads[member])
        payloads |= licence_members(name)
        target = out / content_name(name, {m: hashlib.sha256(data).hexdigest() for m, data in payloads.items()})
        with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for member, data in payloads.items():
                info = zipfile.ZipInfo(member, date_time=(1980, 1, 1, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                info.external_attr = (0o100644 if member.startswith(bridge_assets.ASSET_ROOT) else 0o100755) << 16
                archive.writestr(info, data)
        made.append(target)
        print(f"{target.name}: {len(members)} files, {target.stat().st_size:,} B")
    return made


def verify_build(name: str, member: str, payload: bytes) -> None:
    """These bytes are this checkout's build of ``name``, by the stamp and the contract marker in them."""
    artifact = next(row for row in bridge_assets.BUNDLED_ARTIFACTS if row.name == name)
    marker = bridges.BRIDGE_ABI_MARKERS.get(name)
    if (artifact.vendored and marker is None) or (marker is not None and marker not in payload):
        raise SystemExit(f"metal_parts: {member} does not carry this release's {name} contract marker; rebuild it")
    if artifact.vendored:
        return
    head = _git("rev-parse", "HEAD")
    try:
        bridge_assets.verify_source_revision(
            payload, expected=head, label=member,
            equivalent=lambda built: bridge_assets.native_input_difference(ROOT, artifact.crate, built, head))
    except bridge_assets.BridgeAssetError as error:
        raise SystemExit(f"metal_parts: {error}") from error


# --- reuse -----------------------------------------------------------------

def members_of(archive: Path) -> dict[str, tuple[int, str]]:
    with zipfile.ZipFile(archive) as held:
        names = held.namelist()
        if len(names) != len(set(names)):
            raise ValueError(f"{archive.name} holds a name twice")
        return {name: (len(data), hashlib.sha256(data).hexdigest()) for name in names for data in [held.read(name)]}


def published_versions() -> set[str]:
    """The versions PyPI has, without withdrawn ones."""
    with urllib.request.urlopen(PYPI, timeout=30) as answer:
        releases = json.load(answer)["releases"]
    return {version for version, files in releases.items() if any(not row["yanked"] for row in files)}


def held_files(repository: str) -> dict[str, list[tuple[str, dict]]]:
    """Part file name to the ``(release tag, asset)`` of every published version that holds one of that name."""
    done = subprocess.run(["gh", "api", "--paginate", "--slurp", f"repos/{repository}/releases?per_page=100"],
                          capture_output=True, text=True, check=True)
    versions, found = published_versions(), {}
    for release in (row for page in json.loads(done.stdout) for row in page):
        tag = release["tag_name"]
        if release["draft"] or not tag.startswith(bridge_assets.METAL_RELEASE_PREFIX):
            continue
        if tag.removeprefix(bridge_assets.METAL_RELEASE_PREFIX) not in versions:
            continue
        for asset in release["assets"]:
            if (asset["name"].startswith(PREFIX) and asset["state"] == "uploaded"
                    and (asset.get("uploader") or {}).get("login") == UPLOADER):
                found.setdefault(asset["name"], []).append((tag, asset))
    return {name: sorted(rows, key=lambda row: row[1]["created_at"]) for name, rows in found.items()}


def download(url: str, target: Path, attempts: int = 3) -> None:
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(url, timeout=60) as answer, target.open("wb") as sink:
                while block := answer.read(1 << 20):
                    sink.write(block)
            return
        except OSError:
            if attempt == attempts - 1:
                raise
            time.sleep(5 * 2 ** attempt)


def reusable(own: Path, rows: list[tuple[str, dict]]) -> tuple[str, Path] | None:
    """``(release, downloaded file)`` of the first earlier copy that is right in every respect."""
    wanted = members_of(own)
    for tag, asset in rows:
        copy = own.with_suffix(".earlier")
        try:
            download(f"{bridge_assets.METAL_RELEASES_URL}/{tag}/{own.name}", copy)
            digest = bridge_assets.sha256_file(copy)
            if (copy.stat().st_size, f"sha256:{digest}") != (asset["size"], asset.get("digest")):
                raise ValueError("other bytes than GitHub recorded")
            if members_of(copy) != wanted:
                raise ValueError("other files than this build's")
            return tag, copy
        except (*NO_ANSWER, RuntimeError, zipfile.BadZipFile) as error:
            copy.unlink(missing_ok=True)
            print(f"{own.name} on {tag} is not reused: {error}")
    return None


def pin(version: str, folder: Path, out: Path, reuse: bool) -> dict:
    tag = f"{bridge_assets.METAL_RELEASE_PREFIX}{version}"
    held: dict[str, list[tuple[str, dict]]] = {}
    if reuse:
        try:
            held = held_files(bridge_assets.METAL_RELEASES_URL.split("github.com/")[1].split("/releases")[0])
        except NO_ANSWER as error:
            print(f"::warning::nothing is reused, GitHub or PyPI gave no usable answer: {error!r}")
    artifacts = {bridge_assets.artifact_filename(row, PLATFORM): row.name for row in bridge_assets.metal_artifacts()}
    parts, listed = [], []
    for path in sorted(folder.glob(f"{PREFIX}*.zip")):
        release = tag
        earlier = reusable(path, [row for row in held.get(path.name, []) if row[0] != tag])
        if earlier is not None:
            release, copy = earlier
            os.replace(copy, path)
        size, digest = path.stat().st_size, bridge_assets.sha256_file(path)
        members = members_of(path)
        with zipfile.ZipFile(path) as archive:
            stamps = {stamp for name in members if name in artifacts
                      for stamp in bridge_assets.embedded_source_revisions(archive.read(name))}
        row = [{"bytes": bytes_, "sha256": sha, **({"path": name} if name not in artifacts else
                                                   {"artifact": artifacts[name], "filename": name})}
               for name, (bytes_, sha) in members.items()]
        parts.append({"release": release, "source_revision": stamps.pop() if len(stamps) == 1 else None, "bundle": {"filename": path.name, "bytes": size, "sha256": digest},
                      "binaries": [r for r in row if "artifact" in r], "assets": [r for r in row if "path" in r]})
        listed.append({"filename": path.name, "bytes": size, "sha256": digest, "release": release})
    pinned = {pin["artifact"] for part in parts for pin in part["binaries"]}
    licensed = all(any("/" + bridge_assets.LICENCE_ROOT + "/" in pin["path"] for pin in part["assets"]) for part in parts)
    if pinned != set(artifacts.values()) or not licensed or not any(not part["binaries"] for part in parts):
        raise SystemExit(f"metal_parts: {folder} does not hold every part with its licences; missing "
                         f"{sorted(set(artifacts.values()) - pinned)}")
    document = {"schema": bridge_assets.PINS_SCHEMA, "release": tag, "platforms": {PLATFORM: {"parts": parts}},
                "note": "Written by tools/metal_parts.py from the parts this version uses; each names the release that "
                        "holds it."}
    bridge_assets.parse_pins(document, origin=str(out))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(document, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    (folder / "parts.json").write_text(json.dumps(listed, indent=1) + "\n", encoding="utf-8")
    new = [row for row in listed if row["release"] == tag]
    print(f"{tag}: {len(new)} of {len(listed)} parts are new, {sum(r['bytes'] for r in new):,} of "
          f"{sum(r['bytes'] for r in listed):,} B")
    for row in listed:
        print(f"  {row['release']}  {row['filename']}  {row['bytes']:,} B")
    return document


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="metal_parts", description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    packer = sub.add_parser("pack", help="write the parts from this checkout's builds")
    packer.add_argument("--out", type=Path, required=True)
    pinner = sub.add_parser("pin", help="write the wheel's pins, reusing parts of earlier releases")
    pinner.add_argument("--version", required=True)
    pinner.add_argument("--parts", type=Path, required=True)
    pinner.add_argument("--out", type=Path, required=True)
    pinner.add_argument("--no-reuse", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "pack":
        pack(args.out)
    else:
        pin(args.version, args.parts, args.out, not args.no_reuse)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
