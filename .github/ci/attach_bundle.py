"""Attach a version's new parts to the GitHub release of the version PyPI has just received.

Usage: python attach_bundle.py VERSION FOLDER SHA256SUMS [--dry-run]

FOLDER holds the parts and ``parts.json`` of tools/metal_parts.py, SHA256SUMS
the line of the wheel.  Attaches only the parts ``parts.json`` gives to the
release ``metal-vVERSION``, only when PyPI serves exactly that wheel as VERSION
and the release exists; those on earlier releases must be readable there.
Never creates a release and never replaces or deletes a file: one of the same
name and bytes counts as done, so a second run is safe, and one with other
bytes stops the job.  ``--dry-run`` only reads.  Needs ``gh`` with GH_TOKEN,
and GITHUB_REPOSITORY.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

PROJECT = "metal-woof"
ATTEMPTS = 6


class Stop(Exception):
    """Trying again cannot help."""


def sleep(attempt: int) -> None:
    time.sleep(min(20 * 2 ** attempt, 300))


def gh(*args: str) -> str:
    done = subprocess.run(["gh", *args], capture_output=True, text=True)
    if done.returncode:
        raise OSError(f"gh {args[0]} {args[1]}: {done.stderr.strip()[-400:]}")
    return done.stdout


def sums(path: Path) -> dict[str, str]:
    rows = (line.split(maxsplit=1) for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
    return {Path(name.lstrip("*").strip()).name: digest for digest, name in rows}


def on_pypi(version: str, wheel: str, digest: str) -> None:
    with urllib.request.urlopen(f"https://pypi.org/pypi/{PROJECT}/{version}/json", timeout=30) as answer:
        files = {row["filename"]: row["digests"]["sha256"] for row in json.load(answer)["urls"]}
    if wheel not in files:
        raise OSError(f"PyPI does not list {wheel} yet")
    if files[wheel] != digest:
        raise Stop(f"PyPI's {wheel} is not the wheel of this run")


def release(repository: str, tag: str) -> dict[str, dict]:
    """The release's files by name."""
    try:
        found = json.loads(gh("api", f"repos/{repository}/releases/tags/{tag}"))
    except OSError as error:
        if "HTTP 404" in str(error):
            raise Stop(f"there is no release {tag}; none is made here") from error
        raise
    rows = json.loads(gh("api", "--paginate", "--slurp", f"repos/{repository}/releases/{found['id']}/assets?per_page=100"))
    return {row["name"]: row for page in rows for row in page}


def held(row: dict | None, size: int, digest: str) -> bool:
    """Is the file there already?  Another file under its name stops the job."""
    if row is None:
        return False
    if row["state"] == "uploaded" and row["size"] == size and row.get("digest") == f"sha256:{digest}":
        return True
    raise Stop(f"the release already has another {row['name']} (state {row['state']}, {row['size']} B, "
               f"{row.get('digest')}); nothing is replaced or deleted here, so a person has to look at it")


def readable(url: str, size: int) -> None:
    """The way woof reads it: without a login, by byte range."""
    request = urllib.request.Request(url, headers={"Range": f"bytes={size - 64}-{size - 1}"})
    with urllib.request.urlopen(request, timeout=60) as answer:
        if answer.status != 206 or answer.headers.get("Content-Range") != f"bytes {size - 64}-{size - 1}/{size}":
            raise OSError(f"{url}: no byte range of the attached file")


def dry(repository: str, tag: str, new: list[dict], old: list[dict]) -> str:
    try:
        files = release(repository, tag)
        there = [row["filename"] for row in new if held(files.get(row["filename"]), row["bytes"], row["sha256"])]
        state = f"it has {len(there)} of them already"
    except Stop as error:
        state = str(error)
    lines = [f"dry run, nothing attached. {tag} would get {len(new)} files, {sum(r['bytes'] for r in new):,} B: {state}"]
    lines += [f"  new   {row['filename']}  {row['bytes']:,} B" for row in new]
    lines += [f"  older {row['filename']}  {row['bytes']:,} B  on {row['release']}" for row in old]
    return "\n".join(lines)


def attach(repository: str, version: str, folder: Path, wheel: str, digest: str, dry_run: bool) -> str:
    tag = f"metal-v{version}"
    parts = json.loads((folder / "parts.json").read_text(encoding="utf-8"))
    new, old = [r for r in parts if r["release"] == tag], [r for r in parts if r["release"] != tag]
    for row in new:
        path = folder / row["filename"]
        if (path.stat().st_size, hashlib.sha256(path.read_bytes()).hexdigest()) != (row["bytes"], row["sha256"]):
            raise Stop(f"{path.name} is not the file the build recorded")
    if dry_run:
        return dry(repository, tag, new, old)
    for attempt in range(ATTEMPTS):
        try:
            on_pypi(version, wheel, digest)
            files = release(repository, tag)
            # All of them are looked at before the first is sent.
            missing = [row for row in new if not held(files.get(row["filename"]), row["bytes"], row["sha256"])]
            for row in missing:
                gh("release", "upload", tag, str(folder / row["filename"]), "--repo", repository)
            files = release(repository, tag) if missing else files
            for row in new:
                if not held(files.get(row["filename"]), row["bytes"], row["sha256"]):
                    raise OSError(f"{row['filename']} is not listed yet")
            for row in parts:
                readable(f"https://github.com/{repository}/releases/download/{row['release']}/{row['filename']}", row["bytes"])
            return f"{tag} holds its {len(new)} new files; {len(old)} are on earlier releases"
        except OSError as error:
            print(f"try {attempt + 1} of {ATTEMPTS}: {error}", flush=True)
            if attempt == ATTEMPTS - 1:
                raise Stop(f"not complete after {ATTEMPTS} tries; run this job again: {error}") from error
            sleep(attempt)
    raise AssertionError("unreachable")


def main(argv: list[str]) -> int:
    dry_run = "--dry-run" in argv
    version, folder, recorded = (arg for arg in argv if arg != "--dry-run")
    try:
        ((wheel, digest),) = [row for row in sums(Path(recorded)).items() if row[0].endswith(".whl")]
        print(attach(os.environ["GITHUB_REPOSITORY"], version, Path(folder), wheel, digest, dry_run))
    except Stop as error:
        print(f"::error::{error}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
