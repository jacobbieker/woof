"""Attach what the newest metal-woof on PyPI fetches from its release and does not find there.

Usage: python attach_missing.py

attach_bundle.py does this straight after an upload.  When it was cancelled or
failed, later runs saw the version on PyPI and skipped it, and its programs
could never be fetched.  So every scheduled run asks here.  What belongs on the
release is read from the wheel PyPI serves: it pins each archive's size and
SHA-256.  The archives come from the run that built that very wheel, whose
source was the version's own tag, and are attached by attach_bundle.py: it
never replaces or deletes a file.  A file with other bytes, an archive that is
gone from an earlier release, or a run whose files have expired fails the job.
Needs ``gh`` with GH_TOKEN (actions: read, contents: write), and
GITHUB_REPOSITORY.
"""
from __future__ import annotations

import hashlib
import http.client
import json
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import attach_bundle as ab  # noqa: E402
import pypi_publish_due  # noqa: E402

PINS = "woof/data/bridges/bridge-pins.json"
ARTIFACT = "metal-woof-bundle"
#: As long as GitHub keeps a run's files: its upload can have been run again late.
BEFORE_UPLOAD = timedelta(days=14)
RUNS = 8


def moment(text: str) -> datetime:
    return datetime.fromisoformat(text.replace("Z", "+00:00"))


def newest(document: dict) -> tuple[str, dict]:
    """The version PyPI received last, and its wheel's row."""
    wheels = [(moment(row["upload_time_iso_8601"]), version, row) for version, rows in document["releases"].items()
              for row in rows if row["filename"].endswith("_arm64.whl") and not row["yanked"]]
    if not wheels:
        raise ab.Stop("PyPI lists no wheel")
    _, version, row = max(wheels, key=lambda found: found[0])
    return version, row


def download(row: dict, path: Path) -> Path:
    with urllib.request.urlopen(row["url"], timeout=120) as answer, path.open("wb") as stream:
        shutil.copyfileobj(answer, stream)
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != row["digests"]["sha256"]:
            raise OSError(f"{row['filename']} did not arrive whole")
    return path


def pinned(wheel: Path) -> list[dict]:
    """The archives the wheel fetches; none for a version from before it fetched any."""
    with zipfile.ZipFile(wheel) as archive:
        platforms = json.loads(archive.read(PINS))["platforms"]
    return [{"release": part["release"], **{key: part["bundle"][key] for key in ("filename", "bytes", "sha256")}}
            for part in platforms.get("macos-arm64", {}).get("parts", [])]


def from_its_run(repository: str, row: dict, wanted: list[dict], folder: Path) -> None:
    """Put the ``wanted`` archives in ``folder``, from the run that built the wheel ``row``."""
    upload = moment(row["upload_time_iso_8601"])
    pages = json.loads(ab.gh("api", "--paginate", "--slurp",
                             f"repos/{repository}/actions/artifacts?name={ARTIFACT}&per_page=100"))
    kept = [found for page in pages for found in page["artifacts"]
            if not found["expired"] and upload - BEFORE_UPLOAD <= moment(found["created_at"]) <= upload]
    kept.sort(key=lambda found: found["created_at"], reverse=True)
    for found in kept[:RUNS]:
        path = folder / "run.zip"
        with path.open("wb") as stream:
            done = subprocess.run(["gh", "api", f"repos/{repository}/actions/artifacts/{found['id']}/zip"],
                                  stdout=stream, stderr=subprocess.PIPE)
        if done.returncode:
            raise OSError(f"the files of an earlier run: {done.stderr.decode(errors='replace').strip()[-400:]}")
        with zipfile.ZipFile(path) as archive:
            names = set(archive.namelist())
            (folder / "SHA256SUMS").write_bytes(archive.read("SHA256SUMS") if "SHA256SUMS" in names else b"")
            its = (ab.sums(folder / "SHA256SUMS").get(row["filename"]) == row["digests"]["sha256"]
                   and all(f"bundle/{part['filename']}" in names for part in wanted))
            for part in wanted if its else ():
                (folder / part["filename"]).write_bytes(archive.read(f"bundle/{part['filename']}"))
        path.unlink()
        if its:
            return
    raise ab.Stop(f"{len(wanted)} files are missing on {wanted[0]['release']}, and no run that built {row['filename']} "
                  "still has them (they are kept 14 days).  Those programs cannot be fetched with this version; "
                  "publish a newer one")


def check(repository: str, folder: Path) -> str:
    version, row = newest(pypi_publish_due.fetch())
    tag = f"metal-v{version}"
    wheel = download(row, folder / "wheel.whl")
    parts = pinned(wheel)
    wheel.unlink()
    if not parts:
        return f"metal-woof {version} fetches nothing from a release"
    new = [part for part in parts if part["release"] == tag]
    files = ab.release(repository, tag) if new else {}
    missing = [part for part in new if not ab.held(files.get(part["filename"]), part["bytes"], part["sha256"])]
    if not missing:
        for part in parts:
            ab.readable(f"https://github.com/{repository}/releases/download/{part['release']}/{part['filename']}", part["bytes"])
        return f"metal-woof {version}: all {len(parts)} files are on their releases"
    print(f"{tag} lacks {len(missing)} of its {len(new)} files", flush=True)
    from_its_run(repository, row, new, folder)
    (folder / "parts.json").write_text(json.dumps(parts), encoding="utf-8")   # the wheel's own words
    return ab.attach(repository, version, folder, row["filename"], row["digests"]["sha256"], False)


def main() -> int:
    last = None
    for attempt in range(ab.ATTEMPTS):
        try:
            with tempfile.TemporaryDirectory() as folder:
                print(check(os.environ["GITHUB_REPOSITORY"], Path(folder)))
            return 0
        except ab.Stop as error:
            print(f"::error::{error}")
            return 1
        except (OSError, ValueError, KeyError, TypeError, zipfile.BadZipFile, http.client.HTTPException) as error:
            last = error
            print(f"try {attempt + 1} of {ab.ATTEMPTS}: {error!r}", flush=True)
            if attempt < ab.ATTEMPTS - 1:
                ab.sleep(attempt)
    print(f"::error::the newest version's files could not all be found on their releases: {last!r}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
