"""Whether publish-metal.yml's schedule should publish a version now.

Usage: python pypi_publish_due.py VERSION

Prints ``due=true`` or ``due=false`` (a GitHub step output) and the reason on
stderr.  Not due: PyPI has VERSION, or received any version in the last
``QUIET_HOURS``.  An unreachable PyPI, or an answer that cannot be read, exits
1: the run stops instead of publishing on a guess.
"""
from __future__ import annotations

import http.client
import json
import sys
import time
import urllib.request
from datetime import datetime, timedelta, timezone

PROJECT = "metal-woof"
# Four tries a day, one version a day.  Under 24 h, so that a late publish does
# not push the next day's to an ever later try.
QUIET_HOURS = 20


def decide(document: dict, version: str, now: datetime) -> tuple[bool, str]:
    """(due, reason) from PyPI's JSON document of the project."""
    releases = document["releases"]
    if releases.get(version):
        return False, f"{PROJECT} {version} is already on PyPI"
    uploads = [(datetime.fromisoformat(f["upload_time_iso_8601"].replace("Z", "+00:00")), v)
               for v, files in releases.items() for f in files]
    if not uploads:
        raise ValueError("PyPI lists no uploaded file")
    when, newest = max(uploads)
    if now - when < timedelta(hours=QUIET_HOURS):
        return False, f"PyPI received {newest} at {when:%Y-%m-%d %H:%M} UTC, under {QUIET_HOURS} h ago"
    return True, f"PyPI's last upload is {newest}, {when:%Y-%m-%d %H:%M} UTC"


def fetch(attempts: int = 4) -> dict:
    request = urllib.request.Request(f"https://pypi.org/pypi/{PROJECT}/json",
                                     headers={"Cache-Control": "no-cache"})
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(request, timeout=30) as answer:
                return json.load(answer)
        except (OSError, ValueError, http.client.HTTPException):
            if attempt == attempts - 1:
                raise
            time.sleep(5 * 2 ** attempt)
    raise AssertionError("unreachable")


def main(argv: list[str]) -> int:
    (version,) = argv
    try:
        due, reason = decide(fetch(), version, datetime.now(timezone.utc))
    except (OSError, ValueError, KeyError, TypeError, AttributeError,
            http.client.HTTPException) as error:
        print(f"::error::no usable answer from PyPI, so nothing is published: {error!r}",
              file=sys.stderr)
        return 1
    print(reason, file=sys.stderr)
    print(f"due={'true' if due else 'false'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
