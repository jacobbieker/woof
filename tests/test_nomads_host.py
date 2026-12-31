"""The NOMADS host is one setting: new host by default, old host as the fallback."""

from __future__ import annotations

import io
from urllib.error import HTTPError, URLError
from urllib.request import Request

import pytest

from woof import fetch_endpoints, nomads_governor as governor

NEW = "nomads.hpc.noaa.gov"
OLD = "nomads.ncep.noaa.gov"
PATH = "/pub/data/nccf/com/hrrr/prod/hrrr.20270126/conus/hrrr.t00z.wrfprsf00.grib2.idx"


class _Answer:
    status = 200

    def __init__(self, url):
        self.url = url

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def close(self):
        pass


@pytest.fixture(autouse=True)
def _quiet(monkeypatch):
    monkeypatch.delenv(governor.NOMADS_HOST_ENV, raising=False)
    monkeypatch.setattr(governor, "pace", lambda *a, **k: None)
    monkeypatch.setenv(governor.STATE_PATH_ENV, "/nonexistent/none")


def _opener(failures):
    seen = []

    def opener(request, timeout=None):
        url = request if isinstance(request, str) else request.full_url
        seen.append(url)
        failure = failures.get(url.split("/")[2])
        if failure is not None:
            raise failure(url)
        return _Answer(url)

    return opener, seen


def _not_found(url):
    return HTTPError(url, 404, "Not Found", {}, io.BytesIO(b""))


def _refused(url):
    return URLError(ConnectionRefusedError("refused"))


def test_default_host_is_the_new_one():
    assert governor.nomads_host() == NEW
    for source in ("gfs", "gdas", "hrrr"):
        assert urlsplit_host(fetch_endpoints.endpoint_named(source, "nomads").base) == NEW
    cap = fetch_endpoints.host_caps()[NEW]
    assert fetch_endpoints.host_worker_cap(OLD, 8) == fetch_endpoints.host_worker_cap(NEW, 8) == cap


def urlsplit_host(url):
    return url.split("/")[2]


def test_setting_overrides_the_ladder(monkeypatch):
    monkeypatch.setenv(governor.NOMADS_HOST_ENV, "mirror.example.org")
    fetch_endpoints.document.cache_clear()
    try:
        assert governor.retarget_nomads(f"https://{OLD}/x") == "https://mirror.example.org/x"
        assert governor.is_nomads_url("https://mirror.example.org/x")
        assert governor.legacy_url("https://mirror.example.org/x") == f"https://{OLD}/x"
    finally:
        monkeypatch.delenv(governor.NOMADS_HOST_ENV)
        fetch_endpoints.document.cache_clear()


def test_both_hosts_are_nomads():
    assert governor.is_nomads_url(f"https://{NEW}{PATH}")
    assert governor.is_nomads_url(f"https://{OLD}{PATH}")
    assert not governor.is_nomads_url("https://noaa-hrrr-bdp-pds.s3.amazonaws.com/x")


def test_new_host_is_asked_first_and_served():
    opener, seen = _opener({})
    governor.paced_urlopen(Request(f"https://{NEW}{PATH}"), opener=opener)
    assert seen == [f"https://{NEW}{PATH}"]


@pytest.mark.parametrize("failure", [_not_found, _refused])
def test_falls_back_to_the_old_host(failure):
    opener, seen = _opener({NEW: failure})
    governor.paced_urlopen(
        Request(f"https://{NEW}{PATH}", headers={"Range": "bytes=0-9"}), opener=opener)
    assert seen == [f"https://{NEW}{PATH}", f"https://{OLD}{PATH}"]


def test_fallback_keeps_request_headers():
    captured = []

    def opener(request, timeout=None):
        captured.append(request)
        if request.full_url.split("/")[2] == NEW:
            raise _not_found(request.full_url)
        return _Answer(request.full_url)

    governor.paced_urlopen(
        Request(f"https://{NEW}{PATH}", headers={"Range": "bytes=0-9"}, method="HEAD"),
        opener=opener)
    assert captured[-1].get_header("Range") == "bytes=0-9"
    assert captured[-1].get_method() == "HEAD"


def test_other_errors_do_not_fall_back():
    for status in (403, 500):
        def failure(url, status=status):
            return HTTPError(url, status, "x", {}, io.BytesIO(b""))
        opener, seen = _opener({NEW: failure})
        with pytest.raises(HTTPError):
            governor.paced_urlopen(Request(f"https://{NEW}{PATH}"), opener=opener)
        assert seen == [f"https://{NEW}{PATH}"]


def test_old_host_failure_is_not_retried():
    opener, seen = _opener({OLD: _not_found})
    with pytest.raises(HTTPError):
        governor.paced_urlopen(f"https://{OLD}{PATH}", opener=opener)
    assert len(seen) == 1


def test_other_hosts_never_fall_back():
    opener, seen = _opener({"example.org": _refused})
    with pytest.raises(URLError):
        governor.paced_urlopen("https://example.org/x", opener=opener)
    assert len(seen) == 1


@pytest.mark.parametrize("value", [
    "https://nomads.hpc.noaa.gov", "nomads.hpc.noaa.gov/", "nomads.hpc.noaa.gov/pub",
    "http://x", "a b", "host:", "host:port", "-bad.example"])
def test_the_setting_must_be_a_bare_host(monkeypatch, value):
    monkeypatch.setenv(governor.NOMADS_HOST_ENV, value)
    with pytest.raises(governor.NomadsHostError):
        governor.nomads_host()


@pytest.mark.parametrize("value", ["mirror.example.org", "mirror.example.org:8443", "localhost"])
def test_a_bare_host_is_accepted(monkeypatch, value):
    monkeypatch.setenv(governor.NOMADS_HOST_ENV, value)
    assert governor.nomads_host() == value


def test_both_hosts_failing_asks_exactly_twice():
    opener, seen = _opener({NEW: _not_found, OLD: _not_found})
    with pytest.raises(HTTPError):
        governor.paced_urlopen(Request(f"https://{NEW}{PATH}"), opener=opener)
    assert seen == [f"https://{NEW}{PATH}", f"https://{OLD}{PATH}"]


def test_the_served_url_is_recorded():
    opener, _ = _opener({})
    assert governor.paced_urlopen(f"https://{NEW}{PATH}", opener=opener).served_url == f"https://{NEW}{PATH}"
    opener, _ = _opener({NEW: _refused})
    assert governor.paced_urlopen(f"https://{NEW}{PATH}", opener=opener).served_url == f"https://{OLD}{PATH}"


def test_the_retry_spends_the_remaining_wait_budget(monkeypatch):
    budgets = []

    def once(request, **kwargs):
        budgets.append(kwargs["max_wait_s"])
        url = request if isinstance(request, str) else request.full_url
        if NEW in url:
            raise _not_found(url)
        return _Answer(url)

    clock = iter([100.0, 104.0])
    monkeypatch.setattr(governor.time, "monotonic", lambda: next(clock))
    monkeypatch.setattr(governor, "_paced_urlopen_once", once)
    governor.paced_urlopen(f"https://{NEW}{PATH}", max_wait_s=10.0)
    assert budgets == [10.0, pytest.approx(6.0)]
