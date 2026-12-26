"""The WIS2 live feed (woof.obs.wis2_live) on recorded Global Broker notifications; no network."""
from __future__ import annotations

import base64
import datetime as dt
import hashlib
import json
import os
import re
import sys
import threading
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest

from woof.obs import wis2_e2s, wis2_live

FIXTURES = Path(__file__).resolve().parent / "data" / "wis2_live" / "notifications.jsonl"
UTC = dt.timezone.utc


def _recorded():
    """(topic, payload bytes) of the recorded notifications: three synops, each from several Global Caches."""
    rows = [json.loads(line) for line in FIXTURES.read_text().splitlines()]
    return [(r["topic"], json.dumps(r["payload"]).encode()) for r in rows]


def _edit(payload: bytes, **props) -> bytes:
    message = json.loads(payload)
    for name, value in props.items():
        if name in ("id",):
            message[name] = value
        elif name == "rel":
            message["links"] = [{**l, "rel": value} if l["rel"] in ("canonical", "update") else l
                                for l in message["links"]]
        else:
            message["properties"][name] = value
    return json.dumps(message).encode()


def _feed(tmp_path, *, wants=lambda key, size: True, fetch=None, **kw):
    def no_fetch(url):
        raise AssertionError(f"downloaded {url}; the recorded messages embed their data")
    return wis2_live.Feed(wis2_live.Spool(tmp_path / "spool"), wants, fetch=fetch or no_fetch, workers=2,
                          sleep=lambda s: None, **kw)


def _aws(messages):
    return [(t, p) for t, p in messages if json.loads(p)["properties"]["global-cache"] ==
            "data-metoffice-noaa-global-cache"]


def test_recorded_notifications_parse_and_embedded_data_pass_their_hash():
    notices = [wis2_live.parse_notice(t, p) for t, p in _recorded()]
    assert all(n is not None for n in notices) and len({n.data_id for n in notices}) == 3
    for n in notices:
        assert n.rel == "canonical" and n.content.startswith(b"BUFR") and n.integrity[0] == "sha512"
        assert wis2_live.integrity_ok(n.content, n.integrity) is True
        assert wis2_live.integrity_ok(n.content + b"x", n.integrity) is False
    assert wis2_live.parse_notice("t", b"{not json") is None
    assert wis2_live.parse_notice("t", b'{"id": "x", "properties": {}}') is None


def test_every_caches_copy_keys_as_the_archive_cache_names_it():
    by_data = {}
    for t, p in _recorded():
        n = wis2_live.parse_notice(t, p)
        by_data.setdefault(n.data_id, []).append(n)
    for copies in by_data.values():
        aws = [n for n in copies if n.href.startswith(wis2_live.ARCHIVE_CACHE)]
        assert len(aws) == 1
        key = wis2_live.archive_key(aws[0])
        assert key.startswith("data/") and "/data/core/weather/surface-based-observations/" in key
        assert aws[0].href == wis2_live.ARCHIVE_CACHE + key
        for other in copies:
            if other is aws[0]:
                continue
            assert wis2_live.archive_key(other) is None  # the default: the archive's cache only
            assert wis2_live.archive_key(other, any_cache=True) == key


def test_feed_takes_the_archive_caches_copies_from_their_embedded_data(tmp_path):
    feed = _feed(tmp_path)
    messages = _recorded()
    for topic, payload in messages:
        feed.on_message(topic, payload)
    feed.close()
    c = feed.counts
    assert c["notifications"] == len(messages) and c["stored"] == 3 and c["embedded"] == 3
    assert c["other_cache"] == len(messages) - 3 and c["downloaded"] == 0
    stored = {key: body for key, _, body, _ in feed.spool.objects()}
    for topic, payload in _aws(messages):
        n = wis2_live.parse_notice(topic, payload)
        assert stored[wis2_live.archive_key(n)] == n.content
    assert all(arrived.tzinfo is not None for *_, arrived in feed.spool.objects())


def test_any_cache_keeps_the_first_copy_of_each_item(tmp_path):
    feed = _feed(tmp_path, any_cache=True)
    messages = _recorded()
    for topic, payload in messages:
        feed.on_message(topic, payload)
    feed.close()
    assert feed.counts["stored"] == 3 and feed.counts["duplicate_data"] == len(messages) - 3


def test_resends_updates_unread_and_malformed_messages(tmp_path):
    seen = []
    feed = _feed(tmp_path, wants=lambda key, size: (seen.append(key), "ship" not in key)[1])
    topic, payload = _aws(_recorded())[0]
    feed.on_message(topic, payload)
    feed.on_message(topic, payload)  # the same notification again
    feed.on_message(topic, _edit(payload, id="another-id"))  # the same item, not an update
    later = (wis2_live.parse_notice(topic, payload).pubtime + dt.timedelta(minutes=5)).strftime("%Y-%m-%dT%H:%M:%SZ")
    feed.on_message(topic, _edit(payload, id="update-id", pubtime=later, rel="update"))
    feed.on_message(topic, b"\x00garbage")
    feed.on_message(topic.replace("synop", "ship"),
                    _edit(payload.replace(b"/synop/", b"/ship/"), id="ship-id", data_id="ship"))
    feed.close()
    c = feed.counts
    assert (c["stored"], c["duplicate_id"], c["duplicate_data"], c["updated"], c["malformed"]) == (1, 1, 1, 1, 1)
    assert c["not_read"] == 1  # the selector saw it; it never reached the queue
    (key, _, _, arrived), = feed.spool.objects()
    assert arrived.strftime("%Y-%m-%dT%H:%M:%SZ") == later


def test_a_copy_failing_its_hash_is_refused_and_another_cache_may_supply_it(tmp_path):
    topic, payload = _aws(_recorded())[0]
    message = json.loads(payload)
    good = base64.b64decode(message["properties"]["content"]["value"])
    bad = _edit(payload, content={"encoding": "base64", "value": base64.b64encode(good + b"!").decode()})
    fetched = []
    feed = _feed(tmp_path, fetch=lambda url: (fetched.append(url), good + b"!")[1])
    feed.on_message(topic, bad)
    feed.drain(10)
    assert feed.counts["integrity_failed"] == 1 and fetched  # embedded copy failed: downloaded, failed again
    feed.on_message(topic, _edit(payload, id="second-copy"))  # forgotten, so a later copy is taken
    feed.close()
    assert feed.counts["stored"] == 1


def test_downloads_retry_then_count(tmp_path):
    topic, payload = _aws(_recorded())[0]
    message = json.loads(payload)
    del message["properties"]["content"]
    tries = []

    def flaky(url):
        tries.append(url)
        raise OSError("unreachable")

    feed = _feed(tmp_path, fetch=flaky)
    feed.on_message(topic, json.dumps(message).encode())
    feed.close()
    assert len(tries) == wis2_live.FETCH_TRIES and feed.counts["download_failed"] == 1


def test_a_full_queue_drops_and_counts_without_blocking_the_broker_thread(tmp_path):
    release = threading.Event()

    def slow(url):
        release.wait(10)
        return b""

    feed = _feed(tmp_path, fetch=slow, queue_max=1, any_cache=True)
    feed.workers = feed.workers[:1]
    messages = []
    for i, (topic, payload) in enumerate(_aws(_recorded()) * 4):
        message = json.loads(payload)
        del message["properties"]["content"], message["properties"]["integrity"]
        message["id"] = f"m{i}"
        message["properties"]["data_id"] = f"d{i}"
        for link in message["links"]:
            link["href"] = link["href"].replace(".bufr4", f"_{i}.bufr4")
        messages.append((topic.replace("synop", f"synop{i}"), json.dumps(message).encode()))
    for topic, payload in messages:  # two workers busy, one queued: the rest dropped at once
        feed.on_message(topic, payload)
    assert feed.counts["dropped_queue_full"] >= len(messages) - 3
    dropped_topic, dropped = messages[-1]
    assert feed.dedupe.check(wis2_live.parse_notice(dropped_topic, dropped),
                             wis2_live.archive_key(wis2_live.parse_notice(dropped_topic, dropped), True)) == "new"
    release.set()
    feed.close()


def test_close_never_blocks_on_a_queue_a_timed_out_drain_left_full(tmp_path):
    feed = _feed(tmp_path, queue_max=1)
    busy = threading.Semaphore(0)
    feed._take = lambda *item: (busy.release(), time.sleep(1.0))
    for i in range(len(feed.workers)):  # every worker busy
        feed.queue.put_nowait((f"n{i}", f"k{i}", "new"))
        assert busy.acquire(timeout=5)
    feed.queue.put_nowait(("last", "k", "new"))  # and the queue full again
    t = time.monotonic()
    feed.close(timeout=0.1)
    assert time.monotonic() - t < 5 and feed.counts["dropped_at_close"] == 1
    assert not any(worker.is_alive() for worker in feed.workers)


def test_downloads_are_https_only_and_bounded(monkeypatch):
    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self, n=-1):
            return b"z" * (n if n > 0 else 100)

    monkeypatch.setattr(wis2_live.urllib.request, "urlopen", lambda request, timeout: Response())
    for url in ("file:///etc/passwd", "ftp://example.invalid/x", "http://example.invalid/x"):
        with pytest.raises(wis2_live.LiveError, match="https"):
            wis2_live.http_get(url)
    with pytest.raises(wis2_live.LiveError, match="larger"):
        wis2_live.http_get("https://example.invalid/x", limit=10)
    topic, payload = _aws(_recorded())[0]
    message = json.loads(payload)
    for link in message["links"]:
        link["href"] = "file:///etc/passwd"
    assert wis2_live.archive_key(wis2_live.parse_notice(topic, json.dumps(message).encode()), True) is None
    message["properties"]["pubtime"] = "2999-01-01T00:00:00Z"  # far ahead of the clock: refused
    assert wis2_live.parse_notice(topic, json.dumps(message).encode()) is None


def test_coverage_counts_the_connected_spells():
    t = dt.datetime(2026, 12, 18, 0, tzinfo=UTC)
    sessions = [{"ended": "2026-12-18T02:00:00Z",
                 "connected": [{"from": "2026-12-17T23:00:00Z", "to": "2026-12-18T00:30:00Z"},
                               {"from": "2026-12-18T00:31:00Z", "to": None}]},
                {"connected": [{"from": "2026-12-18T00:20:00Z", "to": "2026-12-18T00:40:00Z"}]}]
    assert wis2_live.uncovered_seconds(sessions, t, t + dt.timedelta(hours=1)) == 0.0
    assert wis2_live.uncovered_seconds(sessions, t, t + dt.timedelta(hours=3)) == 3600.0
    assert wis2_live.uncovered_seconds([], t, t + dt.timedelta(hours=1)) == 3600.0


def test_the_targets_see_a_local_only_environment_and_the_callers_comes_back(monkeypatch, tmp_path):
    import types
    cleared = []
    fake = types.ModuleType("planetary_datasets.config")
    fake.get_config = types.SimpleNamespace(cache_clear=lambda: cleared.append(1))
    monkeypatch.setitem(sys.modules, "planetary_datasets", types.ModuleType("planetary_datasets"))
    monkeypatch.setitem(sys.modules, "planetary_datasets.config", fake)
    sys.modules["planetary_datasets"].config = fake
    monkeypatch.setenv("AWS_PROFILE", "archive")
    monkeypatch.delenv("ICECHUNK_LOCAL_PATH", raising=False)
    with wis2_live._local_env(tmp_path):
        assert os.environ["ICECHUNK_LOCAL_PATH"] == str(tmp_path) and "AWS_PROFILE" not in os.environ
    assert os.environ["AWS_PROFILE"] == "archive" and "ICECHUNK_LOCAL_PATH" not in os.environ and len(cleared) == 2


def test_spool_bounds_and_reload(tmp_path):
    counts = Counter()
    t0 = dt.datetime(2026, 12, 18, 0, tzinfo=UTC)
    spool = wis2_live.Spool(tmp_path, max_bytes=25, keep_hours=1, wall=lambda: t0 + dt.timedelta(minutes=3))
    for i in range(3):
        spool.put(f"data/c/k{i}", b"x" * 10, data_id=f"d{i}", arrived=t0 + dt.timedelta(minutes=i), counts=counts)
    assert counts["spool_evicted_bytes"] == 1 and sorted(spool.entries) == ["data/c/k1", "data/c/k2"]
    spool.put("data/c/k3", b"y", data_id="d3", arrived=t0 + dt.timedelta(hours=2), counts=counts)
    spool._evict(counts, now=t0 + dt.timedelta(hours=2))
    assert counts["spool_evicted_age"] == 2 and list(spool.entries) == ["data/c/k3"]
    again = wis2_live.Spool(tmp_path)
    assert list(again.entries) == ["data/c/k3"] and again.bytes == 1
    assert [o[2] for o in again.objects()] == [b"y"]
    assert len([f for f in (tmp_path / "objects").rglob("*") if f.is_file()]) == 1
    again.put("data/c/k3", b"old", data_id="d3", arrived=t0, counts=counts)  # an older copy, finished late
    assert counts["stale_update"] == 1 and [o[2] for o in again.objects()] == [b"y"]
    with open(tmp_path / "index.jsonl", "a") as index:
        index.write('{"not": "ours"}\n[1, 2]\n')
    assert list(wis2_live.Spool(tmp_path).entries) == ["data/c/k3"]


class ScriptedClient:
    """A paho-like client: connects per ``plan`` and plays messages from ``loop``."""

    log: list = []

    def __init__(self, cid, plan):
        self.cid, self.plan = cid, plan
        self.subscribed = []

    def connect(self, host, port, keepalive=60, clean_start=True):
        ScriptedClient.log.append(("connect", host, port, clean_start, self.cid))
        step = self.plan.pop(0)
        if step == "refuse":
            raise ConnectionRefusedError(host)
        self.script = list(step)

    def subscribe(self, topic, qos=0):
        self.subscribed.append((topic, qos))

    def loop(self, timeout=1.0):
        item = self.script.pop(0) if self.script else ("idle",)
        if item[0] == "connack":
            self.on_connect(self, None, {}, 0, None)
        elif item[0] == "message":
            self.on_message(self, None, SimpleNamespace(topic=item[1], payload=item[2]))
        elif item[0] == "lost":
            self.on_disconnect(self, None, {}, "connection lost", None)
            return 7
        return 0

    def disconnect(self):
        ScriptedClient.log.append(("disconnect", self.cid))


def test_connection_resubscribes_after_a_loss_and_moves_broker_after_failures(tmp_path, monkeypatch):
    messages = _aws(_recorded())
    plan = ["refuse", "refuse", "refuse",
            [("connack",), ("message", *messages[0]), ("lost",)],
            [("connack",), ("message", *messages[1]), ("message", *messages[2])]]
    clients, now, slept = [], [0.0], []

    def factory(cid):
        clients.append(ScriptedClient(cid, plan))
        return clients[-1]

    def clock():
        now[0] += 1.0
        return now[0]

    ScriptedClient.log = []
    feed = _feed(tmp_path)
    link = wis2_live.Connection(feed, brokers=("a.example", "b.example"), topics=("cache/a/wis2/#",),
                                client_factory=factory, clock=clock, sleep=slept.append)
    link.run(30)
    feed.close()
    hosts = [e[1] for e in ScriptedClient.log if e[0] == "connect"]
    assert hosts == ["a.example", "a.example", "a.example", "b.example", "b.example"]
    assert all(e[3] is True for e in ScriptedClient.log if e[0] == "connect")
    assert len({e[4] for e in ScriptedClient.log if e[0] == "connect"}) == 1  # one id per collection
    assert re.fullmatch(r"woof-wis2-[0-9a-f]{16}", link.client_id)
    assert [c.subscribed for c in clients[3:]] == [[("cache/a/wis2/#", 1)]] * 2  # resubscribed, QoS 1
    assert feed.counts["stored"] == 3 and feed.counts["reconnects"] == 4 and feed.counts["broker_moves"] == 1
    assert slept[:3] == [1.0, 2.0, 1.0] and max(slept) <= wis2_live.BACKOFF_S[1]
    assert [s["broker"] for s in link.spells] == ["b.example", "b.example"]
    assert link.spells[0]["to"] and link.spells[0]["why"] == "connection lost" and link.spells[1]["why"] == "done"


def test_collect_writes_a_receipt_with_a_generic_identity(tmp_path):
    import getpass
    import socket
    messages = _recorded()
    plan = [[("connack",)] + [("message", t, p) for t, p in messages]]
    now = [0.0]

    def clock():
        now[0] += 1.0
        return now[0]

    receipt = wis2_live.collect(tmp_path / "spool", minutes=1, brokers=("a.example",), wants=lambda k, s: True,
                                client_factory=lambda cid: ScriptedClient(cid, plan), clock=clock,
                                sleep=lambda s: None, workers=2)
    on_disk = json.loads((tmp_path / "spool" / "receipt.json").read_text())
    assert on_disk == receipt and receipt["schema"] == wis2_live.SCHEMA and receipt["objects"] == 3
    session, = receipt["sessions"]
    assert session["counts"]["stored"] == 3 and session["counts"]["other_cache"] == len(messages) - 3
    assert session["topics"] == list(wis2_live.TOPICS) and receipt["coverage"]["first_arrival"]
    assert re.fullmatch(r"woof-wis2-[0-9a-f]{16}", session["client_id"])
    text = json.dumps(receipt)
    for private in {getpass.getuser(), socket.gethostname().split(".")[0]}:
        if len(private) > 3:
            assert private not in session["client_id"]
    again = wis2_live.collect(tmp_path / "spool", minutes=0, brokers=("a.example",), wants=lambda k, s: True,
                              client_factory=lambda cid: ScriptedClient(cid, [[]]), clock=clock,
                              sleep=lambda s: None, workers=1)
    assert len(again["sessions"]) == 2 and again["objects"] == 3 and "woof-wis2-" in text


def test_downloads_send_only_a_generic_user_agent(monkeypatch):
    seen = {}

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self, n=-1):
            return b"body"

    def urlopen(request, timeout):
        seen.update(request.header_items())
        return Response()

    monkeypatch.setattr(wis2_live.urllib.request, "urlopen", urlopen)
    assert wis2_live.http_get("https://example.invalid/x") == b"body"
    assert seen == {"User-agent": wis2_live.USER_AGENT}


class FakeDecoder:
    """Stands in for the archive targets: records what it is fed and opens a made-up store."""

    def __init__(self, root):
        self.root, self.fed = root, []

    def ingest(self, objects, start, end, partition):
        self.fed = list(objects)
        self.window = (start, end, partition)
        return {"objects_fed": len(self.fed), "targets": {}}

    def open(self):
        return self.root, "LOCAL"


def test_e2s_writes_the_archive_builders_frames_from_the_live_store(tmp_path):
    from tests.test_obs_wis2 import BOX, _land, _ocean, _soundings
    root = {**_land(), **_ocean(), **_soundings()}
    spool = wis2_live.Spool(tmp_path / "spool")
    counts = Counter()
    t = dt.datetime(2008, 2, 5, 11, 30, tzinfo=UTC)
    spool.put("data/x/late", b"2", data_id="b", arrived=t + dt.timedelta(minutes=5), counts=counts)
    spool.put("data/x/early", b"1", data_id="a", arrived=t, counts=counts)
    spool.put("data/x/stale", b"0", data_id="c", arrived=t - dt.timedelta(days=3), counts=counts)
    wis2_live._write_receipt(tmp_path / "spool", {"sessions": [{"connected": [
        {"from": "2008-02-05T10:00:00Z", "to": "2008-02-05T14:00:00Z"}]}]})
    decoder = FakeDecoder(root)
    streams = ("prepbufr", "surface")
    live = wis2_live.e2s(tmp_path / "spool", "2008-02-05T12:00:00", tmp_path / "live", streams=streams,
                         window_hours=(-1, 1), box=BOX, decoder=decoder)
    archive = wis2_e2s.build("2008-02-05T12:00:00", tmp_path / "archive", streams=streams, window_hours=(-1, 1),
                             root=root, snapshot="LOCAL", box=BOX)
    for stream in streams:
        assert (tmp_path / "live" / f"{stream}.parquet").read_bytes() == \
            (tmp_path / "archive" / f"{stream}.parquet").read_bytes()
    assert live["qc"] == archive["qc"] and live["streams"] == archive["streams"]
    assert [k for k, *_ in decoder.fed] == ["data/x/early", "data/x/late"]  # oldest first, the stale one not fed
    assert live["store"] == wis2_live.store_label(tmp_path / "spool") and live["store"].startswith("live:")
    assert live["live"]["fed"]["objects_fed"] == 2 and live["live"]["window_covered"] is True
    assert str(tmp_path) not in json.dumps(live)  # no local paths in the receipt
    assert json.loads((tmp_path / "live" / "wis2-e2s.json").read_text())["store"] == live["store"]


def test_e2s_refuses_a_directory_without_a_spool(tmp_path):
    from woof.obs import wis2
    with pytest.raises(wis2.Wis2Error, match="no live WIS2 spool"):
        wis2_live.e2s(tmp_path, "2008-02-05T12:00:00", tmp_path / "out")


def test_earth2_reads_the_live_spool_only_when_asked(monkeypatch, tmp_path):
    from woof import earth2_run
    calls = []

    def fake(kind):
        def build(spool_or_init, *args, **kw):
            calls.append(kind)
            directory = Path(args[1] if kind == "live" else args[0])
            directory.mkdir(parents=True, exist_ok=True)
            receipt = {"schema": wis2_e2s.SCHEMA, "store": "live:/s" if kind == "live" else "s3://x", "snapshot": "S",
                       "init": "2026-01-15T00:00:00", "window_hours": list(kw["window_hours"]),
                       "box": list(wis2_e2s.GLOBE), "requested": list(kw["streams"]),
                       "channels": {"amsua": {"channels": [1], "antenna_temperature":
                                              {"fitted": earth2_run._amsua_ta_fitted(None)}}},
                       "streams": {s: {"path": f"{s}.parquet", "rows": 0} for s in kw["streams"]},
                       **({"live": {"coverage": {}}} if kind == "live" else {})}
            for s in kw["streams"]:
                (directory / f"{s}.parquet").write_bytes(b"")
            (directory / "wis2-e2s.json").write_text(json.dumps(receipt))
            return receipt
        return build

    monkeypatch.setattr(wis2_e2s, "build", fake("archive"))
    monkeypatch.setattr(wis2_live, "e2s", fake("live"))
    obs = {"window_hours": [-45, 3]}
    when = dt.datetime(2026, 1, 15)
    monkeypatch.delenv("WOOF_WIS2_LIVE", raising=False)
    earth2_run.wis2_observations(tmp_path, when, obs, "wis2")
    earth2_run.wis2_observations(tmp_path, when, obs, "wis2")
    assert calls == ["archive"]  # reused
    monkeypatch.setenv("WOOF_WIS2_LIVE", str(tmp_path / "spool"))
    first = earth2_run.wis2_observations(tmp_path, when, obs, "wis2")
    earth2_run.wis2_observations(tmp_path, when, obs, "wis2")
    assert calls == ["archive", "live", "live"]  # live frames are built every time
    assert first["receipt"]["store"] == "live:/s" and "live" in first["receipt"]
    monkeypatch.delenv("WOOF_WIS2_LIVE")
    back = earth2_run.wis2_observations(tmp_path, when, obs, "wis2")
    assert calls[-1] == "archive" and "live" not in back["receipt"]  # live frames are never reused as archive ones


def test_the_command_line_has_collect_and_e2s():
    import argparse
    from woof.obs import wis2
    parser = argparse.ArgumentParser()
    wis2.register_cli(parser.add_subparsers(dest="obs_command"))
    args = parser.parse_args(["wis2", "live", "collect", "--spool", "s", "--minutes", "5"])
    assert args.func is wis2_live._cli_collect and args.minutes == 5.0 and args.any_cache is False
    args = parser.parse_args(["wis2", "live", "e2s", "--spool", "s", "--init", "2026-12-18T00:00Z", "--out", "o"])
    assert args.func is wis2_live._cli_e2s and args.window == list(wis2_e2s.WINDOW_HOURS)


def test_missing_optional_dependencies_are_named(monkeypatch):
    import builtins
    real = builtins.__import__

    def refuse(name, *a, **kw):
        if name.startswith(("paho", "planetary_datasets")):
            raise ImportError(name)
        return real(name, *a, **kw)

    monkeypatch.setattr(builtins, "__import__", refuse)
    with pytest.raises(wis2_live.LiveError, match="paho-mqtt"):
        wis2_live.paho_client("woof-wis2-0")
    with pytest.raises(wis2_live.LiveError, match="planetary-datasets"):
        wis2_live._local_config(Path("/nonexistent"))


def test_integrity_methods_hashlib_lacks_are_unknown_not_failures():
    assert wis2_live.integrity_ok(b"x", ("no-such-hash", "AA==")) is None
    assert wis2_live.integrity_ok(b"x", None) is None
    digest = base64.b64encode(hashlib.sha256(b"x").digest()).decode()
    assert wis2_live.integrity_ok(b"x", ("SHA-256", digest)) is True
