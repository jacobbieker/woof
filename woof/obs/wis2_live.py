"""The WIS2 live feed (opt-in): Global Broker notifications -> the archive's objects -> the archive's frames.

The archive reader (:mod:`woof.obs.wis2`, :mod:`woof.obs.wis2_e2s`) reads
``bkr/obs/wis2.icechunk``, which the WIS2 archive builds every 12 h from the
objects that arrived in the Met Office / NOAA Global Cache
(``s3://wis2globalcache``), decoded by its archive targets
(``planetary_datasets.providers.observations.wis2_targets``). This module gets the
same objects as they arrive instead, from the WIS2 Global Broker's notifications,
and runs the same targets over them into a local store laid out like the archive.
The frame builders then read that store unchanged, so ``woof obs wis2 live e2s``
writes the frames ``woof obs wis2 e2s`` would, for a window that the archive has
not reached yet.

Two steps::

    woof obs wis2 live collect --spool DIR --minutes 180
    woof obs wis2 live e2s --spool DIR --init 2026-12-18T00:00Z --out OUT

``collect`` subscribes (MQTT v5 over TLS, QoS 1, clean start) with the public
read-only login every WIS2 Global Broker gives (``everyone`` / ``everyone``,
WMO-No. 1061, Vol. II) and a generic client id (``woof-wis2-<random>``: no user,
host or organisation in it or in the download ``User-Agent``). It keeps the
notifications whose canonical link is the archive's Global Cache (``--any-cache``
also takes the other caches' copies), drops what no archive target reads, and
downloads the rest (or takes the embedded content) after checking each one's
integrity hash. It dedupes as the WIS2 Guide asks, by notification ``id`` and by
``data_id`` (a later ``update`` replaces), and by the archive key. Notifications
wait in a bounded queue (a full queue drops and counts, never blocks the broker's
thread); objects go to a spool directory bounded in bytes and age (the oldest
are evicted first). A lost connection is retried with backoff, moving to the next
broker after repeated failures. ``receipt.json`` in the spool records the brokers,
topics, connected spells and every count.

``e2s`` feeds the spooled objects (oldest arrival first, as the archive does) to the
archive targets with a local store, then runs :func:`woof.obs.wis2_e2s.build` on it.
The receipt says ``store: live:<spool name>`` (no local paths) and carries the
collection's coverage: ``uncovered_s`` counts the window's seconds when no
collection was connected, and ``window_covered`` allows a few minutes of reconnects.
``WOOF_WIS2_LIVE=<spool>`` makes ``--earth2-obs wis2`` (and its merges) read the
live spool the same way instead of the archive.

What needs installing (nothing else in woof does): ``paho-mqtt`` for ``collect``;
``planetary-datasets`` (the archive's own decoders, MIT,
https://github.com/jacobbieker/planetary-datasets) with ``eccodes`` for ``e2s``.
Not the same as the archive in two ways: an object's arrival time is the
notification's ``pubtime`` (the archive takes the cache's object time), and the
objects are the ones the broker announced while subscribed.

Terms: WIS2 core data are under the WMO Unified Data Policy (Resolution 1,
Cg-Ext(2021)); the Global Brokers' public login is for exactly this use. Be
polite to them: one connection, the wildcard the Global Caches themselves use.
"""
from __future__ import annotations

import base64
import datetime as dt
import hashlib
import json
import os
import queue
import secrets
import shutil
import sys
import threading
import time
import urllib.parse
import urllib.request
from collections import Counter, OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

SCHEMA = "woof.wis2-live.v1"
BROKERS = ("globalbroker.meteo.fr", "globalbroker.inmet.gov.br", "gb.wis.cma.cn", "wis2globalbroker.nws.noaa.gov")
PORT = 8883
LOGIN = ("everyone", "everyone")  # the Global Brokers' public read-only login (WIS2 Guide)
TOPICS = ("cache/a/wis2/#",)  # what a Global Cache subscribes to; the targets pick their objects by key
ARCHIVE_CACHE = "https://wis2globalcache.s3.amazonaws.com/"  # the Global Cache the archive copies
CLIENT_PREFIX = "woof-wis2-"
USER_AGENT = "woof-wis2-live"
QUEUE_MAX = 20_000  # notifications waiting for a download
WORKERS = 8
MEMORY = 2_000_000  # ids and data_ids remembered (the WIS2 Guide asks for 60 min)
SPOOL_MAX_BYTES = 20 * 2**30
KEEP_HOURS = 51.0  # HealDA v2's 48 h window and a margin
FAILURES_PER_BROKER = 3
BACKOFF_S = (1.0, 120.0)
FETCH_TRIES = 3
FETCH_TIMEOUT_S = 60.0
RECEIPT_EVERY_S = 60.0
EVICT_EVERY = 1000  # puts between age checks (a byte overflow is checked on every put)
EVICT_TO = 0.9  # a byte overflow evicts down to this share of the bound (one sort per batch)
MAX_OBJECT_BYTES = 2**30  # a larger download is refused
FUTURE_SKEW = dt.timedelta(minutes=10)  # a pubtime further ahead of the clock is malformed
COVER_GAP_S = 300.0  # uncovered seconds a window may hold and still count as covered
# The objects woof's readers never read (the land target's radar volumes and river gauges: ~3 GB a window).
SKIPPED_PARTS = ("radar", "hydrometric")


class LiveError(RuntimeError):
    """The live feed cannot do what was asked."""


def client_id() -> str:
    """A generic MQTT client id: the prefix and 16 random hex digits."""
    return CLIENT_PREFIX + secrets.token_hex(8)


def _utc(text) -> dt.datetime | None:
    try:
        when = dt.datetime.fromisoformat(str(text).replace("Z", "+00:00"))
    except ValueError:
        return None
    return when if when.tzinfo else when.replace(tzinfo=dt.timezone.utc)


def _stamp(when: dt.datetime | None) -> str | None:
    return None if when is None else when.astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ----------------------------------------------------------------------------- notifications
@dataclass(frozen=True)
class Notice:
    """One WIS2 notification message, as far as the live feed needs it."""

    id: str
    data_id: str
    pubtime: dt.datetime
    topic: str
    href: str
    rel: str  # "canonical" or "update"
    length: int
    integrity: tuple | None  # (method, base64 value)
    content: bytes | None  # embedded data, when the message carries it
    cache: str


def parse_notice(topic: str, payload: bytes) -> Notice | None:
    """A notification from its topic and JSON payload (None: not a usable data notification)."""
    try:
        message = json.loads(payload)
        props = message["properties"]
        pubtime = _utc(props["pubtime"])
        link = next((l for l in message.get("links", ()) if l.get("rel") in ("update", "canonical")), None)
    except (ValueError, KeyError, TypeError, AttributeError):
        return None
    if pubtime is None or link is None or not link.get("href") or not message.get("id"):
        return None
    if pubtime > dt.datetime.now(dt.timezone.utc) + FUTURE_SKEW:  # a skewed clock would age out the spool
        return None
    content = None
    embedded = props.get("content") or {}
    if isinstance(embedded, dict) and embedded.get("value") is not None:
        try:
            raw = embedded["value"].encode() if isinstance(embedded["value"], str) else bytes(embedded["value"])
            content = base64.b64decode(raw) if embedded.get("encoding", "base64") == "base64" else raw
        except (ValueError, TypeError):
            content = None
    integrity = props.get("integrity") or {}
    return Notice(id=str(message["id"]), data_id=str(props.get("data_id") or ""), pubtime=pubtime, topic=topic,
                  href=str(link["href"]), rel=str(link["rel"]), length=int(link.get("length") or 0),
                  integrity=(str(integrity["method"]), str(integrity["value"]))
                  if isinstance(integrity, dict) and integrity.get("method") and integrity.get("value") else None,
                  content=content, cache=str(props.get("global-cache") or ""))


def archive_key(notice: Notice, any_cache: bool = False) -> str | None:
    """The object's key in the archive's Global Cache (``data/<centre>/data/core/...``), or None.

    The archive's cache names it in the link; another cache's copy (``any_cache``) is
    keyed from its topic (``cache/a/wis2/<centre>/data/core/...``) and file name, as
    the archive's cache keys the same object.
    """
    if notice.href.startswith(ARCHIVE_CACHE):
        return urllib.parse.unquote(urllib.parse.urlsplit(notice.href).path.lstrip("/"))
    if not any_cache or urllib.parse.urlsplit(notice.href).scheme != "https":
        return None
    parts = notice.topic.split("/")
    name = urllib.parse.unquote(urllib.parse.urlsplit(notice.href).path.rsplit("/", 1)[-1])
    if len(parts) < 5 or parts[:3] != ["cache", "a", "wis2"] or not name:
        return None
    return "/".join(["data", *parts[3:], name])


def integrity_ok(body: bytes, integrity) -> bool | None:
    """Whether ``body`` matches the notification's hash (None: no hash, or a method hashlib lacks)."""
    if not integrity:
        return None
    method, value = integrity
    name = method.lower().replace("-", "")
    if name not in hashlib.algorithms_available:
        return None
    try:
        return hashlib.new(name, body).digest() == base64.b64decode(value)
    except ValueError:
        return False


class Dedupe:
    """The WIS2 Guide's duplicate rules over bounded memory.

    A notification id seen before is a duplicate. So is a ``data_id`` or archive key
    seen before, unless this copy is an ``update`` published later, which replaces.
    """

    def __init__(self, memory: int = MEMORY):
        self.memory = int(memory)
        self.ids: OrderedDict = OrderedDict()
        self.items: OrderedDict = OrderedDict()  # data_id or key -> pubtime
        self.lock = threading.Lock()

    def _remember(self, table: OrderedDict, key, value) -> None:
        table[key] = value
        table.move_to_end(key)
        while len(table) > self.memory:
            table.popitem(last=False)

    def check(self, notice: Notice, key: str) -> str:
        """``new``, ``update`` or the duplicate's kind (``duplicate_id`` / ``duplicate_data``)."""
        with self.lock:
            if notice.id in self.ids:
                return "duplicate_id"
            self._remember(self.ids, notice.id, True)
            names = [n for n in (notice.data_id and f"id:{notice.data_id}", f"key:{key}") if n]
            seen = [self.items[n] for n in names if n in self.items]
            if seen and not (notice.rel == "update" and notice.pubtime > max(seen)):
                return "duplicate_data"
            for name in names:
                self._remember(self.items, name, notice.pubtime)
            return "update" if seen else "new"

    def forget(self, notice: Notice, key: str) -> None:
        """Forget a copy that could not be had, so another cache's copy of it is taken."""
        with self.lock:
            self.ids.pop(notice.id, None)
            for name in (notice.data_id and f"id:{notice.data_id}", f"key:{key}"):
                if name and self.items.get(name) == notice.pubtime:
                    del self.items[name]


# ----------------------------------------------------------------------------- spool
class Spool:
    """Objects on disk with an append-only index, bounded in bytes and age.

    ``<dir>/objects/<aa>/<sha1 of key>`` holds a body; ``<dir>/index.jsonl`` a line per
    stored object (key, data_id, arrived, size, file). The last line for a key wins.
    """

    def __init__(self, directory, max_bytes: int = SPOOL_MAX_BYTES, keep_hours: float = KEEP_HOURS, wall=None):
        self.dir = Path(directory)
        self.wall = wall or (lambda: dt.datetime.now(dt.timezone.utc))  # ages count from the clock, not pubtimes
        self.max_bytes = int(max_bytes)
        self.keep = dt.timedelta(hours=float(keep_hours))
        self.lock = threading.Lock()
        (self.dir / "objects").mkdir(parents=True, exist_ok=True)
        self.entries: dict[str, dict] = {}
        index = self.dir / "index.jsonl"
        if index.is_file():
            for line in index.read_text(encoding="utf-8").splitlines():
                try:
                    entry = json.loads(line)
                    found = (self.dir / entry["file"]).is_file()
                    key = entry["key"]
                    int(entry["size"]), str(entry["arrived"])
                except (ValueError, KeyError, TypeError):  # a line cut short by a kill, or not ours
                    continue
                if found:
                    self.entries[key] = entry
                else:
                    self.entries.pop(key, None)
        self.bytes = sum(int(e["size"]) for e in self.entries.values())
        self.puts = 0

    def _file(self, key: str) -> str:
        digest = hashlib.sha1(key.encode()).hexdigest()
        return f"objects/{digest[:2]}/{digest}"

    def put(self, key: str, body: bytes, *, data_id: str, arrived: dt.datetime, counts: Counter) -> None:
        """Store (or replace) one object, then evict past the bounds."""
        entry = {"key": key, "data_id": data_id, "arrived": _stamp(arrived), "size": len(body),
                 "file": self._file(key)}
        path = self.dir / entry["file"]
        with self.lock:
            held = self.entries.get(key)
            if held is not None and held["arrived"] > entry["arrived"]:  # a newer copy got here first
                counts["stale_update"] += 1
                return
            path.parent.mkdir(parents=True, exist_ok=True)
            part = path.with_suffix(".part")
            part.write_bytes(body)
            os.replace(part, path)
            old = self.entries.pop(key, None)
            self.bytes += len(body) - (int(old["size"]) if old else 0)
            self.entries[key] = entry
            with open(self.dir / "index.jsonl", "a", encoding="utf-8") as index:
                index.write(json.dumps(entry) + "\n")
            self.puts += 1
            if self.bytes > self.max_bytes or self.puts % EVICT_EVERY == 0:
                self._evict(counts, now=self.wall())

    def _evict(self, counts: Counter, now: dt.datetime) -> None:
        oldest = sorted(self.entries.values(), key=lambda e: e["arrived"])
        cut = _stamp(now - self.keep)
        evicted = False
        target = self.max_bytes * EVICT_TO if self.bytes > self.max_bytes else self.max_bytes
        for entry in oldest:
            too_old = entry["arrived"] < cut
            if not too_old and self.bytes <= target:
                break
            (self.dir / entry["file"]).unlink(missing_ok=True)
            del self.entries[entry["key"]]
            self.bytes -= int(entry["size"])
            counts["spool_evicted_age" if too_old else "spool_evicted_bytes"] += 1
            evicted = True
        if evicted:
            self._compact()

    def _compact(self) -> None:
        tmp = self.dir / "index.jsonl.tmp"
        tmp.write_text("".join(json.dumps(e) + "\n" for e in self.entries.values()), encoding="utf-8")
        os.replace(tmp, self.dir / "index.jsonl")

    def objects(self, start: dt.datetime | None = None, end: dt.datetime | None = None):
        """(key, size, body, arrived) of the objects that arrived in [start, end], oldest first."""
        lo, hi = _stamp(start) or "", _stamp(end) or "9999"
        with self.lock:
            chosen = sorted((e for e in self.entries.values() if lo <= e["arrived"] <= hi),
                            key=lambda e: (e["arrived"], e["key"]))
        for entry in chosen:
            try:
                body = (self.dir / entry["file"]).read_bytes()
            except OSError:
                continue
            yield entry["key"], int(entry["size"]), body, _utc(entry["arrived"])

    def coverage(self) -> tuple[str | None, str | None]:
        """First and last arrival held."""
        with self.lock:
            times = sorted(e["arrived"] for e in self.entries.values())
        return (times[0], times[-1]) if times else (None, None)


# ----------------------------------------------------------------------------- the feed
def http_get(url: str, timeout: float = FETCH_TIMEOUT_S, limit: int = MAX_OBJECT_BYTES) -> bytes:
    """One object from a Global Cache over https (generic User-Agent, at most ``limit`` bytes)."""
    if urllib.parse.urlsplit(url).scheme != "https":
        raise LiveError(f"not an https link: {url}")
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310 - https only, checked above
        body = response.read(limit + 1)
    if len(body) > limit:
        raise LiveError(f"{url} is larger than {limit} bytes")
    return body


class Feed:
    """Notifications in, spooled objects out: filter, dedupe, a bounded queue, downloads.

    Transport-free: :meth:`on_message` takes a topic and payload from whatever
    delivered them (paho's thread in :func:`collect`, recorded fixtures in tests) and
    never blocks.
    """

    def __init__(self, spool: Spool, wants, *, any_cache: bool = False, queue_max: int = QUEUE_MAX,
                 workers: int = WORKERS, fetch=http_get, memory: int = MEMORY, sleep=time.sleep):
        self.spool, self.wants, self.any_cache = spool, wants, bool(any_cache)
        self.fetch, self.sleep = fetch, sleep
        self.dedupe = Dedupe(memory)
        self.queue: queue.Queue = queue.Queue(int(queue_max))
        self.counts: Counter = Counter()
        self.counts_lock = threading.Lock()
        self.workers = [threading.Thread(target=self._work, name=f"wis2-live-{i}", daemon=True)
                        for i in range(max(1, int(workers)))]
        for worker in self.workers:
            worker.start()

    def count(self, name: str, n: int = 1) -> None:
        with self.counts_lock:
            self.counts[name] += n

    def on_message(self, topic: str, payload: bytes) -> None:
        """Take one notification (on the transport's thread): filter, dedupe and queue it."""
        self.count("notifications")
        notice = parse_notice(topic, payload)
        if notice is None:
            self.count("malformed")
            return
        key = archive_key(notice, self.any_cache)
        if key is None:
            self.count("other_cache")
            return
        try:
            wanted = self.wants(key, notice.length)
        except Exception:  # noqa: BLE001 - a selector failure drops one object, never the feed
            wanted = False
        if not wanted:
            self.count("not_read")
            return
        verdict = self.dedupe.check(notice, key)
        if verdict.startswith("duplicate"):
            self.count(verdict)
            return
        try:
            self.queue.put_nowait((notice, key, verdict))
        except queue.Full:
            self.dedupe.forget(notice, key)  # a redelivery or another cache's copy may still be taken
            self.count("dropped_queue_full")

    def _work(self) -> None:
        while (item := self.queue.get()) is not None:
            try:
                self._take(*item)
            except Exception:  # noqa: BLE001 - a failed object never stops the feed
                self.count("failed")
            finally:
                self.queue.task_done()
        self.queue.task_done()

    def _take(self, notice: Notice, key: str, verdict: str) -> None:
        body, source = notice.content, "embedded"
        if body is not None and integrity_ok(body, notice.integrity) is False:
            body = None  # an embedded copy that fails its hash: download instead
        if body is None:
            source = "downloaded"
            for attempt in range(FETCH_TRIES):
                try:
                    body = self.fetch(notice.href)
                    break
                except Exception:  # noqa: BLE001 - retried, then counted
                    if attempt + 1 < FETCH_TRIES:
                        self.sleep(2.0 ** attempt)
            if body is None:
                self.count("download_failed")
                self.dedupe.forget(notice, key)
                return
        if integrity_ok(body, notice.integrity) is False:
            self.count("integrity_failed")
            self.dedupe.forget(notice, key)
            return
        self.spool.put(key, body, data_id=notice.data_id, arrived=notice.pubtime, counts=self.counts)
        self.count(source)
        self.count("updated" if verdict == "update" else "stored")
        self.count("bytes", len(body))

    def drain(self, timeout: float | None = None) -> bool:
        """Wait for the queued notifications to be handled (True when done)."""
        deadline = None if timeout is None else time.monotonic() + timeout
        while self.queue.unfinished_tasks:
            if deadline is not None and time.monotonic() > deadline:
                return False
            time.sleep(0.05)
        return True

    def close(self, timeout: float = 600.0) -> None:
        """Finish the queue and stop the workers."""
        self.drain(timeout)
        while True:  # what a timed-out drain left behind is dropped, so the stop signals fit
            try:
                self.queue.get_nowait()
            except queue.Empty:
                break
            self.queue.task_done()
            self.count("dropped_at_close")
        for _ in self.workers:  # each waits only for a worker to finish the object in hand
            try:
                self.queue.put(None, timeout=FETCH_TIMEOUT_S * FETCH_TRIES)
            except queue.Full:
                break
        for worker in self.workers:
            worker.join(timeout=5)


def paho_client(cid: str):
    """A paho-mqtt v2 client (MQTT v5, TLS, the public login)."""
    try:
        import paho.mqtt.client as mqtt
    except ImportError:
        raise LiveError("the WIS2 live feed needs paho-mqtt (`pip install paho-mqtt`); nothing else in woof does") \
            from None
    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=cid, protocol=mqtt.MQTTv5)
    client.username_pw_set(*LOGIN)
    client.tls_set()
    return client


class Connection:
    """One subscription kept alive: connect, subscribe, pump, and reconnect with backoff.

    ``client_factory(client_id)`` returns a paho-like client (``connect``, ``subscribe``,
    ``loop``, ``disconnect`` and the ``on_connect`` / ``on_message`` / ``on_disconnect``
    callbacks); tests hand in a scripted one.
    """

    def __init__(self, feed: Feed, *, brokers=BROKERS, topics=TOPICS, port: int = PORT,
                 client_factory=paho_client, clock=time.monotonic, sleep=time.sleep, wall=None):
        if not brokers:
            raise LiveError("no broker given")
        self.feed, self.brokers, self.topics, self.port = feed, list(brokers), list(topics), int(port)
        self.client_factory, self.clock, self.sleep = client_factory, clock, sleep
        self.wall = wall or (lambda: dt.datetime.now(dt.timezone.utc))
        self.client_id = client_id()
        self.broker = 0
        self.failures = 0
        self.connected = False
        self.lost = False
        self.spells: list[dict] = []  # connected spells: broker, from, to, why it ended

    # paho callbacks (VERSION2 signatures)
    def _on_connect(self, client, userdata, flags, reason, properties=None):
        if getattr(reason, "is_failure", False) or (isinstance(reason, int) and reason != 0):
            self.feed.count("connect_refused")
            return
        self.connected = True  # failures reset on the first message: a broker that drops at once is left
        self.spells.append({"broker": self.brokers[self.broker], "from": _stamp(self.wall()), "to": None})
        for topic in self.topics:
            client.subscribe(topic, qos=1)

    def _on_message(self, client, userdata, message):
        self.failures = 0
        self.feed.on_message(message.topic, message.payload)

    def _on_disconnect(self, client, userdata, flags=None, reason=None, properties=None):
        if self.connected and self.spells:
            self.spells[-1]["to"] = _stamp(self.wall())
            self.spells[-1]["why"] = str(reason)
        self.connected = False
        self.lost = True

    def _backoff(self) -> float:
        lo, hi = BACKOFF_S
        return min(hi, lo * 2 ** max(0, self.failures - 1))

    def run(self, seconds: float | None, on_tick=None) -> None:
        """Keep subscribed for ``seconds`` (None: until interrupted)."""
        stop = None if seconds is None else self.clock() + float(seconds)
        client = None
        while stop is None or self.clock() < stop:
            if client is None:
                self.lost = False
                client = self.client_factory(self.client_id)
                client.on_connect, client.on_message = self._on_connect, self._on_message
                client.on_disconnect = self._on_disconnect
                try:
                    client.connect(self.brokers[self.broker], self.port, keepalive=60, clean_start=True)
                except Exception:  # noqa: BLE001 - refused, unreachable or TLS: back off, maybe move on
                    client = self._failed(stop)
                    continue
            try:
                rc = client.loop(timeout=1.0)
            except Exception:  # noqa: BLE001 - a broken socket
                rc = -1
            if on_tick is not None:
                on_tick()
            if rc not in (0, None) or self.lost:
                self._on_disconnect(client, None, reason=f"loop rc {rc}")
                try:
                    client.disconnect()
                except Exception:  # noqa: BLE001
                    pass
                client = self._failed(stop)
        if client is not None:
            try:
                client.disconnect()
            except Exception:  # noqa: BLE001
                pass
            self._on_disconnect(client, None, reason="done")

    def _failed(self, stop=None):
        self.failures += 1
        self.feed.count("reconnects")
        if self.failures >= FAILURES_PER_BROKER and len(self.brokers) > 1:
            self.broker = (self.broker + 1) % len(self.brokers)
            self.failures = 1
            self.feed.count("broker_moves")
        wait = self._backoff()
        if stop is not None:
            wait = min(wait, max(0.0, stop - self.clock()))
        if wait > 0:
            self.sleep(wait)
        return None


# ----------------------------------------------------------------------------- the archive targets
LOCAL_ENV = ("ICECHUNK_LOCAL_PATH", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_PROFILE", "ICECHUNK_PREFIX")


def _pd_config():
    try:
        from planetary_datasets import config as pd_config
    except ImportError:
        raise LiveError("the WIS2 live feed decodes with the archive's own targets: install planetary-datasets "
                        "(pip install git+https://github.com/jacobbieker/planetary-datasets) and eccodes") from None
    return pd_config


def _clear_config_cache(pd_config) -> None:
    cache_clear = getattr(getattr(pd_config, "get_config", None), "cache_clear", None)
    if cache_clear is not None:
        cache_clear()


@contextmanager
def _local_env(store_dir: Path):
    """The process seen as local-only while the targets run, then restored.

    ``ICECHUNK_LOCAL_PATH`` is set and the S3 credentials hidden, so a target that
    reads the process-wide configuration writes locally too, never to the archive;
    the caller's environment (an archive read later in the same run) comes back after.
    """
    pd_config = _pd_config()
    saved = {name: os.environ.get(name) for name in LOCAL_ENV}
    os.environ["ICECHUNK_LOCAL_PATH"] = str(store_dir)
    for name in LOCAL_ENV[1:]:
        os.environ.pop(name, None)
    _clear_config_cache(pd_config)
    try:
        yield
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        _clear_config_cache(pd_config)


def _local_config(store_dir: Path):
    """planetary-datasets' configuration for a local store at ``store_dir`` (inside :func:`_local_env`)."""
    pd_config = _pd_config()
    config = pd_config.Config(icechunk_local_path=Path(store_dir), scratch_dir=Path(store_dir) / "scratch")
    if not config.use_local_store:
        raise LiveError("planetary-datasets did not take the local store")
    return config


class ArchiveTargets:
    """The archive's decoders (planetary-datasets' WIS2 targets) writing a local store."""

    def __init__(self, store_dir, names=None):
        self.store_dir = Path(store_dir)
        self.names = names
        self._selectors = None

    def _modules(self):
        from planetary_datasets.providers.observations import wis2_land_hydrometric as hydrometric
        from planetary_datasets.providers.observations import wis2_land_radar as radar
        from planetary_datasets.providers.observations import wis2_targets as targets
        return targets, radar, hydrometric

    def skipped(self, key: str, size: int = 0) -> bool:
        """Objects woof never reads (radar volumes, river gauges)."""
        _, radar, hydrometric = self._modules()
        return bool(radar.wants(key, size) or radar.wants_gamic(key, size) or hydrometric.wants(key, size))

    def ready(self) -> "ArchiveTargets":
        """Build the selectors (slow: eccodes and the targets import) before a broker connection waits on them."""
        if self._selectors is None:
            targets, _, _ = self._modules()
            with _local_env(self.store_dir / "selectors"):
                self._selectors = targets.build_targets(_local_config(self.store_dir / "selectors"), self.names)
        return self

    def wants(self, key: str, size: int = 0) -> bool:
        """Whether some archive target reads the object (and woof reads what it makes)."""
        self.ready()
        return not self.skipped(key, size) and any(t.wants(key, size) for t in self._selectors)

    def ingest(self, objects, start: dt.datetime, end: dt.datetime, partition: str) -> dict:
        """Feed ``objects`` ((key, size, body, arrived), oldest first) to fresh targets; their summaries."""
        targets, _, _ = self._modules()
        if self.store_dir.exists():
            shutil.rmtree(self.store_dir)
        self.store_dir.mkdir(parents=True)
        with _local_env(self.store_dir):
            built = targets.build_targets(_local_config(self.store_dir), self.names)
            for target in built:
                target.prepare(partition)
            route = targets.Router(built)
            fed = 0
            for key, size, body, arrived in objects:
                if not self.skipped(key, size) and any(t.wants(key, size) for t in built):
                    route(key, size, body, arrived)
                    fed += 1
            summaries = targets.run_targets(built, start, end, partition)
        return {"objects_fed": fed, "targets": summaries}

    def open(self):
        """The local store's root group and snapshot id."""
        import icechunk
        import zarr
        from planetary_datasets.providers.observations import wis2_targets as targets
        with _local_env(self.store_dir):
            config = _local_config(self.store_dir)
        repo = icechunk.Repository.open(icechunk.local_filesystem_storage(str(config.local_store_path(
            targets.STORE_PREFIX))))
        session = repo.readonly_session("main")
        return zarr.open_group(session.store, mode="r"), session.snapshot_id


# ----------------------------------------------------------------------------- entry points
def _read_receipt(spool_dir: Path) -> dict:
    path = Path(spool_dir) / "receipt.json"
    try:
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    except (OSError, ValueError):
        return {}


def _write_receipt(spool_dir: Path, receipt: dict) -> None:
    path = Path(spool_dir) / "receipt.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def collect(spool_dir, *, minutes: float | None, brokers=BROKERS, topics=TOPICS, any_cache: bool = False,
            max_bytes: int = SPOOL_MAX_BYTES, keep_hours: float = KEEP_HOURS, workers: int = WORKERS,
            queue_max: int = QUEUE_MAX, wants=None, client_factory=paho_client, fetch=http_get,
            clock=time.monotonic, sleep=time.sleep) -> dict:
    """Subscribe for ``minutes`` (None: until interrupted), spooling what the archive targets read.

    The spool's ``receipt.json`` is rewritten every minute and at the end; a later
    collection into the same spool adds a session to it.
    """
    spool_dir = Path(spool_dir)
    spool = Spool(spool_dir, max_bytes=max_bytes, keep_hours=keep_hours)
    if wants is None:  # selectors under <spool>/collect, apart from the store an e2s build replaces
        wants = ArchiveTargets(spool_dir / "collect").ready().wants
    feed = Feed(spool, wants, any_cache=any_cache, queue_max=queue_max, workers=workers, fetch=fetch, sleep=sleep)
    link = Connection(feed, brokers=brokers, topics=topics, client_factory=client_factory, clock=clock, sleep=sleep)
    previous = _read_receipt(spool_dir)
    started = _stamp(dt.datetime.now(dt.timezone.utc))
    last = [clock()]

    def receipt() -> dict:
        first, latest = spool.coverage()
        with feed.counts_lock:
            counts = dict(sorted(feed.counts.items()))
        session = {"client_id": link.client_id, "started": started, "ended": _stamp(dt.datetime.now(dt.timezone.utc)),
                   "brokers": link.brokers, "port": link.port, "topics": link.topics, "any_cache": any_cache,
                   "connected": link.spells, "counts": counts}
        return {"schema": SCHEMA, "spool": spool_dir.resolve().name, "source": "WIS2 Global Broker notifications",
                "archive_cache": ARCHIVE_CACHE, "objects": len(spool.entries), "bytes": spool.bytes,
                "bounds": {"max_bytes": spool.max_bytes, "keep_hours": spool.keep.total_seconds() / 3600,
                           "queue_max": feed.queue.maxsize},
                "coverage": {"first_arrival": first, "last_arrival": latest},
                "licence": "WMO Unified Data Policy (Resolution 1, Cg-Ext(2021)) core data via the WIS2 Global Caches",
                "sessions": [*previous.get("sessions", []), session]}

    def tick() -> None:
        if clock() - last[0] >= RECEIPT_EVERY_S:
            last[0] = clock()
            _write_receipt(spool_dir, receipt())

    try:
        link.run(None if minutes is None else float(minutes) * 60.0, on_tick=tick)
    except KeyboardInterrupt:
        pass
    finally:
        feed.close()
        final = receipt()
        _write_receipt(spool_dir, final)
    return final


def uncovered_seconds(sessions, start: dt.datetime, end: dt.datetime) -> float:
    """Seconds of [start, end] when no collection was connected (from the receipt's connected spells)."""
    spells = []
    for session in sessions or ():
        for spell in session.get("connected") or ():
            lo, hi = _utc(spell.get("from")), _utc(spell.get("to") or session.get("ended"))
            if lo is not None and hi is not None and hi > lo:
                spells.append((max(lo, start), min(hi, end)))
    covered, reach = 0.0, start
    for lo, hi in sorted(s for s in spells if s[1] > s[0]):
        if hi > reach:
            covered += (hi - max(lo, reach)).total_seconds()
            reach = hi
    return round(max(0.0, (end - start).total_seconds() - covered), 3)


def store_label(spool_dir) -> str:
    """The ``store`` a live build's receipt names."""
    return f"live:{Path(spool_dir).resolve().name}"  # the name only: receipts carry no local paths


def e2s(spool_dir, init, out_dir, *, streams=None, window_hours=None, box=None, decoder=None, amv_direct=()) -> dict:
    """:func:`woof.obs.wis2_e2s.build` over the spooled objects of the window around ``init``.

    The objects that arrived from the window's start (less the archive's look-back)
    to its end go through the archive targets into ``<spool>/e2s-store``; the frames are
    built from it. The receipt names the live spool and its coverage. ``amv_direct``
    is :func:`woof.obs.wis2_e2s.build`'s (the GOES / Himawari AMVs WIS2 lacks).
    """
    import numpy as np

    from woof.obs import wis2, wis2_e2s
    spool_dir = Path(spool_dir)
    if not (spool_dir / "index.jsonl").is_file():
        raise wis2.Wis2Error(f"{spool_dir} holds no live WIS2 spool (run `woof obs wis2 live collect` first)")
    streams = wis2_e2s.HEALDA_STREAMS if streams is None else tuple(streams)
    window_hours = wis2_e2s.WINDOW_HOURS if window_hours is None else tuple(int(h) for h in window_hours)
    box = wis2_e2s.GLOBE if box is None else box
    at = np.datetime64(wis2._naive(init), "s")
    start = (at + np.timedelta64(int(window_hours[0]), "h")).astype(object).replace(tzinfo=dt.timezone.utc)
    end = (at + np.timedelta64(int(window_hours[1]), "h")).astype(object).replace(tzinfo=dt.timezone.utc)
    spool = Spool(spool_dir, max_bytes=sys.maxsize, keep_hours=1e9)
    decoder = decoder or ArchiveTargets(spool_dir / "e2s-store")
    # Reports reach the cache after their time; the archive's windows are by arrival, so objects that
    # arrived up to the window's end plus a day are fed (the readers cut by observation time).
    fed_from, fed_to = start - dt.timedelta(hours=12), end + dt.timedelta(hours=24)
    partition = f"live_{start:%Y%m%dT%H%M}_{end:%Y%m%dT%H%M}"
    ingest = decoder.ingest(spool.objects(fed_from, fed_to), fed_from, fed_to, partition)
    root, snapshot = decoder.open()
    receipt = wis2_e2s.build(init, out_dir, streams=streams, window_hours=window_hours, root=root,
                             snapshot=snapshot, box=box, amv_direct=amv_direct)
    first, latest = spool.coverage()
    sessions = _read_receipt(spool_dir).get("sessions", [])
    uncovered = uncovered_seconds(sessions, start, end)
    receipt["store"] = store_label(spool_dir)
    receipt["live"] = {"schema": SCHEMA, "spool": store_label(spool_dir)[5:],
                       "coverage": {"first_arrival": first, "last_arrival": latest},
                       "uncovered_s": uncovered, "window_covered": uncovered <= COVER_GAP_S,
                       "fed": {"from": _stamp(fed_from), "to": _stamp(fed_to), **ingest},
                       "collection": {"sessions": sessions}}
    (Path(out_dir) / "wis2-e2s.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


# ----------------------------------------------------------------------------- command line
def _cli_collect(args) -> int:
    try:
        receipt = collect(args.spool, minutes=args.minutes, brokers=args.broker or BROKERS,
                          topics=args.topic or TOPICS, any_cache=args.any_cache,
                          max_bytes=int(args.max_gb * 2**30), keep_hours=args.keep_hours, workers=args.workers)
    except LiveError as error:
        print(f"woof obs wis2 live collect: {error}", file=sys.stderr)
        return 1
    print(json.dumps({k: receipt[k] for k in ("objects", "bytes", "coverage")} |
                     {"counts": receipt["sessions"][-1]["counts"]}, indent=2))
    return 0


def _cli_e2s(args) -> int:
    from woof.obs import wis2, wis2_e2s
    streams = tuple(s.strip() for s in args.streams.split(",") if s.strip())
    try:
        receipt = e2s(args.spool, dt.datetime.fromisoformat(args.init.replace("Z", "+00:00")), args.out,
                      streams=streams, window_hours=tuple(args.window))
    except (LiveError, wis2.Wis2Error, wis2_e2s.E2SError) as error:
        print(f"woof obs wis2 live e2s: {error}", file=sys.stderr)
        return 1
    print(json.dumps({k: receipt[k] for k in ("store", "init", "start", "end", "streams")} |
                     {"coverage": receipt["live"]["coverage"], "window_covered": receipt["live"]["window_covered"]},
                     indent=2))
    return 0


def register_cli(sub) -> None:
    """``woof obs wis2 live``: the live feed (``collect``) and frames from it (``e2s``)."""
    from woof.obs import wis2_e2s
    live = sub.add_parser("live", help="the WIS2 live feed (opt-in): Global Broker notifications into a spool, "
                                       "and the archive's frames from it")
    live_sub = live.add_subparsers(dest="obs_wis2_live_command", required=True)
    c = live_sub.add_parser("collect", help="subscribe to a WIS2 Global Broker and spool the objects the "
                                            "archive targets read (needs paho-mqtt)")
    c.add_argument("--spool", required=True, help="spool directory (objects, index.jsonl, receipt.json)")
    c.add_argument("--minutes", type=float, default=None, help="how long to stay subscribed (default: until "
                                                               "interrupted)")
    c.add_argument("--broker", action="append", help=f"broker host, repeatable, in failover order (default: "
                                                     f"{', '.join(BROKERS)})")
    c.add_argument("--topic", action="append", help=f"topic filter, repeatable (default: {', '.join(TOPICS)})")
    c.add_argument("--any-cache", action="store_true", help="also take other Global Caches' copies (default: "
                                                            "only the archive's cache, " + ARCHIVE_CACHE + ")")
    c.add_argument("--max-gb", type=float, default=SPOOL_MAX_BYTES / 2**30, help="spool size bound; the oldest "
                                                                                 "objects go first (default 20)")
    c.add_argument("--keep-hours", type=float, default=KEEP_HOURS, help="drop objects older than this (default 51)")
    c.add_argument("--workers", type=int, default=WORKERS, help="download threads (default 8)")
    c.set_defaults(func=_cli_collect)
    e = live_sub.add_parser("e2s", help="the Earth2Studio DA frames of `woof obs wis2 e2s`, from the spool "
                                        "(needs planetary-datasets and eccodes)")
    e.add_argument("--spool", required=True, help="a spool `collect` wrote")
    e.add_argument("--init", required=True, help="analysis time, ISO 8601 UTC")
    e.add_argument("--out", required=True, help="directory for <stream>.parquet and wis2-e2s.json")
    e.add_argument("--streams", default=",".join(wis2_e2s.HEALDA_STREAMS),
                   help=f"comma list of {', '.join(wis2_e2s.STREAMS)} (default: HealDA v2's)")
    e.add_argument("--window", nargs=2, type=int, default=list(wis2_e2s.WINDOW_HOURS), metavar=("FROM_H", "TO_H"),
                   help="window around --init in hours (default HealDA v2's -45 3)")
    e.set_defaults(func=_cli_e2s)


__all__ = ["ARCHIVE_CACHE", "ArchiveTargets", "BROKERS", "Connection", "Dedupe", "Feed", "LiveError", "Notice",
           "SCHEMA", "Spool", "TOPICS", "archive_key", "client_id", "collect", "e2s", "integrity_ok",
           "parse_notice", "register_cli", "store_label"]
