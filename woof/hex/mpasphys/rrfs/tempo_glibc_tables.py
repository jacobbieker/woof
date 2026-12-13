"""The opt-in TEMPO computed tables from a glibc host, for hosts whose libm cannot give their words (macOS).

tempo_table_compute (rust/physics-tables) evaluates compute_drop_evap, compute_efrw, compute_efsw and qi_aut_qs
with the host C library's binary64 exp/log/pow.  On macOS, Apple's libm moves their last bits, so
framework_init_rrfs.tempo_compute_refusal refuses the RRFS/hrrrv5 route there by name.  The words the native
reference gives are glibc's, and glibc's libm is LGPL, so (as with woof.core.glibc239_gpu) they are used only
behind an opt-in and no wheel or default build carries them:

* On a Linux glibc host, ``python tools/tempo_glibc_tables.py --out DIR`` runs tempo_table_compute and writes
  ``DIR/<sha256 of its stdin>.f64`` (its stdout, unchanged) plus ``<sha256>.json`` (the output's sha256, its
  length, the glibc version).  By default it computes the inputs every hail-aware / melting-reflectivity
  combination gives; ``--input FILE`` computes from an input a refused run saved.
* On the Mac, ``WOOF_TEMPO_GLIBC_TABLES=DIR`` (the opt-in) serves those words for the run's own input, keyed by
  the sha256 of the exact bytes tempo_table_compute would have read, after checking the output's recorded sha256
  and length.  An input the directory does not hold is saved as ``DIR/<sha256>.in`` and refused by name, so it
  can be computed on the glibc host with ``--input``.

The words served are the glibc host's stdout byte for byte; nothing is recomputed or overlaid.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

VARIABLE = "WOOF_TEMPO_GLIBC_TABLES"


def directory() -> Path | None:
    """The opt-in's table directory, or None when ``WOOF_TEMPO_GLIBC_TABLES`` is unset."""
    value = os.environ.get(VARIABLE, "").strip()
    return Path(value).expanduser() if value else None


def refusal_suffix() -> str:
    """The sentence a refusal ends with: how to opt in."""
    return (f"; set {VARIABLE}=<dir> to opt in to glibc-computed TEMPO tables (LGPL-derived words; none ship), "
            "made on a Linux glibc host with `python tools/tempo_glibc_tables.py --out <dir>`")


def input_digest(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def serve(payload: bytes, expected_bytes: int, table_dir: Path | None = None) -> bytes:
    """tempo_table_compute's glibc-host stdout for this exact input, verified, or a named refusal."""
    table_dir = directory() if table_dir is None else Path(table_dir)
    if table_dir is None:
        raise ValueError(f"{VARIABLE} is not set")
    key = input_digest(payload)
    words, manifest = table_dir / f"{key}.f64", table_dir / f"{key}.json"
    if not (words.is_file() and manifest.is_file()):
        saved = ""
        try:
            table_dir.mkdir(parents=True, exist_ok=True)
            (table_dir / f"{key}.in").write_bytes(payload)
            saved = f"; the input is saved as {table_dir / (key + '.in')}"
        except OSError:
            pass
        raise ValueError(
            f"{VARIABLE}={table_dir} holds no glibc TEMPO tables for input sha256 {key}{saved}; compute them on a "
            f"Linux glibc host with `python tools/tempo_glibc_tables.py --out <dir> [--input {key}.in]` and copy "
            f"{key}.f64 and {key}.json here")
    record = json.loads(manifest.read_text())
    raw = words.read_bytes()
    if record.get("input_sha256") != key:
        raise ValueError(f"{manifest} records input {record.get('input_sha256')}, not {key}")
    if len(raw) != expected_bytes or record.get("bytes") != expected_bytes:
        raise ValueError(f"{words} holds {len(raw)} bytes (manifest {record.get('bytes')}); "
                         f"the TEMPO tables are {expected_bytes}")
    if hashlib.sha256(raw).hexdigest() != record.get("output_sha256"):
        raise ValueError(f"{words} is not the words its manifest records (sha256 mismatch)")
    return raw


def write_entry(table_dir: Path, payload: bytes, output: bytes, **meta) -> Path:
    """Record one glibc-host computation: ``<sha256>.f64`` (the stdout) and ``<sha256>.json``."""
    table_dir = Path(table_dir)
    table_dir.mkdir(parents=True, exist_ok=True)
    key = input_digest(payload)
    (table_dir / f"{key}.f64").write_bytes(output)
    record = dict(input_sha256=key, output_sha256=hashlib.sha256(output).hexdigest(), bytes=len(output), **meta)
    path = table_dir / f"{key}.json"
    path.write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")
    return path
