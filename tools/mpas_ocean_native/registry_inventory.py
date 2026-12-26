"""The MPAS-Ocean v8.4.2 stream inventory: every namelist option and every
field of the build's preprocessed Registry.

``src/core_ocean/Registry.xml`` includes the init mode's, the tracer groups'
and the analysis members' Registries through cpp; the build writes the
result to ``src/core_ocean/Registry_processed.xml`` (``build.sh``). This
reads that file and writes ``woof/hex/mpas_ocean/data/registry-stream.json``:

- ``options``: name, type, default, namelist record and the record's run
  modes (empty: every mode) of every option, so
  ``woof hex ocean run`` accepts a namelist MPAS writes (and refuses a name
  MPAS does not know);
- ``dims``: every dimension with its definition (``nCells+1``, ``2``, ...);
- ``fields``: every field by name with its var_struct path, type, Fortran
  dimensions, ``default_value``, packages and, for a constituent of a
  ``var_array`` (``temperature`` of ``activeTracers``), the array and the
  constituent's 1-based index. A name the Registry declares in several
  structs (the scratch structs) keeps its first declaration;
- ``streams``: the Registry's immutable streams (``mesh``, ``input``,
  ``restart``, ...) by name and run mode (``mesh@forward``: a stream each
  mode in its ``mode`` attribute reads), with their members: ``var``,
  ``var_array``, ``var_struct`` and nested ``stream`` names, each with its
  packages.

    python tools/mpas_ocean_native/registry_inventory.py \\
        <build>/src/core_ocean/Registry_processed.xml \\
        woof/hex/mpas_ocean/data/registry-stream.json
"""
from __future__ import annotations

import hashlib
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

#: the v8.4.2 pin (MPAS-Dev/MPAS-Model) and its unprocessed Registry
PIN = "f34984b2c89353cf31c235b08d3b4acd96b37bb3"
REGISTRY_SHA256 = "818ffa800ef3a9140a4d75b2db63089dfb2088ede8e3a8157236da037e2ea50e"


def inventory(path: Path) -> dict:
    raw = path.read_bytes()
    # cpp leaves blank lines ahead of the XML declaration
    root = ET.fromstring(raw.lstrip())
    options = []
    for record in root.iter("nml_record"):
        for o in record.iter("nml_option"):
            options.append({"name": o.get("name"), "type": o.get("type"), "default": o.get("default_value"),
                            "record": record.get("name"), "mode": record.get("mode") or ""})
    dims = [{"name": d.get("name"), "definition": d.get("definition")} for d in root.iter("dim")]
    fields: dict[str, dict] = {}

    def add(name: str, entry: dict) -> None:
        fields.setdefault(name, entry)

    def walk(struct, path: list[str], time_levs: int) -> None:
        for child in struct:
            if child.tag == "var_struct":
                walk(child, path + [child.get("name")], time_levs)
            elif child.tag == "var" and child.get("type") is not None:
                add(child.get("name"), {"struct": "/".join(path), "type": child.get("type"),
                                        "dims": " ".join((child.get("dimensions") or "").split()),
                                        "default": child.get("default_value"),
                                        "packages": child.get("packages") or struct.get("packages") or "",
                                        "time_levs": time_levs})
            elif child.tag == "var_array":
                members = [v.get("name") for v in child.iter("var")]
                common = {"struct": "/".join(path), "type": child.get("type"),
                          "dims": " ".join((child.get("dimensions") or "").split()),
                          "default": child.get("default_value"),
                          "packages": child.get("packages") or struct.get("packages") or "",
                          "time_levs": time_levs}
                add(child.get("name"), {**common, "constituents": members})
                for i, member in enumerate(members, 1):
                    add(member, {**common, "array": child.get("name"), "index": i})

    for struct in root:
        if struct.tag == "var_struct":
            walk(struct, [struct.get("name")], int(struct.get("time_levs") or 1))
    streams = {}
    for streams_el in root.iter("streams"):
        for stream in streams_el.findall("stream"):
            if stream.get("immutable") != "true":
                continue
            for mode in (stream.get("mode") or "forward;analysis;init").split(";"):
                streams.setdefault(f"{stream.get('name')}@{mode}", {
                    "type": stream.get("type"),
                    "members": [{"kind": m.tag, "name": m.get("name"), "packages": m.get("packages") or ""}
                                for m in stream]})
    return {"schema": "woof.mpas-ocean.registry-stream/v1", "pin": PIN,
            "registry": {"path": "src/core_ocean/Registry.xml", "sha256": REGISTRY_SHA256},
            "processed": {"path": "src/core_ocean/Registry_processed.xml",
                          "sha256": hashlib.sha256(raw).hexdigest()},
            "options": options, "dims": dims, "fields": fields, "streams": streams}


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    data = inventory(Path(argv[0]))
    Path(argv[1]).write_text(json.dumps(data, indent=0, sort_keys=False) + "\n", encoding="utf-8")
    print(f"{len(data['options'])} options, {len(data['fields'])} fields -> {argv[1]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
