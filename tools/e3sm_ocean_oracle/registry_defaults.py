"""Write the defaults of every E3SM v3.2.0 MPAS-Ocean namelist option.

    python registry_defaults.py Registry_processed.xml OUT.json

``Registry_processed.xml`` is the ocean core's Registry.xml after the C
preprocessor, as E3SM's build runs it (``cpp -P -traditional
-DEXCLUDE_INIT_MODE``; build.sh writes it).  The JSON maps each option's
name to its type and default, in the registry's order, without the analysis
members' options (``config_AM_*``: the oracle's config pool leaves them
out, as no compiled routine reads one).  The registry parser writes the
same defaults into ``config_get.inc``'s pool; the oracle cases send every
one of them, so ``ocn_config_init`` finds each name it asks for.
"""
from __future__ import annotations

import json
import sys
import xml.etree.ElementTree as ET


def fortran_value(kind: str, text: str):
    text = text.strip()
    if kind == "logical":
        return text.lower() in (".true.", "true", "t")
    if kind == "integer":
        return int(text)
    if kind == "real":
        return float(text.lower().replace("d", "e"))
    if kind == "character":
        return text
    raise ValueError(f"option type {kind!r}")


def defaults(path: str) -> dict[str, dict]:
    out = {}
    with open(path) as fh:
        root = ET.fromstring(fh.read().lstrip())  # cpp leaves blank lines before the declaration
    for record in root.iter("nml_record"):
        for opt in record.iter("nml_option"):
            name = opt.get("name")
            if name.startswith("config_AM_"):
                continue
            kind = opt.get("type")
            out[name] = {"type": kind, "default": fortran_value(kind, opt.get("default_value")),
                         "record": record.get("name")}
    return out


if __name__ == "__main__":
    table = defaults(sys.argv[1])
    with open(sys.argv[2], "w") as fh:
        json.dump(table, fh, indent=0, sort_keys=False)
        fh.write("\n")
    print(f"{len(table)} options -> {sys.argv[2]}")
