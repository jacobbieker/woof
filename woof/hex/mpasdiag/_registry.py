"""Registry-tree helper shared by the diagnostic modules' ``extend_registry``."""
from __future__ import annotations


def add_diag_field(struct, stream, name: str, row: dict, package: str) -> None:
    """Add field ``name`` to the ``diag`` struct and (when the tree has one) the ``diagnostics`` stream of a
    parsed Registry, unless it is already there. ``row`` is a ``FIELDS`` row; ``package`` gates both entries."""
    import xml.etree.ElementTree as ET
    if struct.find(f"./var[@name='{name}']") is None:
        ET.SubElement(struct, "var", {
            "name": name, "type": "real", "dimensions": " ".join(row["dimensions"]),
            "units": row["attrs"]["units"], "description": row["attrs"]["long_name"],
            "default_value": "0.0", "packages": package})
    if stream is not None and stream.find(f"./var[@name='{name}']") is None:
        ET.SubElement(stream, "var", {"name": name, "packages": package})
