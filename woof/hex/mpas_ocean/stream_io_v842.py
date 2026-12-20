"""MPAS-Ocean v8.4.2's streams: the namelist, the mesh and init files, the output.

What ``ocean_model``'s forward mode reads and writes through MPAS's stream
layer, for :mod:`woof.hex.mpas_ocean.run_v842` (``woof hex ocean run``):

- :func:`read_namelist`: every v8.4.2 option at its Registry default
  (``data/registry-stream.json``, the build's preprocessed Registry:
  ``tools/mpas_ocean_native/registry_inventory.py``), the namelist's
  settings over them. A name v8.4.2 does not declare is refused by name, as
  MPAS's namelist read stops on it; so is an option outside the port that
  changes the run (a tracer group's ``config_use_*``, an analysis member's
  ``_enable``) when it is not at its default. The init mode's case records
  (``&baroclinic_channel`` ...) are read and, as in MPAS's forward mode,
  not used. woof's own keys (``config_physics_mode``,
  ``woof_quirk_corrections`` and the corrections' keys) are accepted too.
- :func:`read_streams`: a ``streams.ocean``: the ``mesh`` and ``input``
  files and the ``output`` stream's file, interval and members.
- :func:`read_input`: the host pools of a cold start from an MPAS mesh and
  init file (one block owns every cell: ``nCellsSolve = nCells``). Each
  field the Registry's ``mesh`` and ``input`` streams name is read by its
  Registry name (a tracer group by its constituents: ``temperature``,
  ``salinity``); every other field takes its Registry ``default_value``,
  as MPAS allocates it. One block holds the mesh as MPAS's single-task
  decomposition lays it out: the cells in global order, the edges and
  vertices in their first appearance over the cells' ``edgesOnCell`` and
  ``verticesOnCell`` (:func:`local_order`; ``indexToEdgeID`` and
  ``indexToVertexID`` name each one's global id). The local order shows
  where v8.4.2 loops over an extent of the wrong kind (the
  ``normalVelocitySurfaceLayer`` copy runs over the first nCells local
  edges). The connectivity is re-indexed as
  ``mpas_block_creator_reindex_block_fields`` does (an index that names no
  element, 0 in a file, becomes ``n+1``; slots past ``nEdgesOnCell`` keep
  the file's words). The file must hold its elements in global order
  (``indexToCellID`` ... = 1 ... n), as MPAS writes it.
- :func:`write_output` / :func:`append_output`: an MPAS output file: one
  ``Time`` record per write, ``xtime``, every field by its Registry name
  and dimensions (a var_array by its constituents) in global order, the
  garbage elements stripped, the connectivity written with global indices
  (0 where MPAS writes ``UNUSED_*``: ``prewrite_reindex``). Fields the port
  does not carry are not written.

Round trip: a file this module writes reads back to the same pools, word for word.
"""
from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from functools import lru_cache
from importlib.resources import files
from pathlib import Path

import numpy as np

from woof.hex.errors import ConfigurationRefusal

STRLEN = 64
#: the port's own keys an ocean namelist may carry, beyond the Registry's
WOOF_RECORD = "woof"
#: the Registry structs a pool takes its name from (the tracers sub-struct is its own pool)
_ARRAY_DIMS = {"nCells": "C1", "nEdges": "E1", "nVertices": "V1", "nVertLevels": "L", "nVertLevelsP1": "LP1",
               "maxEdges": "ME", "maxEdges2": "ME2", "vertexDegree": "VD", "nAdvectionCells": "NA"}
#: the connectivity MPAS re-indexes (field: (index space, the count of used slots or None for every slot))
CONNECTIVITY = {"cellsOnCell": ("nCells", "nEdgesOnCell"), "edgesOnCell": ("nEdges", "nEdgesOnCell"),
                "verticesOnCell": ("nVertices", "nEdgesOnCell"), "cellsOnEdge": ("nCells", None),
                "verticesOnEdge": ("nVertices", None), "edgesOnEdge": ("nEdges", "nEdgesOnEdge"),
                "cellsOnVertex": ("nCells", None), "edgesOnVertex": ("nEdges", None)}
#: v8.4.2's tracer groups (each a package ``<group>PKG`` under ``config_use_<group>``)
TRACER_GROUPS = ("activeTracers", "debugTracers", "ecosysTracers", "DMSTracers", "MacroMoleculesTracers")
#: the mesh fields ``ocn_forward_mode_init`` derives (mesh_init_v842), beyond the forward table's
MESH_INIT = ("boundaryEdge", "boundaryVertex", "cellMask", "vertexMask", "edgeNormalVectors", "edgeTangentVectors",
             "localVerticalUnitVectors", "cellTangentPlane", "refZMid", "refLayerThickness", "boundaryLayerDepth",
             "maxLevelVertexTop", "edgeSignOnCell", "kiteIndexOnCell")


def _refuse(knob: str, value, reason: str, declaration: str):
    raise ConfigurationRefusal(knob=knob, value=value, reason=reason, declaration=declaration)


@lru_cache(maxsize=None)
def registry() -> dict:
    """The v8.4.2 stream inventory (``data/registry-stream.json``)."""
    return json.loads(files("woof.hex.mpas_ocean").joinpath("data", "registry-stream.json").read_text(
        encoding="utf-8"))


@lru_cache(maxsize=None)
def _port_options() -> frozenset[str]:
    data = json.loads(files("woof.hex.mpas_ocean").joinpath("data", "registry-options.json").read_text(
        encoding="utf-8"))
    return frozenset(o["name"] for o in data["options"])


def _literal(text, kind: str):
    """A Registry ``default_value`` (a Fortran literal, or None: zero) as Python."""
    if text is None:
        return {"logical": False, "integer": 0, "real": 0.0}.get(kind, "")
    text = str(text).strip()
    if kind == "logical":
        return text.strip(".").lower() in ("true", "t")
    if kind == "integer":
        return int(text)
    if kind == "real":
        return float(text.lower().replace("d", "e"))
    return text.strip("'\"")


def _coerce(name: str, value, kind: str):
    if kind == "logical" and isinstance(value, bool):
        return value
    if kind == "integer" and isinstance(value, int) and not isinstance(value, bool):
        return value
    if kind == "real" and isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    if kind == "character" and isinstance(value, str):
        return value
    _refuse(name, value, f"not a {kind} value", f"{name} is a v8.4.2 {kind} option")


def default_config() -> dict:
    """Every v8.4.2 ocean option at its Registry default."""
    return {o["name"]: _literal(o["default"], o["type"]) for o in registry()["options"]}


def _woof_keys() -> set[str]:
    from woof import quirk_corrections as qc
    return {qc.MODE_KEY, qc.UMBRELLA} | {c.key for c in qc.CORRECTIONS if c.route == "mpas_ocean"}


#: tracer-group options the run door admits besides registry-options.json's: the active tracers' surface
#: and interior restoring (plan C3's kernels), whose fields the forcing_data stream reads (C6b, ziso), and
#: their surface bulk forcing (C6c, ISOMIP+ Ocean0: the evaporation and sea-ice fluxes it reads)
TRACER_FORCING_OPTIONS = frozenset({"config_use_activeTracers_surface_restoring",
                                    "config_use_activeTracers_interior_restoring",
                                    "config_use_activeTracers_surface_bulk_forcing"})


def _checked(config: dict) -> None:
    """Refuse an option outside the port that changes the forward run."""
    known = _port_options() | TRACER_FORCING_OPTIONS
    defaults = {o["name"]: o for o in registry()["options"]}
    for name, value in config.items():
        o = defaults.get(name)
        if o is None or name in known:
            continue
        record = o["record"]
        if record.startswith("AM_"):
            from .analysis_v842 import PORTED
            if name.endswith("_enable") and value and record[3:] not in PORTED:
                _refuse(name, value, f"the analysis member {record[3:]} is not ported (MPAS-Ocean plan item P3; "
                        f"ported: {', '.join(PORTED)})", f"{name} = .false.")
        elif o["mode"] and "forward" not in o["mode"].split(";"):
            continue   # an init-mode record: the forward mode reads it and does not use it
        elif value != _literal(o["default"], o["type"]):
            _refuse(name, value, f"&{record} is not ported; only its v8.4.2 default runs",
                    f"{name} = {o['default']} (the Registry default)")
    if config.get("config_use_activeTracers_surface_bulk_forcing") and not config.get(
            "config_use_bulk_thickness_flux"):
        _refuse("config_use_activeTracers_surface_bulk_forcing", True,
                "the run door holds the surface bulk forcing to v8.4.2 only with the bulk thickness flux on "
                "(ISOMIP+ Ocean0); without it the freshwater fields are not allocated in v8.4.2 and the "
                "combination has no native comparison", "config_use_bulk_thickness_flux = .true.")


def read_namelist(path) -> dict:
    """The configuration: the Registry defaults with ``path``'s settings."""
    from woof.fortran_namelist import parse_namelist
    options = {o["name"]: o for o in registry()["options"]}
    woof_keys = _woof_keys()
    spelled = {name.lower(): name for name in (*options, *woof_keys)}   # Fortran names are case blind
    config = default_config()
    for group, table in parse_namelist(path).items():
        for name, values in table.items():
            name = spelled.get(name, name)
            if name not in options and name not in woof_keys:
                _refuse(f"&{group}/{name}", values, "not an MPAS-Ocean v8.4.2 namelist option",
                        "woof hex ocean options lists the ocean core's options")
            if name in options and options[name]["record"].lower() != group.lower():
                _refuse(f"&{group}/{name}", values, f"{name} belongs to &{options[name]['record']}; MPAS's "
                        "namelist read stops on it elsewhere", f"&{options[name]['record']} {name} = ...")
            if len(values) != 1:
                _refuse(name, values, "an ocean option takes one value", f"{name} = <one value>")
            config[name] = values[0] if name in woof_keys else _coerce(name, values[0], options[name]["type"])
    if config["config_ocean_run_mode"] != "forward":
        _refuse("config_ocean_run_mode", config["config_ocean_run_mode"],
                "woof hex ocean run runs the forward mode (the init mode is woof.hex.mpas_ocean.init_v842)",
                "config_ocean_run_mode = 'forward'")
    _checked(config)
    return config


# ---------------------------------------------------------------- streams.ocean


def read_streams(path) -> dict:
    """``streams.ocean``: ``{"mesh": file, "input": file, "output": {"file",
    "interval", "reference_time", "members": [(kind, name)]} | None,
    "streams": {name: {...}}, "inputs": {name: {...}}}`` (``streams``: the
    other output streams, an analysis member's; ``inputs``: the other input
    streams, the transects'), the files relative to the streams file's folder."""
    path = Path(path)
    root = ET.fromstring(path.read_bytes().lstrip())
    out: dict = {"mesh": None, "input": None, "output": None, "streams": {}, "forcing": None, "inputs": {}}
    for stream in root:
        name = stream.get("name")
        template = stream.get("filename_template")
        if name == "forcing_data" and "input" in (stream.get("type") or "input"):
            interval = (stream.get("input_interval") or "initial_only").strip()
            if interval not in ("initial_only", "none"):
                _refuse("streams.forcing_data.input_interval", interval,
                        "the forcing_data stream is read once, at the start; time-varying forcing is not read",
                        'input_interval="initial_only"')
            if interval == "initial_only":
                out["forcing"] = {"file": path.parent / (template or "forcing_data.nc"),
                                  "members": [(m.tag, m.get("name")) for m in stream]}
            continue
        if name not in ("mesh", "input", "output", "restart") and "input" in (stream.get("type") or "").split(";"):
            # another input stream (read by what needs it: transectTransport's transects)
            out["inputs"][name] = {"name": name, "file": path.parent / (template or ""),
                                   "interval": (stream.get("input_interval") or "initial_only").strip(),
                                   "members": [(m.tag, m.get("name")) for m in stream]}
        if name not in ("mesh", "input", "output", "restart") and "output" in (stream.get("type") or ""):
            # an analysis member's stream (refused where a member writes it with a time-stamped template)
            out["streams"][name] = {"file": template, "interval": stream.get("output_interval") or "none",
                                    "reference_time": stream.get("reference_time"),
                                    "members": [(m.tag, m.get("name")) for m in stream]}
        if name in ("mesh", "input") and template:
            out[name] = path.parent / template
        elif name == "output" and "output" in (stream.get("type") or ""):
            if "$" in (template or ""):
                _refuse("streams.output.filename_template", template,
                        "one output file is written; a template with time stamps is not expanded",
                        'filename_template="output.nc" (and filename_interval="none")')
            out["output"] = {"file": template or "output.nc", "interval": stream.get("output_interval") or "none",
                             "reference_time": stream.get("reference_time"),
                             "members": [(m.tag, m.get("name")) for m in stream]}
    return out


# ---------------------------------------------------------------- the pools


def _field(name: str) -> dict | None:
    return registry()["fields"].get(name)


def _pool_of(entry: dict) -> str:
    struct = entry["struct"]
    return "tracers" if struct.startswith("state/tracers") else struct.split("/")[-1]


def _fortran_shape(entry: dict) -> tuple:
    """A Registry field's shape in the stream table's symbols (``Time`` dropped)."""
    fixed = {d["name"]: d["definition"] for d in registry()["dims"]}
    shape = []
    for d in entry["dims"].split():
        if d == "Time":
            continue
        if d in _ARRAY_DIMS:
            shape.append(_ARRAY_DIMS[d])
        elif fixed.get(d) and fixed[d].isdigit():
            shape.append(int(fixed[d]))
        else:
            raise ValueError(f"no stream symbol for the Registry dimension {d}")
    return tuple(shape)


def stream_members(stream: str, mode: str = "forward") -> list[str]:
    """The field names a Registry stream reads (nested streams and structs
    expanded; a var_array by its own name)."""
    streams = registry()["streams"]
    names: list[str] = []
    for m in streams[f"{stream}@{mode}"]["members"]:
        if m["kind"] == "stream":
            names += stream_members(m["name"], mode)
        elif m["kind"] == "var_struct":
            # a struct with every struct nested in it, as MPAS expands it
            names += [n for n, e in registry()["fields"].items()
                      if m["name"] in e["struct"].split("/") and "array" not in e]
        else:
            names.append(m["name"])
    return list(dict.fromkeys(names))


def input_members(members) -> list[str]:
    """The pool field names a mutable input stream's members name (its
    ``var_struct`` expanded with every struct nested in it, a ``var_array``
    by its own name), as :func:`stream_members` names an immutable one's."""
    fields = registry()["fields"]
    names: list[str] = []
    for kind, name in members:
        if kind == "var_struct":
            names += [n for n, e in fields.items() if name in e["struct"].split("/") and "array" not in e]
        elif kind == "stream":
            names += stream_members(name)
        else:
            names.append(name)
    return list(dict.fromkeys(names))


def field_table(config: dict) -> tuple:
    """The forward run's pool table for ``config``: the forward oracle's,
    with the variants each option turns on, and the mesh-init and mesh
    stream's fields."""
    from woof.verify import mpas_ocean_forward_frazil_oracle as _fz
    from woof.verify import mpas_ocean_forward_land_ice_oracle as _li
    from woof.verify import mpas_ocean_forward_oracle as _fw
    from woof.verify import mpas_ocean_split_step_cvmix_oracle as _sscv
    from woof.verify import mpas_ocean_split_step_gm_oracle as _ssgm
    from woof.verify import mpas_ocean_stream as _stream
    rows = _fw.FIELDS
    if config.get("config_use_standardGM"):
        rows = _ssgm.field_table(rows)
    if config.get("config_use_cvmix"):
        rows = _sscv.field_table(rows)
    if config.get("config_use_frazil_ice_formation"):
        rows = rows + _fz._FRAZIL
    if config.get("config_land_ice_flux_mode", "off") != "off":
        rows = rows + _li._LAND_ICE
    # the active tracers' restoring fields (MPAS's forcing subpools), in the forcing pool tend_tracer reads
    if config.get("config_use_activeTracers_surface_restoring"):
        rows = rows + tuple(("forcing", f"activeTracers{s}", _stream.REAL, ("T", "C1"))
                            for s in ("PistonVelocity", "SurfaceRestoringValue"))
    if config.get("config_use_activeTracers_interior_restoring"):
        rows = rows + tuple(("forcing", f"activeTracers{s}", _stream.REAL, ("T", "L", "C1"))
                            for s in ("InteriorRestoringRate", "InteriorRestoringValue"))
    # derivTwo is maxEdges2 wide in MPAS's pools (the oracles' fifteen holds any maxEdges2 <= 15)
    rows = tuple((p, n, k, (("ME2", 2, "E1") if n == "derivTwo" else s)) for p, n, k, s in rows)
    seen = {(p, n.split("@")[0]) for p, n, _, _ in rows}
    names = {n for _, n, _, _ in rows}
    extra = []
    for name in (*MESH_INIT, *stream_members("mesh"), "meshDensity", "indexToEdgeID", "indexToVertexID"):
        entry = _field(name)
        if name in names or entry is None or "array" in entry:
            continue
        pool = _pool_of(entry)
        if (pool, name) in seen:
            continue
        kind = _stream.INT if entry["type"] == "integer" else _stream.REAL
        extra.append((pool, name, kind, _fortran_shape(entry)))
        seen.add((pool, name))
        names.add(name)
    return tuple(rows) + tuple(extra)


def _present(config: dict, pool: str, name: str, kind: int) -> bool:
    from woof.verify import mpas_ocean_diagnostics_oracle as _diag
    from woof.verify import mpas_ocean_forward_land_ice_oracle as _li
    from woof.verify import mpas_ocean_split_step_oracle as _ss
    from woof.verify import mpas_ocean_stream as _stream
    if kind == _stream.SCRATCH:
        return False
    if (pool, name) in _ss.ABSENT and not config.get("config_use_freq_filtered_thickness", False):
        return False
    case = {"config": config}
    if not _diag.present(case, name):
        return False
    if config.get("config_land_ice_flux_mode", "off") != "off" and not _li.present(case, name):
        return False
    return True


class _Var:
    """One variable of a :class:`_Source`: its metadata now, its stored words on first index."""

    def __init__(self, source: "_Source", name: str, var):
        self._source = source
        self.name = name
        self.dimensions = tuple(var.dimensions)
        self.shape = tuple(var.shape)
        self.dtype = np.dtype("S1") if var.is_character else var.dtype
        self.attribute_types = dict(var.attribute_types)
        self._attributes = dict(var._attributes)

    def ncattrs(self) -> list[str]:
        return list(self._attributes)

    def attribute_order(self) -> list[str]:
        """The attributes in the file's order (the bridge's JSON object is sorted by name)."""
        return list(self.attribute_types) or list(self._attributes)

    def getncattr(self, name: str):
        return _typed_attribute(self.attribute_types, name, self._attributes[name])

    def __getitem__(self, item):
        return self._source.words(self.name)[item]


class _Source:
    """An MPAS NetCDF file read through the Rust bridge (``rw_netcdf``), as stored.

    The words come from the bridge's ``stored-words`` read (the stored integer bits, real kind
    and text, not the decoder's promoted f64 and not CF masked or scaled), so a field reads as
    netCDF4-python read it with auto mask off. The first index of any variable decodes every
    variable not yet decoded in one bridge run (one process, not one per field); ``load`` names
    the ones wanted. The surface is the part of ``netCDF4.Dataset`` this module used.
    """

    def __init__(self, path):
        from woof import netcdf_bridge
        finish_outputs(path)
        self.path = Path(path)
        self._ds = netcdf_bridge.Dataset(self.path)
        self.dimensions = self._ds.dimensions
        self.variables = {name: _Var(self, name, var) for name, var in self._ds.variables.items()}
        self.global_attribute_types = dict(self._ds.global_attribute_types)
        self._words: dict[str, np.ndarray] = {}

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
        return False

    def close(self) -> None:
        self._words = {}

    def set_auto_mask(self, on) -> None:
        """Always unmasked: the stored words are what is read."""

    set_auto_scale = set_auto_mask

    def ncattrs(self) -> list[str]:
        return list(self._ds.global_attributes)

    def attribute_order(self) -> list[str]:
        """The global attributes in the file's order (the bridge's JSON object is sorted by name)."""
        return list(self.global_attribute_types) or list(self._ds.global_attributes)

    def getncattr(self, name: str):
        return _typed_attribute(self.global_attribute_types, name, self._ds.global_attributes[name])

    def load(self, names=None) -> None:
        todo = [n for n in (self.variables if names is None else names)
                if n in self.variables and n not in self._words]
        if todo:
            self._words.update(self._ds.stored_words(todo))

    def words(self, name: str) -> np.ndarray:
        if name not in self._words:
            self.load(None)
        return self._words[name]


def _typed_attribute(types: dict, name: str, value):
    """An attribute as stored: text as str, a number as its stored numpy type (the bridge's JSON
    value alone cannot say NC_INT from NC_FLOAT from NC_DOUBLE)."""
    kind = types.get(name)
    if kind is None or kind in ("char", "string") or isinstance(value, str):
        return value
    array = np.asarray(value, dtype=np.dtype(kind))
    return array if array.ndim else array[()]


def _text(value) -> str:
    raw = np.asarray(value)
    if raw.dtype.kind == "S":
        raw = raw.reshape(-1).tobytes()
    else:
        raw = str(raw).encode()
    return raw.decode("ascii", "replace").rstrip("\x00 ")


def _attribute(ds, name: str, default=None):
    return ds.getncattr(name) if name in ds.ncattrs() else default


def _truth(value) -> bool:
    return str(value).strip().upper() in ("YES", "TRUE", "T", "1")


def mesh_config(ds) -> dict:
    """The mesh's global attributes as the port's configs keys."""
    return {"mesh:on_a_sphere": _truth(_attribute(ds, "on_a_sphere", "NO")),
            "mesh:sphere_radius": float(_attribute(ds, "sphere_radius", 0.0)),
            "mesh:is_periodic": _truth(_attribute(ds, "is_periodic", "NO")),
            "mesh:x_period": float(_attribute(ds, "x_period", 0.0)),
            "mesh:y_period": float(_attribute(ds, "y_period", 0.0))}


def _dims(ds, n_vert_levels: int | None = None) -> dict[str, int]:
    need = ("nCells", "nEdges", "nVertices", "nVertLevels", "maxEdges", "maxEdges2", "vertexDegree")
    if n_vert_levels is not None:
        need = tuple(d for d in need if d != "nVertLevels")
    missing = [d for d in need if d not in ds.dimensions]
    if missing:
        _refuse("input.dimensions", missing, "the input is not an MPAS-Ocean mesh with its vertical levels",
                "an MPAS-Ocean init file with " + ", ".join(need))
    dims = {d: len(ds.dimensions[d]) for d in need}
    if n_vert_levels is not None:
        dims["nVertLevels"] = int(n_vert_levels)
    dims["nAdvectionCells"] = dims["maxEdges2"]
    # the Registry's derived dimension (nVertLevels+1)
    dims["nVertLevelsP1"] = dims["nVertLevels"] + 1
    dims["nTracers"] = 2
    return dims


def _time_index(ds, start: str) -> int | None:
    n = len(ds.dimensions["Time"]) if "Time" in ds.dimensions else 0
    if n <= 1:
        return 0 if n else None
    if "xtime" not in ds.variables:
        _refuse("input.Time", n, "several Time records and no xtime", "an input file with one Time record")
    stamps = [_text(ds.variables["xtime"][i]) for i in range(n)]
    if start not in stamps:
        _refuse("config_start_time", start, "no input Time record has this xtime",
                "config_start_time = one of " + ", ".join(stamps))
    return stamps.index(start)


def _record(var, index: int | None) -> np.ndarray:
    if var.dimensions and var.dimensions[0] == "Time":
        return np.asarray(var[index if index is not None else 0])
    return np.asarray(var[...])


def _dim_value(pool: str, name: str, dims: dict, n_halo: int):
    """A dimension or index the pools carry as a host integer."""
    if name in dims:
        return dims[name]
    solve = {"nCellsSolve": "nCells", "nEdgesSolve": "nEdges", "nVerticesSolve": "nVertices"}
    if name in solve:
        return dims[solve[name]]
    arrays = {"nCellsArray": "nCells", "nEdgesArray": "nEdges", "nVerticesArray": "nVertices"}
    if name in arrays:
        return np.full(n_halo + 1, dims[arrays[name]], np.int32)
    if name == "activeGRP_start":
        return 1
    if name == "activeGRP_end":
        return dims["nTracers"]
    if name.startswith("index_"):
        entry = _field(name[len("index_"):])
        if entry is not None and "index" in entry:
            return int(entry["index"])
    entry = _field(name)
    if entry is not None:
        return int(_literal(entry["default"], entry["type"]))
    raise ValueError(f"no value for the pool dimension {pool}/{name}")


def local_order(n_cells: int, n_edges_on_cell: np.ndarray, on_cell: np.ndarray, n: int, what: str) -> np.ndarray:
    """One block's local order of the edges (or vertices): each 0-based
    global index in its first appearance over the cells' ``edgesOnCell``
    (``verticesOnCell``) slots 1..nEdgesOnCell
    (``mpas_block_decomp_all_edges_in_block``; one block owns them all, so
    ``mpas_block_decomp_partitioned_edge_list`` keeps the order)."""
    seen = np.zeros(n, bool)
    order = []
    for c in range(n_cells):
        for g in on_cell[c, :int(n_edges_on_cell[c])]:
            g = int(g) - 1
            if 0 <= g < n and not seen[g]:
                seen[g] = True
                order.append(g)
    if len(order) != n:
        _refuse(f"input.{what}", len(order), f"MPAS's block holds the {what} its cells name; "
                f"{n - len(order)} of the file's are on no cell", f"a mesh whose every {what[:-1]} is on a cell")
    return np.asarray(order, np.int64)


#: the stream table's symbols of the axes MPAS orders by its block (edges and vertices)
_LOCAL_AXES = {"E1": "nEdges", "V1": "nVertices"}


def _permute(value: np.ndarray, fshape: tuple, perms: dict) -> np.ndarray:
    """A pool array (C order: the Fortran shape reversed) with its edge and
    vertex axes in the block's local order (the garbage element stays last)."""
    for axis, symbol in enumerate(reversed(fshape)):
        if symbol in _LOCAL_AXES:
            perm = perms[_LOCAL_AXES[symbol]]
            index = [slice(None)] * value.ndim
            index[axis] = np.concatenate([perm, [len(perm)]])
            value = value[tuple(index)]
    return value


def _reindex(name: str, value: np.ndarray, dims: dict, pools: dict, local: dict) -> np.ndarray:
    """``mpas_block_creator_reindex_block_fields``: a global index in a used
    slot to its local index (``nCells+1`` ... where it names none); the
    slots past the used ones keep the file's words."""
    space, count = CONNECTIVITY[name]
    n = dims[space]
    rows = value[:-1]
    inside = (rows >= 1) & (rows <= n)
    mapped = np.where(inside, local[space][np.clip(rows - 1, 0, n - 1)] + 1, n + 1).astype(np.int32)
    if count is not None:
        used = np.arange(rows.shape[1])[None, :] < pools["mesh"][count][:-1, None]
        mapped = np.where(used, mapped, rows)
    out = value.copy()
    out[:-1] = mapped
    return out


def read_input(path, *, config: dict, precision: str, mesh_path=None,
               n_vert_levels: int | None = None) -> tuple[dict, dict]:
    """The host pools of a cold start from the init file ``path`` (and the
    mesh file ``mesh_path``, the init file when not given), and the mesh's
    configs keys (its global attributes).

    ``n_vert_levels`` (WOOF-only, for building an init file from a bare
    mesh): lay the pools out on that many levels whatever the file's
    ``nVertLevels`` (a mesh file may have none, or an atmosphere's); the
    fields on nVertLevels are then not read from the file (the init builder
    sets them)."""
    from woof.verify import mpas_ocean_stream as _stream
    from woof.verify.mpas_ocean_tend_oracle import PRECISIONS
    real = PRECISIONS[precision]
    table = field_table(config)
    wanted = set(stream_members("input")) | set(stream_members("mesh"))
    paths = [Path(path)] if mesh_path is None or Path(mesh_path) == Path(path) else [Path(mesh_path), Path(path)]
    datasets = [_Source(p) for p in paths]
    try:
        for ds in datasets:
            ds.set_auto_mask(False)
        ds0 = datasets[0]
        dims = _dims(ds0, n_vert_levels)
        geometry = mesh_config(ds0)
        index = _time_index(datasets[-1], config["config_start_time"])
        case = {"dims": dims}

        def source(name):
            for ds in reversed(datasets):
                if name in ds.variables:
                    return ds.variables[name]
            return None

        n_halo = int(config.get("config_num_halos", 3))
        pools: dict[str, dict] = {}
        for pool, name, kind, fshape in table:
            base = name.split("@")[0]
            if kind in (_stream.DIM, _stream.DIMS):
                pools.setdefault(pool, {})[name] = _dim_value(pool, name, dims, n_halo)
                continue
            if not _present(config, pool, name, kind):
                pools.setdefault(pool, {})[name] = None
                continue
            size = _stream.shape(case, fshape)
            dtype = np.int32 if kind == _stream.INT else real
            entry = _field(base)
            fill = _literal(entry["default"], entry["type"]) if entry is not None else 0
            value = np.full(size, fill, dtype)
            vertical = entry is not None and "nVertLevels" in entry["dims"].split()
            if "@" not in name and not (n_vert_levels is not None and vertical):
                _read_into(value, base, entry, wanted, source, index, dims)
            pools.setdefault(pool, {})[name] = value
        m = pools["mesh"]
        for space, ids in (("nCells", "indexToCellID"), ("nEdges", "indexToEdgeID"), ("nVertices", "indexToVertexID")):
            if not np.array_equal(m[ids][:-1], np.arange(1, dims[space] + 1)):
                _refuse(f"input.{ids}", "not 1 ... " + space,
                        "an MPAS file holds its elements in global order (the ids 1 ... n); a decomposed "
                        "or permuted file is not read", f"an MPAS file whose {ids} is 1 ... {space}")
        # one block: the cells in global order, the edges and vertices in their first appearance on the cells
        nc = dims["nCells"]
        perms = {"nEdges": local_order(nc, m["nEdgesOnCell"], m["edgesOnCell"], dims["nEdges"], "edges"),
                 "nVertices": local_order(nc, m["nEdgesOnCell"], m["verticesOnCell"], dims["nVertices"], "vertices")}
        local = {"nCells": np.arange(nc)}
        for space, perm in perms.items():
            inverse = np.empty_like(perm)
            inverse[perm] = np.arange(len(perm))
            local[space] = inverse
        for pool, name, kind, fshape in table:
            value = pools[pool].get(name)
            if isinstance(value, np.ndarray) and kind in (_stream.REAL, _stream.INT):
                pools[pool][name] = _permute(value, fshape, perms)
        for name in CONNECTIVITY:
            if m.get(name) is not None and source(name) is not None:
                m[name] = _reindex(name, m[name], dims, pools, local)
        start = _text(source("simulationStartTime")[...]) if source("simulationStartTime") is not None else ""
    finally:
        for ds in datasets:
            ds.close()
    pools["diagnostics"]["xtime"] = config["config_start_time"]
    pools["diagnostics"]["simulationStartTime"] = (
        start if start and start != "no_date_available" else config["config_start_time"])
    return pools, geometry


def read_forcing(host: dict, forcing: dict, *, config: dict) -> list[str]:
    """Read the ``forcing_data`` stream (``read_streams``'s ``"forcing"``: its
    file and members) into the host pools of :func:`read_input`, as the
    forward mode reads its remaining ``initial_only`` input streams: after the
    input stream and ``ocn_analysis_bootstrap``. Each member from the file
    alone (a member the file lacks, or of an inactive package, keeps its
    value). Returns the fields read."""
    path = Path(forcing["file"])
    if not path.exists():
        _refuse("streams.forcing_data.filename_template", str(path),
                "the forcing_data stream's file does not exist", "the forcing file the init mode wrote")
    wanted = set(input_members(forcing["members"]))
    read: list[str] = []
    with _Source(path) as ds:
        index = _time_index(ds, config["config_start_time"])

        def source(name):
            return ds.variables[name] if name in ds.variables else None

        for pool, name, kind, _ in field_table(config):
            value = host.get(pool, {}).get(name)
            if name not in wanted or not isinstance(value, np.ndarray):
                continue
            entry = _field(name)
            if entry is None:
                continue
            members = entry.get("constituents", [name])
            if not any(m in ds.variables for m in members):
                continue
            if {"nEdges", "nVertices"} & set(entry["dims"].split()):
                # cells keep their global order in the pools; edges and vertices are permuted
                _refuse(f"streams.forcing_data.{name}", entry["dims"],
                        "a forcing field on edges or vertices is not read", "forcing fields on cells")
            _read_into(value, name, entry, wanted, source, index, {})
            read.append(name)
    return read


def _read_into(value: np.ndarray, name: str, entry, wanted: set, source, index, dims: dict) -> None:
    """Fill a pool array's elements 1..n from the file (a var_array from its constituents)."""
    if entry is None:
        return
    if name not in wanted:
        return
    if "constituents" in entry:
        for i, member in enumerate(entry["constituents"]):
            var = source(member)
            if var is None or i >= value.shape[-1]:
                continue
            data = _record(var, index)
            value[(slice(0, data.shape[0]),) + (slice(None),) * (data.ndim - 1) + (i,)] = data
        return
    var = source(name)
    if var is None:
        return
    data = _record(var, index)
    expect = tuple(s - 1 if g else s for s, g in zip(value.shape, _garbage_axes(entry)))
    if data.shape != expect:
        _refuse(f"input.{name}", data.shape, f"v8.4.2's {name} is {expect} ({entry['dims']})",
                f"{name} with the Registry dimensions {entry['dims']}")
    value[tuple(slice(0, s) for s in data.shape)] = data


def _garbage_axes(entry: dict) -> tuple[bool, ...]:
    """Per C-order axis of the pool array: whether it carries a garbage element."""
    axes = [d for d in entry["dims"].split() if d != "Time"][::-1]
    return tuple(d in ("nCells", "nEdges", "nVertices") for d in axes)


#: the fields ocn_init_setup_isomip_plus_read_topo reads from config_isomip_plus_topography_file
ISOMIP_PLUS_TOPOGRAPHY = ("x", "y", "Z_bed", "Z_ice_draft", "landFraction", "floatingIceFraction",
                          "smoothedDraftMask")


def read_isomip_plus_topography(path, *, precision: str) -> dict:
    """The init mode's isomip_plus topography file (``config_isomip_plus_topography_file``,
    compass's processed input geometry) as ``ocn_init_setup_isomip_plus_read_topo``
    reads it: ``x`` (nx), ``y`` (ny) and ``Z_bed``, ``Z_ice_draft``,
    ``landFraction``, ``floatingIceFraction`` and ``smoothedDraftMask`` on
    ``(y, x)`` (Fortran ``(x, y)``), each in the precision's real type, as host
    arrays for :func:`woof.hex.mpas_ocean.init_v842.setup_isomip_plus`'s
    ``pools['topography']`` (:func:`device_pools` moves them). A missing
    variable, or a 2-d one on other dimensions, is refused by name."""
    from woof.verify.mpas_ocean_tend_oracle import PRECISIONS
    real = PRECISIONS[precision]
    out = {}
    with _Source(path) as ds:
        for name in ISOMIP_PLUS_TOPOGRAPHY:
            want = (name,) if name in ("x", "y") else ("y", "x")
            var = ds.variables.get(name)
            if var is None or tuple(var.dimensions) != want:
                found = None if var is None else tuple(var.dimensions)
                _refuse("config_isomip_plus_topography_file", str(path),
                        f"{name} is {'missing' if var is None else f'on {found}'}; MPAS reads it on {want}",
                        f"a topography file with {name}{want}")
            out[name] = np.ascontiguousarray(np.asarray(var[...], dtype=np.float64).astype(real))
    return out


def device_pools(pools: dict) -> dict:
    """Host pools as the port takes them: arrays on the device; dimensions and text stay host values."""
    import cupy as cp
    return {pool: {name: (cp.asarray(value) if isinstance(value, np.ndarray) and not name.endswith("Array")
                          else value)
                   for name, value in fields.items()}
            for pool, fields in pools.items()}


# ---------------------------------------------------------------- the output


def _host(value):
    if isinstance(value, np.ndarray) or value is None or isinstance(value, (str, int, np.integer)):
        return value
    import cupy as cp
    return cp.asnumpy(value)


def active_packages(config: dict) -> set[str]:
    """The packages ``ocn_setup_packages`` turns on for a forward run (with
    each enabled analysis member's ``<name>AMPKG``)."""
    on = {"forwardMode"}
    on |= {f"{record[3:]}AMPKG" for record in {o["record"] for o in registry()["options"]}
           if record.startswith("AM_") and config.get(f"config_{record}_enable")}
    if config.get("config_time_integrator") in ("split_explicit", "unsplit_explicit"):
        on.add("splitTimeIntegrator")
    flags = {"thicknessFilter": "config_use_freq_filtered_thickness", "thicknessBulkPKG": "config_use_bulk_thickness_flux",
             "windStressBulkPKG": "config_use_bulk_wind_stress", "tracerBudget": "config_compute_active_tracer_budgets",
             "frazilIce": "config_use_frazil_ice_formation"}
    on |= {package for package, key in flags.items() if config.get(key)}
    if config.get("config_sw_absorption_type") == "ohlmann00":
        on.add("variableShortwave")
    mode = config.get("config_land_ice_flux_mode", "off")
    on |= {"pressure_only": {"landIcePressurePKG"}, "standalone": {"landIcePressurePKG", "landIceFluxesPKG"},
           "coupled": {"landIcePressurePKG", "landIceFluxesPKG", "landIceCouplingPKG"}}.get(mode, set())
    if config.get("config_pressure_gradient_type") == "Jacobian_from_TS":
        on.add("inSituEOS")
    switches = {"_surface_bulk_forcing": "BulkRestoringPKG", "_surface_restoring": "SurfaceRestoringPKG",
                "_interior_restoring": "InteriorRestoringPKG", "_exponential_decay": "ExponentialDecayPKG",
                "_idealAge_forcing": "IdealAgePKG", "_ttd_forcing": "TTDPKG"}
    for group in TRACER_GROUPS:
        if config.get(f"config_use_{group}"):
            on.add(f"{group}PKG")
            on |= {f"{group}{package}" for switch, package in switches.items()
                   if config.get(f"config_use_{group}{switch}")}
    return on


def output_fields(members, pools: dict, config: dict | None = None) -> list[str]:
    """The Registry field names an output stream's members name that the
    pools carry (of the active packages, when ``config`` is given)."""
    out: list[str] = []
    fields = registry()["fields"]
    active = None if config is None else active_packages(config)
    for kind, name in members:
        if kind == "var_struct":
            # a struct with every struct nested in it (state/tracers/activeTracers, forcing/...), as MPAS expands it
            names = [n for n, e in fields.items() if name in e["struct"].split("/")]
        elif kind == "var_array":
            names = list(fields.get(name, {}).get("constituents", []))
        elif kind == "stream":
            names = stream_members(name)
        else:
            names = [name]
        for n in names:
            entry = fields.get(n)
            if entry is None or entry["type"] == "text":
                continue
            if active is not None and entry["packages"] and not set(entry["packages"].split(";")) & active:
                continue
            if "constituents" in entry:
                names_c = entry["constituents"]
                out += [c for c in names_c if _locate(c, pools) is not None]
            elif _locate(n, pools) is not None:
                out.append(n)
    return list(dict.fromkeys(out))


def _locate(name: str, pools: dict):
    """``(array, constituent index or None)`` of a Registry field in the pools, or None."""
    entry = _field(name)
    if entry is None:
        return None
    target, index = (entry["array"], entry["index"]) if "array" in entry else (name, None)
    pool = _pool_of(entry)
    for p in (pool, *pools):
        if p in ("scratch", "tend"):
            continue
        value = pools.get(p, {}).get(target)
        if value is not None and not isinstance(value, (int, np.integer)):
            return value, index
    return None


def _registry_shape(entry: dict, dims: dict) -> tuple[int, ...]:
    fixed = {d["name"]: d["definition"] for d in registry()["dims"]}
    sizes = {**dims, "nVertLevelsP1": dims["nVertLevels"] + 1, "nAdvectionCells": dims["maxEdges2"]}
    shape = []
    for d in entry["dims"].split():
        if d == "Time":
            continue
        shape.append(sizes[d] if d in sizes else int(fixed[d]))
    return tuple(shape[::-1])


def _out_dims(pools: dict) -> dict[str, int]:
    m = pools["mesh"]
    dims = {"nCells": int(m["nCells"]), "nEdges": int(m["nEdges"]), "nVertices": int(m["nVertices"]),
            "nVertLevels": int(m["nVertLevels"]), "maxEdges": int(m["edgesOnCell"].shape[1]),
            "maxEdges2": int(m["edgesOnEdge"].shape[1]), "vertexDegree": int(m["cellsOnVertex"].shape[1])}
    if "transectTransportAM" in pools:
        # the transect file's count (v8.4.2's Registry fixes it to 1; correct mode reads the file's)
        dims["nTransects"] = int(pools["transectTransportAM"]["transectVolumeTransport"].shape[0])
    return dims


def _file_value(name: str, pools: dict, dims: dict, located=None):
    """A field's words as MPAS writes them (garbage stripped, global
    indices), or None when the pools' array is not the Registry's shape.
    ``located``: ``(array, constituent index or None)`` written in the
    field's place (an analysis member's copy of it)."""
    entry = _field(name)
    value, index = located if located is not None else _locate(name, pools)
    host = np.asarray(_host(value))
    if index is not None:
        host = host[..., index - 1]
    shape = _registry_shape(entry, dims)
    garbage = _garbage_axes(entry)
    if host.ndim != len(shape):
        return None
    if name == "edgeSignOnVertex" and host.shape[1] < shape[1]:
        # the step holds it vertexDegree wide; MPAS declares maxEdges (the slots past vertexDegree are 0)
        host = np.concatenate([host, np.zeros((host.shape[0], shape[1] - host.shape[1]), host.dtype)], axis=1)
    want = tuple(s + 1 if g else s for s, g in zip(shape, garbage))
    if host.shape != want:
        return None
    host = host[tuple(slice(0, s) for s in shape)]
    ids = _global_ids(pools)
    if name in CONNECTIVITY:
        # prewrite_reindex: local to global ids (indexTo*ID(n+1) = 0), 0 past the used slots
        space, count = CONNECTIVITY[name]
        n = dims[space]
        inside = (host >= 1) & (host <= n)
        host = np.where(inside, ids[space][np.clip(host - 1, 0, n - 1)], 0).astype(np.int32)
        if count is not None:
            used = np.arange(host.shape[1])[None, :] < np.asarray(_host(pools["mesh"][count]))[:shape[0], None]
            host = np.where(used, host, 0).astype(np.int32)
    # each element to its global position
    for axis, d in enumerate(_netcdf_dims(entry)):
        if d in ("nEdges", "nVertices"):
            index = [slice(None)] * host.ndim
            index[axis] = np.argsort(ids[d])
            host = host[tuple(index)]
    return np.array(host, order="C")


def _global_ids(pools: dict) -> dict[str, np.ndarray]:
    m = pools["mesh"]
    return {space: np.asarray(_host(m[ids]))[:-1].astype(np.int64)
            for space, ids in (("nCells", "indexToCellID"), ("nEdges", "indexToEdgeID"),
                               ("nVertices", "indexToVertexID"))}


def _netcdf_dims(entry: dict) -> tuple[str, ...]:
    return tuple(d for d in entry["dims"].split() if d != "Time")[::-1]


#: Output files being written, by absolute path. The Rust NetCDF-4 writer writes a file once, in
#: order, and cannot append to a finished one: a run keeps its output file's writer open across
#: the records (``write_output(..., stream=True)``, ``write_record``) and :func:`finish_outputs`
#: closes it (``run`` does, and a read of the file, and the interpreter's exit, as a backstop).
_STREAMS: dict[str, "_OutStream"] = {}

#: netCDF4-python's ``format`` names -> the Rust writer's container (None: NetCDF-4)
_CONTAINERS = {"NETCDF4": None, "NETCDF4_CLASSIC": None, "NETCDF3_CLASSIC": "cdf1",
               "NETCDF3_64BIT_OFFSET": "cdf2", "NETCDF3_64BIT_DATA": "cdf5"}


def _key(path) -> str:
    return str(Path(path).absolute())


class _OutStream:
    """A NetCDF file being written through the Rust writer (``woof.io.nc_writer_bridge``).

    ``dims``: ``(name, size, unlimited)`` in order; ``attributes``: ``(name, value)`` pairs (text,
    or a numpy value of its stored type); ``variables``: ``(name, dtype, dimension names,
    attributes)`` in order. Records are written as they come (``put_record``); a fixed
    variable's words are held to the end and written once (``put_fixed``: the latest value
    wins, as a rewrite of it did), then :meth:`finish` closes the file under its name. Until
    then the words are in ``<name>.partial``."""

    def __init__(self, path, dims, attributes, variables, *, container=None):
        from woof.io.nc_writer_bridge import ClassicSchema
        self.path = Path(path)
        self.partial = self.path.with_name(self.path.name + ".partial")
        schema = ClassicSchema(container or "cdf2")
        ids = {name: schema.def_dim(name, 0 if unlimited else size, unlimited=bool(unlimited))
               for name, size, unlimited in dims}
        unlimited = {name for name, _, flag in dims if flag}
        for key, value in attributes:
            schema.put_global_attr(key, value)
        self.varids: dict[str, int] = {}
        self.dtypes: dict[str, np.dtype] = {}
        self.record: dict[str, bool] = {}
        for name, dtype, dnames, var_attrs in variables:
            varid = schema.def_var(name, dtype, [ids[d] for d in dnames])
            for key, value in var_attrs.items():
                schema.put_var_attr(varid, key, value)
            self.varids[name] = varid
            self.dtypes[name] = np.dtype(dtype)
            self.record[name] = bool(dnames) and dnames[0] in unlimited
        self.writer = (schema.create(self.partial) if container else schema.create_netcdf4(self.partial))
        self.records = 0
        self.fixed: dict[str, np.ndarray] = {}

    def put_record(self, name: str, t: int, value) -> None:
        self.writer.write_record(t, self.varids[name], np.asarray(value, dtype=self.dtypes[name]))

    def put_fixed(self, name: str, value) -> None:
        self.fixed[name] = np.array(value, dtype=self.dtypes[name])

    def write(self, values: dict) -> None:
        """One more ``Time`` record: every variable's value (a fixed one replaces the last)."""
        for name in self.varids:
            if self.record[name]:
                self.put_record(name, self.records, values[name])
            else:
                self.put_fixed(name, values[name])
        self.records += 1

    def finish(self) -> None:
        import os
        try:
            for name, value in self.fixed.items():
                self.writer.write_var(self.varids[name], value)
            self.writer.finish()
        except BaseException:
            self.abort()
            raise
        os.replace(self.partial, self.path)

    def abort(self) -> None:
        self.writer.abort()
        self.partial.unlink(missing_ok=True)


def finish_outputs(path=None, *, abort: bool = False) -> None:
    """Close the output files being written (the one at ``path``, or all): complete them, or with
    ``abort`` drop them. A file whose last record is incomplete is dropped, as a partial one."""
    keys = list(_STREAMS) if path is None else [k for k in (_key(path),) if k in _STREAMS]
    errors = []
    for key in keys:
        stream = _STREAMS.pop(key)
        try:
            if abort:
                stream.abort()
            else:
                stream.finish()
        except Exception as error:
            errors.append(error)
    if errors and not abort:
        raise errors[0]


def _finish_at_exit() -> None:
    try:
        finish_outputs()
    except Exception:
        pass


import atexit as _atexit  # noqa: E402

_atexit.register(_finish_at_exit)


def _text_chars(text) -> np.ndarray:
    return np.frombuffer(str(text).ljust(STRLEN)[:STRLEN].encode("ascii"), "S1")


def _attribute_value(value):
    """An attribute as netCDF4-python wrote it: text without its NULs."""
    return value.replace("\0", "") if isinstance(value, str) else value


def _start(path, dims, attributes, variables, *, container=None) -> "_OutStream":
    finish_outputs(path, abort=True)
    stream = _OutStream(path, dims, attributes, variables, container=container)
    _STREAMS[_key(path)] = stream
    return stream


def _load_model(path):
    """A finished file's dimensions, attributes, variables and words, as stored."""
    with _Source(path) as src:
        src.load()
        dims = [(name, len(dim), dim.isunlimited()) for name, dim in src.dimensions.items()]
        attributes = {name: src.getncattr(name) for name in src.attribute_order()}
        variables = [(name, var.dtype, var.dimensions, {key: var.getncattr(key) for key in var.attribute_order()})
                     for name, var in src.variables.items()]
        data = {name: src.words(name) for name in src.variables}
        container = {"Classic": "cdf1", "Offset64": "cdf2", "Cdf5": "cdf5"}.get(src._ds.format)
    return dims, attributes, variables, data, container


def _replay(path, dims, attributes, variables, data, container=None) -> "_OutStream":
    """A stream on ``path`` holding the model's words, open for more records, in the container the
    file had (a classic file stays classic: an HDF5 rewrite of an empty-Time mesh is unreadable)."""
    stream = _start(path, dims, list(attributes.items()), variables, container=container)
    try:
        unlimited = [size for _, size, flag in dims if flag]
        for t in range(max(unlimited) if unlimited else 0):
            stream.write({name: (data[name][t] if stream.record[name] else data[name]) for name in stream.varids})
        for name in stream.varids:
            if not stream.record[name]:
                stream.put_fixed(name, data[name])
    except BaseException:
        finish_outputs(path, abort=True)
        raise
    return stream


def _reopen(path) -> "_OutStream":
    """The stream of a finished file, to append a record to it (the file is rewritten)."""
    return _replay(path, *_load_model(path))


def _stream_of(path) -> "_OutStream":
    return _STREAMS.get(_key(path)) or _reopen(path)


def write_output(path, *, pools: dict, members, attributes: dict | None = None, config: dict | None = None,
                 stream: bool = False) -> None:
    """A new MPAS output file with the pools' first record (the fields of
    ``config``'s active packages, when given). ``stream``: leave the file open for
    :func:`append_output` (the run closes it with :func:`finish_outputs`)."""
    path = Path(path)
    dims = _out_dims(pools)
    names = output_fields(members, pools, config)
    fixed = {d["name"]: d["definition"] for d in registry()["dims"]}
    sizes = [("Time", 0, True), ("StrLen", STRLEN, False)]
    sizes += [(k, v, False) for k, v in {**dims, "nVertLevelsP1": dims["nVertLevels"] + 1,
                                         "nAdvectionCells": dims["maxEdges2"]}.items()]
    variables = [("xtime", "S1", ("Time", "StrLen"), {})]
    for name in names:
        entry = _field(name)
        value = _file_value(name, pools, dims)
        if value is None:
            continue
        axes = _netcdf_dims(entry)
        for a in axes:
            if a not in [n for n, _, _ in sizes]:
                sizes.append((a, int(fixed[a]), False))
        timed = "Time" in entry["dims"].split()
        variables.append((name, value.dtype, (("Time",) if timed else ()) + axes, {}))
    if "simulationStartTime" in [n for k, n in members] or any(k == "var_struct" and n == "diagnostics"
                                                               for k, n in members):
        variables.append(("simulationStartTime", "S1", ("StrLen",), {}))
    out = _start(path, sizes, [(k, _attribute_value(v)) for k, v in (attributes or {}).items()], variables)
    _write_record_or_abort(path, out, pools, dims)
    if not stream:
        finish_outputs(path)


def _write_record(out: "_OutStream", pools: dict, dims: dict, own: dict | None = None) -> None:
    d = pools["diagnostics"]
    values = {}
    for name in out.varids:
        if name == "xtime":
            values[name] = _text_chars(d["xtime"])
        elif name == "simulationStartTime":
            values[name] = _text_chars(d["simulationStartTime"])
        elif own is not None and name in own:
            values[name] = own[name]
        else:
            values[name] = _file_value(name, pools, dims)
    out.write(values)


def _write_record_or_abort(path, out, pools, dims=None, own=None) -> None:
    """:func:`_write_record`; a stream whose record failed is unregistered and dropped (its last record
    is incomplete), so :func:`finish_outputs` cannot complete a truncated file over a good one."""
    try:
        _write_record(out, pools, _out_dims(pools) if dims is None else dims, own)
    except BaseException:
        finish_outputs(path, abort=True)
        raise


def append_output(path, *, pools: dict) -> None:
    """One more ``Time`` record of ``path``'s fields from the pools (the
    fields without ``Time`` are written again, as MPAS does)."""
    _write_record_or_abort(path, _stream_of(path), pools)


def write_record(path, *, pools: dict, members, extra, attributes: dict | None = None, config: dict | None = None,
                 first: bool) -> None:
    """One ``Time`` record of an output file holding ``xtime``, the fields
    ``members`` name as MPAS writes them, and ``extra``: ``(name, netCDF
    dimensions, value)`` an analysis member computes (a timeSeriesStats
    buffer, counter or time; the file is created when ``first``). The file stays open
    for the next record until :func:`finish_outputs`."""
    path = Path(path)
    dims = _out_dims(pools)
    own = {name: value for name, _, value in extra}
    if first:
        fixed = {d["name"]: d["definition"] for d in registry()["dims"]}
        sizes = [("Time", 0, True), ("StrLen", STRLEN, False)]
        sizes += [(k, v, False) for k, v in {**dims, "nVertLevelsP1": dims["nVertLevels"] + 1,
                                             "nAdvectionCells": dims["maxEdges2"]}.items()]
        variables = [("xtime", "S1", ("Time", "StrLen"), {})]
        listed = []
        for name in output_fields(members, pools, config):
            entry = _field(name)
            value = _file_value(name, pools, dims)
            if value is not None:
                timed = "Time" in entry["dims"].split()
                listed.append((name, (("Time",) if timed else ()) + _netcdf_dims(entry), value))
        for name, axes, value in listed + list(extra):
            for a in axes:
                if a not in [n for n, _, _ in sizes]:
                    sizes.append((a, int(fixed[a]), False))
            variables.append((name, np.asarray(value).dtype, tuple(axes), {}))
        out = _start(path, sizes, [(k, _attribute_value(v)) for k, v in (attributes or {}).items()], variables)
    else:
        out = _stream_of(path)
    _write_record_or_abort(path, out, pools, dims, own)


def read_output(path) -> dict[str, np.ndarray]:
    """An MPAS output file's fields, every record (text as str)."""
    out = {}
    with _Source(path) as ds:
        for name, var in ds.variables.items():
            data = np.asarray(var[...])
            if data.dtype.kind == "S":
                out[name] = ([_text(r) for r in data] if data.ndim > 1 else _text(data))
            else:
                out[name] = data
    return out


def read_mesh_file(path, names=None) -> tuple[dict, dict, dict]:
    """An MPAS mesh file as it is stored, for :mod:`woof.hex.mpas_ocean.cull_v842`.

    Returns ``(variables, attributes, dims)``: each variable (or only those
    in ``names`` the file has) as its stored array and dtype, the global
    attributes (text as str, a number as its stored numpy type), and the dimension sizes in
    file order."""
    with _Source(path) as ds:
        wanted = list(ds.variables) if names is None else [n for n in names if n in ds.variables]
        ds.load(wanted)
        variables = {name: np.asarray(ds.variables[name][...]) for name in wanted}
        attributes = {name: ds.getncattr(name) for name in ds.attribute_order()}
        dims = {name: len(dim) for name, dim in ds.dimensions.items()}
    return variables, attributes, dims


def append_variables(path, variables: dict, attributes: dict | None = None) -> None:
    """Add ``variables`` (name: (dimension names, array, attributes)) and the global ``attributes`` to an
    existing file (the coupled ocean init's cell map and runoff map); a dimension the file lacks is made
    with the variable's length along it. The file is rewritten with them (the Rust writer does not append)."""
    dims, attrs, listed, data, container = _load_model(path)
    known = {name for name, _, _ in dims}
    for name, (dnames, value, var_attrs) in variables.items():
        value = np.asarray(value)
        for axis, dname in enumerate(dnames):
            if dname not in known:
                dims.append((dname, int(value.shape[axis]), False))
                known.add(dname)
        listed.append((name, value.dtype, tuple(dnames), dict(var_attrs or {})))
        data[name] = value
    attrs.update(attributes or {})
    _replay(path, dims, attrs, listed, data, container)
    finish_outputs(path)


def write_mesh_file(path, *, dims: dict, variables: dict, attributes: dict,
                    unlimited=("Time",), format: str = "NETCDF3_64BIT_DATA") -> None:
    """Write a mesh file: ``dims`` (name: size), each of ``variables`` (name:
    (dimension names, array) or (dimension names, array, attributes)) in
    order, stored in its array's dtype, then the global ``attributes`` in
    order. The container is the classic CDF-5 one, not the NetCDF-4 (HDF5) one MpasCellCuller.x
    writes: a mesh file's unlimited ``Time`` has no records (size 0), which the Rust reader
    refuses to resolve in an HDF5 file ("unresolved zero length"); a classic header states it.
    The words, dtypes, dimensions, variable and attribute order and types are the culler's. A text
    attribute holding a NUL keeps it, and then every numeric global attribute is written as a
    double (as the culler's ``nc_put_att_double``)."""
    path = Path(path)
    raw = any(isinstance(v, str) and "\0" in v for v in attributes.values())
    if raw:
        attributes = {k: (v if isinstance(v, str) else np.atleast_1d(np.asarray(v, dtype=np.float64)))
                      for k, v in attributes.items()}
    arrays = {name: np.asarray(spec[1]) for name, spec in variables.items()}
    listed = [(name, arrays[name].dtype, tuple(spec[0]), dict(spec[2]) if len(spec) > 2 else {})
              for name, spec in variables.items()]
    sizes = [(name, size, name in unlimited) for name, size in dims.items()]
    container = _CONTAINERS[format]
    records = max((size for name, size, flag in sizes if flag), default=0)
    if container is None and any(flag for _, _, flag in sizes) and not records:
        raise ValueError(f"{format} is the HDF5 container, whose unlimited dimension with no records the Rust reader "
                         f"cannot resolve (this module could not read {path} back): write a classic container "
                         f"(the default NETCDF3_64BIT_DATA)")
    out = _start(path, sizes, list(attributes.items()), listed, container=container)
    try:
        for name, value in arrays.items():
            if out.record[name]:
                for t in range(records):
                    out.put_record(name, t, value[t])
            else:
                out.put_fixed(name, value)
        finish_outputs(path)
    except BaseException:
        finish_outputs(path, abort=True)
        raise
