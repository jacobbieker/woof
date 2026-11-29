"""ERA5-style variable names in the Icechunk history store (``--output-format icechunk``).

``rw_icechunk`` names a new store's arrays by :data:`TABLE`
(``woof/data/icechunk_names.json``, written by ``tools/icechunk_names.py``):
planetary-datasets' convention, ARCO-ERA5's names -- ``T2`` is
``2m_temperature``, ``U10`` ``10m_u_component_of_wind``, ``PSFC``
``surface_pressure``, MPAS's ``theta`` ``potential_temperature`` -- with the
native name kept in each renamed array's ``source_name`` attribute.  WRF's
grid dimensions become ``x``/``y``/``model_level`` as planetary-datasets
renames them; hex (MPAS) cell dimensions keep their names.  The classic
wrfout netCDF keeps WRF's names.

A store so named says so in its root ``variable_names`` attribute
(:data:`SCHEMA`).  A store written before it has native names, and keeps them
when a run resumes into it.  :func:`era5_view` reads either kind with the new
names, :func:`native_view` with the native ones, so a reader works on old and
new stores alike.
"""

from __future__ import annotations

import functools
import json
from pathlib import Path
from typing import Any, Mapping

TABLE = Path(__file__).resolve().parents[1] / "data" / "icechunk_names.json"
SCHEMA = "woof.icechunk-names/v1"
#: Root attribute naming the store's naming table; absent in a store of native names.
STORE_ATTRIBUTE = "variable_names"


@functools.lru_cache(maxsize=1)
def table() -> dict[str, Any]:
    document = json.loads(TABLE.read_text(encoding="utf-8"))
    if document.get("schema") != SCHEMA:
        raise ValueError(f"{TABLE} is {document.get('schema')!r}, not {SCHEMA}")
    return document


def request_names() -> dict[str, Any]:
    """The ``names`` member of an ``icechunk-output.request/v1`` request."""
    document = table()
    return {"schema": document["schema"],
            "source_name_attribute": document["source_name_attribute"],
            "routes": document["routes"]}


def store_naming(attrs: Mapping[str, Any]) -> str | None:
    """The naming schema of a store's root attributes, ``None`` for native names."""
    return attrs.get(STORE_ATTRIBUTE)


def route_of(dims) -> str:
    """``hex`` for MPAS-style cell history, else ``wrf``."""
    return "hex" if "nCells" in set(dims) else "wrf"


def era5_name(native: str, route: str = "wrf") -> str:
    """The name the store gives the native history field ``native``."""
    return table()["routes"][route]["variables"].get(native, native)


def _source_attribute() -> str:
    return table()["source_name_attribute"]


def era5_view(ds, *, decoded: bool = True):
    """``ds`` (an opened history store) with ERA5-style names, whichever kind it is.

    A store of native names is renamed as the writer would have named it: its
    variables and dimensions, ``source_name`` recorded, and where the table converts
    units (WRF ``HGT`` metres to ``geopotential_at_surface``) the values converted
    and ``units`` set, as a new store decodes them -- or, with ``decoded=False`` (a store
    opened with ``mask_and_scale=False``), the native values kept under the
    ``scale_factor``/``add_offset`` a new store carries.  Two variables the table would
    give one name both keep their native names, as the writer does.
    """
    if store_naming(ds.attrs) == SCHEMA:
        return ds
    route = table()["routes"][route_of(ds.dims)]
    wanted: dict[str, list[str]] = {}
    for name in ds.variables:
        wanted.setdefault(route["variables"].get(name, name), []).append(name)
    names = {members[0]: new for new, members in wanted.items()
             if len(members) == 1 and members[0] != new}
    dims = {d: n for d, n in route["dimensions"].items() if d in ds.dims}
    ds = ds.rename({**names, **dims}).copy(deep=False)
    attribute = _source_attribute()
    for native, new in names.items():
        attrs = ds.variables[new].attrs
        attrs[attribute] = native
        standard = route["standard_names"].get(native)
        if standard:
            attrs["standard_name"] = standard
        conversion = route["conversions"].get(native)
        units = str(attrs.get("units", "")).strip()
        if conversion and units in ("", conversion["from_units"]) and "scale_factor" not in attrs:
            attrs["units"] = conversion["units"]
            if decoded:
                # In float64, as xarray decodes a scale_factor over a new store's float32.
                converted = (ds[new].astype("float64") * conversion["scale_factor"]
                             + conversion["add_offset"])
                converted.attrs = dict(attrs)
                ds[new] = converted
            else:
                attrs.update(scale_factor=conversion["scale_factor"],
                             add_offset=conversion["add_offset"])
    return ds.assign_attrs({STORE_ATTRIBUTE: SCHEMA})


def native_view(ds):
    """``ds`` with the history file's native names (``T2``, ``U10``), whichever kind it is.

    The inverse of :func:`era5_view`: each variable carrying ``source_name`` takes it
    back, the table's dimensions go back to WRF's, and a converted variable is returned
    in its native units -- divided back when it was decoded, its ``scale_factor`` and
    ``add_offset`` dropped when it was opened undecoded (``mask_and_scale=False``).
    A store of native names is returned unchanged.
    """
    if store_naming(ds.attrs) != SCHEMA:
        return ds
    attribute = _source_attribute()
    route = table()["routes"][route_of(ds.dims)]
    names = {name: variable.attrs[attribute] for name, variable in ds.variables.items()
             if attribute in variable.attrs and variable.attrs[attribute] != name}
    dims = {n: d for d, n in route["dimensions"].items() if n in ds.dims}
    ds = ds.rename({**names, **dims}).copy(deep=False)
    for native in names.values():
        attrs = ds.variables[native].attrs
        attrs.pop(attribute, None)
        conversion = route["conversions"].get(native)
        if conversion and attrs.get("units") == conversion["units"]:
            attrs["units"] = conversion["from_units"]
            if "scale_factor" in attrs:
                attrs.pop("scale_factor")
                attrs.pop("add_offset", None)
            else:
                converted = (ds[native] - conversion["add_offset"]) / conversion["scale_factor"]
                if ds[native].encoding.get("dtype") is not None:
                    converted = converted.astype(ds[native].encoding["dtype"])
                converted.attrs = dict(attrs)
                ds[native] = converted
    ds.attrs = {k: v for k, v in ds.attrs.items() if k != STORE_ATTRIBUTE}
    return ds


def open_history(storage, *, names: str = "era5", snapshot_id: str | None = None,
                 tag: str | None = None, branch: str = "main", **kwargs):
    """Open a history store with ``names="era5"`` (default) or ``"native"`` names.

    ``storage`` is an ``icechunk.Storage`` or a local path; ``kwargs`` go to
    ``xarray.open_zarr`` (``consolidated=False`` is the default here).
    """
    import icechunk
    import xarray as xr

    if names not in ("era5", "native"):
        raise ValueError(f"names must be 'era5' or 'native', not {names!r}")
    if isinstance(storage, (str, Path)):
        storage = icechunk.local_filesystem_storage(str(storage))
    repo = icechunk.Repository.open(storage)
    if snapshot_id is not None:
        session = repo.readonly_session(snapshot_id=snapshot_id)
    elif tag is not None:
        session = repo.readonly_session(tag=tag)
    else:
        session = repo.readonly_session(branch)
    kwargs.setdefault("consolidated", False)
    ds = xr.open_zarr(session.store, **kwargs)
    if names == "native":
        return native_view(ds)
    return era5_view(ds, decoded=kwargs.get("mask_and_scale", True) is not False)


__all__ = ["SCHEMA", "STORE_ATTRIBUTE", "TABLE", "era5_name", "era5_view", "native_view",
           "open_history", "request_names", "route_of", "store_naming", "table"]
