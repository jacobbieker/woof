"""Earth2Studio's data/coordinate/IO APIs, with diagnostic identity from a row.

Executed in WOOF_EARTH2_PYTHON. No woof imports are required there.
"""
from collections import OrderedDict
import hashlib
import json
import os
from pathlib import Path
import sys
import time


def main(request_path):
    request = json.loads(Path(request_path).read_text())
    row = request["row"]
    # Load the same policy without requiring woof in the E2S environment.
    import importlib.util
    policy_spec = importlib.util.spec_from_file_location(
        "earth2_licensing", Path(__file__).with_name("earth2_licensing.py"))
    policy = importlib.util.module_from_spec(policy_spec)
    policy_spec.loader.exec_module(policy)
    policy.require_licence(request["model"], row, request.get("accept_licence", ()))
    # Preserve non-licence refusals even under explicit licence acceptance.
    if row.get("runtime_refusal"):
        raise ValueError(row["runtime_refusal"])
    if row.get("weights", {}).get("account_needed"):
        raise ValueError("diagnostic weights require an account")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    # Earth2Studio 1.x swaps Torch's CUDA allocator for RMM on import, which
    # breaks torch.cuda memory statistics (the run receipt's peaks, the batch
    # sizing measured against the caching allocator). Keep Torch's allocator,
    # as under 0.19; a caller may still set EARTH2STUDIO_DISABLE_RMM=0.
    os.environ.setdefault("EARTH2STUDIO_DISABLE_RMM", "1")
    import numpy as np
    import torch
    import xarray as xr
    from earth2studio.data import InferenceOutputSource, fetch_data
    from earth2studio.models import dx
    from earth2studio.models.auto import Package
    from earth2studio.run import map_field
    start = time.monotonic()
    cls = getattr(dx, row["earth2studio_class"])
    uri = row.get("weights", {}).get("uri")
    if row.get("initialization") == "constructor":
        model = cls(**row.get("constructor_kwargs", {}))
    else:
        package = Package(uri) if uri else cls.load_default_package()
        model = cls.load_model(package, **row.get("load_model_kwargs", {}))
    device = torch.device(request.get("device", "cuda"))
    model = model.to(device)
    model.eval()
    signature = model.input_coords()
    variables = np.asarray(signature.coords["variable"].values)
    dataset = xr.open_dataset(request["input"], engine="zarr" if Path(request["input"]).suffix == ".zarr" else None)
    # Exporters may store one tensor or separate lexicon variables. Only
    # reshape the tensor's named variable axis; E2S owns time and data access.
    if "variable" in dataset.dims:
        tensors = [name for name, value in dataset.data_vars.items() if "variable" in value.dims]
        if len(tensors) != 1:
            raise ValueError("Earth2Studio export must contain one tensor with a variable axis")
        dataset = dataset[tensors[0]].to_dataset(dim="variable")
    source = InferenceOutputSource(dataset)
    times = source.da.coords["time"].values
    frames = []
    try:
        for moment in times:
            # Empty spatial coordinates mean the model accepts the export's
            # grid. Earth2Studio owns coordinate selection and batch packing.
            x = fetch_data(source=source, time=[moment], variable=variables,
                           lead_time=np.asarray([np.timedelta64(0, "h")]), device=device)
            x = map_field(x, signature)
            values = x.e2s.to_torch()[0]
            if not torch.isfinite(values).all().item() and row.get("missing_input_policy") != "propagate":
                raise ValueError("diagnostic input does not cover the model's complete finite input grid")
            if not torch.isfinite(values).any().item():
                raise ValueError("diagnostic input contains no finite data")
            with torch.inference_mode():
                y = model(x)
            # Keep frames on the host: a long export would otherwise hold every
            # output on the card until the file is written.
            frames.append(y.copy(data=y.data.get() if hasattr(y.data, "get") else np.asarray(y.data)))
        if not frames:
            raise ValueError("diagnostic export contains no valid times")
        _write_output(request["output"], frames, times, row)
    finally:
        dataset.close()
    report = dict(schema="gpuwm-earth2-diagnostic-v1", model=request["model"], row=row,
        request_sha256=hashlib.sha256(Path(request_path).read_bytes()).hexdigest(),
        output=request["output"], output_sha256=hashlib.sha256(Path(request["output"]).read_bytes()).hexdigest(),
        output_bytes=Path(request["output"]).stat().st_size,
        valid_times=[str(t) for t in _whole_seconds(times)], frames=len(times), wall_seconds=time.monotonic()-start,
        peak_vram_mib=torch.cuda.max_memory_allocated(device)/2**20 if device.type == "cuda" else 0)
    Path(request["output"]).with_suffix(".receipt.json").write_text(json.dumps(report, indent=2)+"\n")


def _whole_seconds(times, *, raw=None, unit_seconds=3600.0):
    """Mirrors ``woof.earth2_runner.whole_seconds`` (this file runs without woof). Decoded times on the nearest whole second when they lie within the f64 rounding error of it.

    The rule is the Rust decoders' (mapped engine, rw_netcdf ``snap_to_whole_second``): a time is
    snapped when it is within ``4 * eps * |value| * unit_seconds`` of a whole second, ``value`` being
    the raw coordinate in its CF unit. Give ``raw`` and ``unit_seconds`` when the reader has them.
    Without them the bound is taken on Earth2Studio's clock (f8 hours since 0001-01-01, the units
    these frames carry), which is ``4 * eps * |seconds since 0001-01-01|``: tens of microseconds in
    this era, the tightest bound that still covers that clock's rounding. f8 hours since 0001-01-01
    cannot hold a minute such as 07:40 exactly and decodes it microseconds off; a genuine fraction of
    a second (0.0005 s) is never moved."""
    import numpy as np
    values = np.atleast_1d(np.asarray(times, dtype="datetime64[ns]"))
    nanos = values.astype("int64")
    second = 1_000_000_000
    nearest = np.floor_divide(nanos + second // 2, second) * second
    if raw is not None:
        tolerance = 4.0 * np.finfo(np.float64).eps * np.abs(np.atleast_1d(np.asarray(raw, dtype=float))) \
            * float(unit_seconds)
    else:
        epoch = np.datetime64("0001-01-01T00:00:00", "s")
        since = (nearest // second).astype("datetime64[s]") - epoch
        tolerance = 4.0 * np.finfo(np.float64).eps * np.abs(since.astype("int64").astype(float))
    close = np.abs(nanos - nearest) <= tolerance * 1e9
    return np.where(close, nearest, nanos).astype("datetime64[ns]")


def _write_output(path, frames, times, row):
    """Write the diagnostic stream in the NetCDF layout woof's readers take.

    The layout is Earth2Studio 0.19's NetCDF4Backend's, which the diagnostic
    readers were authored against and 1.x no longer writes: one dimension
    coordinate per axis, ``time`` as float hours since 0001-01-01 (proleptic
    Gregorian), ``lead_time`` as integer hours, one float32 variable per channel.
    """
    from datetime import datetime, timezone
    import numpy as np
    from cftime import date2num
    from netCDF4 import Dataset
    first = frames[0]
    dims = [dim for dim in first.dims if dim != "variable"]
    if "time" not in dims:
        raise ValueError("diagnostic output has no time axis")
    host = []
    for frame in frames:
        host.append(np.asarray(frame.transpose("time", *[d for d in first.dims if d != "time"]).data,
                               dtype=np.float32))
    order = ["time", *[d for d in first.dims if d != "time"]]
    variable_axis = order.index("variable")
    dims = [d for d in order if d != "variable"]
    values = np.concatenate(host, axis=0)
    root = Dataset(path, mode="w", format="NETCDF4")
    try:
        for name in dims:
            labels = (_whole_seconds(times).astype("datetime64[us]") if name == "time"
                      else np.asarray(first.coords[name].values))
            root.createDimension(name, labels.shape[0])
            if name == "time":
                variable = root.createVariable(name, "f8", (name,))
                variable.units = "hours since 0001-01-01 00:00:00.0"
                variable.calendar = "proleptic_gregorian"
                seconds = (labels - np.datetime64(0, "s")) / np.timedelta64(1, "s")
                variable[:] = date2num([datetime.fromtimestamp(float(v), timezone.utc).replace(tzinfo=None)
                                        for v in seconds], units=variable.units, calendar=variable.calendar)
            elif np.issubdtype(labels.dtype, np.timedelta64):
                hours = labels.astype("timedelta64[h]")
                if not np.all(hours == labels):
                    raise ValueError(f"diagnostic {name} needs whole hours")
                variable = root.createVariable(name, "i8", (name,))
                variable.units = "hours"
                variable.calendar = "gregorian"
                variable.setncattr("dtype", "timedelta64[ns]")
                variable[:] = hours / np.timedelta64(1, "h")
            else:
                root.createVariable(name, labels.dtype, (name,))[:] = labels
        for index, name in enumerate(np.asarray(first.coords["variable"].values)):
            root.createVariable(str(name), "float32", tuple(dims))[:] = np.take(values, index, axis=variable_axis)
        for name, attributes in row.get("output_attributes", {}).items():
            if name in root.variables:
                for attribute, value in attributes.items():
                    root[name].setncattr(attribute, value)
        for key, units in (("lat", "degrees_north"), ("lon", "degrees_east")):
            if key in root.variables:
                root[key].setncattr("units", units)
        root.setncattr("Conventions", "CF-1.8")
        root.setncattr("source", "Earth2Studio " + row["earth2studio_class"])
    finally:
        root.close()


if __name__ == "__main__":
    main(sys.argv[1])
