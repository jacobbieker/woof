"""StormCast-CONUS conditioned on a WOOF forecast instead of GFS.

StormCast-CONUS (NVIDIA Earth-2, weights nvidia/stormcast-conus on Hugging Face,
OpenMDW-1.1, no account) starts from the HRRR analysis and is driven hour by hour
by a coarse "conditioning" forecast, GFS by default. Here the conditioning is a
WOOF (WOOF-ArWen or hex) forecast exported on the HRRR grid with

    woof export RUN/wrfout --earth2 e2s-hrrr-3km --for stormcast-conus --out STORE

and read through Earth2Studio's own InferenceOutputSource. The export is already on
the HRRR grid (dimensions y/x, the projected coordinates Earth2Studio 1.x names), so it
is passed to PrognosticRunner as StormCast's forcing source without regridding.

usage: python stormcast_from_woof.py --init 2024-05-21T18 --hours 6 --cond STORE/d01.zarr --out refc.nc
       (--cond gfs runs the stock GFS-conditioned model for comparison;
        --window y0,y1,x0,x1 runs a sub-window of the HRRR grid on a smaller card)
Output: CF NetCDF of refc, t2m, u10m, v10m, msl by valid time, drawn with
    woof render --cf refc.nc --variable refc --valid T --observation MRMS_...grib2.gz
Needs: earth2studio[stormcast-conus]==1.0.0 (natten wheel matching torch), about 24 GB of
GPU memory for the full CONUS domain, 7.5 GB for a 512x768 window.
"""
import argparse, json, time
from datetime import datetime
import numpy as np, torch, xarray as xr

ap = argparse.ArgumentParser()
ap.add_argument("--init", required=True)
ap.add_argument("--hours", type=int, default=6)
ap.add_argument("--cond", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--window", default=None, help="y0,y1,x0,x1 HRRR index window (StormCastCONUS hrrr_lat_lim/hrrr_lon_lim)")
a = ap.parse_args()

from earth2studio.data import GFS_FX, HRRR, InferenceOutputSource, RegriddedSource
from earth2studio.grids import BilinearRegridder
from earth2studio.models.px import StormCastCONUS
from earth2studio.run import PrognosticRunner, WorkItem

t_start = time.time()
torch.manual_seed(a.seed); np.random.seed(a.seed)
dev = torch.device("cuda")
import os
if os.environ.get("E2C_VRAM_MIB"):
    torch.cuda.set_per_process_memory_fraction(int(os.environ["E2C_VRAM_MIB"]) * 2**20 / torch.cuda.get_device_properties(0).total_memory)
init = np.datetime64(datetime.fromisoformat(a.init), "s")
pkg = StormCastCONUS.load_default_package()
kw = {}
if a.window:
    y0, y1, x0, x1 = map(int, a.window.split(","))
    kw = {"hrrr_lat_lim": (y0, y1), "hrrr_lon_lim": (x0, x1)}
model = StormCastCONUS.load_model(pkg, **kw)


class CycleAlignedGFS:
    """GFS_FX from the newest six-hour cycle at or before each requested time.

    GFS runs every six hours, but HRRR starts hourly: a 19Z start reads the 18Z
    cycle at leads shifted by one hour, labelled back to the requested time.
    """

    def __init__(self):
        self.gfs = GFS_FX()

    def __call__(self, time, lead_time, variable):
        leads = np.asarray(lead_time).astype("timedelta64[ns]")
        frames = []
        for t in np.asarray(time).astype("datetime64[ns]"):
            hour = t.astype("datetime64[h]")
            cycle = (hour - np.timedelta64(int(hour.astype(int) % 6), "h")).astype("datetime64[ns]")
            x = self.gfs(np.array([cycle]), leads + (t - cycle), variable)
            frames.append(x.assign_coords(time=np.array([t]), lead_time=leads))
        return xr.concat(frames, "time")


# --cond gfs keeps the model's recommended GFS forecast conditioning, regridded
# onto the model grid, from the six-hour cycle at or before --init; otherwise the
# WOOF export is the forcing.
if a.cond == "gfs":
    forcing = (RegriddedSource(CycleAlignedGFS(), BilinearRegridder("latlon-0.25deg", model.grid)),)
else:
    forcing = (InferenceOutputSource(a.cond, engine="zarr"),)
runner = PrognosticRunner(model, source=HRRR(), forcing=forcing, seed=a.seed).to(dev)
t_load = time.time()
keep = ["refc", "t2m", "u10m", "v10m", "msl"]
frames, leads = [], []
for step, streams in enumerate(runner.run_item(WorkItem(init, runner.step * a.hours))):
    y = streams["forecast"].sel(variable=keep)
    data = y.data.get() if hasattr(y.data, "get") else np.asarray(y.data)
    frames.append(np.asarray(data, dtype=np.float32).reshape(len(keep), *y.shape[-2:]))
    leads.append(y.coords["lead_time"].values[-1])
    print(json.dumps({"step": step, "lead": str(leads[-1]), "refc_max": float(np.nanmax(frames[-1][0]))}), flush=True)
t_end = time.time()
lat, lon = model.lat, model.lon
arr = np.stack(frames)
units = {"refc": ("dBZ", "equivalent_reflectivity_factor"), "t2m": ("K", "air_temperature"),
         "u10m": ("m s-1", "eastward_wind"), "v10m": ("m s-1", "northward_wind"), "msl": ("Pa", "air_pressure_at_mean_sea_level")}
valid = (init + np.array(leads).astype("timedelta64[ns]")).astype("datetime64[ns]")
label = "GFS" if a.cond == "gfs" else f"WOOF export {a.cond}"
ds = xr.Dataset({k: (("time", "y", "x"), arr[:, i].astype("float32"), {"units": units[k][0], "standard_name": units[k][1]}) for i, k in enumerate(keep)},
                coords={"time": ("time", valid, {"standard_name": "time", "axis": "T"}),
                        "lat": (("y", "x"), np.asarray(lat, "float32"), {"units": "degrees_north", "standard_name": "latitude"}),
                        "lon": (("y", "x"), np.asarray(lon, "float32"), {"units": "degrees_east", "standard_name": "longitude"})},
                attrs={"source": f"StormCast-CONUS conditioned on {label}", "seed": a.seed, "init": str(init)})
ds.to_netcdf(a.out)
print(json.dumps({"load_s": round(t_load - t_start, 1), "forecast_s": round(t_end - t_load, 1),
                  "peak_vram_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2), "out": a.out}))
