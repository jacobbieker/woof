"""GOCART DMS ocean emission (WRF-Chem ``dmsemis_opt = 1``), opt-in.

WRF v4.8.1 chem/module_gocart_dmsemis.F (public domain): over water, the
seawater DMS concentration ``DMS_0`` (nmol/L) times a Liss and Merlivat (1986)
transfer velocity with Saltzman et al. (1993)'s Schmidt number, added to the
lowest level of the DMS row (``chem_dms_gocart``, word for word against a
WRF v4.8.1 oracle, tests/test_chem_dms_wrf481_parity.py).

``DMS_0`` is written once, at the process's init, and carried by restarts,
as WRF carries the field real.exe reads once.  Its source:

* ``wrf-gocart-bg`` in ``chem_sources``: WRF-Chem's own route, record 1 of
  prep_chem_sources' ``-gocartBG.bin`` (convert_emiss.F:395-408), or
  ``DMS_0`` of ``wrfchemi_gocart_bg_d01``, read by woof.chem_gocart_bg from
  the user's file (WOOF neither ships nor fetches it).
* otherwise the Wang et al. (2020) global monthly sea-surface DMS climatology
  (1 degree, CC BY 4.0, Zenodo record 3833233), fetched once on first use
  and pinned by size and sha256 (:data:`WANG2020`), for the month of the
  run's start (WRF's file also holds one month), bilinear in latitude and
  longitude over the ocean cells it covers.
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from woof.core.chem_context import ChemAllocation

KEY = "emission.dms"
LEDGER = "emitted"
KERNEL_MODULES = ("chem_dms",)
REQUIRES = ("xland", "u10", "v10", "tsk", "u_phy", "v_phy", "dz8w", "p8w")
ALLOCATES = (
    ChemAllocation("dms_0", "2d", output_name="DMS_0", units="nmol L-1",
                   description="seawater DMS concentration (WRF DMS_0, "
                               "Registry/registry.chem:1165)"),
    ChemAllocation("dms_0_ready", "2d", units="1",
                   description="1 once DMS_0 is written (at the first chem "
                               "step; carried by restarts)"),
)
#: WRF's gravity (share/module_model_constants.F:17) and dry-air molar mass
#: (mwdry, :34), REAL.
G = 9.81
MWDRY = 28.966

#: The opt-in climatology: Wang, S., Maltrud, M., Elliott, S., Cameron-Smith,
#: P. and Jonko, A. (2020), Biogeosciences 17, 5335-5354; data
#: doi:10.5281/zenodo.3833233, CC BY 4.0.  DMS (lat 180, lon 360, month 12)
#: in nM, rows -89.5..89.5 N, columns 0.5..359.5 E (the ANN-DMS-code grid,
#: PostProcessing/Monthly_climatology.py), NaN over land and ice.
WANG2020 = {
    "name": "dms-wang2020",
    "url": "https://zenodo.org/api/records/3833233/files/DMS_clim_Wang20_v1.mat/content",
    "file": "DMS_clim_Wang20_v1.mat",
    "bytes": 2762872,
    "sha256": "b67dbd9fe6820271a7987d5a8f53c0a6291ab3f184209ea5af397c7054ae61ac",
    "licence": "CC-BY-4.0",
    "attribution": ("Wang et al. (2020), Global ocean dimethyl sulfide "
                    "climatology estimated from observations and an artificial "
                    "neural network, Biogeosciences 17, 5335; "
                    "doi:10.5281/zenodo.3833233"),
}
GOCART_BG = "wrf-gocart-bg"


def rows(table):
    return table.rows_for(KEY)


def requires(cfg):
    """What the process reads: nothing unless dmsemis_opt = 1 selects it."""
    return REQUIRES if _active(cfg) else ()


def _active(cfg) -> bool:
    return int(getattr(cfg, "dmsemis_opt", 0)) == 1


def uses_gocart_bg(cfg) -> bool:
    from woof.chem_table import chem_names
    return GOCART_BG in chem_names(getattr(cfg, "chem_sources", ""),
                                   "chem_sources")


# ----------------------------------------------------------------- sources

def fetch_wang2020(cache: Path | None = None, *, download=None) -> Path:
    """The pinned climatology file, fetched once into the chem source cache."""
    from woof.chem_inventory_frames import _sha256
    if cache is None:
        from woof.chem_emission_frames import source_cache_dir
        cache = source_cache_dir(WANG2020["name"])
    cache = Path(cache)
    path = cache / WANG2020["file"]

    def check(p):
        if p.stat().st_size != WANG2020["bytes"] or _sha256(p) != WANG2020["sha256"]:
            raise ValueError(f"{p} is not the pinned {WANG2020['file']} (size "
                             f"{WANG2020['bytes']}, sha256 {WANG2020['sha256']}); "
                             "refusing a different file under its identity")
    if not path.is_file():
        cache.mkdir(parents=True, exist_ok=True)
        if download is None:
            from woof.fetch_routes import _download_object
            download = lambda url, dest, size: _download_object(
                url, dest, magic="", declared_size=size)
        with tempfile.TemporaryDirectory(dir=cache) as scratch:
            staged = Path(scratch) / WANG2020["file"]
            try:
                download(WANG2020["url"], staged, WANG2020["bytes"])
            except Exception as error:
                raise ValueError(
                    f"dmsemis_opt = 1: cannot fetch the DMS climatology from "
                    f"{WANG2020['url']} ({error}); place the pinned file at "
                    f"{path} or name {GOCART_BG!r} in chem_sources") from error
            check(staged)
            staged.replace(path)
    check(path)
    return path


def wang2020_month(path: Path, month: int) -> np.ndarray:
    """One month of the climatology, (180, 360) float64, NaN off the ocean."""
    from scipy.io import loadmat
    dms = np.asarray(loadmat(str(path), variable_names=["DMS"])["DMS"],
                     dtype=np.float64)
    if dms.shape != (180, 360, 12):
        raise ValueError(f"{path}: DMS is {dms.shape}, not (180, 360, 12)")
    if not 1 <= int(month) <= 12:
        raise ValueError(f"month {month} is not 1-12")
    return dms[:, :, int(month) - 1]


def sample_climatology(field: np.ndarray, lat_deg, lon_deg) -> np.ndarray:
    """Bilinear on the 1-degree cell centres, periodic in longitude, over the
    corners that carry a value (their weights renormalised); a cell with no
    ocean corner takes 0, so it emits nothing."""
    lat = np.asarray(lat_deg, dtype=np.float64)
    lon = np.mod(np.asarray(lon_deg, dtype=np.float64), 360.0)
    y = np.clip(lat + 89.5, 0.0, 179.0)
    x = lon - 0.5
    j0 = np.clip(np.floor(y).astype(np.int64), 0, 178)
    fy = y - j0
    i0 = np.floor(x).astype(np.int64)
    fx = x - i0
    i0 = np.mod(i0, 360)
    i1 = np.mod(i0 + 1, 360)
    total = np.zeros(lat.shape)
    weight = np.zeros(lat.shape)
    for jj, ii, w in ((j0, i0, (1 - fy) * (1 - fx)), (j0, i1, (1 - fy) * fx),
                      (j0 + 1, i0, fy * (1 - fx)), (j0 + 1, i1, fy * fx)):
        v = field[jj, ii]
        ok = np.isfinite(v) & (w > 0)
        total += np.where(ok, w * np.where(ok, v, 0.0), 0.0)
        weight += np.where(ok, w, 0.0)
    out = np.where(weight > 0, total / np.where(weight > 0, weight, 1.0), 0.0)
    return out.astype(np.float32)


def _start_month(ctx) -> int:
    from datetime import datetime
    state = getattr(ctx, "state", None)
    for start in (getattr(ctx.cfg, "start_time", None),
                  getattr(getattr(state, "chem", None), "start_time", None),
                  getattr(state, "start_time", None)):
        if isinstance(start, datetime):
            return start.month
    raise ValueError("dmsemis_opt = 1 needs the run's start time to choose "
                     "the climatology's month")


def _fill_dms_0(ctx):
    import cupy as cp
    target = ctx.diag["dms_0"]
    ny, nx = target.shape
    if uses_gocart_bg(ctx.cfg):
        from woof import chem_gocart_bg
        path = chem_gocart_bg.find_file()
        values = chem_gocart_bg.dms_field(path, ny, nx)
        receipt = {"dms_0": GOCART_BG, "file": str(path),
                   "sha256": chem_gocart_bg.file_digest(path)}
    else:
        lat = cp.asnumpy(ctx.diag["sulfur_xlat"]).astype(np.float64)
        lon = cp.asnumpy(ctx.diag["sulfur_xlong"]).astype(np.float64)
        if not np.any(lat) and not np.any(lon):
            raise ValueError("dmsemis_opt = 1: the grid's latitude and "
                             "longitude were never written (chem statics)")
        month = _start_month(ctx)
        values = sample_climatology(wang2020_month(fetch_wang2020(), month),
                                    lat, lon)
        receipt = {"dms_0": WANG2020["name"], "month": month,
                   "sha256": WANG2020["sha256"]}
    target[...] = cp.asarray(values, dtype=cp.float32)
    ctx.diag["dms_0_ready"][...] = 1.0
    ctx.state.chem.dms_0_receipt = receipt


# ----------------------------------------------------------------- process

def launch_dms(dms, *, dms_0, tsk, xland, u10, v10, u_phy, v_phy, dz8w, p8w,
               dx, dt, g=G, airmw=MWDRY):
    """gocart_dmsemis on level 0 of ``dms`` (nz, ny, nx) ppmv, in place.
    p8w is (nz + 1, ny, nx); the rest of the 3-D fields (nz, ny, nx)."""
    import cupy as cp
    from woof.core.kernels import get_kernel
    nz, ny, nx = dms.shape
    for name, a, shape in (("dms", dms, (nz, ny, nx)), ("dms_0", dms_0, (ny, nx)),
                           ("tsk", tsk, (ny, nx)), ("xland", xland, (ny, nx)),
                           ("u10", u10, (ny, nx)), ("v10", v10, (ny, nx)),
                           ("u_phy", u_phy, (nz, ny, nx)), ("v_phy", v_phy, (nz, ny, nx)),
                           ("dz8w", dz8w, (nz, ny, nx)), ("p8w", p8w, (nz + 1, ny, nx))):
        if (not isinstance(a, cp.ndarray) or a.dtype != cp.float32
                or a.shape != shape or not a.flags.c_contiguous):
            raise ValueError(f"{name} must be a contiguous float32 {shape} array")
    nc = nx * ny
    get_kernel("chem_dms", "chem_dms_gocart")(((nc + 127) // 128,), (128,), (
        dms, np.int32(nc), dms_0, tsk, xland, u10, v10, u_phy, v_phy, dz8w,
        p8w, np.float32(dx), np.float32(g), np.float32(dt), np.float32(airmw)))
    return dms


def init(ctx):
    if not _active(ctx.cfg):
        return
    missing = [name for name in REQUIRES if not ctx.has(name)]
    if missing:
        raise ValueError(f"dmsemis_opt=1 reads {missing}, which this run does "
                         "not produce")
    if len(rows(ctx.table)) != 1:
        raise ValueError("dmsemis_opt=1 emits into one DMS row; this selection "
                         f"has {len(rows(ctx.table))}")
    # DMS_0 is written once (before the first step, so a fetch or a bad file
    # fails at the start) and carried by restarts.
    import cupy as cp
    if not bool(cp.any(ctx.diag["dms_0_ready"] > 0)):
        _fill_dms_0(ctx)


def step(ctx, dt, ktau):
    if not _active(ctx.cfg):
        return
    import cupy as cp
    (row,) = rows(ctx.table)
    c = lambda a: cp.ascontiguousarray(a)
    launch_dms(ctx.field(row), dms_0=ctx.diag["dms_0"], tsk=c(ctx.met("tsk")),
               xland=c(ctx.met("xland")), u10=c(ctx.met("u10")),
               v10=c(ctx.met("v10")), u_phy=ctx.met("u_phy"),
               v_phy=ctx.met("v_phy"), dz8w=ctx.met("dz8w"),
               p8w=ctx.met("p8w"), dx=float(ctx.cfg.dx), dt=float(dt))
