"""The forecast route's door to a coupled WRF/WRF-Hydro run (``--wrf-hydro``).

WRF built with ``WRF_HYDRO`` couples its LSM to WRF-Hydro's routing: after
every surface-driver call that ran the LSM (``HYDRO_dt = DTBL``,
module_surface_driver.F :2647 Noah, :3125 Noah-MP) the first RK step calls
``wrf_drv_HYDRO`` (dyn_em/module_first_rk_step_part1.F :1093-1097), which
hands SMOIS, SH2O, INFXSRT and SOLDRAIN to the routing and takes SMOIS, SH2O
and the ponded head SFCHEADRT back; the next LSM call reads SFCHEADRT
through its ``WRF_HYDRO`` hooks.  This module is that seam on WOOF's side:
the exchange planes, the LSM hooks (``launch_noah(wrf_hydro=...)``,
``noahmp_lsm_step(wrf_hydro=...)``) and the call after the land surface.

The routing itself is the WRF-Hydro opt-in (``optional/wrf_hydro``, UCAR's
licence, ``WOOF_ENABLE_WRF_HYDRO=1``; docs/coupling/WRF-HYDRO-NEMO.md),
reached only through :func:`woof.optin.load` when a run asks for it.  This
door is distinct from upstream's NextGen coupling (``--hydro on``, a
hydrofabric), and the two are not combined.

A run asks with ``--wrf-hydro HYDRO.NAMELIST`` (``woof run`` and ``woof go``)
or a ``[wrf_hydro]`` table in the run TOML::

    [wrf_hydro]
    namelist = "hydro.namelist"      # relative to the TOML
    output_dir = "wrf_hydro_output"  # optional; frxst_pts_out.txt, CHRTOUT, RTOUT
    gpu_exchange = false             # optional, hex only: the host exchange; see below
    version = "wrf_471"              # optional: WRF-Hydro as in WRF 4.7.1; see below

``--wrf-hydro-version`` (``version``, ``WOOF_WRF_HYDRO_VERSION``) names the
WRF-Hydro tree the routing follows: ``wrf_481`` (WRF 4.8.1's hydro/, the
default) or ``wrf_471`` (WRF 4.7.1's, the default before 2026-12-23, its
words unchanged).  4.8.1 keeps the outflow of a reservoir reach on
Route_Link reaches (channel_option 1/2 with lakes), which 4.7.1 overwrites
with zero, and reads ``diversions_file`` (applied by UDMP_OPT = 1's
Muskingum-Cunge reaches); nothing else in the routing differs.

Either sets ``WOOF_WRF_HYDRO_NAMELIST`` (and ``WOOF_WRF_HYDRO_OUTPUT``) for
the launch and every process it starts.  Without them nothing here runs: no
plane is allocated, no driver attribute is set, the LSM calls are the
default ones, so the forecast is byte-identical to a run without this module.

On hex both routes couple: the WOOF column route through WRF's Noah and
Noah-MP (woof.hex.wrf_hydro_hex), the MPAS v8.4.2 suite route through
Noah's WRF_HYDRO build (woof.hex.mpasphys.wrf_hydro_v842, Noah only).
The conservative cell <-> grid exchange (woof.hex.hydro_remap) runs
on the device by default (woof.hex.hydro_remap_gpu, the host route's words
on the host it runs beside).  ``--no-wrf-hydro-gpu-exchange`` (or
``gpu_exchange = false``, or ``WOOF_WRF_HYDRO_GPU_EXCHANGE=0``) keeps it on
the host; without a GPU backend the host route runs and the log says so.
On the WRF mass grid the exchange is cell for cell and already on the
device, so the switch changes nothing there.

Refused by name: an LSM other than Noah (2) or Noah-MP (4); Noah's mosaic;
an adaptive time step; an ensemble of more than one member; a run with more
than one domain (WRF couples only a domain without nests, and WRF-Hydro
holds one routing domain); Noah with urban physics (noah_column_hydro has
no urban hand-over); the NextGen coupling at the same time; a streamed
([tiles]) inventory.

Checkpoints carry the routing (woof.io.restart, ``wrf_hydro/``): the
exchange planes and every array the routing keeps between exchanges
(:meth:`WrfHydroSeam.checkpoint_arrays`), with its clocks and counters, so a
forecast resumed from a checkpoint takes the same words as one never
stopped.  A resume refuses, by name, a checkpoint whose WRF-Hydro tree,
routing options, grids, steps, start or static domain differ from the
run's, one that carries routing state into a run without ``--wrf-hydro``,
and one without it into a run with ``--wrf-hydro`` unless the
hydro.namelist names a RESTART_FILE (WRF's own way to restart the routing,
which woof_wrf_hydro.restart_file reads and, every rst_dt minutes, writes).
"""

from __future__ import annotations

import argparse
import os
from contextlib import contextmanager
from pathlib import Path

ENV_NAMELIST = "WOOF_WRF_HYDRO_NAMELIST"
ENV_OUTPUT = "WOOF_WRF_HYDRO_OUTPUT"
ENV_GPU_EXCHANGE = "WOOF_WRF_HYDRO_GPU_EXCHANGE"
ENV_VERSION = "WOOF_WRF_HYDRO_VERSION"
TABLE = "wrf_hydro"
TABLE_KEYS = frozenset({"namelist", "output_dir", "gpu_exchange", "version"})
#: the WRF-Hydro trees the routing can follow; the first is the default
VERSIONS = ("wrf_481", "wrf_471")
#: LSMs with ported WRF_HYDRO hooks: sf_surface_physics -> exchange planes
LSM_PLANES = {2: ("sfcheadrt", "infxsrt", "soldrain"),
              4: ("sfcheadrt", "infxsrt", "soldrain", "qtiledrain")}


def add_arguments(parser) -> None:
    parser.add_argument(
        "--wrf-hydro", default=None, metavar="HYDRO.NAMELIST",
        help="couple WRF-Hydro's routing (the opt-in under optional/wrf_hydro, "
             "WOOF_ENABLE_WRF_HYDRO=1) to the LSM as WRF built with WRF_HYDRO does, "
             "from this hydro.namelist; distinct from --hydro (NextGen)")
    parser.add_argument(
        "--wrf-hydro-output", default=None, metavar="DIR",
        help="where --wrf-hydro writes frxst_pts_out.txt and its CHRTOUT/RTOUT files "
             "(default: wrf_hydro_output in the working directory)")
    parser.add_argument(
        "--wrf-hydro-gpu-exchange", action=argparse.BooleanOptionalAction, default=None,
        help="on hex, run --wrf-hydro's conservative cell <-> LSM grid exchange on the GPU (the default on a "
             "GPU backend; the host route's words); --no-wrf-hydro-gpu-exchange keeps it on the host")
    parser.add_argument(
        "--wrf-hydro-version", default=None, choices=VERSIONS,
        help="the WRF-Hydro tree --wrf-hydro follows: wrf_481 (WRF 4.8.1's hydro/, the default: a reservoir "
             "reach on Route_Link reaches passes its outflow downstream) or wrf_471 (WRF 4.7.1's, which "
             "overwrites that outflow with zero)")


def read_table(path) -> dict | None:
    """The ``[wrf_hydro]`` table of a run TOML, paths anchored at the TOML,
    or None when there is none.  Unknown keys are refused."""
    import tomllib

    path = Path(path)
    try:
        raw = tomllib.loads(path.read_text())
    except (OSError, tomllib.TOMLDecodeError):
        return None
    table = raw.get(TABLE)
    if table is None:
        return None
    if not isinstance(table, dict):
        raise ValueError(f"[{TABLE}] in {path} must be a table")
    unknown = sorted(set(table) - TABLE_KEYS)
    if unknown:
        raise ValueError(f"unknown [{TABLE}] key(s) {unknown} in {path}; known: "
                         f"{sorted(TABLE_KEYS)}")
    if not isinstance(table.get("namelist"), str) or not table["namelist"]:
        raise ValueError(f"[{TABLE}] in {path} needs namelist = \"hydro.namelist\"")
    if not isinstance(table.get("gpu_exchange", False), bool):
        raise ValueError(f"[{TABLE}] gpu_exchange in {path} must be true or false")
    if table.get("version", VERSIONS[0]) not in VERSIONS:
        raise ValueError(f"[{TABLE}] version in {path} must be one of {list(VERSIONS)}")
    out = {"gpu_exchange": table.get("gpu_exchange"), "version": table.get("version")}
    for key in ("namelist", "output_dir"):
        if key in table:
            value = Path(table[key])
            out[key] = str(value if value.is_absolute() else (path.parent / value).resolve())
    return out


def consume_table(raw: dict, source) -> dict:
    """A config loader's check of ``[wrf_hydro]``: the launch (``launch_scope``)
    reads the table; a door that loads the file without that launch refuses
    it rather than run uncoupled under its name.  Returns ``raw`` without it."""
    if TABLE not in raw:
        return raw
    table = raw[TABLE]
    if not isinstance(table, dict) or sorted(set(table) - TABLE_KEYS) or not isinstance(
            table.get("namelist"), str):
        raise ValueError(f"[{TABLE}] in {source} takes namelist = \"hydro.namelist\" and "
                         f"optionally output_dir, gpu_exchange and version; got {table!r}")
    if configured() is None:
        raise ValueError(
            f"{source} carries [{TABLE}], which `woof run` and `woof go` read at launch "
            f"(it sets {ENV_NAMELIST}); this door loads the file without that launch and "
            "would run uncoupled under the table's name")
    return {k: v for k, v in raw.items() if k != TABLE}


@contextmanager
def launch_scope(namelist=None, output=None, config=None, members=None, gpu_exchange=None,
                 version=None):
    """Set the environment a coupled launch reads, for its duration.  The
    command line wins over a ``[wrf_hydro]`` table in ``config``.  An ensemble
    (``members`` > 1) is refused: every member would write the one output
    directory."""
    table = read_table(config) if config else None
    if namelist is None and table is not None:
        namelist, output = table["namelist"], output or table.get("output_dir")
    if gpu_exchange is None and table is not None:
        gpu_exchange = table["gpu_exchange"]
    if version is None and table is not None:
        version = table["version"]
    if namelist is None:
        if gpu_exchange is not None:
            raise ValueError("--[no-]wrf-hydro-gpu-exchange without --wrf-hydro: there is no exchange to place")
        if version is not None:
            raise ValueError("--wrf-hydro-version without --wrf-hydro: there is no routing to select")
        yield
        return
    if version is not None and version not in VERSIONS:
        raise ValueError(f"--wrf-hydro-version {version!r}: use one of {list(VERSIONS)}")
    if members is not None and int(members) > 1:
        raise NotImplementedError(
            f"--wrf-hydro with {int(members)} ensemble members: the members would share one "
            "WRF-Hydro output directory; run the coupled forecast as a single member")
    saved = {k: os.environ.get(k) for k in (ENV_NAMELIST, ENV_OUTPUT, ENV_GPU_EXCHANGE, ENV_VERSION)}
    os.environ[ENV_NAMELIST] = str(Path(namelist).resolve())
    if output is not None:
        os.environ[ENV_OUTPUT] = str(Path(output).resolve())
    if gpu_exchange is not None:
        os.environ[ENV_GPU_EXCHANGE] = "1" if gpu_exchange else "0"
    if version is not None:
        os.environ[ENV_VERSION] = version
    try:
        yield
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def configured() -> str | None:
    """The hydro.namelist this launch couples, or None (the default)."""
    return os.environ.get(ENV_NAMELIST) or None


def gpu_exchange() -> bool:
    """Whether this launch asks for hex's cell <-> grid exchange on the device:
    the default, unless ``--no-wrf-hydro-gpu-exchange`` (``gpu_exchange =
    false``, ``WOOF_WRF_HYDRO_GPU_EXCHANGE=0``)."""
    value = os.environ.get(ENV_GPU_EXCHANGE, "1").strip().lower()
    if value in ("1", "true", "yes", "on", ""):
        return True
    if value in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"{ENV_GPU_EXCHANGE}={value!r}: use 1 or 0")


def version() -> str:
    """The WRF-Hydro tree this launch's routing follows: ``wrf_481`` (the
    default) unless ``--wrf-hydro-version`` (``version``,
    ``WOOF_WRF_HYDRO_VERSION``) names ``wrf_471``."""
    value = (os.environ.get(ENV_VERSION) or VERSIONS[0]).strip().lower()
    if value not in VERSIONS:
        raise ValueError(f"{ENV_VERSION}={value!r}: use one of {list(VERSIONS)}")
    return value


def refuse_multiple_domains(count: int) -> None:
    if configured() and int(count) > 1:
        raise NotImplementedError(
            f"--wrf-hydro with {count} domains: WRF calls wrf_drv_HYDRO only on a domain "
            "without nests (num_nests < 1) and WRF-Hydro holds one routing domain; run "
            "the coupled forecast on a single domain")


def soil_centres(dzs):
    """WRF's ZS from the layer thicknesses as real.exe forms it
    (share/module_soil_pre.F :1145-1149, binary32)."""
    import numpy as np

    f = np.float32
    dzs = np.asarray(dzs, f)
    zs = np.empty_like(dzs)
    zs[0] = f(f(0.5) * dzs[0])
    for k in range(1, len(dzs)):
        zs[k] = f(f(zs[k - 1] + f(f(0.5) * dzs[k - 1])) + f(f(0.5) * dzs[k]))
    return zs


class WrfHydroSeam:
    """The exchange planes and the call after the land surface."""

    def __init__(self, routing, shape, lsm):
        import cupy as cp

        self.routing = routing
        self.lsm = int(lsm)
        self.planes = {name: cp.zeros(shape, cp.float32) for name in LSM_PLANES[self.lsm]}

    def lsm_kwargs(self) -> dict:
        """The keyword the LSM call takes: its WRF_HYDRO planes."""
        return {"wrf_hydro": self.planes}

    def exchange(self, fields) -> None:
        """wrf_drv_HYDRO after the surface driver: the routing reads SMOIS, SH2O,
        INFXSRT and SOLDRAIN (and TSLB, which only its HYDRO_RST files carry)
        and writes SMOIS, SH2O and SFCHEADRT."""
        p = self.planes
        self.routing.exchange(smois=fields["smois"], sh2o=fields["sh2o"],
                              infxsrt=p["infxsrt"], soldrain=p["soldrain"],
                              sfcheadrt=p["sfcheadrt"], tslb=fields.get("tslb"))

    # -- checkpoints (woof.io.restart's ``wrf_hydro/`` namespace) -----------
    def checkpoint_arrays(self) -> dict:
        out = {f"lsm/{k}": v for k, v in self.planes.items()}
        out.update({f"routing/{k}": v for k, v in self.routing.checkpoint_arrays().items()})
        return out

    def checkpoint_metadata(self) -> dict:
        return {"lsm": self.lsm, "planes": sorted(self.planes),
                "routing": self.routing.checkpoint_metadata()}

    def validate_checkpoint(self, metadata, arrays) -> None:
        """Raise ValueError naming what the checkpoint and this run do not share."""
        if not isinstance(metadata, dict) or "routing" not in metadata:
            raise ValueError("the checkpoint has no WRF-Hydro metadata")
        if metadata.get("lsm") != self.lsm:
            raise ValueError(f"the checkpoint couples sf_surface_physics = {metadata.get('lsm')}, "
                             f"this run {self.lsm}")
        for name in self.planes:
            got = arrays.get(f"lsm/{name}")
            if got is None or tuple(got.shape) != tuple(self.planes[name].shape):
                raise ValueError(f"the checkpoint's WRF-Hydro exchange plane {name} is missing or "
                                 "of another shape")
        extra = sorted(k for k in arrays if k.startswith("lsm/")
                       and k[4:] not in self.planes)
        if extra:
            raise ValueError(f"the checkpoint carries WRF-Hydro exchange planes {extra} this run "
                             "does not")
        self.routing.validate_checkpoint(
            metadata["routing"], {k[8:]: v for k, v in arrays.items() if k.startswith("routing/")})

    def restore_checkpoint(self, metadata, arrays, asarray) -> None:
        for name, plane in self.planes.items():
            plane[...] = asarray(arrays[f"lsm/{name}"])
        self.routing.restore_checkpoint(
            metadata["routing"], {k[8:]: v for k, v in arrays.items() if k.startswith("routing/")},
            asarray)

    def resume_from_file(self, elapsed_seconds) -> None:
        """A resumed forecast whose checkpoint holds no routing state, the
        routing restarted from its RESTART_FILE: its clock starts at the
        resume time."""
        self.routing.resume_clock(elapsed_seconds)

    def restarts_from_file(self) -> bool:
        """Whether the hydro.namelist names a RESTART_FILE (HYDRO_RST)."""
        return bool(self.routing.restart_file)

    def history_fields(self) -> dict:
        """WRF's WRF_HYDRO history rows on the mass grid (Registry: SFCHEADRT,
        INFXSRT, SOLDRAIN)."""
        p = self.planes
        return {"SFCHEADRT": p["sfcheadrt"], "INFXSRT": p["infxsrt"],
                "SOLDRAIN": p["soldrain"]}

    def digest_arrays(self) -> dict:
        out = {f"wrf_hydro/lsm/{k}": v for k, v in self.planes.items()}
        out.update(self.routing.digest_arrays())
        return out


def attach(driver, state, cfg, *, start_time=None, dzs=None) -> WrfHydroSeam | None:
    """Attach the coupled routing to ``driver`` when this launch asked for it.
    Returns None, touching nothing, otherwise."""
    namelist = configured()
    if namelist is None:
        return None
    if getattr(state, "hex_columns", False):
        # Hex columns (woof.core.mpas_column_batch) are not the routing domain's mass grid: the hex host
        # couples them through the conservative cell <-> grid exchange (woof.hex.wrf_hydro_hex.attach_host).
        return None
    lsm = int(getattr(cfg, "sf_surface_physics", 0))
    if lsm not in LSM_PLANES:
        raise NotImplementedError(
            f"--wrf-hydro with sf_surface_physics = {lsm}: only Noah (2) and Noah-MP (4) "
            "carry the ported WRF_HYDRO hooks")
    if int(getattr(cfg, "grid_id", 1)) != 1:
        raise NotImplementedError("--wrf-hydro on a nest: WRF couples one domain without "
                                  "nests (refuse_multiple_domains)")
    if lsm == 2 and int(getattr(cfg, "sf_surface_mosaic", 0) or 0) == 1:
        raise NotImplementedError("--wrf-hydro with Noah and sf_surface_mosaic = 1: the mosaic "
                                  "path (_run_noah_mosaic) has no WRF_HYDRO exchange")
    if bool(getattr(cfg, "use_adaptive_time_step", False)):
        raise NotImplementedError("--wrf-hydro with use_adaptive_time_step: HYDRO_dt and the "
                                  "snapped DTRT_TER/DTRT_CH are fixed at attachment, and the "
                                  "routing does not follow a changing LSM step")
    if lsm == 2 and int(getattr(cfg, "sf_urban_physics", 0) or 0) > 0:
        raise NotImplementedError("--wrf-hydro with Noah and sf_urban_physics > 0: "
                                  "noah_column_hydro has no urban hand-over")
    if getattr(driver, "hydro", None) is not None:
        raise NotImplementedError("--wrf-hydro together with --hydro (NextGen): two "
                                  "routings of the same runoff are not combined")
    if start_time is None:
        raise ValueError("--wrf-hydro needs the forecast start time for WRF-Hydro's output "
                         "clock")
    if dzs is None:
        raise ValueError("--wrf-hydro needs the LSM's soil layer thicknesses")
    from woof import optin

    module = optin.load("wrf_hydro")
    from importlib import import_module

    coupled = import_module(module.__name__ + ".coupled")
    fields = driver.fields
    shape = tuple(fields["smois"].shape[1:])
    ivgtyp, isltyp = fields.get("ivgtyp"), fields.get("isltyp")
    if ivgtyp is None or isltyp is None:
        raise NotImplementedError("--wrf-hydro needs IVGTYP and ISLTYP on the mass grid")
    routing = coupled.WrfHydroCoupled(
        namelist, ix=shape[1], jx=shape[0], zs=soil_centres(dzs), vegtyp=ivgtyp.get(),
        soltyp=isltyp.get(), hydro_dt=float(driver.bldt_seconds), start=start_time,
        output_dir=os.environ.get(ENV_OUTPUT) or str(Path.cwd() / "wrf_hydro_output"),
        version=version())
    seam = WrfHydroSeam(routing, shape, lsm)
    driver.wrf_hydro = seam
    return seam
