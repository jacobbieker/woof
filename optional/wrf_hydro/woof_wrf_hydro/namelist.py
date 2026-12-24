# WOOF-OPTIN: wrf-hydro
"""``hydro.namelist`` mapped to the WRF-Hydro opt-in, refusing what is not ported.

Reads the ``&HYDRO_nlist`` group WRF-Hydro reads (read_rt_nlst,
hydro/OrchestratorLayer/config.F90 in WRF 4.7.1's hydro/, :621-638) and,
when lake_option = 3, the ``&reservoir_nlist`` group (:640-644, read at
:711-714; its DA flags select woof_wrf_hydro.reservoir_da), and maps them to :class:`HydroConfig`, the switches and constants
the ported pieces take.  An option whose value selects something not ported
is refused by name with the reason; a key WRF-Hydro does not read is refused
as unknown.  File names and output switches are recorded for the caller and
not acted on here.  A ``&NUDGING_nlist`` group turns streamflow nudging on
(woof_wrf_hydro.nudging, as a WRF_HYDRO_NUDGING build reads it), with
temporal and bias persistence as it sets them; WRF-Hydro nudges only with
UDMP_OPT = 1, so with UDMP_OPT = 0 the group is refused.

``UDMP_OPT = 1`` (the NWM user-defined mapping: udmap_file's spatial
weights, drive_CHANNEL_RSL's reach routing, the NHDPlus bucket with
``GWBASESWCRT`` 1 or 4 and ``bucket_loss``) maps with channel_option 1
or 2; read_rt_nlst's own checks stop the rest.

``version`` names the WRF-Hydro tree the run follows: ``"wrf_481"`` (WRF
4.8.1's hydro/, the default) or ``"wrf_471"`` (WRF 4.7.1's, selectable).
The 4.8.1 read_rt_nlst also reads ``diversions_file`` (config.F90 :633
there), accepted under ``"wrf_481"`` and recorded in ``io``: HYDRO_ini
reads a named file (woof_wrf_hydro.diversions), and drive_CHANNEL_RSL
(UDMP_OPT = 1) applies it on Muskingum-Cunge reaches; elsewhere it is read
and does nothing, as in WRF.  Under ``"wrf_471"`` the key is unknown, as it
is to WRF 4.7.1.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

#: Every key of read_rt_nlst's HYDRO_nlist (config.F90 :621-638), lower case.
HYDRO_NLIST_KEYS = frozenset(k.lower() for k in """
NSOIL ZSOIL8 RESTART_FILE SPLIT_OUTPUT_COUNT IGRID geo_static_flnm land_spatial_meta_flnm
out_dt rst_dt DEEPGWSPIN SOLVEG_INITSWC RT_OPTION CHANRTSWCRT channel_option SUBRTSWCRT
OVRTSWCRT AGGFACTRT dtrt_ter dtrt_ch dxrt GwSpinCycles GwPreCycles GwSpinUp GwPreDiag
GwPreDiagInterval gwIhShift GWBASESWCRT gwChanCondSw gwChanCondConstIn gwChanCondConstOut
route_topo_f route_chan_f route_link_f compound_channel channel_loss_option lake_option
route_lake_f route_direction_f route_order_f gwbasmskfil geo_finegrid_flnm gwstrmfil
GW_RESTART RSTRT_SWC TERADJ_SOLAR sys_cpl order_to_write rst_typ rst_bi_in rst_bi_out
gwsoilcpl CHRTOUT_DOMAIN CHANOBS_DOMAIN CHRTOUT_GRID LSMOUT_DOMAIN RTOUT_DOMAIN output_gw
outlake frxst_pts_out udmap_file UDMP_OPT GWBUCKPARM_file bucket_loss io_config_outputs
io_form_outputs hydrotbl_f t0OutputFlag output_channelBucket_influx imperv_adj""".split())

#: Keys WRF 4.8.1's HYDRO_nlist adds (config.F90 :633 in 4.8.1).
HYDRO_NLIST_KEYS_481 = frozenset({"diversions_file"})

#: The WRF-Hydro trees a hydro.namelist is read as (woof.wrf_hydro_route's
#: ``version``): WRF 4.8.1's hydro/ (the first, the default) and WRF 4.7.1's.
VERSIONS = ("wrf_481", "wrf_471")

#: reservoir_nlist (config.F90 :640-644), read only when lake_option = 3.
RESERVOIR_NLIST_KEYS = frozenset(k.lower() for k in """
reservoir_persistence_usgs reservoir_persistence_usace reservoir_parameter_file
reservoir_usgs_timeslice_path reservoir_usace_timeslice_path
reservoir_observation_lookback_hours reservoir_observation_update_time_interval_seconds
reservoir_rfc_forecasts reservoir_rfc_forecasts_time_series_path
reservoir_rfc_forecasts_lookback_hours reservoir_type_specified""".split())

#: read_rt_nlst's defaults (config.F90 :659-682) for the keys mapped below.
DEFAULTS = {"udmp_opt": 0, "compound_channel": False, "bucket_loss": 0, "lake_option": -99,
            "reservoir_persistence_usgs": False, "reservoir_persistence_usace": False,
            "reservoir_rfc_forecasts": False, "reservoir_type_specified": False,
            "imperv_adj": 0, "teradj_solar": 0, "channel_loss_option": 0}

#: Keys that name files or set output and restart I/O: recorded, not acted on.
IO_KEYS = frozenset(k for k in HYDRO_NLIST_KEYS if k.endswith(("_f", "_file", "_flnm", "fil",
                                                                  "_path")) or k in {
    "restart_file", "split_output_count", "igrid", "out_dt", "rst_dt", "order_to_write",
    "rst_typ", "rst_bi_in", "rst_bi_out", "chrtout_domain", "chanobs_domain", "chrtout_grid",
    "lsmout_domain", "rtout_domain", "output_gw", "outlake", "frxst_pts_out",
    "io_config_outputs", "io_form_outputs", "t0outputflag", "output_channelbucket_influx",
    "gw_restart", "rstrt_swc",
    # channel_loss_option only selects NWM output variables (module_NWM_io.F90)
    "channel_loss_option"})


class UnportedOption(NotImplementedError):
    pass


@dataclass(frozen=True)
class HydroConfig:
    nsoil: int
    zsoil: tuple[float, ...]
    dxrt: float
    aggfactrt: int
    dtrt_ter: float
    dtrt_ch: float
    subsurface: bool          # SUBRTSWCRT = 1 -> SubsurfaceRouting
    overland: bool            # OVRTSWCRT = 1 -> OverlandRouting
    rt_option: int
    channel: bool             # CHANRTSWCRT = 1 -> ReachRouting
    channel_option: int
    gwbaseswcrt: int          # 0 none, 1/2 -> GroundwaterBucket
    compound_channel: bool
    lake_option: int = 0      # 0 no lakes, 1 level pool, 2 pass-through (LevelPool lake_opt)
    gwsoilcpl: int = 0        # GWBASESWCRT = 3: gwSoilFlux each call when > 0 (Gw2d)
    gw_pre_cycles: int = 0    # GWBASESWCRT = 3: gw2d_ini's gwstep pre-cycles
    gw_chan_cond_sw: int = 0  # GWBASESWCRT = 3, channel_option 3: groundwater-channel exchange
    gw_chan_cond_const_in: float = 0.0
    gw_chan_cond_const_out: float = 0.0
    gw_ih_shift: float = 0.0  # GWBASESWCRT = 3: readGW2d's shift of the initial head (m)
    io: dict = field(default_factory=dict)
    reservoir: dict = field(default_factory=dict)   # lake_option 3's reservoir_nlist, when on
    version: str = "wrf_481"  # the WRF-Hydro tree followed: "wrf_481" (default) or "wrf_471"
    imperv_adj: int = 0       # > 0: IMPERVFRAC read; != 0: the retention depth scaled by it
    udmp: bool = False        # UDMP_OPT = 1: udmap_file's mapping, drive_CHANNEL_RSL, NHD bucket
    bucket_loss: int = 0      # UDMP_OPT = 1: the NHD bucket's Loss fraction (bucket_loss = 1)
    nudging: bool = False     # &NUDGING_nlist (UDMP_OPT = 1): streamflow nudging (woof_wrf_hydro.nudging)


def _value(text: str):
    t = text.strip().rstrip(",").strip()
    low = t.lower()
    if low in (".true.", "t", ".t."):
        return True
    if low in (".false.", "f", ".f."):
        return False
    if t[:1] in "'\"":
        return t[1:-1]
    try:
        return int(t)
    except ValueError:
        return float(t.replace("d", "e").replace("D", "e"))


def parse(text: str) -> dict[str, dict]:
    """A Fortran namelist file -> {group: {key: value}}; ``ZSOIL8(2) = x``
    lands in a list.  Enough of the namelist grammar for hydro.namelist."""
    groups: dict[str, dict] = {}
    current = None
    for raw in text.splitlines():
        line = re.sub(r"!.*$", "", raw).strip()
        if not line:
            continue
        if line.startswith("&"):
            current = line[1:].strip().lower()
            groups[current] = {}
            continue
        if line == "/":
            current = None
            continue
        if current is None:
            continue
        for part in re.findall(r"([A-Za-z_][\w]*(?:\(\s*\d+\s*\))?)\s*=\s*('[^']*'|\"[^\"]*\"|[^,]+)", line):
            key, val = part
            m = re.match(r"([A-Za-z_]\w*)\(\s*(\d+)\s*\)", key)
            if m:
                name, idx = m.group(1).lower(), int(m.group(2))
                lst = groups[current].setdefault(name, [])
                while len(lst) < idx:
                    lst.append(None)
                lst[idx - 1] = _value(val)
            else:
                groups[current][key.lower()] = _value(val)
    return groups


def map_hydro_nlist(groups: dict[str, dict], version: str = VERSIONS[0]) -> HydroConfig:
    """Map a parsed hydro.namelist; raise UnportedOption naming the first
    option that selects something not ported."""
    if version not in VERSIONS:
        raise ValueError(f"version = {version!r}: must be one of {VERSIONS}")
    if "hydro_nlist" not in groups:
        raise ValueError("hydro.namelist has no &HYDRO_nlist group")
    nl = {**DEFAULTS, **groups["hydro_nlist"]}
    known = HYDRO_NLIST_KEYS | (HYDRO_NLIST_KEYS_481 if version == "wrf_481" else frozenset())
    unknown = sorted(set(groups["hydro_nlist"]) - known)
    if unknown:
        hint = ("; diversions_file is read from WRF 4.8.1 on (select version wrf_481)"
                if "diversions_file" in unknown else "")
        raise ValueError(f"keys WRF-Hydro's HYDRO_nlist does not read: {unknown}{hint}")
    lake_option = int(nl["lake_option"])
    if lake_option == 3:                              # :711-714, then :762-769
        reservoir = groups.get("reservoir_nlist")
        if reservoir is None:
            raise ValueError("lake_option = 3 reads a &reservoir_nlist group; there is none")
        unknown = sorted(set(reservoir) - RESERVOIR_NLIST_KEYS)
        if unknown:
            raise ValueError(f"keys WRF-Hydro's reservoir_nlist does not read: {unknown}")
        nl.update(reservoir)
    elif lake_option not in (-99, 0, 1, 2):
        raise ValueError(f"lake_option = {lake_option}: must be 0, 1, 2 or 3 (config.F90 :478)")

    def refuse(key, value, why):
        raise UnportedOption(f"{key} = {value!r}: {why}")

    if nl.get("sys_cpl", 1) not in (1, 2):
        refuse("sys_cpl", nl["sys_cpl"], "only sys_cpl = 1 (HRLDAS's offline Noah, the "
                                         "template's value) and 2 (WRF, which the coupled "
                                         "driver requires) map; 3 (LIS) and 4 (CLM) do not")
    udmp = int(nl.get("udmp_opt", 0) or 0)
    if udmp not in (0, 1):                            # config.F90 :447-449
        raise ValueError(f"UDMP_OPT = {udmp}: WRF-Hydro stops (\"hydro.namelist ERROR: "
                         "Invalid UDMP_OPT specified\")")
    udmp = udmp == 1
    nudging = "nudging_nlist" in groups
    if nudging and not udmp:
        # init_stream_nudging reads the gauges in any WRF_HYDRO_NUDGING build, but
        # only drive_CHANNEL_RSL nudges (module_channel_routing.F90 :1857, :2073),
        # which HYDRO_drv runs only with UDMP_OPT = 1 (module_HYDRO_drv.F90 :909)
        raise UnportedOption(
            "&NUDGING_nlist with UDMP_OPT = 0: WRF-Hydro nudges streamflow only in "
            "drive_CHANNEL_RSL, the UDMP_OPT = 1 reach routing; the gridded and UDMP_OPT = 0 "
            "reach routing never apply a nudge, so the group would do nothing")
    if nudging:
        from .nudging import KEYS as NUDGING_KEYS

        group = groups["nudging_nlist"]
        unknown = sorted(set(group) - set(NUDGING_KEYS))
        if unknown:
            raise ValueError(f"keys WRF-Hydro's NUDGING_nlist does not read: {unknown}")
        g = {**NUDGING_KEYS, **group}
        if bool(g["temporalpersistence"]):
            n_last = int(g["nlastobs"])
            if n_last < 1:
                raise ValueError(f"nLastObs = {n_last}: init_stream_nudging allocates the "
                                 "lastObs window with nLastObs times, which must be at least 1")
            max_age = int(g["maxagepairsbiaspersist"])
            if max_age == -99999:                     # read_rt_nlst :722
                max_age = -n_last
            if bool(g["persistbias"]) and bool(g["invdisttimeweightbias"]) and max_age <= 0:
                raise ValueError(
                    f"invDistTimeWeightBias = .true. with maxAgePairsBiasPersist = {max_age}: "
                    "nudge_term_link sets the inverse-distance bias weights only in the "
                    "maxAgePairsBiasPersist > 0 branch and reads them undefined otherwise")
    # lake_option 3 (reservoir DA): read_rt_nlst sets reservoir_type_specified
    # when a DA flag is on and lake_option to 1 either way (:762-769); the
    # hybrid and RFC reservoirs are woof_wrf_hydro.reservoir_da
    reservoir = {}
    if lake_option == 3 and any(nl.get(k) for k in ("reservoir_persistence_usgs",
                                                       "reservoir_persistence_usace",
                                                       "reservoir_rfc_forecasts")):
        reservoir = {k: nl[k] for k in RESERVOIR_NLIST_KEYS if k in nl}
    if lake_option == 3:
        lake_option = 1                               # :768 "set to 1 either way"
    if lake_option == -99:                            # :771-778
        lake_option = 1 if nl.get("route_lake_f", "") != "" else 0
    bucket_loss = int(nl.get("bucket_loss", 0) or 0)
    if bucket_loss not in (0, 1):                     # config.F90 :417-423
        raise ValueError(f"bucket_loss = {bucket_loss}: WRF-Hydro stops (\"hydro.namelist "
                         "ERROR: Invalid bucket_loss specified\")")
    if bucket_loss == 1 and not udmp:
        raise ValueError("bucket_loss = 1 without UDMP_OPT = 1: WRF-Hydro stops (\"hydro.namelist "
                         "ERROR: Bucket loss only available when UDMP=1\")")
    if nl.get("teradj_solar", 0) != 0:
        refuse("TERADJ_SOLAR", nl["teradj_solar"], "terrain-adjusted solar radiation is not ported")
    rt_option = int(nl.get("rt_option", 1))
    if rt_option not in (1, 2):
        raise ValueError(f"rt_option = {rt_option}: must be 1 or 2 (config.F90 :387)")
    channel = int(nl.get("chanrtswcrt", 0)) == 1
    channel_option = int(nl.get("channel_option", 3))
    if channel and channel_option == 5:                # config.F90 :399-402
        refuse("channel_option", 5, "channel_bypass (channel_option 2 with drive_CHANNEL_RSL's "
               "reach loop skipped, UDMP_OPT = 1) is not ported")
    if channel and channel_option not in (1, 2, 3):
        raise ValueError(f"channel_option = {channel_option} is not a WRF-Hydro option")
    if channel_option == 3 and bool(nl.get("compound_channel")):
        # config.F90 :475-476
        raise ValueError("compound_channel = .true. with channel_option = 3: WRF-Hydro stops "
                         "(\"Compound channel option not available for diffusive wave "
                         "routing.\")")
    if int(nl.get("imperv_adj", 0)) not in (0, 1):
        # config.F90 :530-531
        raise ValueError(f"imperv_adj = {nl['imperv_adj']!r}: WRF-Hydro stops "
                         "(\"hydro.namelist ERROR: Invalid imperv_adj specified\")")
    gw = int(nl.get("gwbaseswcrt", 0))
    if gw not in (0, 1, 2, 3, 4):                     # config.F90 :425-427
        raise ValueError(f"GWBASESWCRT = {gw} is not a WRF-Hydro option")
    if gw == 4 and not udmp:
        refuse("GWBASESWCRT", 4, "the area-normalised bucket runs only in simp_gw_buck_nhd "
               "(UDMP_OPT = 1); with UDMP_OPT = 0 WRF-Hydro's simp_gw_buck leaves it without "
               "an outflow")
    if udmp:
        # config.F90 :451-462, then what drive_CHANNEL_RSL and LandRT_ini run
        if not str(nl.get("udmap_file", "") or "").strip():
            raise ValueError("UDMP_OPT = 1 with an empty udmap_file: WRF-Hydro stops "
                             "(\"hydro.namelist ERROR: Please specify a udmap_file file.\")")
        if not channel:
            raise ValueError("UDMP_OPT = 1 with CHANRTSWCRT = 0: WRF-Hydro stops "
                             "(\"User-defined mapping requires channel routing on.\")")
        if channel_option not in (1, 2):
            raise ValueError(f"UDMP_OPT = 1 with channel_option = {channel_option}: "
                             "drive_CHANNEL_RSL routes Route_Link reaches only and stops "
                             "(\"no channel option selected\") otherwise")
        if gw == 2:
            refuse("GWBASESWCRT", 2, "with UDMP_OPT = 1: simp_gw_buck_nhd adds qout_spill, which "
                   "it sets only for GWBASESWCRT 1 and 4, so the pass-through bucket's outflow "
                   "takes whatever the previous bucket (or the stack) left there")
        if gw == 3:
            refuse("GWBASESWCRT", 3, "with UDMP_OPT = 1: the 2-D groundwater model is not "
                   "wired to the user-defined mapping's reaches (its channel exchange is "
                   "drive_CHANNEL's gridded nodes)")
    nsoil = int(nl["nsoil"])
    zsoil = tuple(float(z) for z in nl["zsoil8"])
    if len(zsoil) != nsoil or any(z is None for z in zsoil):
        raise ValueError(f"ZSOIL8 needs {nsoil} values, got {zsoil}")
    return HydroConfig(
        nsoil=nsoil, zsoil=zsoil, dxrt=float(nl["dxrt"]), aggfactrt=int(nl["aggfactrt"]),
        dtrt_ter=float(nl["dtrt_ter"]), dtrt_ch=float(nl["dtrt_ch"]),
        subsurface=int(nl.get("subrtswcrt", 0)) == 1, overland=int(nl.get("ovrtswcrt", 0)) == 1,
        rt_option=rt_option, channel=channel, channel_option=channel_option, gwbaseswcrt=gw,
        compound_channel=bool(nl.get("compound_channel")), lake_option=lake_option,
        gwsoilcpl=int(nl.get("gwsoilcpl", 0)), gw_pre_cycles=int(nl.get("gwprecycles", 0)),
        gw_chan_cond_sw=int(nl.get("gwchancondsw", 0)),
        gw_chan_cond_const_in=float(nl.get("gwchancondconstin", 0.0)),
        gw_chan_cond_const_out=float(nl.get("gwchancondconstout", 0.0)),
        gw_ih_shift=float(nl.get("gwihshift", 0.0)), version=version,
        imperv_adj=int(nl.get("imperv_adj", 0)), udmp=udmp, bucket_loss=bucket_loss,
        nudging=nudging,
        io={**{k: v for k, v in groups["hydro_nlist"].items() if k in IO_KEYS
               and not (lake_option == 0 and k in ("route_lake_f", "outlake"))},
            # a named diversions_file (WRF 4.8.1): HYDRO_ini's init_diversions reads it
            **({"diversions_file": str(nl["diversions_file"]).strip()}
               if str(nl.get("diversions_file", "") or "").strip() else {})},
        reservoir=reservoir)


def read(path, version: str = VERSIONS[0]) -> HydroConfig:
    from pathlib import Path

    return map_hydro_nlist(parse(Path(path).read_text(encoding="utf-8", errors="replace")),
                           version=version)
