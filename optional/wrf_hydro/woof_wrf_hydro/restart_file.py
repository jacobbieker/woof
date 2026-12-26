# WOOF-OPTIN: wrf-hydro
"""WRF-Hydro's own restart file, ``HYDRO_RST.<date>_DOMAIN<igrid>``.

RESTART_OUT_nc and RESTART_IN_nc (hydro/Routing/module_HYDRO_io.F90 in WRF
4.7.1's hydro/, :5801-6187 and :6658-6894; WRF 4.8.1's are the same) for the
coupled driver (woof_wrf_hydro.coupled), with channel_only and
channelBucket_only 0 and one process (MPP_LAND's gathers and scatters are
the identity there):

* :func:`write` defines and fills the file as RESTART_OUT_nc does: the LSM
  grid's stc/smc/sh2ox per layer, infxsrt, soldrain and sfcheadrt; with
  SUBRTSWCRT, OVRTSWCRT or GWBASESWCRT the routing grid's QBDRYRT,
  infxswgt, sfcheadsubrt, sh2owgt per layer and qstrmvolrt; with
  CHANRTSWCRT = 1 hlink, qlink1, qlink2 (and cvol for channel_option 3) on
  the links, resht, qlakeo and qlakei on the lakes and lake_inflort; the
  bucket's z_gwsubbas (GWBASESWCRT = 1 only, as WRF-Hydro) or the aquifer's HEAD
  (GWBASESWCRT = 3); and the global attributes his_out_counts,
  Restart_Time, Since_Date, DTCT, channel_only and channelBucket_only.  A
  dimension of length 0 is defined unlimited, as nf90_def_dim does with 0.
* :func:`read` is RESTART_IN_nc: a variable the file lacks is skipped and
  its field keeps HYDRO_ini's value; the LSM grid's fields are read only
  with ``rst_typ = 1``; the routing grid's only with SUBRTSWCRT or
  OVRTSWCRT; the bucket's only with GW_RESTART != 0; HEAD only with
  SUBRTSWCRT or OVRTSWCRT; a Route_Link reach variable's scale_factor and
  add_offset are applied; DTCT becomes min(DTCT, DTRT_CH) (DTRT_CH when the
  file's is not positive).  A file from a channel_only or
  channelBucket_only run is refused, as WRF-Hydro stops on it ("Restart is
  not respecting the hierarchy of model restarting ability").

Where WRF-Hydro would read a file whose grid or network has another size
than the run's (nf90_get_var reads whatever lies there), this refuses it,
naming the dimension.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from woof.io.netcdf_serialization import NETCDF4_IO_LOCK, open_written

F = np.float32


class RestartFileMismatch(ValueError):
    """A HYDRO_RST file that does not fit the run reading it."""


def file_name(when, igrid) -> str:
    """HYDRO_rst_out's name: ``"HYDRO_RST." // olddate(1:16) // "_DOMAIN" // hgrid``."""
    return f"HYDRO_RST.{when:%Y-%m-%d_%H:%M}_DOMAIN{igrid}"


def _sizes(c):
    """The dimensions RESTART_OUT_nc defines for coupled run ``c``."""
    cfg, dom = c.cfg, c.dom
    if not cfg.channel:
        links = 0
    elif c.reaches:
        links = int(dom.reaches["nlinksl"])
    else:
        links = int(len(dom.network["chanxi"]))
    basns = int(len(dom.buckets["basnsind"])) if c.bucket is not None else 0
    if cfg.udmp and cfg.gwbaseswcrt >= 1:      # LandRT_ini: numbasns = gnumbasns = NLINKSL
        basns = int(dom.reaches["nlinksl"])
    lakes = int(c.channel.lakes.n) if c.channel is not None else 0
    return dict(depth=dom.nsoil, ix=dom.ix, iy=dom.jx, ixrt=dom.ixrt, iyrt=dom.jxrt,
                links=links, basns=basns, lakes=lakes)


def _global_links(c):
    """channel_option 3: map_l2g, each node's place in the file.  The run's
    nodes are MPP_READ_ROUTEDIM's raster renumbering; the file's are
    READ_ROUTEDIM's, which numbers in raster order first the nodes draining
    into another node, then the pour points and lake inflows
    (module_HYDRO_io.F90 :805-990, :5575-5598)."""
    inner = np.asarray(c.dom.network["to_node"]) > 0
    g = np.empty(len(inner), np.int64)
    g[inner] = np.arange(int(inner.sum()))
    g[~inner] = int(inner.sum()) + np.arange(int((~inner).sum()))
    return g


def _host(a):
    return np.ascontiguousarray(a.get() if hasattr(a, "get") else a, F)


def _routing_on(cfg):
    return cfg.subsurface or cfg.overland or cfg.gwbaseswcrt != 0


def write(c, path) -> None:
    """RESTART_OUT_nc of coupled run ``c`` at its current time to ``path``."""
    import netCDF4

    cfg, s = c.cfg, _sizes(c)
    nsoil = s["depth"]
    rows = []                              # (name, dims, host words), in RESTART_OUT_nc's order
    for k in range(nsoil):
        for name, arr in (("stc", c.stc), ("smc", c.smc), ("sh2ox", c.sh2ox)):
            rows.append((f"{name}{k + 1}", ("iy", "ix"), _host(arr[k])))
    for name, arr in (("infxsrt", c.infxsrt), ("soldrain", c.soldrain),
                      ("sfcheadrt", c.head_lsm)):
        rows.append((name, ("iy", "ix"), _host(arr)))
    if _routing_on(cfg):
        rt = ("iyrt", "ixrt")
        rows += [("QBDRYRT", rt, _host(c.ostate.boundary_flux)),
                 ("infxswgt", rt, _host(c.infxswgt)),
                 ("sfcheadsubrt", rt, _host(c.ostate.head))]
        rows += [(f"sh2owgt{k + 1}", rt, _host(c.sh2owgt[k])) for k in range(nsoil)]
        rows.append(("qstrmvolrt", rt, _host(c.qstrm_acc)))
        if cfg.channel:
            n = s["links"]
            if c.reaches:                  # w_rst_crt_reach: Route_Link's order
                links = lambda a: _host(a)[:n]  # noqa: E731
            else:                          # w_rst_crt_nc1: g_var(map_l2g(l)) = var(l)
                g = _global_links(c)

                def links(a):
                    out = np.zeros(n, F)
                    out[g] = _host(a)[:n]
                    return out
            qlink2 = c.qlink2 if c.reaches else np.zeros(n, F)
            rows += [("hlink", ("links",), links(c.hlink)),
                     ("qlink1", ("links",), links(c.qlink1)),
                     ("qlink2", ("links",), links(qlink2))]
            if not c.reaches:
                rows.append(("cvol", ("links",), links(c.cvol)))
            if s["lakes"] > 0:
                L = c.channel.lakes
                rows += [("resht", ("lakes",), _host(L.resht)),
                         ("qlakeo", ("lakes",), _host(L.qlakeo)),
                         ("qlakei", ("lakes",), _host(L.qlakei))]
            rows.append(("lake_inflort", rt, _host(c.ostate.to_lake)))
        if c.cfg.udmp and c.nhd is not None and c.cfg.gwbaseswcrt in (1, 4):
            # UDMP_OPT = 1: w_rst_crt_reach, the NHD buckets on the links
            rows.append(("z_gwsubbas", ("links",), _host(c.z_nhd)[:s["links"]]))
        elif c.cfg.gwbaseswcrt == 1:    # GWBASESWCRT 1 (4 is UDMP_OPT = 1's); not 2
            # w_rst_gwbucket_real: buf(basnsInd(k)) = z_gwsubbas(k)
            buf = np.zeros(s["basns"], F)
            buf[np.asarray(c.dom.buckets["basnsind"], np.int64) - 1] = _host(c.z_gw)
            rows.append(("z_gwsubbas", ("basns",), buf))
        if c.gw2d is not None:
            rows.append(("HEAD", rt, _host(c.gw2d.ho)))
    with NETCDF4_IO_LOCK, netCDF4.Dataset(str(path), "w", format="NETCDF4") as ds:
        for name in ("depth", "ix", "iy", "ixrt", "iyrt", "links", "basns"):
            ds.createDimension(name, s[name] or None)
        if s["lakes"] > 0:
            ds.createDimension("lakes", s["lakes"])
        for name, dims, _ in rows:
            ds.createVariable(name, "f4", dims)
        ds.setncattr("compiler_version", f"woof WRF-Hydro opt-in ({cfg.version})")
        ds.setncattr("his_out_counts", np.int32(c.his_out_counts))
        ds.setncattr("Restart_Time", c.now().strftime("%Y-%m-%d_%H:%M:%S"))
        ds.setncattr("Since_Date", c.since_date.strftime("%Y-%m-%d_%H:%M:%S"))
        ds.setncattr("DTCT", F(c.dtct()))
        ds.setncattr("channel_only", np.int32(0))
        ds.setncattr("channelBucket_only", np.int32(0))
        for name, _, data in rows:
            ds[name][...] = data


def read(c, path, *, rst_typ, gw_restart) -> dict:
    """RESTART_IN_nc into coupled run ``c`` (in place).  Returns the global
    attributes it reads: his_out_counts, DTCT and Since_Date (each None when
    the file lacks it)."""
    import cupy as cp
    import netCDF4

    cfg, s = c.cfg, _sizes(c)
    path = Path(path)
    with open_written(str(path), "r") as ds:
        ds.set_auto_maskandscale(False)
        attrs = ds.ncattrs()
        if "channel_only" in attrs:
            ch_only = int(ds.getncattr("channel_only"))
            bucket_only = int(ds.getncattr("channelBucket_only")) \
                if "channelBucket_only" in attrs else 0
            if ch_only == 1 or bucket_only == 1:
                raise RestartFileMismatch(
                    f"RESTART_FILE {path.name} is from a channel_only ({ch_only}) or "
                    f"channelBucket_only ({bucket_only}) run; WRF-Hydro stops on it in a full "
                    "run (\"Restart is not respecting the hierarchy of model restarting "
                    "ability\")")
        for name, want in s.items():
            if name in ds.dimensions:
                have = len(ds.dimensions[name])
                if want and have != want:
                    raise RestartFileMismatch(
                        f"RESTART_FILE {path.name} has {name} = {have}; this run's is {want}")

        def get(name, n=None):
            if name not in ds.variables:
                return None
            v = ds.variables[name]
            data = np.asarray(v[...], F)
            if n is not None:
                if data.size < n:
                    raise RestartFileMismatch(
                        f"RESTART_FILE {path.name}: {name} holds {data.size} values; this "
                        f"run's has {n}")
                data = data[:n]
            return data

        def put(target, data):
            if data is not None:
                target[...] = cp.asarray(np.ascontiguousarray(data, F).reshape(target.shape))

        def layers(name, target):
            # read_rst_nc3 / read_rst_rt_nc3 return at the first missing layer
            for k in range(target.shape[0]):
                data = get(f"{name}{k + 1}")
                if data is None:
                    return
                put(target[k], data)

        out = {"his_out_counts": int(ds.getncattr("his_out_counts"))
               if "his_out_counts" in attrs else None,
               "DTCT": F(ds.getncattr("DTCT")) if "DTCT" in attrs else None,
               "Since_Date": str(ds.getncattr("Since_Date")) if "Since_Date" in attrs else None}
        if int(rst_typ) == 1:
            layers("stc", c.stc)
            layers("smc", c.smc)
            layers("sh2ox", c.sh2ox)
            put(c.infxsrt, get("infxsrt"))
            put(c.head_lsm, get("sfcheadrt"))
            put(c.soldrain, get("soldrain"))
        if _routing_on(cfg):
            if cfg.subsurface or cfg.overland:
                put(c.infxswgt, get("infxswgt"))
                put(c.ostate.head, get("sfcheadsubrt"))
                put(c.ostate.boundary_flux, get("QBDRYRT"))
                put(c.qstrm_acc, get("qstrmvolrt"))
                layers("sh2owgt", c.sh2owgt)
            if cfg.channel:
                n = s["links"]
                names = ("hlink", "qlink1", "qlink2") if c.reaches else (
                    "hlink", "qlink1", "qlink2", "cvol")
                for name in names:
                    data = get(name, n)
                    if data is None:
                        continue
                    if c.reaches:
                        # read_rst_crt_reach_nc_real: var * scale_factor + add_offset
                        v = ds.variables[name]
                        if "scale_factor" in v.ncattrs():
                            data = (data * F(v.getncattr("scale_factor"))).astype(F)
                        if "add_offset" in v.ncattrs():
                            data = (data + F(v.getncattr("add_offset"))).astype(F)
                    if not c.reaches:
                        if name == "qlink2":
                            continue       # QLINK(:,2): the diffusive wave never reads it
                        data = data[_global_links(c)]   # var_out(l) = var(map_l2g(l))
                    target = {"hlink": c.hlink, "qlink1": c.qlink1, "qlink2": c.qlink2
                              if c.reaches else None, "cvol": c.cvol}[name]
                    put(target[:n], data)
                if s["lakes"] > 0:
                    L = c.channel.lakes
                    for name, target in (("resht", L.resht), ("qlakeo", L.qlakeo),
                                         ("qlakei", L.qlakei)):
                        put(target, get(name, s["lakes"]))
                if cfg.subsurface or cfg.overland:
                    put(c.ostate.to_lake, get("lake_inflort"))
            if (c.cfg.udmp and c.nhd is not None and c.cfg.gwbaseswcrt in (1, 4)
                    and int(gw_restart) != 0 and s["basns"] > 0):
                # read_rst_crt_reach_nc: the links' levels, scale_factor and add_offset applied
                data = get("z_gwsubbas", s["links"])
                if data is not None:
                    v = ds.variables["z_gwsubbas"]
                    if "scale_factor" in v.ncattrs():
                        data = (data * F(v.getncattr("scale_factor"))).astype(F)
                    if "add_offset" in v.ncattrs():
                        data = (data + F(v.getncattr("add_offset"))).astype(F)
                    put(c.z_nhd[:s["links"]], data)
            elif c.cfg.gwbaseswcrt == 1 and int(gw_restart) != 0 and s["basns"] > 0:
                data = get("z_gwsubbas", s["basns"])
                if data is not None:
                    idx = np.asarray(c.dom.buckets["basnsind"], np.int64) - 1
                    put(c.z_gw, data[idx])
            if c.gw2d is not None and (cfg.subsurface or cfg.overland):
                put(c.gw2d.ho, get("HEAD"))
    return out
