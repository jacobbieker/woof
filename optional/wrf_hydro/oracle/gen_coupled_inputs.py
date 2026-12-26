# WOOF-OPTIN: wrf-hydro
"""Write the coupled oracle's inputs: the synthetic domain
(tests/wrf_hydro_synthetic.py) and ``coupled-inputs.txt``, the LSM fields
handed to wrf_cpl_HYDRO on each cycle, as binary32 bit patterns.

    pixi run -e default python optional/wrf_hydro/oracle/gen_coupled_inputs.py OUT_DIR

The parity test (tests/test_wrf_hydro_coupled_parity.py) regenerates the
same inputs with :func:`cycles` and checks their hash against the build's.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

NX, NY, NSOIL, NCYCLES, HYDRO_DT = 8, 6, 4, 4, 60.0
DZS = (0.1, 0.3, 0.6, 1.0)
#: the mass grid and AGGFACTRT per variant; GWBASESWCRT = 3 runs on
#: AGGFACTRT = 1 with JXRT >= IXRT (woof_wrf_hydro.routing_domain, gw2d)
GRIDS = {"": (NX, NY, 4), "da": (NX, NY, 4), "gw2d": (8, 10, 1), "reach": (NX, NY, 4),
         "musk": (NX, NY, 4), "compound": (NX, NY, 4), "reachda": (NX, NY, 4),
         "imperv": (NX, NY, 4), "udmp": (NX, NY, 4), "udmpmusk": (NX, NY, 4),
         "udmpsub": (NX, NY, 4), "udmpnudge": (NX, NY, 4), "udmpnudgemusk": (NX, NY, 4),
         "udmpprst": (NX, NY, 4), "udmpbias": (NX, NY, 4), "udmpbiasage": (NX, NY, 4),
         "udmpbiascount": (NX, NY, 4), "udmpdiv": (NX, NY, 4)}
#: UDMP_OPT = 1 variants (wrf_hydro_synthetic.write_udmp): channel_option,
#: SUBRTSWCRT, OVRTSWCRT, GWBASESWCRT, bucket_loss
UDMP = {"udmp": (2, 1, 1, 1, 0), "udmpmusk": (1, 0, 0, 4, 1), "udmpsub": (2, 1, 0, 1, 1),
        "udmpnudge": (2, 1, 1, 1, 0), "udmpnudgemusk": (1, 1, 0, 4, 1),
        "udmpprst": (2, 1, 1, 1, 0), "udmpbias": (2, 1, 1, 1, 0), "udmpbiasage": (2, 1, 1, 1, 0),
        "udmpbiascount": (2, 1, 1, 1, 0), "udmpdiv": (2, 1, 1, 1, 0)}
#: UDMP variants with streamflow nudging (wrf_hydro_synthetic.write_nudging): spatial or not
NUDGE = {"udmpnudge": True, "udmpnudgemusk": False, "udmpprst": False, "udmpbias": False,
         "udmpbiasage": False, "udmpbiascount": False}
#: nudging variants with temporal persistence: NUDGING_nlist keys (write_nudging's persistence)
PERSIST = {
    "udmpprst": {},
    "udmpbias": {"persistBias": ".TRUE.", "minNumPairsBiasPersist": "3",
                 "noConstInterfBias": ".TRUE."},
    "udmpbiasage": {"persistBias": ".TRUE.", "maxAgePairsBiasPersist": "2",
                    "minNumPairsBiasPersist": "2", "invDistTimeWeightBias": ".TRUE.",
                    "biasWindowBeforeT0": ".TRUE."},
    "udmpbiascount": {"persistBias": ".TRUE.", "maxAgePairsBiasPersist": "-3",
                      "minNumPairsBiasPersist": "2", "nudgingLastObsFile": '"lastobs-start.nc"',
                      "timeSlicePath": '"nudgingTimeSliceObs"'}}
#: UDMP variants with WRF 4.8.1's diversions_file (wrf_hydro_synthetic.write_diversions)
DIVERT = ("udmpbiascount", "udmpdiv")


def vegsoil(variant=""):
    NX, NY, _ = GRIDS[variant]
    veg = np.full((NY, NX), 10, np.int32)
    veg[:, -1] = 17
    sol = np.full((NY, NX), 6, np.int32)
    sol[:, -1] = 14
    return veg, sol


def cycles(variant=""):
    """Per cycle: smois, sh2o (nsoil, ny, nx), infxsrt, soldrain (ny, nx),
    binary32.  Saturated deep layers (lateral subsurface flow), frozen water
    in the top layer of one column, ponding that varies cell to cell."""
    NX, NY, _ = GRIDS[variant]
    f = np.float32
    out = []
    jj, ii = np.meshgrid(np.arange(NY), np.arange(NX), indexing="ij")
    for c in range(NCYCLES):
        smois = np.empty((NSOIL, NY, NX), f)
        smois[0] = f(0.30) + f(0.01) * ((ii + jj + c) % 5).astype(f)
        smois[1] = f(0.33)
        smois[2] = f(0.41) + f(0.005) * (ii % 3).astype(f)
        smois[3] = f(0.436)
        smois[:, :, -1] = f(1.0)
        sh2o = smois.copy()
        sh2o[0, 2, 3] = f(smois[0, 2, 3] - f(0.05))
        infx = (f(4.0) + f(3.0) * ((ii * 7 + jj * 3 + c) % 4).astype(f)).astype(f)
        infx[:, -1] = f(0.0)
        sold = (f(0.05) + f(0.01) * jj.astype(f)).astype(f)
        sold[:, -1] = f(0.0)
        out.append((smois, sh2o, infx, sold))
    return out


def write(out_dir, variant=""):
    """``variant = "da"``: the lake is lake_option 3's USGS hybrid
    (wrf_hydro_synthetic.write_reservoir_da); ``"gw2d"``: the groundwater is
    GWBASESWCRT = 3's 2-D aquifer (wrf_hydro_synthetic.write_gw2d); ``"reach"``
    and ``"musk"``: Route_Link reaches routed by Muskingum-Cunge
    (channel_option 2) and Muskingum (1) (wrf_hydro_synthetic.write_route_link);
    ``"compound"``: "reach" with compound_channel and Route_Link's TopWdth,
    TopWdthCC and nCC; ``"reachda"``: "reach" with "da"'s lake_option 3 hybrid
    on the lake's outlet reach; ``"imperv"``: the run as built with imperv_adj = 1
    and an IMPERVFRAC grid (wrf_hydro_synthetic.write_impervious); ``"udmp"``,
    ``"udmpmusk"``, ``"udmpsub"``: Route_Link reaches under UDMP_OPT = 1
    (wrf_hydro_synthetic.write_udmp) with the routing, bucket and channel
    options of ``UDMP``; ``"udmpnudge"`` and ``"udmpnudgemusk"`` add streamflow
    nudging (``NUDGE``); ``"udmpprst"``, ``"udmpbias"``, ``"udmpbiasage"`` and
    ``"udmpbiascount"`` nudge with temporal persistence (``PERSIST``), from a
    nudgingLastObs file; ``"udmpdiv"`` and ``"udmpbiascount"`` divert with
    WRF 4.8.1's diversions_file (``DIVERT``)."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tests"))
    import wrf_hydro_synthetic as synthetic

    from woof.wrf_hydro_route import soil_centres

    NX, NY, agg = GRIDS[variant]
    out = Path(out_dir)
    if variant in UDMP:
        chan, sub, ov, gw, loss = UDMP[variant]
        synthetic.write(out, nx=NX, ny=NY, agg=agg, dxrt=250.0, sub=sub, ov=ov)
        synthetic.write_route_link(out, channel_option=chan)
        synthetic.write_udmp(out, gw=gw, bucket_loss=loss)
        from datetime import datetime

        if variant in NUDGE:
            synthetic.write_nudging(out, start=datetime(2020, 1, 1), spatial=NUDGE[variant],
                                    persistence=PERSIST.get(variant))
        if variant in DIVERT:
            synthetic.write_diversions(out, start=datetime(2020, 1, 1),
                                       slices=variant not in NUDGE)
    else:
        synthetic.write(out, nx=NX, ny=NY, agg=agg, dxrt=250.0)
    if variant in ("da", "reachda"):
        from datetime import datetime

        synthetic.write_reservoir_da(out, start=datetime(2020, 1, 1))
    if variant == "gw2d":
        synthetic.write_gw2d(out)
    if variant in ("reach", "musk", "compound", "reachda"):
        synthetic.write_route_link(out, channel_option=1 if variant == "musk" else 2,
                                   compound=variant == "compound")
    if variant == "imperv":
        synthetic.write_impervious(out)
    veg, sol = vegsoil(variant)
    bits = lambda a: np.asarray(a, np.float32).view(np.int32)  # noqa: E731
    lines = [f"{NX} {NY} {NSOIL} {NCYCLES} {HYDRO_DT}"]
    lines += [str(int(b)) for b in bits(soil_centres(DZS))]
    lines += [f"{int(veg[j, i])} {int(sol[j, i])}" for j in range(NY) for i in range(NX)]
    for smois, sh2o, infx, sold in cycles(variant):
        for j in range(NY):
            for i in range(NX):
                for k in range(NSOIL):
                    lines += [str(int(bits(smois[k, j, i]))), str(int(bits(sh2o[k, j, i])))]
                lines += [str(int(bits(infx[j, i]))), str(int(bits(sold[j, i])))]
    (out / "coupled-inputs.txt").write_text("\n".join(lines) + "\n")
    # read_rt_nlst reads &CROCUS_nlist from namelist.hrldas unconditionally
    # (config.F90 :724, :1218-1222) and stops when the file is absent, even
    # coupled to WRF; with no such group crocus_opt stays 0
    (out / "namelist.hrldas").write_text("")


if __name__ == "__main__":
    write(sys.argv[1], *sys.argv[2:3])
