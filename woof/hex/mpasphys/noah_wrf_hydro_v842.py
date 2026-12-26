"""MPAS-A v8.4.2 Noah built with ``WRF_HYDRO``: the land surface's side of the WRF-Hydro exchange (opt-in).

MPAS v8.4.2 ships WRF's Noah unchanged in ``physics_wrf/`` (module_sf_noahlsm.F is WRF 4.7.1's byte for byte
below its header), including WRF's ``#ifdef WRF_HYDRO`` blocks.  MPAS never defines ``WRF_HYDRO``, so the
default port (:mod:`woof.hex.mpasphys.noah_v842`) transcribes the ``#else`` side.  This module is the same
port with the ``WRF_HYDRO`` side, as WRF's ``-DWRF_HYDRO`` build compiles it:

* SMFLX adds the ponded head WRF-Hydro handed back (``SFHEAD1RT``, mm) to ``PCPDRP`` before the infiltration
  test (module_sf_noahlsm.F:2779-2782);
* SRT infiltrates ``SFCWATR`` (the merged precipitation and head) and returns the infiltration excess
  ``INFXS1RT`` in mm, starting it from zero (:3723-3734, :3743-3749, :3781-3787, :3826-3836);
* SSTEP pushes the water the bottom layer could not hold (``WPLUS``) back up the profile and adds what the top
  layer cannot hold to ``INFXS1RT`` (:4033-4068);
* the driver reads ``sfcheadrt``/``infxsrt`` into SFLX and hands ``soldrain = RUNOFF2*DT*1000``,
  ``sfcheadrt`` and ``infxsrt`` back on every land column that ran SFLX (module_sf_noahdrv.F:1093-1096,
  :1131-1135).  Water, sea-ice and land-ice columns leave the three planes as they were, as WRF's do.

The source is the default port's text with exactly these statements swapped in (:func:`hydro_source`; each
edit must match its anchor the stated number of times, so a change to the port cannot slip past it).  The
default module is compiled from the untouched text, so a run without WRF-Hydro is byte-identical.  The
exchange planes reach the driver as a ``(columns, 3)`` float32 buffer in :data:`HYDRO_COLUMNS` order
(``replay_driver``'s and ``replay_driver_with_state``'s extra argument).

The WRF-Hydro routing that consumes these planes is the opt-in under ``optional/wrf_hydro``; the coupling on
this route is :mod:`woof.hex.mpasphys.wrf_hydro_v842`.  This module carries no UCAR code.
"""
from __future__ import annotations

#: The exchange buffer's columns (module_sf_noahdrv.F:2607-2610 names), in order.
HYDRO_COLUMNS = ("SFCHEADRT", "INFXSRT", "SOLDRAIN")

_THOUSAND = "0x1.f400000000000p+9f"

#: (anchor in the default port, replacement, occurrences).  Citations are MPAS v8.4.2 (f34984b) line numbers.
EDITS = (
    # SMFLX: the ponded head joins the precipitation and drip reaching the soil.
    ("if (((MU(PCPDRP,DT) > MU(MU(0x1.9999980000000p-4f,(-ZSOIL[(1)-(1)])),SMCMAX)) || (FAC2 > FLIMIT))) "
     "{ // module_sf_noahlsm.F:2785",
     f"PCPDRP = AD(PCPDRP,DV(DV(SFHEAD1RT,{_THOUSAND}),DT)); // module_sf_noahlsm.F:2781\n"
     "if (((MU(PCPDRP,DT) > MU(MU(0x1.9999980000000p-4f,(-ZSOIL[(1)-(1)])),SMCMAX)) || (FAC2 > FLIMIT))) "
     "{ // module_sf_noahlsm.F:2785", 1),
    # SRT: SFCWATR is the water offered for infiltration; INFXS1RT starts from zero.
    ("PDDUM = PCPDRP; // module_sf_noahlsm.F:3732\nRUNOFF1 = 0x0.0p+0f; // module_sf_noahlsm.F:3733\n",
     "SFCWATR = PCPDRP; // module_sf_noahlsm.F:3726\nPDDUM = SFCWATR; // module_sf_noahlsm.F:3727\n"
     "RUNOFF1 = 0x0.0p+0f; // module_sf_noahlsm.F:3729\nINFXS1RT = 0x0.0p+0f; // module_sf_noahlsm.F:3730\n", 1),
    ("if ((PCPDRP != 0x0.0p+0f)) { // module_sf_noahlsm.F:3748",
     "if ((SFCWATR != 0x0.0p+0f)) { // module_sf_noahlsm.F:3746", 1),
    ("PX = MU(PCPDRP,DT); // module_sf_noahlsm.F:3786",
     "PX = MU(SFCWATR,DT); // module_sf_noahlsm.F:3784", 1),
    ("if ((PCPDRP > INFMAX)) { // module_sf_noahlsm.F:3833\nRUNOFF1 = SU(PCPDRP,INFMAX); // module_sf_noahlsm.F:3834",
     "if ((SFCWATR > INFMAX)) { // module_sf_noahlsm.F:3829\nRUNOFF1 = SU(SFCWATR,INFMAX); // module_sf_noahlsm.F:3831",
     1),
    # SSTEP: WPLUS back up the profile from the bottom; what the top layer cannot hold joins INFXS1RT.
    ("} // module_sf_noahlsm.F:4032\nRUNOFF3 = WPLUS; // module_sf_noahlsm.F:4075\n",
     "} // module_sf_noahlsm.F:4032\n"
     "if ((WPLUS > 0x0.0p+0f)) { // module_sf_noahlsm.F:4037\n"
     "for (K=NSOIL; K>=2; K+=-1) { // module_sf_noahlsm.F:4038\n"
     "if ((K == 2)) { // module_sf_noahlsm.F:4040\n"
     "DDZ = (-ZSOIL[(1)-(1)]); // module_sf_noahlsm.F:4041\n"
     "} else { // module_sf_noahlsm.F:4042\n"
     "DDZ = SU(ZSOIL[((K - 2))-(1)],ZSOIL[((K - 1))-(1)]); // module_sf_noahlsm.F:4043\n"
     "} // module_sf_noahlsm.F:4044\n"
     "AVAIL = MU(SU(SMCMAX,SMC[((K - 1))-(1)]),DDZ); // module_sf_noahlsm.F:4046\n"
     "if ((WPLUS <= AVAIL)) { // module_sf_noahlsm.F:4050\n"
     "SMC[((K - 1))-(1)] = AD(SMC[((K - 1))-(1)],DV(WPLUS,DDZ)); // module_sf_noahlsm.F:4051\n"
     "WPLUS = 0x0.0p+0f; // module_sf_noahlsm.F:4052\n"
     "} else { // module_sf_noahlsm.F:4053\n"
     "SMC[((K - 1))-(1)] = SMCMAX; // module_sf_noahlsm.F:4054\n"
     "WPLUS = SU(WPLUS,AVAIL); // module_sf_noahlsm.F:4055\n"
     "if (((K - 1) == 1)) { // module_sf_noahlsm.F:4056\n"
     f"INFXS1RT = AD(INFXS1RT,MU(WPLUS,{_THOUSAND})); // module_sf_noahlsm.F:4057\n"
     "WPLUS = 0x0.0p+0f; // module_sf_noahlsm.F:4058\n"
     "} // module_sf_noahlsm.F:4059\n"
     "} // module_sf_noahlsm.F:4060\n"
     "SH2OOUT[(K)-(1)] = noah_max(SU(SMC[(K)-(1)],SICE[(K)-(1)]),0x0.0p+0f); // module_sf_noahlsm.F:4063\n"
     "} // module_sf_noahlsm.F:4065\n"
     "} // module_sf_noahlsm.F:4066\n"
     "RUNOFF3 = WPLUS; // module_sf_noahlsm.F:4075\n", 1),
    # Driver: the planes into SFLX and back (module_sf_noahdrv.F).
    ("int I = 1, int J = 1, int* called = nullptr){",
     "int I = 1, int J = 1, int* called = nullptr, float* HYDRO = nullptr){", 1),
    ("ETPND1_HYDRO = 0x0.0p+0f; // module_sf_noahdrv.F:1098\nSFCHEADRT_HYDRO = 0x0.0p+0f; // module_sf_noahdrv.F:1099\n"
     "INFXSRT_HYDRO = 0x0.0p+0f; // module_sf_noahdrv.F:1100\n",
     "ETPND1_HYDRO = 0x0.0p+0f; // module_sf_noahdrv.F:1094\nSFCHEADRT_HYDRO = HYDRO[0]; // module_sf_noahdrv.F:1095\n"
     "INFXSRT_HYDRO = HYDRO[1]; // module_sf_noahdrv.F:1096\n", 1),
    ("IRRIGATION_CHANNEL,true); if(tables.error)return; } // module_sf_noahdrv.F:1102\n",
     "IRRIGATION_CHANNEL,true); if(tables.error)return; } // module_sf_noahdrv.F:1102\n"
     f"HYDRO[2] = MU(MU(RUNOFF2,DT),{_THOUSAND}); // module_sf_noahdrv.F:1132\n"
     "HYDRO[0] = SFCHEADRT_HYDRO; // module_sf_noahdrv.F:1133\n"
     "HYDRO[1] = INFXSRT_HYDRO; // module_sf_noahdrv.F:1134\n", 1),
    # Entries: the (columns, 3) exchange buffer.
    ('void replay_driver(float* xs,int* ixs,const NoahTables* ts,int* status,int n){',
     'void replay_driver(float* xs,int* ixs,const NoahTables* ts,int* status,int n,float* hydro){', 1),
    ('void replay_driver_with_state(float* xs,int* ixs,const NoahTables* ts,int* status,int n,'
     'const int* locations,int* calls){',
     'void replay_driver_with_state(float* xs,int* ixs,const NoahTables* ts,int* status,int n,'
     'const int* locations,int* calls,float* hydro){', 1),
    ("FGSN_2D_arg);", "FGSN_2D_arg,1,1,nullptr,hydro+3*c);", 1),
    ("FGSN_2D_arg,locations[2*c],locations[2*c+1],calls+c);",
     "FGSN_2D_arg,locations[2*c],locations[2*c+1],calls+c,hydro+3*c);", 1),
)


def hydro_source(source: str) -> str:
    """The composed default Noah source with the ``WRF_HYDRO`` side swapped in (:data:`EDITS`)."""
    for anchor, replacement, count in EDITS:
        found = source.count(anchor)
        if found != count:
            raise ValueError(f"WRF_HYDRO Noah edit anchor found {found} times, expected {count}: {anchor[:80]!r}")
        source = source.replace(anchor, replacement)
    return source
