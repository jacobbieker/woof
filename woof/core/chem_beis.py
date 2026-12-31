"""WRF-Chem's BEIS 3.1.4 biogenic emissions for RADM2 and RADM2SORG
(``bio_emiss_opt = 2``, BEIS314; process ``emission.beis``): the chem
driver's glue to the opt-in port.

The arithmetic is in the optional WRF-Chem package
(optional/wrfchem_pnnl/woof_wrfchem_pnnl/beis.py and beis.cu), reached only
through ``woof.optin.load("wrfchem_pnnl")`` with
``WOOF_ENABLE_WRFCHEM_PNNL=1``: chem/module_bioemi_beis314.F's ``getpar`` is
SMOKE code under MCNC's 2001 copyright notice, whose conditions file WRF
does not carry, so the default build holds none of it.  This module holds no
BEIS code: the switch, the rows, the cadence and the input file.

What WRF does (WRF 4.8.1): emissions_driver calls ``bio_emissions_beis314``
when ``do_bioemiss`` (``ktau = 1``, or every ``stepbioe`` steps;
chem/emissions_driver.F:735-746, :912-938), which writes the ``ebio_*``
fluxes (mol km-2 hr-1) from the lowest level's temperature and pressure, the
surface shortwave ``gsw``, the solar zenith angle and the reference
emissions of ``wrfbiochemi_d<nn>`` (stream i06: ``SEBIO_*``, ``NOAG_GROW``,
``NOAG_NONGROW``, ``NONONAG``, ``SLAI``); add_biogenics' BEIS314 case adds
``ebio*4.828e-4/rho*dtstep/(dz8w*60.)`` to the lowest level of the RADM2
rows every step.  The day WRF hands it is chem_driver's 0-based ``ijulian``,
and ``growseason`` stops WRF on day 0 (1 January): this port refuses that day
by name.  The input file is the user's (``bio_emiss_input``); WOOF neither
ships nor fetches it.
"""
from __future__ import annotations

from woof.core.chem_context import ChemAllocation, wrf_ijulian

KEY = "emission.beis"
LEDGER = "emitted"
OPTION = 2
#: The opt-in that carries the port.
OPT_IN = "wrfchem_pnnl"
ACTIVE_REQUIRES = ("t_phy", "p_phy", "rho", "dz8w", "gsw", "xlat", "xlong")
#: add_biogenics' BEIS314 rows for RADM2, the port's slot order
#: (woof_wrfchem_pnnl.beis.ROWS).
ROWS = ("iso", "oli", "xyl", "hc3", "olt", "ket", "ald", "hcho", "eth",
        "ora2", "co", "no", "ol2")

ALLOCATES = (
    ChemAllocation("beis_ebio", "rows_2d", restart="serialize",
                   units="mol km-2 hr-1",
                   description="WRF ebio_*: the BEIS 3.1.4 flux of each "
                               "emission.beis row, last computed at a "
                               "do_bioemiss step and added every step"),
)


def rows(table):
    return table.rows_for(KEY)


def _ordered(table):
    by_name = {row.name: row for row in rows(table)}
    return [by_name[name] for name in ROWS]


def _active(cfg) -> bool:
    return int(getattr(cfg, "bio_emiss_opt", 0) or 0) == OPTION


def requires(cfg):
    return ACTIVE_REQUIRES if _active(cfg) else ()


def refusal(cfg):
    """The chem law's hook (woof.config.validate_chem_config)."""
    if not _active(cfg):
        return None
    from woof import optin

    why = optin.unavailable_reason(OPT_IN)
    if why:
        return ("bio_emiss_opt = 2 (BEIS 3.1.4) runs from the optional "
                f"WRF-Chem package, which is not enabled here: {why}")
    if not str(getattr(cfg, "bio_emiss_input", "") or ""):
        return ("bio_emiss_opt = 2 reads BEIS's reference emissions (the "
                "wrfbiochemi_d<nn> file, SEBIO_*, NOAG_* and SLAI; WOOF "
                "neither ships nor fetches it), and bio_emiss_input names none")
    from woof.chem_table import load

    table = load(cfg)
    if table is None:
        return None
    names = {row.name for row in rows(table)}
    missing = [name for name in ROWS if name not in names]
    if missing:
        return (f"bio_emiss_opt = 2 adds to the RADM2 rows {list(ROWS)}, and "
                f"{missing} do not name {KEY} in this selection, so their "
                "biogenic emission would be dropped")
    return None


def _port():
    from woof import optin

    optin.load(OPT_IN)
    from woof_wrfchem_pnnl import beis
    return beis


def init(ctx):
    if not _active(ctx.cfg):
        return
    reason = refusal(ctx.cfg)
    if reason:
        raise ValueError(reason)
    import cupy as cp
    from pathlib import Path

    beis = _port()
    nz, ny, nx = ctx.state.p.shape
    host = beis.read_input(Path(str(ctx.cfg.bio_emiss_input)).expanduser(), ny, nx)
    ctx.state.chem.beis_inputs = {k: cp.asarray(v) for k, v in host.items()}


def _level1(value):
    import cupy as cp
    return cp.ascontiguousarray(value[0], dtype=cp.float32)


def _plane(value):
    import cupy as cp
    return cp.ascontiguousarray(value, dtype=cp.float32)


def step(ctx, dt, ktau):
    if not _active(ctx.cfg):
        return
    from woof.core.chem_bioemi import bio_due

    beis = _port()
    clock = ctx.clock
    beis.launch_beis([ctx.field(row) for row in _ordered(ctx.table)],
                     ctx.diag["beis_ebio"], inputs=ctx.state.chem.beis_inputs,
                     t1=_level1(ctx.met("t_phy")), p1=_level1(ctx.met("p_phy")),
                     gsw=_plane(ctx.met("gsw")), xlat=_plane(ctx.met("xlat")),
                     xlong=_plane(ctx.met("xlong")), rho1=_level1(ctx.met("rho")),
                     dz1=_level1(ctx.met("dz8w")), julday=wrf_ijulian(ctx),
                     gmtp_hours=beis.gmtp(clock.curr_secs, clock.gmt),
                     dtstep=float(dt),
                     compute=bio_due(ktau, getattr(ctx.cfg, "bioemdt", 0.0), dt))
