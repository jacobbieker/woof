"""``woof var``: WRFDA 3D-Var (the experimental port in :mod:`woof.da.var`) to an analysis bundle.

The one door to :mod:`woof.da.var` (``tests/test_var_import_graph.py``):
WRFDA's ``be.dat``, OBSPROC's ``ob.ascii`` and a WRF first guess in, a
``wrf-analysis-bundle/1`` out, which ``woof run --analysis BUNDLE`` (and the
other forecast doors' ``--analysis``) start from.  It prints WRFDA's
minimiser log (``da_minimise_cg``'s lines) as the iterations run.

Scope is the WRFDA 4.7.1 regional 3D-Var the port gates on (cv5, the
conventional observation types, GPS PW/refractivity and SATEM); see
docs/var.md.  Clear-sky geostationary radiances with VarBC are opt-in
(``--radiance-scene``; CRTM from ``python -m woof.rtm.crtm_build --install``, or ``WOOF_CRTM_LIB``/``WOOF_CRTM_COEFFS``).
Hybrid 3DEnVar is opt-in: ``--ensemble-member`` (members' history files,
``gen_be_ep2``'s perturbations) or ``--ep-dir`` (WRFDA ``ep`` files) with
``--je-factor``.  FGAT is opt-in: one ``--fgat-obs`` and one
``--fgat-first-guess`` per time slot (WRFDA's ``obNN.ascii`` and ``fgNN``);
with an ensemble it is WRFDA's FGAT hybrid (one ensemble for every slot), and
with ``--4denvar`` 4DEnVar (``use_4denvar``: one ensemble per slot,
``--fgat-ep-dir`` per slot or the members' records at each slot's time).
4D-Var is opt-in and experimental (``--4dvar``, WRFDA's ``var4d``): one
``--fgat-obs`` per slot, the first guess at the window's start, its
boundary file (``--boundary``) and WRFDA's ``namelist.input``
(``--namelist``).  woof's forecast of the window (the namelist's full
physics, :mod:`woof.da.var.nlmodel4d`) is the nonlinear trajectory and
each slot's first guess, P3a's binary64 window with WRFPLUS's simplified
physics the TL and AD (``--tl window``; ``--tl identity`` is WRFPLUS's
``enable_identity``), and every outer loop after the first reruns the
forecast from the analysis (``--max-ext-its``, WRFDA's ``da_nl_model``).
``--fgat-first-guess`` per slot keeps the file trajectory for the slots.
With ``--ensemble-member`` or ``--ep-dir`` it is hybrid 4D-Var (one ensemble at
the window's start); the analysis adds the ensemble increment unless
``--var4d-hybrid-increment wrfda`` (WRFDA's analysis, the static increment only).
Multi-incremental (``--multi-inc 1|2``, WRFDA's ``multi_inc``): stage 1 writes the
innovations to ``--omb-dir`` and stops; stage 2 minimises on a thinned first guess
with them (the thinning, boundary and increment tools are
``python -m woof.da.var.multi_inc``).
Radiances in FGAT and 4D-Var are ``--fgat-radiance-scene`` (binned into the slots
by time; 4D-Var with radiances runs one outer loop).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from woof.cli_numbers import positive_float, positive_int

TIERS = ("reference", "oracle", "production")
TIER_CHOICES = ("auto", *TIERS)


def resolve_tier(tier: str, *, var4d: bool = False, backend: str | None = None,
                 ensemble: bool = False) -> tuple[str, str | None]:
    """``--tier``'s tier and, for ``auto``, the one-line reason it was chosen.

    ``auto`` is the ``oracle`` tier (binary64 with WRFDA's serial dot product,
    the reference tier's words on CUDA and Metal; ``tests/test_var_tier_auto.py``)
    on a CUDA device or on Metal, and the ``reference`` tier otherwise:

    - 4D-Var (its observation term has no device tier yet);
    - no CUDA device, or the host backend.

    ``ensemble`` (hybrid or 4DEnVar) does not change the pick: on Metal the
    oracle tier is ~5x the reference tier's speed there too, with its words.
    An explicit tier is returned as given, with no reason.
    """
    if tier != "auto":
        return tier, None
    if var4d:
        return "reference", "4D-Var's observation term has no device tier"
    if backend is None:
        from woof.backend import BackendUnavailable, requested

        try:
            backend = requested()
        except BackendUnavailable as exc:
            return "reference", f"no device backend ({exc})"
    if backend == "mlx":
        return "oracle", "Metal (the oracle tier gives the reference tier's words)"
    if backend != "cuda":
        return "reference", f"backend {backend} has no device tier"
    try:
        import cupy as cp

        count = cp.cuda.runtime.getDeviceCount()
    except Exception as exc:   # no driver, no CuPy, no device: the host tier
        return "reference", f"no CUDA device ({type(exc).__name__})"
    if count < 1:
        return "reference", "no CUDA device"
    return "oracle", "CUDA device present (the oracle tier gives the reference tier's words)"


def register_cli(subparsers):
    p = subparsers.add_parser(
        "var",
        help="3D-Var analysis (experimental WRFDA 4.7.1 port): be.dat + ob.ascii + first guess -> analysis bundle",
        description=(
            "Run WRFDA 4.7.1's regional 3D-Var (cv5) on a WRF first guess with OBSPROC "
            "observations and WRFDA's be.dat, print WRFDA's minimiser log, and write the "
            "analysis as a wrf-analysis-bundle/1 for `woof run --analysis BUNDLE`.  Experimental."))
    p.add_argument("--be", type=Path, default=None,
                   help="WRFDA background-error file (be.dat, cv_options = 5); required except with --multi-inc 1")
    p.add_argument("--obs", type=Path, default=None,
                   help="OBSPROC observations (ob.ascii); with FGAT give --fgat-obs per slot instead")
    p.add_argument("--first-guess", required=True, type=Path,
                   help="WRF first guess (wrfinput_d01 or a wrfout), WRFDA's fg")
    p.add_argument("--out", type=Path, default=None,
                   help="analysis bundle directory to write (must not exist); required except with --multi-inc 1")
    p.add_argument("--tier", choices=TIER_CHOICES, default="auto",
                   help="auto (default): oracle on a CUDA device or Metal, otherwise reference (4D-Var, "
                        "no device), with a one-line notice; reference: NumPy binary64; oracle: GPU binary64 with "
                        "WRFDA's serial dot product (the reference's words); production: GPU binary32")
    p.add_argument("--ntmax", type=_ntmax, default=50,
                   help="inner iterations per outer loop (WRFDA ntmax; default 50); a comma list gives each loop's")
    p.add_argument("--eps", type=positive_float, default=0.01,
                   help="gradient reduction target (WRFDA eps; default 0.01)")
    p.add_argument("--max-ext-its", type=positive_int, default=1, help="outer loops (WRFDA max_ext_its; default 1)")
    p.add_argument("--no-orthonorm-gradient", dest="orthonorm_gradient", action="store_false",
                   help="turn off WRFDA's orthonorm_gradient (on by default, as in the tutorial)")
    p.add_argument("--check-rh", type=int, choices=(0, 1), default=0,
                   help="WRFDA check_rh in the analysis transfer (0 or 1; default 0)")
    p.add_argument("--cloud-cv-options", type=int, choices=(0, 2, 3), default=0,
                   help="WRFDA cloud_cv_options: 2 and 3 add cloud water, rain, ice, snow and graupel to the control "
                        "variables, 2 with be.dat's statistics for them, 3 with WRFDA's fixed ones (0.001 kg/kg, "
                        "one grid length); default 0")
    p.add_argument("--cloud-var-scaling", type=_five_scalings, default=None, metavar="S[,S,S,S,S]",
                   help="with --cloud-cv-options: WRFDA var_scaling6-10, one value or five (qc,qr,qi,qs,qg)")
    p.add_argument("--cloud-len-scaling", type=_five_scalings, default=None, metavar="S[,S,S,S,S]",
                   help="with --cloud-cv-options: WRFDA len_scaling6-10, one value or five (qc,qr,qi,qs,qg)")
    p.add_argument("--window-minutes", type=positive_float, default=60.0,
                   help="observation window half-width around the first guess's time (default 60; WRFDA's "
                        "time_window_min/max)")
    p.add_argument("--landuse-table", type=Path,
                   help="LANDUSE.TBL for the roughness (default: woof's packaged WRF table)")
    p.add_argument("--grid-id", default=None,
                   help="the bundle's grid name (default: the first guess's file name)")
    p.add_argument("--ph", choices=("analysis", "balance"), default="analysis",
                   help="bundle PH: WRFDA's hydrostatic PH (analysis, default) or rebuilt by the bundle (balance)")
    p.add_argument("--iau-window-s", type=positive_float, default=None,
                   help="record an IAU window in the bundle (seconds); default: insert at once")
    p.add_argument("--increment", type=Path, default=None,
                   help="also write analysis minus first guess (the bundle's increment.nc form, float64) to "
                        "this path, for a cycle that applies it to a checkpoint")
    p.add_argument("--log", type=Path, default=None, help="also write the minimiser log to this file")
    r = p.add_argument_group("radiances (opt-in; plan section 13)")
    r.add_argument("--radiance-scene", type=Path, action="append", default=[],
                   help="a cached imager scene directory (woof.obs.imager_scene: SatWeave, GOES ABI, AHI, SEVIRI); "
                        "repeat for several (3D-Var; with FGAT or --4dvar use --fgat-radiance-scene)")
    r.add_argument("--fgat-radiance-scene", type=Path, action="append", default=[],
                   help="FGAT/--4dvar: an imager scene in the window; repeat for each (several per slot are "
                        "fine). Each goes to the time slot its time falls in, as WRFDA bins radiances, and is "
                        "compared with that slot's --fgat-first-guess; one outside the window is dropped")
    r.add_argument("--radiance-bands", default="6200,6900,7330,11200",
                   help="imager bands in nm (default: the three WV bands and the 11.2 um window)")
    r.add_argument("--thinning-km", type=positive_float, default=60.0,
                   help="GSI thinning mesh (WRFDA thinning_mesh; default 60 km)")
    r.add_argument("--varbc-in", type=Path, default=None,
                   help="WRFDA VARBC.in; default: a cold start for every sensor")
    r.add_argument("--varbc-out", type=Path, default=None, help="write the updated coefficients (VARBC.out)")
    r.add_argument("--no-varbc", dest="varbc", action="store_false", help="radiances without bias correction")
    r.add_argument("--rtm-emulator", type=Path, default=None,
                   help="opt-in: a CRTM emulator artefact (woof.rtm.emulator; tools/crtm_emulator.py trains one) "
                        "for CRTM's forward model and K-matrix; out-of-range columns fall back to CRTM. Not WRFDA: "
                        "refused under GPUWM_WRF_EXACT=1")
    r.add_argument("--rtm-emulator-spot-fraction", type=float, default=0.01,
                   help="fraction of emulated columns re-run through CRTM each call, errors in the receipt "
                        "(default 0.01; 0 turns the check off)")
    r.add_argument("--rtm-emulator-margin", type=float, default=0.0,
                   help="widen the emulator's trained input range by this fraction before falling back (default 0)")
    r.add_argument("--rtm-emulator-backend", default="auto", choices=("auto", "torch", "mlx", "numpy", "cupy"),
                   help="the emulator's runner (default auto: MLX on Metal, torch or CuPy on CUDA, NumPy on the host)")
    h = p.add_argument_group("hybrid 3DEnVar (opt-in; WRFDA's alpha control variable)")
    h.add_argument("--ensemble-member", type=Path, action="append", default=[],
                   help="a member's history file (wrfout) valid at the analysis time; repeat for each member "
                        "(perturbations as WRFDA's gen_be_ep2)")
    h.add_argument("--ep-dir", type=Path, default=None,
                   help="WRFDA ensemble perturbation files (u.e001 ... as gen_be_ep2 writes them) instead of members")
    h.add_argument("--ensdim-alpha", type=positive_int, default=None,
                   help="members to read from --ep-dir (WRFDA ensdim_alpha)")
    h.add_argument("--ep-format", type=int, choices=(1, 11), default=None, help="--ep-dir's ep_format (default 1)")
    h.add_argument("--je-factor", type=positive_float, default=None,
                   help="WRFDA je_factor (required with an ensemble): Jb is weighted je/(je-1); <= 1 is "
                        "full-ensemble mode (no static B)")
    h.add_argument("--alpha-corr-scale", type=positive_float, default=None,
                   help="horizontal localisation, km (WRFDA alpha_corr_scale; default 200)")
    h.add_argument("--alpha-vertloc-opt", type=int, choices=(0, 1, 2), default=None,
                   help="vertical localisation: 0 none, 1 --be-vertloc file, 2 log-p (default)")
    h.add_argument("--be-vertloc", type=Path, default=None, help="WRFDA be.vertloc.dat (--alpha-vertloc-opt 1)")
    h.add_argument("--max-vert-var-alpha", type=positive_float, default=None,
                   help="percent of the localisation's variance kept (WRFDA max_vert_var_alpha; default 99)")
    h.add_argument("--alpha-std-dev", type=positive_float, default=None, help="WRFDA alpha_std_dev (default 1)")
    h.add_argument("--alpha-hydrometeors", action="store_true",
                   help="WRFDA alpha_hydrometeors: the ensemble's cloud water, rain, ice, snow and graupel "
                        "perturbations too (needs --cloud-cv-options 2 or 3 and members or ep files with all five)")
    h.add_argument("--4denvar", dest="use_4denvar", action="store_true",
                   help="4DEnVar (WRFDA use_4denvar): with the FGAT slots, one ensemble per slot: --fgat-ep-dir "
                        "per slot, or --ensemble-member files read at each slot's first guess time")
    h.add_argument("--fgat-ep-dir", type=Path, action="append", default=[],
                   help="one time slot's ep directory (WRFDA's ep01, ep02, ...), in slot order, one per "
                        "--fgat-obs (--4denvar, with --ensdim-alpha)")
    f = p.add_argument_group("FGAT (opt-in; WRFDA num_fgat_time > 1)")
    f.add_argument("--fgat-obs", type=Path, action="append", default=[],
                   help="one time slot's OBSPROC file (ob01.ascii, ob02.ascii, ...), in slot order; repeat for "
                        "each slot (instead of --obs)")
    f.add_argument("--fgat-first-guess", type=Path, action="append", default=[],
                   help="one time slot's first guess (fg01, fg02, ...), in slot order, one per --fgat-obs: the "
                        "window's start, then evenly spaced, the last at its end.  --first-guess stays the "
                        "analysis-time background")
    v = p.add_argument_group("4D-Var (opt-in, experimental; WRFDA var4d)")
    v.add_argument("--4dvar", dest="var4d", action="store_true",
                   help="4D-Var over the --fgat-obs slots from --first-guess (the window's start): woof's forecast "
                        "of the window (--namelist's physics, --boundary's tables) is the nonlinear trajectory "
                        "and each slot's first guess (WRFDA's nl_d01 states); --max-ext-its reruns it from each "
                        "loop's analysis (da_nl_model)")
    v.add_argument("--tl", choices=("window", "identity"), default="window",
                   help="the TL/AD model: P3a's binary64 window with WRFPLUS's simplified physics, linearised about "
                        "the forecast (window, default: WRFDA's); or WRFPLUS's enable_identity (identity, "
                        "FGAT-like).  On Metal the run with the forecast reruns in a host-backend child process (CPU "
                        "binary64)")
    v.add_argument("--trajectory", choices=("forecast", "fgat"), default=None,
                   help="loop 1's slot first guesses: woof's forecast (default without --fgat-first-guess) or the "
                        "--fgat-first-guess files (default with them); later loops always rerun the forecast")
    v.add_argument("--nl-model", choices=("forecast", "window"), default="forecast",
                   help="the nonlinear model: woof's forecast with the namelist's physics (forecast, default: "
                        "WRFPLUS's wrf_run), or the TL window's own binary64 run with WRFPLUS's simplified physics "
                        "(window; needs --tl window; runs WRFDA's adiabatic diff_opt 0 lane, which the forecast "
                        "refuses)")
    v.add_argument("--boundary", type=Path, default=None,
                   help="the first guess's lateral boundary file (wrfbdy_d01, as WRFDA's 4D-Var reads it: "
                        "real.exe's or woof's own WRF export); needed by the forecast, and rewritten into "
                        "--var4d-lbc-out with --var4d-lbc")
    v.add_argument("--namelist", type=Path, default=None,
                   help="WRFDA's namelist.input (its &time_control, &domains, &physics, &dynamics, &bdy_control "
                        "drive the forecast; the &wrfvar groups are ignored); needed by the forecast")
    v.add_argument("--scheme", action="append", default=[], metavar="KEY=VALUE",
                   help="a scheme generation selector for the forecast and window (mu_relax_generation=wrf_481, "
                        "...); repeat for several")
    v.add_argument("--work", type=Path, default=None,
                   help="keep the forecast's prepared cases here (default: a temporary directory, removed)")
    v.add_argument("--wrfvar-output", type=Path, default=None,
                   help="also write the analysis at the window's start as a WRF file (WRFDA's wrfvar_output)")
    v.add_argument("--var4d-bin", type=positive_int, default=None,
                   help="WRFDA var4d_bin in seconds (default: the window over the slots); must divide the window "
                        "and be divisible by the time step")
    v.add_argument("--time-step", type=positive_int, default=None,
                   help="WRF time_step in seconds (default: the first guess's DT)")
    v.add_argument("--time-window-min", default=None,
                   help="WRFDA time_window_min, YYYY-MM-DD_hh:mm:ss (default: --first-guess's time); 4D-Var's "
                        "analysis is at the window's start")
    v.add_argument("--time-window-max", default=None,
                   help="WRFDA time_window_max (default: the last --fgat-first-guess's time)")
    v.add_argument("--var4d-press", choices=("wrfda", "dnw"), default="wrfda",
                   help="da_transfer_xatowrftl's g_p integration: WRFDA's (default, word-exact) or the opt-in "
                        "dnw correction")
    v.add_argument("--var4d-ph", choices=("zero", "hydrostatic"), default="zero",
                   help="the TL start's g_ph: zero as WRFDA (default) or the opt-in hydrostatic g_ph")
    v.add_argument("--var4d-multi-interval", action="store_true",
                   help="allow a window past the boundary file's first interval (woof's own: WRFDA stops there)")
    v.add_argument("--var4d-adaptive-step", action="store_true",
                   help="allow the namelist's use_adaptive_time_step: loop 1's forecast chooses the steps, and the "
                        "later loops, the TL and the AD repeat them (woof's own: WRFDA has no reference for it)")
    v.add_argument("--var4d-lbc", action="store_true",
                   help="WRFDA var4d_lbc: the boundary at the window's end in the control (needs "
                        "--var4d-lbc-first-guess and --var4d-lbc-out)")
    v.add_argument("--var4d-lbc-first-guess", type=Path, default=None,
                   help="var4d_lbc's first guess at the window's end (WRFDA's fg02)")
    v.add_argument("--var4d-lbc-out", type=Path, default=None,
                   help="var4d_lbc: directory (must not exist) for wrfvar_output, ana02 (the end-of-window "
                        "analysis) and, with --boundary, the updated wrfbdy_d01 (WRFDA's da_update_bc: the first "
                        "record's tendency runs to ana02)")
    v.add_argument("--var4d-lbc-end", choices=("total", "last", "wrfda"), default="total",
                   help="var4d_lbc's ana02: fg02 plus every loop's end increment (default), the last loop's, or "
                        "none (fg02 itself, the ana02 WRFDA 4.7.1/4.8.1 writes)")
    v.add_argument("--var4d-hybrid-increment", choices=("add", "wrfda"), default="add",
                   help="hybrid 4D-Var (--4dvar with --ensemble-member/--ep-dir): the analysis is the background "
                        "plus the static and the ensemble increment (add, default: a correction), or plus the "
                        "static increment only (wrfda: what WRFDA 4.7.1/4.8.1 write, da_solve.inc:1030-1033; the "
                        "word-exact parity setting)")
    v.add_argument("--jcdfi-use", action="store_true",
                   help="WRFDA jcdfi_use: the weak digital-filter constraint Jc (the TL state at the window's "
                        "middle minus its DFI-filtered value) joins J and its gradient.  With --tl identity "
                        "every step's state is the start's, so Jc is ~0, as with WRFDA's enable_identity")
    v.add_argument("--jcdfi-diag", action="store_true",
                   help="compute and report Jc (\"Final value of Jc\") without using it (WRFDA jcdfi_diag = 1 "
                        "with jcdfi_use off; WRFDA's default, woof's opt-in)")
    v.add_argument("--jcdfi-penalty", type=positive_float, default=None,
                   help="WRFDA jcdfi_penalty (default 10; the 4D-Var tutorial's namelist sets 1000)")
    v.add_argument("--dfi-nfilter", type=int, choices=tuple(range(8)), default=None,
                   help="WRF dfi_nfilter, Jc's filter: 0 uniform, 1 Lanczos, 2 Hamming, 3 Blackman, 4 Kaiser, "
                        "5 Potter, 6 Dolph window, 7 Dolph (default); 8 (rhofil) is refused")
    v.add_argument("--dfi-cutoff-seconds", type=positive_float, default=None,
                   help="WRF dfi_cutoff_seconds, Jc's filter cut-off period (default 3600)")
    lt = p.add_argument_group("lightning (opt-in, experimental; WRFDA use_lightningobs)")
    lt.add_argument("--lightning-obs", type=Path, default=None,
                    help="WRFDA's ob.lightning (flash rates as w, divergence and qv pseudo-observations; "
                         "`woof var-lightning-obs` writes it from a flash list); 3D-Var")
    lt.add_argument("--fgat-lightning-obs", type=Path, action="append", default=[],
                    help="one time slot's lightning file (ob01.lightning, ob02.lightning, ...), in slot order, one "
                         "per --fgat-obs (FGAT and --4dvar)")
    lt.add_argument("--lightning-use", default="w,div,qv",
                    help="the pseudo-observations to assimilate (WRFDA use_lightning_w/_div/_qv; default all three)")
    lt.add_argument("--min-flashrate", type=positive_float, default=None,
                    help="WRFDA min_flashrate: reports below it make no w/div (default 2)")
    lt.add_argument("--lightning-min-rh", type=positive_float, default=None,
                    help="WRFDA lightning_min_rh, percent (default 85)")
    rd = p.add_argument_group("radar (opt-in, experimental; WRFDA use_radarobs)")
    rd.add_argument("--radar-obs", type=Path, default=None,
                    help="WRFDA's ob.radar (radial velocity and reflectivity super-observations); 3D-Var")
    rd.add_argument("--fgat-radar-obs", type=Path, action="append", default=[],
                    help="one time slot's radar file (ob01.radar, ob02.radar, ...), in slot order, one per --fgat-obs")
    rd.add_argument("--radar-max-error-rv", type=positive_float, default=None,
                    help="WRFDA max_error_rv: a radial velocity further than this many errors from the first guess is "
                         "rejected (default 5)")
    rd.add_argument("--radar-use", default="rv",
                    help="what to assimilate, a comma list: rv radial velocity (default), rhv rain, snow and graupel "
                         "retrieved from reflectivity (WRFDA use_radar_rhv; needs --cloud-cv-options 2 or 3), rqv "
                         "humidity where an echo above the cloud base means cloud (WRFDA use_radar_rqv)")
    rd.add_argument("--radar-cloud-base", choices=("surface", "level1"), default=None,
                    help="with rqv: the cloud base from the first guess's 2 m temperature and humidity (default; WRFDA "
                         "cloudbase_calc_opt = 1) or from its lowest level (2)")
    rd.add_argument("--radar-saturated-dbz", type=float, default=None,
                    help="with rqv: the least reflectivity that means cloud (WRFDA radar_saturated_rf, default 25)")
    rd.add_argument("--radar-rqv-heights", default=None, metavar="LOWEST,HIGHEST",
                    help="with rqv: only echoes between these heights, m above sea level (WRFDA radar_rqv_h_lbound, "
                         "radar_rqv_h_ubound; default all)")
    rd.add_argument("--radar-null-echo", action="store_true",
                    help="echo-free levels (-999.99 dBZ) pull a first guess above -15 dBZ down to it (rhv) and dry one of "
                         "20 dBZ or more above the cloud base (rqv) (WRFDA radar_non_precip_opt = 1); without it "
                         "they are not used")
    rd.add_argument("--radar-rhv-errors", default=None, metavar="RAIN,SNOW,GRAUPEL",
                    help="errors of the retrieved mixing ratios, g/kg (WRFDA radar_rhv_err_opt = 2, its defaults "
                         "0.15,0.15,0.15); default: from the reflectivity's error, 0.5 to 1 g/kg")
    m = p.add_argument_group("multi-incremental (opt-in; WRFDA multi_inc)")
    m.add_argument("--multi-inc", type=int, choices=(0, 1, 2), default=0,
                   help="WRFDA multi_inc: 0 one resolution (default); 1 stage 1, write the innovations "
                        "(gts_omb.NNN.<type>) to --omb-dir from the full-resolution first guess(es) and stop (no "
                        "--be, no --out); 2 stage 2, minimise on the thinned first guess(es) with --omb-dir's "
                        "innovations.  3D-Var, FGAT or --4dvar; one outer loop")
    m.add_argument("--omb-dir", type=Path, default=None,
                   help="the gts_omb files' directory: written by --multi-inc 1, read by --multi-inc 2")
    p.set_defaults(func=main)
    _register_lightning_obs(subparsers)
    _register_radar_obs(subparsers)
    return p


def main(args) -> int:
    from woof.da.var.analysis import analyse, write_bundle

    try:
        mi_kw = _multi_inc_kwargs(args)
    except ValueError as exc:
        print(f"var: {exc}", file=sys.stderr)
        return 2
    for flag, path in (("--be", args.be), ("--obs", args.obs), ("--first-guess", args.first_guess)):
        if path is not None and not Path(path).is_file():
            print(f"var: {flag} {path} is not a file", file=sys.stderr)
            return 2
    if args.out is not None and Path(args.out).exists():
        print(f"var: --out {args.out} exists; name a new bundle directory", file=sys.stderr)
        return 2
    if isinstance(args.ntmax, list) and len(args.ntmax) != args.max_ext_its:
        # minimise reads one count per outer loop (WRFDA's ntmax(max_ext_its))
        print(f"var: --ntmax gives {len(args.ntmax)} counts for {args.max_ext_its} outer loop(s) "
              "(--max-ext-its); give one count, or one per loop", file=sys.stderr)
        return 2

    def write(line: str) -> None:
        print(line, flush=True)

    args.tier, why = resolve_tier(args.tier, var4d=args.var4d,
                                  ensemble=bool(args.ensemble_member) or bool(args.use_4denvar))
    if why is not None:
        print(f"var: --tier auto: {args.tier} ({why})", file=sys.stderr)
    try:
        cloud_kw, cloud_recipe = _cloud_kwargs(args)
        var4d_kw, var4d_recipe = _var4d_kwargs(args)
    except ValueError as exc:
        print(f"var: {exc}", file=sys.stderr)
        return 2
    try:
        if args.rtm_emulator is not None and not (args.radiance_scene or args.fgat_radiance_scene):
            raise ValueError("--rtm-emulator emulates CRTM for radiances: give --radiance-scene or "
                             "--fgat-radiance-scene")
        rad_kw = _radiance_kwargs(args) if (args.radiance_scene or args.fgat_radiance_scene) else {}
    except ValueError as exc:
        print(f"var: {exc}", file=sys.stderr)
        return 2
    try:
        fgat_kw, fgat_recipe = _fgat_kwargs(args, time_window=var4d_kw.get("time_window"),
                                            slot_times=(var4d_kw.get("_forecast") or {}).get("slot_times"))
        hyb_kw, hyb_recipe = _hybrid_kwargs(args, slots=fgat_kw.get("fgat"))
        lt_kw, lt_recipe = _lightning_kwargs(args, fgat=bool(fgat_kw))
        rd_kw, rd_recipe = _radar_kwargs(args, fgat=bool(fgat_kw))
    except ValueError as exc:
        print(f"var: {exc}", file=sys.stderr)
        return 2
    if (var4d_kw.get("_forecast") or {}).get("host_child"):
        try:
            return _rerun_on_host(args, write)
        except ValueError as exc:
            print(f"var: {exc}", file=sys.stderr)
            return 2
    rad_kw.update(hyb_kw)
    rad_kw.update(fgat_kw)
    rad_kw.update(var4d_kw)
    rad_kw.update(lt_kw)
    rad_kw.update(rd_kw)
    rad_kw.update(mi_kw)
    rad_kw.update(cloud_kw)
    obs = args.fgat_obs if fgat_kw else args.obs
    plan = rad_kw.pop("_forecast", None)
    work = None
    if plan is not None:
        import tempfile

        work = Path(args.work) if args.work is not None else Path(tempfile.mkdtemp(prefix="woof-var4d-"))
    try:
        try:
            if plan is not None:
                _var4d_forecast(args, plan, rad_kw, work, write)
        except (ValueError, NotImplementedError) as exc:
            print(f"var: {exc}", file=sys.stderr)
            return 2
        result = analyse(args.be, obs, args.first_guess, tier=args.tier, ntmax=args.ntmax, eps=args.eps,
                         max_ext_its=args.max_ext_its, orthonorm_gradient=args.orthonorm_gradient,
                         check_rh=args.check_rh, window_minutes=args.window_minutes,
                         landuse_table=args.landuse_table, write=write, **rad_kw)
    finally:
        if work is not None and args.work is None:
            import shutil
            shutil.rmtree(work, ignore_errors=True)
    if args.multi_inc == 1:
        print(f"var: multi_inc 1: {result.nobs} observations, {len(result.omb)} innovation files in {args.omb_dir}")
        print(json.dumps({"omb_dir": str(args.omb_dir), "files": [Path(f).name for f in result.omb]}))
        return 0
    if rad_kw.get("varbc") is not None and args.varbc_out is not None:
        rad_kw["varbc"].write(args.varbc_out)
    if args.log is not None:
        Path(args.log).write_text("\n".join(line for r in result.cg for line in r.lines) + "\n")
    recipe = _recipe(args, hyb_recipe)
    notes = {"var": {"nobs": result.nobs, "iterations": [r.iterations for r in result.cg],
                     "j_final": [r.j_final for r in result.cg], "timings_s": result.timings}}
    if hyb_recipe:
        notes["var"]["hybrid"] = hyb_recipe
    if fgat_recipe:
        recipe["fgat"] = fgat_recipe
        notes["var"]["fgat"] = fgat_recipe
    if var4d_recipe:
        recipe["var4d"] = var4d_recipe
        # each outer loop's J, as WRFDA's da_minimise_cg logs it (not digested: results, not settings)
        loops = [{"it": r.it, "iterations": r.iterations, "j_start": r.j[0] if r.j else None,
                  "j_final": r.j_final, "grad_start": r.g[0] if r.g else None, "grad_final": r.g_final}
                 for r in result.cg]
        notes["var"]["var4d"] = {**var4d_recipe, "outer_loops": loops}
    if cloud_recipe:
        recipe["cloud_cv"] = notes["var"]["cloud_cv"] = cloud_recipe
    if lt_recipe:
        recipe["lightning"] = lt_recipe
        notes["var"]["lightning"] = result.lightning
    if rd_recipe:
        recipe["radar"] = rd_recipe
        notes["var"]["radar"] = result.radar
    if args.multi_inc:
        recipe["multi_inc"] = notes["var"]["multi_inc"] = {
            "stage": args.multi_inc, "omb": [{"name": f.name, "sha256": _sha256(f)}
                                             for f in sorted(Path(args.omb_dir).glob("gts_omb.*"))]}
    if result.radiance is not None:
        # each scene by name and content, so a changed scene under the same name changes the recipe
        if args.fgat_radiance_scene:
            recipe["fgat_radiance_scenes"] = [_scene_entry(d) for d in args.fgat_radiance_scene]
        else:
            recipe["radiance_scenes"] = [_scene_entry(d) for d in args.radiance_scene]
        recipe["varbc"] = bool(args.varbc)
        recipe["radiance_settings"] = {"bands": str(args.radiance_bands), "thinning_km": args.thinning_km}
        if args.varbc_in is not None:
            recipe["radiance_settings"]["varbc_in_sha256"] = _sha256(args.varbc_in)
        emu = result.radiance.get("rtm_emulator")
        if emu is not None:   # the artefact and the setting that changes results, by content
            first = emu[0] if isinstance(emu, list) else emu
            recipe["rtm_emulator"] = {**{k: v for k, v in first["artefact"].items() if k != "path"},
                                      "margin": first["margin"]}
        notes["var"]["radiance"] = result.radiance
    bundle, _ = write_bundle(args.out, args.first_guess, result.wrf, recipe=recipe,
                             grid_id=args.grid_id or Path(args.first_guess).name, ph=args.ph,
                             iau_window_s=args.iau_window_s, notes=notes, increment_out=args.increment)
    # after the bundle and log: a failed write loses neither
    if args.wrfvar_output is not None:
        from woof.da.var.analysis import write_analysis_file

        write_analysis_file(args.first_guess, result.wrf, args.wrfvar_output)
    summary = {"bundle": str(args.out), "valid_time": bundle.manifest.get("valid_time")}
    if getattr(result, "lbc", None) is not None:
        from woof.da.var.analysis import write_var4d_lbc

        paths = write_var4d_lbc(result, args.first_guess, args.var4d_lbc_out, wrfbdy=args.boundary,
                                end_record="any" if args.var4d_multi_interval else "first")
        summary["var4d_lbc"] = {k: str(v) for k, v in paths.items() if k != "receipt"}
    print(f"var: {result.nobs} observations, {sum(r.iterations for r in result.cg)} iterations, "
          f"minimise {result.timings['minimise_s']:.1f} s; bundle {args.out}")
    print(json.dumps(summary))
    return 0


def _recipe(args, hybrid: dict | None) -> dict:
    """The door's settings digested into the bundle's ``recipe_sha256`` (radiances are added by ``main``)."""
    recipe = {"door": "woof var", "tier": args.tier, "ntmax": args.ntmax, "eps": args.eps,
              "max_ext_its": args.max_ext_its, "orthonorm_gradient": args.orthonorm_gradient,
              "check_rh": args.check_rh, "window_minutes": args.window_minutes,
              "be": Path(args.be).name, "obs": Path(args.obs).name if args.obs is not None else None}
    if hybrid:
        recipe["hybrid"] = hybrid
    return recipe


def _five_scalings(text: str) -> tuple:
    """One positive number for every hydrometeor, or five (qc, qr, qi, qs, qg)."""
    values = tuple(positive_float(v) for v in str(text).split(","))
    if len(values) not in (1, 5):
        raise argparse.ArgumentTypeError(f"{text!r}: give one value or five (qc,qr,qi,qs,qg)")
    return values * 5 if len(values) == 1 else values


def _cloud_kwargs(args) -> tuple[dict, dict | None]:
    """``analyse``'s ``be_config`` from the --cloud flags, and the recipe entry (``({}, None)`` without)."""
    if not args.cloud_cv_options:
        if args.alpha_hydrometeors:
            raise ValueError("--alpha-hydrometeors needs --cloud-cv-options 2 or 3")
        for flag, v in (("--cloud-var-scaling", args.cloud_var_scaling), ("--cloud-len-scaling", args.cloud_len_scaling)):
            if v is not None:
                raise ValueError(f"{flag} needs --cloud-cv-options 2 or 3")
        return {}, None
    if args.multi_inc:
        raise ValueError(f"--cloud-cv-options {args.cloud_cv_options} with --multi-inc is not ported")
    from woof.da.var.be_dat import BeConfig

    one = (1.0,) * 5
    config = BeConfig(cloud_cv_options=args.cloud_cv_options, cloud_var_scaling=args.cloud_var_scaling or one,
                      cloud_len_scaling=args.cloud_len_scaling or one)
    return {"be_config": config}, {"cloud_cv_options": config.cloud_cv_options,
                                   "var_scaling": list(config.cloud_var_scaling),
                                   "len_scaling": list(config.cloud_len_scaling)}


def _scene_entry(d) -> dict:
    """A radiance scene for the recipe: its name and the SHA-256 of its file (of
    every file under it, by relative path, for a directory)."""
    import hashlib

    d = Path(d)
    if d.is_file():
        return {"name": d.name, "sha256": _sha256(d)}
    h = hashlib.sha256()
    for f in sorted(p for p in d.rglob("*") if p.is_file()):
        h.update(f.relative_to(d).as_posix().encode() + b"\0" + _sha256(f).encode() + b"\n")
    return {"name": d.name, "sha256": h.hexdigest()}


def _sha256(path) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _fgat_kwargs(args, time_window: tuple[str, str] | None = None,
                 slot_times: list | None = None) -> tuple[dict, dict | None]:
    """``analyse``'s ``fgat`` from --fgat-obs/--fgat-first-guess, and the recipe entry
    (each slot's file names and sha256).  ``({}, None)`` for 3D-Var; every
    refusal is a ValueError the door prints as ``var: ...``.  ``time_window``
    (4D-Var's) replaces the window around the first guess.  ``slot_times``
    (4D-Var on the forecast's trajectory): the slots' times, their first
    guesses the forecast's (``fgat`` None until it has run)."""
    import types

    obs, fgs = list(args.fgat_obs), list(args.fgat_first_guess)
    if not obs and not fgs:
        if args.obs is None:
            raise ValueError("give --obs (3D-Var) or one --fgat-obs per time slot (FGAT)")
        return {}, None
    if args.obs is not None:
        raise ValueError("give --obs or --fgat-obs, not both")
    if slot_times is not None and not fgs:
        fgs = None
    elif not obs or not fgs:
        raise ValueError("FGAT needs --fgat-obs and --fgat-first-guess for every time slot")
    for flag, paths in (("--fgat-obs", obs), ("--fgat-first-guess", fgs or [])):
        for path in paths:
            if not Path(path).is_file():
                raise ValueError(f"{flag} {path} is not a file")
    if args.radiance_scene:
        raise ValueError("FGAT with --radiance-scene: give the scenes as --fgat-radiance-scene (each is binned "
                         "into its time slot, as WRFDA bins radiances)")
    from woof.da.var import fgat as fm
    from woof.da.var.analysis import obs_window

    window = obs_window(types.SimpleNamespace(times=fm.first_guess_time(args.first_guess)), args.window_minutes)
    if time_window is not None:
        window.update(time_window_min=time_window[0], time_window_max=time_window[1])
    try:
        times = slot_times if fgs is None else [fm.first_guess_time(f) for f in fgs]
        fm.check_fgat(len(obs), times, time_window_min=window["time_window_min"],
                      time_window_max=window["time_window_max"],
                      max_ext_its=1 if time_window is not None else args.max_ext_its,
                      analysis_date=window["analysis_date"])
    except NotImplementedError as exc:
        raise ValueError(str(exc)) from None
    recipe = {"obs": [{"name": Path(p).name, "sha256": _sha256(p)} for p in obs],
              "first_guesses": "forecast" if fgs is None else [{"name": Path(p).name, "sha256": _sha256(p)}
                                                              for p in fgs]}
    return {"fgat": fgs}, recipe


def _lightning_kwargs(args, *, fgat: bool) -> tuple[dict, dict | None]:
    """``analyse``'s ``lightning``/``lightning_options`` from the lightning flags, and the recipe entry
    (file names, sha256 and the options).  ``({}, None)`` without lightning; refusals are ValueErrors."""
    one, slots = args.lightning_obs, list(args.fgat_lightning_obs)
    opts = {"--lightning-use": args.lightning_use != "w,div,qv", "--min-flashrate": args.min_flashrate is not None,
            "--lightning-min-rh": args.lightning_min_rh is not None}
    if one is None and not slots:
        given = [flag for flag, on in opts.items() if on]
        if given:
            raise ValueError(f"{', '.join(given)} need --lightning-obs or --fgat-lightning-obs")
        return {}, None
    stage2 = args.multi_inc == 2
    if stage2 and any(opts.values()):
        raise ValueError(f"{', '.join(flag for flag, on in opts.items() if on)} with --multi-inc 2: stage 2 takes the "
                         "reports' use, innovations and errors from stage 1's files; give them to --multi-inc 1")
    if fgat:
        if one is not None:
            raise ValueError("with FGAT/--4dvar give one --fgat-lightning-obs per slot (WRFDA's obNN.lightning), "
                             "not --lightning-obs")
        if len(slots) != len(args.fgat_obs):
            raise ValueError(f"{len(slots)} --fgat-lightning-obs for {len(args.fgat_obs)} slots: give one per "
                             "--fgat-obs (an empty slot is a file with TOTAL = 0)")
        paths = slots
    else:
        if slots:
            raise ValueError("--fgat-lightning-obs needs FGAT (--fgat-obs/--fgat-first-guess); 3D-Var takes "
                             "--lightning-obs")
        paths = [one]
    for path in paths:
        if not Path(path).is_file():
            raise ValueError(f"lightning file {path} is not a file")
    use = [u.strip() for u in str(args.lightning_use).split(",") if u.strip()]
    bad = sorted(set(use) - {"w", "div", "qv"})
    if bad or not use:
        raise ValueError(f"--lightning-use {args.lightning_use!r}: a comma list of w, div, qv")
    files = [{"name": Path(p).name, "sha256": _sha256(p)} for p in paths]
    if stage2:
        return {"lightning": paths if fgat else paths[0]}, {"files": files, "options": "stage 1's (--omb-dir)"}
    from woof.da.var.lightning_wrfda import LightningOptions

    kw = {"use_w": "w" in use, "use_div": "div" in use, "use_qv": "qv" in use}
    if args.min_flashrate is not None:
        kw["min_flashrate"] = float(args.min_flashrate)
    if args.lightning_min_rh is not None:
        kw["lightning_min_rh"] = float(args.lightning_min_rh)
    options = LightningOptions(**kw)
    recipe = {"files": files,
              "use": [v for v in ("w", "div", "qv") if v in use], "min_flashrate": options.min_flashrate,
              "lightning_min_rh": options.lightning_min_rh}
    return {"lightning": paths if fgat else paths[0], "lightning_options": options}, recipe


def _radar_kwargs(args, *, fgat: bool) -> tuple[dict, dict | None]:
    """``analyse``'s ``radar``/``radar_options`` from the radar flags, and the recipe entry.
    ``({}, None)`` without radar; refusals are ValueErrors."""
    one, slots = args.radar_obs, list(args.fgat_radar_obs)
    if one is None and not slots:
        given = [f for f, on in (("--radar-max-error-rv", args.radar_max_error_rv is not None),
                                 ("--radar-use", args.radar_use != "rv"), ("--radar-null-echo", args.radar_null_echo),
                                 ("--radar-rhv-errors", args.radar_rhv_errors is not None),
                                 ("--radar-cloud-base", args.radar_cloud_base is not None),
                                 ("--radar-saturated-dbz", args.radar_saturated_dbz is not None),
                                 ("--radar-rqv-heights", args.radar_rqv_heights is not None)) if on]
        if given:
            raise ValueError(f"{', '.join(given)} need --radar-obs or --fgat-radar-obs")
        return {}, None
    if args.multi_inc:
        raise ValueError("radar observations with --multi-inc are not ported")
    if fgat:
        if one is not None:
            raise ValueError("with FGAT give one --fgat-radar-obs per slot (WRFDA's obNN.radar), not --radar-obs")
        if len(slots) != len(args.fgat_obs):
            raise ValueError(f"{len(slots)} --fgat-radar-obs for {len(args.fgat_obs)} slots: give one per "
                             "--fgat-obs (an empty slot is a file with TOTAL NUMBER = 0)")
        paths = slots
    else:
        if slots:
            raise ValueError("--fgat-radar-obs needs FGAT (--fgat-obs/--fgat-first-guess); 3D-Var takes --radar-obs")
        paths = [one]
    for path in paths:
        if not Path(path).is_file():
            raise ValueError(f"radar file {path} is not a file")
    from woof.da.var.radar_wrfda import RadarOptions

    use = [u.strip() for u in str(args.radar_use).split(",") if u.strip()]
    if "rv" not in use and args.radar_max_error_rv is not None:
        raise ValueError("--radar-max-error-rv belongs to the radial velocity: add rv to --radar-use")
    if "rf" in use:
        raise ValueError("--radar-use rf: WRFDA's direct reflectivity operator (use_radar_rf) is not ported; rhv "
                         "assimilates the rain, snow and graupel retrieved from reflectivity")
    if not use or set(use) - {"rv", "rhv", "rqv"}:
        raise ValueError(f"--radar-use {args.radar_use!r}: a comma list of rv, rhv, rqv")
    kw = {} if args.radar_max_error_rv is None else {"max_error_rv": float(args.radar_max_error_rv)}
    if args.radar_rhv_errors is not None:
        try:
            kw["rhv_errors"] = tuple(float(v) for v in str(args.radar_rhv_errors).split(","))
        except ValueError:
            raise ValueError(f"--radar-rhv-errors {args.radar_rhv_errors!r}: three numbers, g/kg") from None
    rqv = {"cloud_base": args.radar_cloud_base, "saturated_rf": args.radar_saturated_dbz}
    if args.radar_rqv_heights is not None:
        try:
            rqv["rqv_heights"] = tuple(float(v) for v in str(args.radar_rqv_heights).split(","))
        except ValueError:
            raise ValueError(f"--radar-rqv-heights {args.radar_rqv_heights!r}: two heights, m") from None
    rqv = {k: v for k, v in rqv.items() if v is not None}
    if rqv and "rqv" not in use:
        raise ValueError("--radar-cloud-base, --radar-saturated-dbz and --radar-rqv-heights need --radar-use rqv")
    kw.update(rqv)
    options = RadarOptions(use_rv="rv" in use, use_rhv="rhv" in use, use_rqv="rqv" in use, null_echo=args.radar_null_echo, **kw)
    if options.use_rhv and not args.cloud_cv_options:
        raise ValueError("--radar-use rhv needs --cloud-cv-options 2 or 3 (the hydrometeors' control variables)")
    recipe = {"files": [{"name": Path(p).name, "sha256": _sha256(p)} for p in paths],
              "use": [u for u in ("rv", "rhv", "rqv") if u in use], "max_error_rv": options.max_error_rv}
    if options.use_rhv or options.use_rqv:
        recipe["null_echo"] = options.null_echo
    if options.use_rhv:
        recipe["rhv_errors"] = options.rhv_errors
    if options.use_rqv:
        recipe.update({k: getattr(options, k) for k in ("cloud_base", "saturated_rf", "rqv_thresholds", "rqv_rh",
                                                        "rqv_heights", "null_echo_rh")})
    return {"radar": paths if fgat else paths[0], "radar_options": options}, recipe


def _register_lightning_obs(subparsers) -> None:
    p = subparsers.add_parser(
        "var-lightning-obs",
        help="flash list (MTG LI-2-LFL NetCDF or time,lat,lon CSV) to WRFDA's lightning observation file(s) "
             "for `woof var --lightning-obs`/`--fgat-lightning-obs` (EXPERIMENTAL)",
        description=(
            "Grid flashes onto the first guess's mass grid (woof.obs.lightning.grid_flashes) and write one "
            "report per lit cell, at the cell's centre, in WRFDA's ob.lightning format.  With --slots N > 1 the "
            "window [start, end) is cut into WRFDA's FGAT/4D-Var slots (slot n at start + (n-1) (end-start)/(N-1), "
            "covering half a slot interval either side, clipped to the window) and ob01.lightning .. "
            "obNN.lightning are written.  The level table is the first guess's domain-mean mass-level height "
            "and a half-sine w profile (--w-base to --w-top)."))
    p.add_argument("--flashes", action="append", required=True,
                   help="flash file or glob (LI-2-LFL .nc, or CSV time,lat,lon); repeatable")
    p.add_argument("--first-guess", required=True, type=Path,
                   help="the WRF first guess of the analysis (grid and level heights)")
    p.add_argument("--start", required=True, help="window start, UTC (e.g. 2026-02-09T12:00Z)")
    p.add_argument("--end", required=True, help="window end, UTC, exclusive")
    p.add_argument("--slots", type=positive_int, default=1,
                   help="1 (default): ob.lightning for 3D-Var; N: ob01..obNN.lightning, one per FGAT/4D-Var slot")
    p.add_argument("--out", required=True, type=Path, help="directory to write the file(s) into (created)")
    p.add_argument("--aggregate", type=positive_int, default=1, help="sum over NxN-cell blocks (grid_flashes)")
    p.add_argument("--reference-area-km2", type=positive_float, default=None,
                   help="flash rate per this area (default: the unit below; give both or neither)")
    p.add_argument("--reference-seconds", type=positive_float, default=None,
                   help="flash rate per this time (default: the unit below)")
    p.add_argument("--unit-product", default="from-flashes",
                   help="whose flash rate unit to use: 'from-flashes' (default: the unit of the flashes' "
                        "own product), 'wrfda' (WRFDA's 81 km2 per 1800 s), or a product key "
                        "(mtg-li-lfl, glm); a product without a unit is refused")
    p.add_argument("--flash-product", default=None,
                   help="the product a CSV flash table comes from (LI-2-LFL files name themselves)")
    p.add_argument("--min-rate", type=float, default=0.0, help="drop cells whose rate is not above this")
    p.add_argument("--rh-indicator", type=int, default=0,
                   help="every report's rh_indicator (qv = (2 rh_indicator + lightning_min_rh) %% of saturation; "
                        "-1: no qv)")
    p.add_argument("--edge", type=int, default=3, help="drop cells within this many points of the edges (default 3)")
    p.add_argument("--w-base", type=float, default=1000.0, help="w profile base, m (default 1000)")
    p.add_argument("--w-top", type=float, default=15000.0, help="w profile top, m (default 15000)")
    p.add_argument("--min-confidence", type=float, default=None,
                   help="drop LI flashes whose flash_filter_confidence is below this")
    p.set_defaults(func=lightning_obs_main)


def lightning_obs_main(args) -> int:
    import glob

    from woof.da.var.analysis import read_first_guess, wrftoxb
    from woof.da.var.lightning_wrfda import lightning_slots, write_ob_lightning
    from woof.obs.lightning import WrfGrid, read_flashes

    paths = sorted({p for pattern in args.flashes for p in glob.glob(pattern)})
    if not paths:
        print("var-lightning-obs: no flash files match", file=sys.stderr)
        return 2
    if not Path(args.first_guess).is_file():
        print(f"var-lightning-obs: --first-guess {args.first_guess} is not a file", file=sys.stderr)
        return 2
    try:
        flashes = read_flashes(paths, min_confidence=args.min_confidence, csv_product=args.flash_product)
    except ValueError as exc:
        print(f"var-lightning-obs: {exc}", file=sys.stderr)
        return 2
    grid = WrfGrid.from_wrf(args.first_guess)
    xb, _ = wrftoxb(read_first_guess(args.first_guess))
    try:
        slots = lightning_slots(flashes, grid, xb, args.start, args.end, args.slots, w_base=args.w_base,
                                w_top=args.w_top, aggregate=args.aggregate,
                                reference_area_km2=args.reference_area_km2,
                                reference_seconds=args.reference_seconds,
                                unit_product=None if args.unit_product == "from-flashes" else args.unit_product,
                                min_rate=args.min_rate,
                                rh_indicator=args.rh_indicator, edge=args.edge)
    except ValueError as exc:
        print(f"var-lightning-obs: {exc}", file=sys.stderr)
        return 2
    Path(args.out).mkdir(parents=True, exist_ok=True)
    written = []
    for n, f in enumerate(slots, 1):
        name = "ob.lightning" if len(slots) == 1 else f"ob{n:02d}.lightning"
        write_ob_lightning(Path(args.out) / name, f.height, f.coff, f.reports, info=f.info)
        written.append({"file": name, "reports": len(f.reports)})
    print(json.dumps({"out": str(args.out), "flash_files": len(paths), "flashes": len(flashes), "slots": written}))
    return 0


def _register_radar_obs(subparsers) -> None:
    p = subparsers.add_parser(
        "var-radar-obs",
        help="woof radar grid files and NOAA's MRMS 3-D reflectivity to WRFDA's ob.radar for `woof var --radar-obs` "
             "(EXPERIMENTAL)",
        description=(
            "Average radar data over blocks of the first guess's columns and write WRFDA's ob.radar for one time "
            "(FGAT and 4D-Var: once per slot, for --fgat-radar-obs).  Radial velocity comes from `woof obs radar "
            "grid` files made with --grid-wrfout FIRST_GUESS.  Reflectivity comes from the same files or, with "
            "--mrms, from the 33 levels of MRMS's MergedReflectivityQC in NOAA's public archive."))
    p.add_argument("--first-guess", required=True, type=Path, help="the WRF first guess of the analysis (the grid)")
    p.add_argument("--time", required=True, help="the observations' time, UTC (e.g. 2026-05-20T21:00Z)")
    p.add_argument("--out", required=True, type=Path, help="the file to write (ob.radar, ob01.radar, ...)")
    p.add_argument("--radar-grid", type=Path, action="append", default=[],
                   help="a gpuwm-obs.radar-grid file on the first guess's grid; repeatable")
    p.add_argument("--mrms", type=Path, default=None, metavar="CACHE",
                   help="take reflectivity from MRMS, fetched into this directory (33 objects), not from --radar-grid")
    p.add_argument("--mrms-offline", action="store_true", help="read --mrms's directory only")
    p.add_argument("--cells", type=positive_int, default=3, help="block size, model columns a side (default 3; an odd size puts the report at its centre)")
    p.add_argument("--edge", type=int, default=1, help="leave out this many columns at the edges (default 1)")
    p.add_argument("--min-fraction", type=positive_float, default=0.5,
                   help="the part of a block's cells a level needs (default 0.5)")
    p.add_argument("--min-dbz", type=float, default=0.0, help="a weaker mean is written as echo-free (default 0)")
    p.set_defaults(func=radar_obs_main)


def radar_obs_main(args) -> int:
    from woof.da.var.radar_file import grid_sites, mosaic_sites, read_mosaic
    from woof.da.var.radar_wrfda import write_ob_radar
    from woof.obs.lightning import _utc64
    from woof.obs.mrms_fetch import MrmsArchiveUnavailable, MrmsFrameAbsent, bbox_around
    from woof.obs.target_grid import TargetGrid

    def stop(why) -> int:
        print(f"var-radar-obs: {why}", file=sys.stderr)
        return 2

    if not args.radar_grid and args.mrms is None:
        return stop("give --radar-grid, --mrms or both")
    if args.mrms is None and args.mrms_offline:
        return stop("--mrms-offline needs --mrms")
    if args.mrms is None and len(args.radar_grid) > 1:
        return stop("several --radar-grid files each hold their own merged reflectivity: grid the radars into one "
                    "file, or take reflectivity from --mrms")
    missing = [str(f) for f in [args.first_guess, *args.radar_grid] if not f.is_file()]
    if missing:
        return stop(f"not a file: {', '.join(missing)}")
    block = dict(cells=args.cells, edge=args.edge, min_fraction=args.min_fraction, min_dbz=args.min_dbz)
    record = {"out": str(args.out)}
    try:
        stamp = str(_utc64(args.time).astype("datetime64[s]"))
        date = stamp.replace("T", "_")
        grid = TargetGrid.from_wrfout(args.first_guess)
        sites = []
        for f in args.radar_grid:
            sites += grid_sites(f, grid, date, reflectivity=args.mrms is None, **block)
        if args.mrms is not None:
            m = read_mosaic(args.mrms, stamp, bbox_around(grid.lat, grid.lon), offline=args.mrms_offline)
            sites += mosaic_sites(m["dbz"], m["observed"], m["lat"], m["lon"], grid, date, **block)
            record["mrms"] = [f["archive_object_uri"] for f in m["frames"]]
        if not sites:
            raise ValueError(f"no block of the first guess has enough observations at {date}: nothing written")
    except (ValueError, MrmsArchiveUnavailable, MrmsFrameAbsent) as exc:
        return stop(exc)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_ob_radar(args.out, sites)
    record["radars"] = [{"name": s.name, "reports": len(s.reports), "levels": sum(r.levels for r in s.reports)}
                        for s in sites]
    print(json.dumps(record))
    return 0


#: 4D-Var flags that mean nothing without --4dvar (flag, attribute, default).
_VAR4D_FLAGS = (("--var4d-bin", "var4d_bin", None), ("--time-step", "time_step", None),
                ("--time-window-min", "time_window_min", None), ("--time-window-max", "time_window_max", None),
                ("--var4d-press", "var4d_press", "wrfda"), ("--var4d-ph", "var4d_ph", "zero"),
                ("--tl", "tl", "window"), ("--trajectory", "trajectory", None), ("--nl-model", "nl_model", "forecast"),
                ("--boundary", "boundary", None),
                ("--namelist", "namelist", None), ("--scheme", "scheme", []), ("--work", "work", None),
                ("--wrfvar-output", "wrfvar_output", None),
                ("--var4d-multi-interval", "var4d_multi_interval", False),
                ("--var4d-adaptive-step", "var4d_adaptive_step", False),
                ("--var4d-lbc", "var4d_lbc", False), ("--var4d-lbc-first-guess", "var4d_lbc_first_guess", None),
                ("--var4d-lbc-out", "var4d_lbc_out", None), ("--var4d-lbc-end", "var4d_lbc_end", "total"),
                ("--var4d-hybrid-increment", "var4d_hybrid_increment", "add"),
                ("--jcdfi-use", "jcdfi_use", False), ("--jcdfi-diag", "jcdfi_diag", False),
                ("--jcdfi-penalty", "jcdfi_penalty", None), ("--dfi-nfilter", "dfi_nfilter", None),
                ("--dfi-cutoff-seconds", "dfi_cutoff_seconds", None))
#: The flags that mean nothing without --var4d-lbc.
_VAR4D_LBC_KEYS = ("var4d_lbc_first_guess", "var4d_lbc_out", "var4d_lbc_end")
#: Jc's settings, which mean nothing without --jcdfi-use or --jcdfi-diag.
_JCDFI_FLAGS = (("--jcdfi-penalty", "jcdfi_penalty"), ("--dfi-nfilter", "dfi_nfilter"),
                ("--dfi-cutoff-seconds", "dfi_cutoff_seconds"))


def _ntmax(text: str):
    """--ntmax: one count for every outer loop, or a comma list (WRFDA's per-loop ntmax)."""
    parts = [positive_int(t) for t in str(text).split(",")]
    return parts[0] if len(parts) == 1 else parts


def _schemes(items) -> dict:
    out = {}
    for item in items:
        key, sep, value = str(item).partition("=")
        if not sep or not key or not value:
            raise ValueError(f"--scheme {item!r}: give KEY=VALUE (a scheme generation selector)")
        out[key.strip()] = value.strip()
    if out:
        from woof.wrfinput_door import check_scheme_selectors

        try:
            check_scheme_selectors(out)
        except Exception as exc:   # ConfigurationRefused
            raise ValueError(str(exc)) from None
    return out


def _on_metal() -> bool:
    from woof import backend

    return backend.active() == "mlx"


def _rerun_on_host(args, write) -> int:
    """``woof var --4dvar`` with the forecast on Metal (docs/dev/WRFDA-4DVAR-PLAN.md, 4D.6.M4 step 1).
    The window and its trajectory are binary64, and the window's kernels do not run on Metal's soft
    binary64 yet; a process has one backend, so the whole command reruns in a child process on the
    host backend (CPU binary64: forecast, window and minimisation), its output and exit status this
    command's."""
    import os
    import subprocess

    argv = getattr(args, "_argv", None)
    if not argv:
        raise ValueError("--4dvar with the forecast on Metal reruns the command line on the host backend; "
                         "called without one, run on the host (WOOF_BACKEND=host) or CUDA backend")
    write("var: --4dvar with the forecast on Metal: the binary64 window runs on the host backend; rerunning "
          "this command in a host-backend child process (WOOF_BACKEND=host)")
    env = dict(os.environ, WOOF_BACKEND="host")
    return subprocess.run([sys.executable, "-m", "woof", *argv], env=env).returncode


def _multi_inc_kwargs(args) -> dict:
    """``analyse``'s ``multi_inc`` and ``omb_dir``; which of --be/--out each stage needs.
    Every refusal is a ValueError the door prints as ``var: ...``."""
    stage = args.multi_inc
    if stage == 1:
        for flag, value in (("--be", args.be), ("--out", args.out)):
            if value is not None:
                raise ValueError(f"--multi-inc 1 writes only the innovations (--omb-dir): drop {flag} (WRFDA's "
                                 "stage 1 reads no be.dat and writes no analysis)")
    else:
        for flag, value in (("--be", args.be), ("--out", args.out)):
            if value is None:
                raise ValueError(f"{flag} is required" + ("" if not stage else " with --multi-inc 2"))
    if not stage:
        if args.omb_dir is not None:
            raise ValueError("--omb-dir needs --multi-inc 1 or 2")
        return {}
    if args.omb_dir is None:
        raise ValueError(f"--multi-inc {stage} needs --omb-dir (the gts_omb files' directory)")
    if stage == 2 and not Path(args.omb_dir).is_dir():
        raise ValueError(f"--omb-dir {args.omb_dir} is not a directory (stage 1's gts_omb files)")
    if stage == 2 and args.lightning_obs is None and not args.fgat_lightning_obs:
        from woof.da.var.multi_inc import refuse_unread_lightning

        refuse_unread_lightning(args.omb_dir)
    if args.max_ext_its > 1:
        raise ValueError(f"--multi-inc {stage} with --max-ext-its {args.max_ext_its}: one outer loop (WRFDA's "
                         "stage 2 resets max_ext_its to 1); the multi-resolution outer loops are the driver's")
    if args.radiance_scene:
        raise ValueError(f"--multi-inc {stage} with --radiance-scene is not ported")
    if stage == 1 and (args.ensemble_member or args.ep_dir):
        raise ValueError("--multi-inc 1 writes only the innovations: give the hybrid's ensemble "
                         "(--ensemble-member/--ep-dir, on the thinned grid) to --multi-inc 2")
    if args.use_4denvar:
        raise ValueError(f"--multi-inc {stage} with --4denvar is not ported")
    if stage == 1 and args.var4d_lbc:
        raise ValueError("--multi-inc 1 writes only the innovations: give --var4d-lbc (fg02 on the thinned grid) "
                         "to --multi-inc 2")
    return {"multi_inc": stage, "omb_dir": args.omb_dir}


def _var4d_kwargs(args) -> tuple[dict, dict | None]:
    """``analyse``'s ``var4d`` and ``time_window`` from --4dvar and its flags, and the recipe entry.

    ``({}, None)`` without --4dvar.  Every refusal is a ValueError the door
    prints as ``var: ...``: WRFDA's options that are not ported, by their
    namelist names, WRFDA's
    window rules (``check_var4d_bins``), a first guess not at the window's
    start, a forecast without its boundary file or namelist, Metal, and the
    device tiers.  When the forecast runs (``--tl window``, the forecast's
    trajectory, or outer loops) the kwargs carry its plan under
    ``_forecast``; :func:`_var4d_forecast` runs it and fills ``var4d.model``,
    ``var4d.nl_model`` and ``fgat``.
    """
    if not args.var4d:
        given = [flag for flag, key, default in _VAR4D_FLAGS if getattr(args, key) != default]
        if given:
            raise ValueError(f"{', '.join(given)} need --4dvar")
        return {}, None
    if not args.fgat_obs:
        raise ValueError("--4dvar needs the observations per time slot: one --fgat-obs per slot (WRFDA's "
                         "obNN.ascii), the first at the window's start")
    trajectory = args.trajectory or ("fgat" if args.fgat_first_guess else "forecast")
    if trajectory == "fgat" and not args.fgat_first_guess:
        raise ValueError("--trajectory fgat needs one --fgat-first-guess per slot (the nonlinear run's states)")
    if trajectory == "forecast" and args.fgat_first_guess:
        raise ValueError("--trajectory forecast: the slots' first guesses are the forecast's; drop "
                         "--fgat-first-guess (or use --trajectory fgat)")
    if args.tier not in ("reference", "auto"):   # auto is the reference tier here (resolve_tier)
        raise ValueError(f"--4dvar with --tier {args.tier}: the 4D-Var observation term runs on the host in binary64 "
                         "and has no device tier; use --tier reference")
    if args.radiance_scene:
        raise ValueError("--4dvar with --radiance-scene: give the scenes as --fgat-radiance-scene (each is binned "
                         "into its time slot, as WRFDA bins radiances)")
    hybrid = bool(args.ensemble_member or args.ep_dir)
    if args.fgat_ep_dir or getattr(args, "use_4denvar", False):
        raise ValueError("--4dvar takes one ensemble at the window's start (--ensemble-member or --ep-dir): "
                         "--4denvar and --fgat-ep-dir are 4DEnVar's (WRFDA reads use_4denvar only without var4d)")
    if hybrid and args.var4d_lbc:
        raise ValueError("--4dvar with the hybrid and --var4d-lbc is not ported")
    if not hybrid and args.var4d_hybrid_increment != "add":
        raise ValueError("--var4d-hybrid-increment needs an ensemble (--ensemble-member or --ep-dir)")
    from woof.da.var import fgat as fm
    from woof.da.var.fourd import Var4D, check_var4d_bins

    for flag, path in (("--fgat-first-guess", p) for p in args.fgat_first_guess):
        if not Path(path).is_file():
            raise ValueError(f"{flag} {path} is not a file")
    fg_time = fm.first_guess_time(args.first_guess)
    tmin = args.time_window_min or fg_time
    _check_stamp("--time-window-min", tmin)
    if args.time_window_max:
        tmax = args.time_window_max
    elif args.fgat_first_guess:
        tmax = fm.first_guess_time(args.fgat_first_guess[-1])
    elif args.var4d_bin is not None:
        import datetime as dt

        t = dt.datetime.strptime(tmin[:19], "%Y-%m-%d_%H:%M:%S")
        tmax = (t + dt.timedelta(seconds=args.var4d_bin * (len(args.fgat_obs) - 1))).strftime("%Y-%m-%d_%H:%M:%S")
    else:
        raise ValueError("--4dvar on the forecast's trajectory: give --time-window-max or --var4d-bin (the slots' "
                         "times; WRFDA's time_window_max and var4d_bin)")
    _check_stamp("--time-window-max", tmax)
    if tmin[:16] != fg_time[:16]:
        raise ValueError(f"--4dvar: --first-guess is at {fg_time}, not at the window's start {tmin[:19]} (WRFDA's "
                         "4D-Var analysis is at time_window_min: the TL model starts from it)")
    time_step = args.time_step if args.time_step is not None else _dt_attribute(args.first_guess)
    bins = check_var4d_bins(tmin, tmax, len(args.fgat_obs), var4d_bin=args.var4d_bin, time_step=time_step)
    jcdfi = _jcdfi(args)
    if args.nl_model == "window" and args.tl != "window":
        raise ValueError("--nl-model window runs the TL window's own base: it needs --tl window")
    if args.nl_model == "window" and args.fgat_radar_obs and "rqv" in str(args.radar_use) \
            and args.radar_cloud_base != "level1":
        raise ValueError("--radar-use rqv takes the cloud base from each slot's 2 m fields, which --nl-model window "
                         "does not have: give --radar-cloud-base level1 or --nl-model forecast")
    forecast = args.tl == "window" or trajectory == "forecast" or args.max_ext_its > 1
    if args.var4d_adaptive_step:
        if args.tl != "window" and trajectory != "forecast":
            raise ValueError("--var4d-adaptive-step: loop 1 runs no forecast to choose the steps (--tl identity "
                             "with --fgat-first-guess)")
        if jcdfi is not None:
            raise ValueError("--var4d-adaptive-step with --jcdfi-use or --jcdfi-diag: WRF's digital-filter weights "
                             "are for equal steps")
    plan = None
    if forecast:
        need = [f for f, v in (("--boundary", args.boundary), ("--namelist", args.namelist)) if v is None]
        if need:
            raise ValueError(f"--4dvar needs {' and '.join(need)}: woof's forecast of the window is the nonlinear "
                             "model (the trajectory"
                             + (", every outer loop's rerun" if args.max_ext_its > 1 else "")
                             + (", the TL/AD's base" if args.tl == "window" else "") + ")")
        for flag, path in (("--boundary", args.boundary), ("--namelist", args.namelist)):
            if not Path(path).is_file():
                raise ValueError(f"{flag} {path} is not a file")
        if args.tl == "window":
            from woof import wrf_exact

            if wrf_exact.ENABLED and not wrf_exact.DIAGNOSTICS_ENABLED:
                # the window is P3a's port of WRF's strict-order step.  Default (fast) mode's
                # states are re-expressed in its storage (woof/grad/wrfplus/model.py
                # strict_storage); a strict run with the diagnosis control off is neither
                raise ValueError("--tl window: GPUWM_WRF_EXACT=1 with WOOF_WRF_EXACT_DIAGNOSTICS=0 keeps no p'; "
                                 "run exact mode whole or the default (fast) mode")
        import datetime as dt

        t0 = dt.datetime.strptime(tmin[:19], "%Y-%m-%d_%H:%M:%S")
        plan = {"trajectory": trajectory, "schemes": _schemes(args.scheme), "host_child": _on_metal(),
                "steps_per_slot": bins["var4d_bin"] // time_step,
                "slot_times": ([(t0 + dt.timedelta(seconds=n * bins["var4d_bin"])).strftime("%Y-%m-%d_%H:%M:%S")
                                for n in range(bins["num_fgat_time"])] if trajectory == "forecast" else None)}
    elif args.scheme:
        raise ValueError("--scheme selects the forecast's generations; this run has no forecast")
    if args.var4d_lbc:
        if args.var4d_lbc_first_guess is None or args.var4d_lbc_out is None:
            raise ValueError("--var4d-lbc needs --var4d-lbc-first-guess (WRFDA's fg02, at the window's end) and "
                             "--var4d-lbc-out (where ana02 and the updated boundary go)")
        if not Path(args.var4d_lbc_first_guess).is_file():
            raise ValueError(f"--var4d-lbc-first-guess {args.var4d_lbc_first_guess} is not a file")
        if Path(args.var4d_lbc_out).exists():
            raise ValueError(f"--var4d-lbc-out {args.var4d_lbc_out} exists; name a new directory")
        if args.boundary is not None and not Path(args.boundary).is_file():
            raise ValueError(f"--boundary {args.boundary} is not a file")
        te = fm.first_guess_time(args.var4d_lbc_first_guess)
        if te[:19] != tmax[:19]:   # to the second: da_update_bc divides by the interval
            raise ValueError(f"--var4d-lbc-first-guess is at {te[:19]}, not at the window's end {tmax[:19]}")
    else:
        given = [flag for flag, key, default in _VAR4D_FLAGS
                 if key in _VAR4D_LBC_KEYS and getattr(args, key) != default]
        if given:
            raise ValueError(f"{', '.join(given)} need --var4d-lbc")
    write_increments = False
    if hybrid and args.var4d_hybrid_increment == "wrfda" and args.namelist is not None:
        # WRFDA's &wrfvar1 write_increments (default .false.): with it the next loop's boundary
        # values come from the static analysis (Var4D.write_increments, a WRFDA quirk)
        from woof.fortran_namelist import parse_namelist
        nl = parse_namelist(args.namelist)
        write_increments = bool(nl.get("wrfvar1", {}).get("write_increments", [False])[0])
    var4d = Var4D(press=args.var4d_press, ph=args.var4d_ph, var4d_bin=bins["var4d_bin"], time_step=time_step,
                  lbc=bool(args.var4d_lbc), lbc_first_guess=args.var4d_lbc_first_guess if args.var4d_lbc else None,
                  lbc_end_increment=args.var4d_lbc_end, jcdfi=jcdfi,
                  hybrid_increment=args.var4d_hybrid_increment, write_increments=write_increments)
    recipe = {"time_window": [tmin[:19], tmax[:19]], "var4d_bin": bins["var4d_bin"], "time_step": time_step,
              "num_fgat_time": bins["num_fgat_time"], "model": args.tl, "press": args.var4d_press,
              "ph": args.var4d_ph}
    if args.var4d_multi_interval:
        recipe["multi_interval"] = True
    if forecast:
        recipe.update(trajectory=trajectory, nonlinear_model=args.nl_model,
                      boundary={"name": Path(args.boundary).name, "sha256": _sha256(args.boundary)},
                      namelist={"name": Path(args.namelist).name, "sha256": _sha256(args.namelist)})
        if plan["schemes"]:
            recipe["schemes"] = plan["schemes"]
        if args.var4d_adaptive_step:
            recipe["adaptive_step"] = True
        if args.tl == "window":
            from woof import wrf_exact
            from woof.grad.wrfplus import _fused

            # exact: the word-exact tape route; fast (the default): the fused DUCU and
            # Kessler kernels on CUDA (WOOF_WRFPLUS_FUSED_PHYSICS=0 keeps the tape)
            recipe["window"] = {"mode": "exact" if wrf_exact.ENABLED else "fast",
                                "physics_route": _fused.route()}
    if args.var4d_lbc:
        recipe["var4d_lbc"] = {"first_guess": Path(args.var4d_lbc_first_guess).name, "end": args.var4d_lbc_end,
                               "wrfbdy": Path(args.boundary).name if args.boundary is not None else None}
    if hybrid:
        recipe["hybrid_increment"] = args.var4d_hybrid_increment
        if write_increments:
            recipe["write_increments"] = True
    if jcdfi is not None:
        recipe["jcdfi"] = {"use": jcdfi.use, "diag": jcdfi.diag, "penalty": jcdfi.penalty,
                           "dfi_nfilter": jcdfi.nfilter, "dfi_cutoff_seconds": jcdfi.cutoff_seconds,
                           "region": jcdfi.region}
    kw = {"var4d": var4d, "time_window": (tmin[:19], tmax[:19])}
    if plan is not None:
        kw["_forecast"] = plan
    return kw, recipe


def _var4d_forecast(args, plan: dict, kw: dict, work: Path, write) -> None:
    """Run loop 1's forecast (:class:`woof.da.var.nlmodel4d.ForecastModel`)
    and fill ``kw`` (``analyse``'s): ``var4d.model`` (the window, or the
    identity), ``var4d.nl_model`` (outer loops) and ``fgat`` (the forecast's
    slots, unless --fgat-first-guess gives them)."""
    from woof.da.var.fourd import IdentityModel
    from woof.da.var.nlmodel4d import ForecastModel

    var4d = kw["var4d"]
    model = ForecastModel(args.first_guess, args.boundary, Path(args.namelist).read_text(), work,
                          nslots=len(args.fgat_obs), steps_per_slot=plan["steps_per_slot"],
                          time_step=var4d.time_step, window=args.tl == "window", nonlinear=args.nl_model,
                          scheme_selectors=plan["schemes"], write=write,
                          multi_interval=args.var4d_multi_interval, adaptive_step=args.var4d_adaptive_step,
                          hydrometeors=bool(args.fgat_radar_obs))
    if args.tl == "window" or plan["trajectory"] == "forecast":
        first = model.first()
        if plan["trajectory"] == "forecast":
            kw["fgat"] = list(first.slots)
        del first
    var4d.model = model.window_model() if args.tl == "window" else IdentityModel()
    if args.max_ext_its > 1:
        var4d.nl_model = model.nl_model


def _jcdfi(args):
    """``Var4D.jcdfi`` from --jcdfi-use/--jcdfi-diag and the filter flags (``None`` without either)."""
    use, diag = bool(getattr(args, "jcdfi_use", False)), bool(getattr(args, "jcdfi_diag", False))
    if not (use or diag):
        given = [flag for flag, key in _JCDFI_FLAGS if getattr(args, key, None) is not None]
        if given:
            raise ValueError(f"{', '.join(given)} need --jcdfi-use or --jcdfi-diag")
        return None
    from woof.da.var.jcdfi import JcDFI

    kw = {"use": use, "diag": 1}
    for key, name in (("jcdfi_penalty", "penalty"), ("dfi_nfilter", "nfilter"),
                      ("dfi_cutoff_seconds", "cutoff_seconds")):
        if getattr(args, key, None) is not None:
            kw[name] = getattr(args, key)
    return JcDFI(**kw)


def _check_stamp(flag: str, stamp: str) -> None:
    import datetime as dt

    try:
        dt.datetime.strptime(stamp[:19], "%Y-%m-%d_%H:%M:%S")
    except ValueError:
        raise ValueError(f"{flag} {stamp!r} is not YYYY-MM-DD_hh:mm:ss") from None


def _dt_attribute(path) -> int:
    """The WRF file's ``DT`` global attribute (its time step, seconds), refused unless whole and positive."""
    import netCDF4

    from woof.io.netcdf_serialization import netcdf4_session

    with netcdf4_session(), netCDF4.Dataset(Path(path)) as nc:
        dt = nc.getncattr("DT") if "DT" in nc.ncattrs() else None
    if dt is None:
        raise ValueError(f"--4dvar: {Path(path).name} has no DT attribute; give --time-step (WRFDA's time_step)")
    if not float(dt) > 0 or float(dt) != int(float(dt)):
        raise ValueError(f"--4dvar: {Path(path).name} has DT = {dt}; WRFDA's time_step is a whole number of "
                         "seconds, give --time-step")
    return int(float(dt))


#: Hybrid flags that mean nothing without an ensemble, and the ones that belong to --ep-dir.
_ALPHA_FLAGS = (("--je-factor", "je_factor"), ("--be-vertloc", "be_vertloc"), ("--ensdim-alpha", "ensdim_alpha"),
                ("--ep-format", "ep_format"), ("--alpha-corr-scale", "alpha_corr_scale"),
                ("--alpha-vertloc-opt", "alpha_vertloc_opt"), ("--max-vert-var-alpha", "max_vert_var_alpha"),
                ("--alpha-std-dev", "alpha_std_dev"))
_EP_DIR_FLAGS = (("--ensdim-alpha", "ensdim_alpha"), ("--ep-format", "ep_format"))


def _hybrid_kwargs(args, slots=None) -> tuple[dict, dict | None]:
    """``analyse``'s ``ensemble``/``hybrid``/``vertloc`` from the hybrid flags, and their recipe entry.

    ``({}, None)`` without an ensemble.  ``slots`` are FGAT's first guesses
    (``--fgat-first-guess``), for 4DEnVar (``--4denvar``): one ensemble per
    slot, from ``--fgat-ep-dir`` or from the members' records at each
    slot's time.  Every refusal is a ValueError the door prints as ``var:
    ...``.  The recipe entry digests what the analysis uses: the
    perturbations' words (so a changed member or ep file changes it) and
    ``be.vertloc.dat``'s bytes.
    """
    import hashlib

    members, ep_dir = list(args.ensemble_member), args.ep_dir
    slot_dirs = list(getattr(args, "fgat_ep_dir", []) or [])
    four = bool(getattr(args, "use_4denvar", False))
    if slot_dirs and not four:
        raise ValueError("--fgat-ep-dir is 4DEnVar's (one ep directory per slot): add --4denvar")
    if four and not slots:
        raise ValueError("--4denvar bins the ensemble by FGAT's time slots: give --fgat-obs and --fgat-first-guess "
                         "per slot")
    if four and ep_dir is not None:
        raise ValueError("--4denvar reads one ensemble per slot: give --fgat-ep-dir per slot (WRFDA's ep01, ep02, "
                         "...), not --ep-dir")
    if not members and ep_dir is None and not slot_dirs:
        given = [flag for flag, key in _ALPHA_FLAGS if getattr(args, key) is not None]
        if four:
            given.insert(0, "--4denvar")
        if args.alpha_hydrometeors:
            given.append("--alpha-hydrometeors")
        if given:
            raise ValueError(f"{', '.join(given)} need an ensemble (--ensemble-member, --ep-dir or --fgat-ep-dir)")
        return {}, None
    if members and (ep_dir is not None or slot_dirs):
        raise ValueError("give --ensemble-member or --ep-dir/--fgat-ep-dir, not both")
    if four and slot_dirs and len(slot_dirs) != len(slots):
        raise ValueError(f"--4denvar: {len(slot_dirs)} --fgat-ep-dir for {len(slots)} time slots (one per slot)")
    if members:
        given = [flag for flag, key in _EP_DIR_FLAGS if getattr(args, key) is not None]
        if given:
            raise ValueError(f"{', '.join(given)} belong to --ep-dir; with --ensemble-member every member is used")
    if args.je_factor is None:
        raise ValueError("an ensemble needs --je-factor (WRFDA's default 1.0 is full-ensemble mode; "
                         "2 weights the static and ensemble B equally)")
    from woof.da.var import hybrid as hy

    fg_times = hy.wrf_times(args.first_guess)
    fg_shape = _mass_shape(args.first_guess)
    cloud = bool(args.alpha_hydrometeors)
    recipe = {"alpha_hydrometeors": True} if cloud else {}
    if members:
        for m in members:
            if not Path(m).is_file():
                raise ValueError(f"--ensemble-member {m} is not a file")
        if four:
            perts = [_slot_members(hy, members, hy.wrf_times(f)[0], n, cloud) for n, f in enumerate(slots, start=1)]
            recipe["members"] = [[Path(m).name for m, _ in p[1]] for p in perts]
            recipe["member_times"] = [hy.wrf_times(f)[0] for f in slots]
            perts = [p[0] for p in perts]
        else:
            indices = []
            for m in members:
                times = hy.wrf_times(m)
                if fg_times[0] not in times:
                    raise ValueError(f"--ensemble-member {m} has no record at the first guess's time {fg_times[0]} "
                                     f"(its times: {', '.join(times)})")
                indices.append(times.index(fg_times[0]))
            perts = hy.ep_from_wrf(members, time_index=indices, hydrometeors=cloud)
            recipe["members"] = [Path(m).name for m in members]
            recipe["member_time"] = fg_times[0]
    else:
        flag = "--fgat-ep-dir" if slot_dirs else "--ep-dir"
        if args.ensdim_alpha is None:
            raise ValueError(f"{flag} needs --ensdim-alpha")
        ep_format = 1 if args.ep_format is None else args.ep_format
        dirs = slot_dirs or [ep_dir]
        for d in dirs:
            hy.ep_paths(d, args.ensdim_alpha, ep_format, hydrometeors=cloud)
        perts = [hy.read_ep(d, args.ensdim_alpha, ep_format=ep_format, shape=fg_shape,
                            hydrometeors=cloud) for d in dirs]
        recipe["ep_dirs" if slot_dirs else "ep_dir"] = [Path(d).name for d in dirs] if slot_dirs else Path(ep_dir).name
        recipe["ep_format"] = ep_format
        if not slot_dirs:
            perts = perts[0]
    for p in perts if four else [perts]:
        if p["t"].shape[1:] != fg_shape:
            raise ValueError(f"the ensemble is on {p['t'].shape[1:]}, the first guess on {fg_shape}")
    cfg_kw = {k: getattr(args, k) for k in ("alpha_corr_scale", "alpha_std_dev", "alpha_vertloc_opt",
                                             "max_vert_var_alpha") if getattr(args, k) is not None}
    cfg = hy.HybridConfig(je_factor=args.je_factor, use_4denvar=four, alpha_hydrometeors=cloud, **cfg_kw)
    cfg.check()
    vertloc = None
    if cfg.alpha_vertloc_opt == 1:
        if args.be_vertloc is None:
            raise ValueError("--alpha-vertloc-opt 1 needs --be-vertloc")
        if not Path(args.be_vertloc).is_file():
            raise ValueError(f"--be-vertloc {args.be_vertloc} is not a file")
        vertloc = hy.read_vertloc(args.be_vertloc)
        recipe["be_vertloc_sha256"] = hashlib.sha256(Path(args.be_vertloc).read_bytes()).hexdigest()
    elif args.be_vertloc is not None:
        raise ValueError("--be-vertloc is read only with --alpha-vertloc-opt 1")
    if four:
        ensemble = [hy.Ensemble.from_perturbations(p) for p in perts]
        recipe.update(use_4denvar=True, ensdim_alpha=ensemble[0].ne,
                      perturbations_sha256=[hy.perturbations_sha256(p) for p in perts])
    else:
        ensemble = hy.Ensemble.from_perturbations(perts)
        recipe.update(ensdim_alpha=ensemble.ne, perturbations_sha256=hy.perturbations_sha256(perts))
    recipe.update(je_factor=cfg.je_factor, alpha_corr_scale=cfg.alpha_corr_scale,
                  alpha_vertloc_opt=cfg.alpha_vertloc_opt, max_vert_var_alpha=cfg.max_vert_var_alpha,
                  alpha_std_dev=cfg.alpha_std_dev)
    return {"ensemble": ensemble, "hybrid": cfg, "vertloc": vertloc}, recipe


def _slot_members(hy, members, when: str, slot: int, hydrometeors: bool = False):
    """4DEnVar's slot ``slot`` from ``--ensemble-member``: every member file with a
    record at ``when`` (the slot's first guess time), in the order given, and
    gen_be_ep2's perturbations of those records; ``(perts, [(file, record)])``."""
    chosen = []
    for m in members:
        times = hy.wrf_times(m)
        if when in times:
            chosen.append((m, times.index(when)))
    if len(chosen) < 2:
        raise ValueError(f"--4denvar: slot {slot} ({when}) has {len(chosen)} --ensemble-member record(s) at its "
                         "time; each slot needs every member at its time (at least 2)")
    return hy.ep_from_wrf([m for m, _ in chosen], time_index=[i for _, i in chosen],
                          hydrometeors=hydrometeors), chosen


def _mass_shape(path) -> tuple:
    """A WRF file's mass-point ``(west_east, south_north, bottom_top)``."""
    import netCDF4

    from woof.io.netcdf_serialization import netcdf4_session

    with netcdf4_session(), netCDF4.Dataset(Path(path)) as nc:
        return tuple(len(nc.dimensions[d]) for d in ("west_east", "south_north", "bottom_top"))


def _radiance_kwargs(args) -> dict:
    from woof.da.var import radiance as rad
    from woof.da.var import varbc as vbc
    from woof.obs.imager_scene import read_scene_netcdf

    if args.fgat_radiance_scene and not (args.fgat_obs or args.fgat_first_guess):
        raise ValueError("--fgat-radiance-scene needs FGAT or --4dvar (--fgat-obs/--fgat-first-guess per slot); "
                         "3D-Var takes --radiance-scene")
    emulator = {}
    if getattr(args, "rtm_emulator", None) is not None:
        from woof.rtm.emulator import EmulatorRefused, refuse_in_exact_mode

        try:
            refuse_in_exact_mode()
        except EmulatorRefused as exc:
            raise ValueError(str(exc)) from None
        if not Path(args.rtm_emulator).exists():
            raise ValueError(f"--rtm-emulator {args.rtm_emulator} does not exist")
        options = {"spot_fraction": args.rtm_emulator_spot_fraction, "margin": args.rtm_emulator_margin,
                   "backend": args.rtm_emulator_backend}
        emulator = {"rtm_emulator": args.rtm_emulator, "rtm_emulator_options": options}
    bands = tuple(int(b) for b in str(args.radiance_bands).split(","))
    records = []
    for d in args.radiance_scene or args.fgat_radiance_scene:
        if not Path(d).exists():
            raise ValueError(f"radiance scene {d} does not exist")
        records += rad.from_imager_scene(read_scene_netcdf(d), bands)
    kw = {"radiances": records, "radiance_qc": rad.RadianceQC(thinning_mesh_km=args.thinning_km)}
    kw.update(emulator)
    if args.varbc:
        sensors = sorted({r.sensor for r in records})
        if args.varbc_in is not None:
            vb = vbc.VarBC.from_file(args.varbc_in, sensors)
        else:
            vb = vbc.VarBC({})
        for r in rad.common_channel_layout(records):  # a sensor VARBC.in lacks starts cold, with the union of its channels
            if r.sensor not in vb.instruments and r.sensor in vbc.VARBC_IDS:
                vb.instruments[r.sensor] = vbc.template(r.sensor, list(r.channels))
        kw["varbc"] = vb
    return kw
