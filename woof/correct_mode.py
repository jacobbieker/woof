"""Correct mode: the switch between matched arithmetic and corrected arithmetic.

WHAT THIS IS.  ``physics.mode`` (the key shared by the engine, woof hex and
the MPAS namelist, where it is ``config_physics_mode``) takes two values:

``"correct"``
    THE DEFAULT from 2.9.0 (fixed means default).  Every registered
    correction below is applied, unless the run names it in
    ``physics.correct_skip`` (the per-correction A/B arm).
``"exact"``
    The matched arithmetic: WRF v4.6.1 / MPAS-A v8.4.2 and its pinned
    MMM-physics, defects included, byte-identical to the code before each
    correction existed.  Every strict, parity and identity proof names it
    explicitly, because the default no longer is.

Strict WRF mode (``GPUWM_WRF_EXACT=1``, :mod:`woof.wrf_exact`) is a 0 ULP
proof of WRF's own arithmetic, so it FORCES exact: a strict process resolves
an unnamed mode to exact and records ``forced_by`` in the receipt, and it
refuses a named ``correct`` (a strict label on corrected arithmetic is a proof
of nothing).  Like :mod:`woof.wrf_exact`, this is read once, at import.

Each correction is one or more mechanism-named :class:`woof.config.RunConfig`
keys (the same pattern ``woof.physics_mode``'s divergence ledger uses), so
a WOOF-ArWen TOML can also set one key alone.  The RunConfig defaults of those
keys are :data:`CORRECT_KEYS_DEFAULT`: on in a default process, off in a
strict one.  The mode is a resolver onto those keys and nothing else, and it
authors EVERY key in both modes, so a resolution never depends on a default.

WHY A REGISTRY.  A run in correct mode must say which findings it changed,
and an A/B arm must be able to drop one correction while keeping the others.
Both need the list to be data.

THE FINDINGS (all class A: unintended, the code contradicts itself):

WB1  Thompson's cloud-water sedimentation computes the flux out of the
     lowest level and books it nowhere, so that water leaves the model's
     budget (0.12 kg m-2 over 60 steps of fog on the MPAS test columns).
     Correct mode books it in its own total, CLOUDNC; rain and the
     atmosphere are unchanged (woof/core/thompson_cloud_booking.py).
     Classic (mp 8) and aerosol-aware (mp 28, the HRRR suite's scheme)
     Thompson both carry it, and both are corrected.

WB4  New Tiedtke water tendencies are per unit of the scheme's moist-air
     frame mass (dp/g) but are added to mixing ratios on fixed dry mass;
     about 1% of convective precipitation is not taken out of the column.
     The Kain-Fritsch family, Grell-Freitas, Betts-Miller-Janjic, CAM's
     Zhang-McFarlane and the original Tiedtke have the same gap
     (:data:`CUMULUS_DRY_MASS_POWER`).
WB5  WSM6 sedimentation books the below-ground part of the straddling cell
     at the flat cell mean while the remap that keeps the rest aloft uses
     the sloped piecewise-linear profile; the column + surface water budget
     is off by either sign (0.0024 kg m-2 per call measured).  WDM6 carries
     the same routine (mp_wdm6.F nislfv_rain_plm6/plmr) and the same defect;
     its key is the second key of WB5.  WSM3, WSM5 and WSM7 carry their own
     copies (module_mp_wsm3.F, module_mp_wsm5.F, module_mp_wsm7.F
     nislfv_rain_plm) and the same defect (up to 0.0082 kg m-2 per call on
     the same columns); from 2.9.1 their keys are WB5's third to fifth.

ML1  MYNN's BouLac downward length (boulac_length, used by mym_length
     CASE(1), bl_mynn_mixlength = 1) solves for the distance a parcel sinks
     into the layer where its energy runs out.  Where that layer has exactly
     constant theta (bbb = 0) the linear branch divides by
     beta*(theta(izz) - theta(iz)) where the bbb -> 0 limit of the quadratic
     branch is beta*(theta(iz) - theta(izz)): the last step comes out negative
     and the downward length is short by twice it.  NCAR/MYNN-EDMF fixed it in
     399f50f (PR 94, issue 93; v6.1.1); correct mode compiles the same sign
     into the wrf_461 and gsd_41 length kernels (kernels/mynn_pbl.cu,
     MYNN_BOULAC_DOWN_SIGN).  The WRF 4.7.1 and 4.8.0 MYNN sources carry it
     too and are listed as uncorrected (:data:`KEY_UNREAD`).  WRF's own
     BouLac (8) and k-epsilon (17) PBL schemes carry the same loop with the
     same sign (module_bl_boulac.F:606, module_bl_keps.F boulac_length);
     ML1's second key, ``pbl_boulac_down_sign``, compiles the same sign
     into both kernels (kernels/boulac.cu, kernels/keps.cu,
     BOULAC_DOWN_SIGN).  WRF 4.8.1 fixed both modules itself
     (wrf-model/WRF PR 2431), so at ``boulac_generation = "wrf_481"`` (the
     default) the fixed sign is the reference's own arithmetic: exact mode
     compiles it too and the second key is not read
     (:data:`KEY_FIXED_UPSTREAM`).  The key corrects the 4.6.1 to 4.8.0
     generation (``"wrf_471"``) only.  WRF 4.8.1's MYNN-EDMF is
     byte-identical to 4.8.0's and keeps the old sign, so the first key is
     unchanged.

HN1  A hydrometeor mass handed from one model to another (prep from a
     hex or other parent, ``woof downscale``, a specified ring) arrives
     with number concentration 0, which a two-moment scheme sizes at its
     slope limit (Morrison: 2.8 mm rain; empty first maps, NaN reflectivity,
     40-55 dBZ edge strips).  Correct mode diagnoses the number from the mass
     with the child scheme's relations and forces a ring number back with
     its mass (woof/ingest/handover_numbers.py).  TEMPO (mp 900), which
     real.exe seeds nothing for, sized such a mass at its own limits on its
     first call (100 um droplets that rained an analysed stratus out in
     minutes) and is closed the same way, as is Thompson graupel-hail
     (mp 38), whose first call left every graupel mass as 25.4 mm hail.
     Exact mode keeps
     real.exe's zeros and WRF's tendency-only scalar ring.  P3 and
     ISHMAEL are also handed mass alone every step by any convection scheme
     and size it at their largest particle (P3: 48.8 mg); correct mode
     numbers it ahead of the scheme (woof/core/fed_numbers.py), as
     Morrison and NSSL do for themselves.

MY1  WRF 4.6.1's MYNN (and every MYNN-EDMF before NCAR/MYNN-EDMF f3c9d9e,
     4 Nov 2026) limits a negative surface vapour flux with
     ``max(qvflux, min(0.9*sqv - 1e-8, 0)/dtz)``; for any sqv above 1.1e-8
     the MIN is 0, so dew and frost are deleted, not limited, which is too
     much moisture left in the lowest layer under a calm clear night (too
     much shallow nocturnal fog, upstream says).  The key is
     ``mynn_fixes_v61``: the upstream MYNN v6.1 fixes that apply to the WRF
     4.6.1 lineage (woof/core/mynn_pbl_v61.py: this dew limit, the surface
     density's virtual-temperature factor, ground-Exner surface theta, the
     PBL-height search start, and no surface-layer cold-start reset on a
     cycled start), read by the wrf_461 MYNN generation only.  WRF 4.7.1's
     and 4.8.0's MYNN (bl_mynn_version wrf_471, wrf_480) carry the same
     limiter and run it as WRF ships it, so a correct-mode run on them lists
     MY1 as uncorrected; GSD MYNN 4.1 (gsd_41) adds the flux with its sign
     and does not carry it.

FQ1-FQ13, FQ16-FQ23, FQ24, FQ25, FQ26, FQ27, FQ28, FQ29, FQ31, FQ32 and FQ33 are the fork's quirk ledger on the WRF route (woof.quirk_corrections,
``woof_quirk_corrections``): corrections of WRF 4.7.1 arithmetic that
contradicts itself, each with its own key.  Like the findings above they are
on in correct mode and off in exact mode (and in a strict WRF process).

FOUR OF THEM HAVE A TWIN (:data:`UPSTREAM_TWINS`): FQ1, FQ2, FQ5 and FQ26
name faults that GF1, the land heat flux of woof.core.pbl_budget and
Thompson's closed limiter repair too.  Where the twin acts the key is not
read, so each fault is repaired once; elsewhere the key still is.

FQ1  Grell-Freitas (cu_physics = 3) deep rain also counts the downdraft
     evaporation it returns to vapour; the key books it once
     (``gf_deep_rain_evaporation_booking``).
FQ2  YSU (bl_pbl_physics = 1) adds HFX as a theta increment and converts the
     result with pi, so the column receives HFX*pi; the key takes HFX/pi(1)
     (``ysu_surface_heat_exner``).  With BEP/BEM (sf_urban_physics = 2, 3)
     YSU takes its heat from the urban sources and the key is not read.
FQ3  The wrf_461 MYNN surface layer (sf_sfclay_physics = 5) integrates the
     2 m / 10 m heat profile from z0/L while its log terms start at zt; the
     key takes zt/L (``mynn_sfclay_psih_zolzt``).
FQ4  Noah (sf_surface_physics = 2) raises soil moisture to its 0.02 floor
     without taking the water from anywhere; the key books it from the layer
     below or RUNOFF3 (``noah_smc_floor_booking``).  A WRF-Hydro coupling
     does not read it.
FQ5  Thompson (mp_physics = 8, 28, 38) re-pairs the rain-snow collection
     only above 0 C wet bulb; below it the graupel gain keeps its
     pre-limiter value while the rain and snow limiters shrink their losses,
     so the exchange creates graupel.  The key sets prg_rcs = -(prr_rcs +
     prs_rcs) after the limiters, floored at zero (snow then takes only
     what rain lost) (``thompson_rain_snow_closure``).
FQ6  WRF's RRTMG longwave (ra_lw_physics = 4 with ra_rrtmg_variant =
     rrtmg_legacy) matches its standard-profile temperature to the column
     starting at kte+1, which overwrites the model-top interface temperature
     and the top layer's; the key keeps both and anchors the profile at the
     top interface (``rrtmg_lw_model_top``).  The RTE+RRTMGP adapter does not
     carry it.
FQ7  Thompson's cloud-water mass/number balance forms the cloud slope lamc
     from the entry cloud mass rc(k) rather than the updated xrc (WRF
     4.7.1 :3003); the key forms it from xrc, which changes the cloud
     number tendency of the aerosol-aware schemes (mp_physics = 28, 38;
     the classic scheme's fixed droplet number never leaves the call)
     (``thompson_lamc_updated_rc``).
FQ8  Noah (sf_surface_physics = 2) on a land-ice point keeps the liquid rain
     in PRCPF and never reads it, and books only the snowmelt as runoff, so
     the rain leaves the water budget; the key books it as surface runoff
     (``noah_land_ice_rain_runoff``).  A WRF-Hydro coupling carries it (the
     glacial arm writes SFCRUNOFF, never the routing planes).
FQ9  Noah (sf_surface_physics = 2) on a snow-covered land point computes the
     series (harmonic) snow-soil conductivity DF1H and never reads it; the
     soil heat flux blends the thickness-weighted arithmetic mean DF1A, a
     parallel-flow mean of layers the heat crosses in series, which
     overstates the conductivity of a thin snowpack over soil.  The key
     blends DF1H (``noah_snow_series_conductivity``); a snow-free column and
     a fully snow-covered one (SNCOVR > 0.97, to rounding) are unchanged.
FQ10 The wrf_461 MYNN surface layer (sf_sfclay_physics = 5) caps its 2 m
     mixing ratio at 1.05*qv(1) at every point, water included, where the
     surface driver's own cap of that limit runs over land only; the key
     caps over land only (``mynn_sfclay_q2_land_cap``).
FQ11 The Kain-Fritsch family (cu_physics = 1, 10, 11) caps the downdraft
     with DDINC = TRPPT/TDER and forms the rain flux TRPPT - TDER with no
     floor; in binary32 TDER*DDINC can round above TRPPT, so RAINCV and
     RAINC go a few ulp negative.  The key floors the flux at zero, the
     float64 answer (``kf_capped_downdraft_rain_floor``).
FQ12 WRF's compute_diff_metrics (diff_opt = 1, 2) fills a periodic axis's
     seam slope (zx at ids/ide, zy at jds/jde) for levels 1..ktf only, so the
     top w level at the seam keeps its cold zero and the top mass level's
     deformation reads it; the key takes the true slope there
     (``diff_metrics_seam_slope``).  Inert on a bounded axis.
FQ13 WRF's advect_scalar_pd (moist_adv_opt = 1) forms the Courant number of
     a bounded x axis's second-order west face (i == ids+1) as
     (ru/mu)*dt/dx, where every other face, the east one included, forms
     ru*dt/dx/mu; WRFPLUS repeats it.  The key takes every face's order
     there (``pd_adv_west_courant``).  Inert on a periodic x axis; the
     default build's face never carried WRF's order, so the words it moves
     are a strict build's and the WRFPLUS PD TL/AD's.
FQ16 WRF-Solar EPS's Deng hook (multi_perturb = 1, pert_deng) multiplies w
     by (1 + perts_w*pert_deng_t), the theta factor
     (module_shallowcu_driver.F:724), and divides it by (1 +
     perts_w*pert_deng_w) on the way out (:760), so pert_deng_w does not set
     the perturbation Deng sees and unequal factors leave w scaled.  The key
     perturbs w with pert_deng_w both ways (``eps_deng_w_factor``).  Read
     only where pert_deng runs.  (FQ14 and FQ15 are MPAS-Ocean's and
     WDM7's.)
FQ17 WRF's rhs_ph (h_sca_adv_order = 5, 6) on a specified or nested
     domain gives x mass columns ids+2 / ide-3 no x-direction geopotential
     advection: the x fourth-order pickup there tests open_xs / open_xe
     only, where y's tests open_ys .or. specified.  The key gives those
     columns y's fourth-order stencil (``rhs_ph_specified_x_fourth``).
     Without it a fast flow across a nest's west boundary grows a 2-dz
     u/phi mode in the relaxation zone.
FQ18 WRF's AFWA precipitation type (afwa_ptype_opt = 1) writes its cloud-top
     test as ``rh .gt. 80 .and. saturation .eqv. .false.``
     (module_diag_afwa.F:1888), which Fortran reads as ``(rh .gt. 80 .and.
     saturation) .eqv. .false.``: the cloud top is re-taken at every level
     that is not a saturated continuation, so a cold column with a dry layer
     under a saturated top can type as freezing rain where the evident
     reading gives snow.  The key keeps the evident intent, rh > 80 and not
     already saturated (``afwa_ptype_cloud_top_intent``); a column with no
     level above 80% RH keeps WRF's literal cloud top.
FQ19 WRF's RRTM longwave (ra_lw_physics = 1) under a scheme without F_QI
     (WSM3, Eta Ferrier) moves cloud below 273.15 K out of QC to radiate it
     as ice, then overwrites the ice column with QI3D whatever F_QI is
     (module_ra_rrtm.F:1941-1968); the driver passes moist(P_QI), the zero
     dummy slot, so cold cloud reaches the longwave as nothing.  Dudhia's
     SWRAD keeps the same ice.  The key radiates it as ice
     (``rrtm_lw_cold_cloud_ice``).  Found as the 4D-Var L0 lane's J0 gap
     against WRFDA 4.8.1 (docs/dev/WRFDA-4DVAR-PLAN.md "4D.6.J0gap").
FQ20 WRF's sixth-order filter (diff_6th_opt = 1, 2) sizes a tendency that
     is integrated over dt by a per-step fraction, diff_6th_coef =
     diff_6th_factor*0.015625/(2*dt) (module_big_step_utilities_em.F), so
     its damping per second goes as 1/dt and the solution does not converge
     as the step shrinks: a 10 m urban LES at dt 0.15 s carried twice the
     near-ground w variance it carried at 0.075 s (docs/dev/URBAN-LES-SPEED.md
     "dt bias").  The key composes the factor over WRF's step guideline,
     6 s per km of grid spacing, so the rate per second is the one the
     factor gives at that step whatever dt the run takes
     (``diff_6th_rate_per_second``).  Inert where dt is the guideline step.
FQ21 WRF 4.8.1's WDM7 rain fall caps the mass and number arriving at a level
     by what the level above still holds (module_mp_wdm7.F:834-841), but the
     sweep has already emptied that level, so where it drains more than half
     its rain in a substep part of it is lost.  The key hands on what the
     level above gave up (``wdm7_rain_fall_conserves_water``).  4.6.1-4.8.0
     conserve.
FQ22 A two-way Kessler nest (mp_physics = 1) in a Thompson parent has no ice
     to feed back, and a WSM5 nest (mp_physics = 4) no graupel or hail, and
     their zero was written over the parent's.  WRF has no such pair
     (module_check_a_mundo.F:786-803 gives every domain the innermost
     mp_physics).  The key leaves the parent what the nest lacks and holds the
     parent's microphysics on the fed-back columns
     (``nest_keeps_parent_ice``, woof.core.nest_held).
FQ23 WRF-Chem's add_biogenics (bio_emiss_opt = 1, GUNTHER1) adds RADM2's
     biogenic ket flux twice: once in its common block
     (chem/module_emissions_anthropogenics.F:325) and again in the
     CRIMECH-only block (:351-353), whose guard ``p_ket >=
     param_first_scalar`` RADM2 also passes.  The key adds it once
     (``bioemi_ket_added_once``, woof.core.chem_bioemi).
FQ26 Thompson (mp_physics = 8, 28, 38) lets snow and graupel collect cloud
     water at every temperature (module_mp_thompson.F:2403-2439).  At or
     above 0 C that water stays liquid, but WRF books it as snow and graupel
     with no freezing heat (the warm temperature tendency, :3176-3180, has
     no riming term) and then melts it with Lf cooling, so the melting layer
     is cooled by Lf times the collected mass with nothing to balance it.
     WRF's own adaptive-step branch (:2836-2844, dt > 120 s) moves that
     water to rain; the key takes the branch at every dt, and the
     hail-aware scheme's rime volume goes with the mass
     (``thompson_warm_rime_to_rain``).  RCON (mp_physics = 29) carries the
     same branch (module_mp_rcon.F:2879-2883) and is repaired by its twin:
     RCON's closed water charges that rime its heat of fusion, so the melting
     is balanced.  There the key switches the twin: on in correct mode,
     left out where FQ26 is skipped, as in exact mode (woof.core.rcon).
FQ27 Kain-Fritsch (cu_physics = 1, 10, 11) makes frozen precipitation in
     its updraft (module_cu_kfeta.F:1313-1316) and books its melting in the
     downdraft only where cloud base is below the melting level, LC < ML
     (:1705-1724); otherwise the ice reaches the ground frozen in KF's own
     heat budget, yet PRATEC and RAINCV carry it as liquid (:2504-2505), and
     Noah types all of RAINBL with the microphysics' snow ratio alone
     (module_sf_noahdrv.F:858-866), so convective snow lands as rain.  The
     key gives Noah (sf_surface_physics = 2) the frozen share of RAINBL:
     SR*(RAINBL - RAINCV) + f_cu*RAINCV over RAINBL, f_cu = 0 where KF melts
     it, else PPTMLT/TRPPT, held with PRATEC; the SR history field stays the
     microphysics' (``kf_convective_snow_ratio``).  RUC and Noah-MP type
     convective precipitation by their own rules and do not read it.
FQ28 Noah-MP's dynamic VIC runoff (sf_surface_physics = 4, opt_run = 8,
     DYNAMIC_VIC) passes the unassigned YD to RR1 (module_sf_noahmplsm.F:8263
     and :8343, Noah-MP 848f54ad) on both branches where the inflow exceeds
     the point infiltration capacity, and RR1's result picks the iteration.
     The port keeps a quiet NaN there, which always takes iteration 3;
     gfortran keeps a leftover stack word.  The key starts YD at
     MIN(I_MAX - I_0, DP), the value the sibling branch sets before the same
     call (``noahmp_dvic_defined_start``,
     woof.core.noahmp_kernel_sources.DVIC_TEXT_CORRECTIONS).  The Noah-MP
     v5.0 opt-in package's OB6 is the same correction.
FQ29 In the same routine's iteration 3, RR2 (:8445) raises VIC's
     infiltration-curve base 1 - (DP - R1)/(FMAX*DT) to BB+1 where the
     inflow left after saturation excess exceeds the largest point
     capacity: a negative base, a NaN from powf, and a NaN surface runoff.
     The key floors the base at 0, the routine's own other branch (:8447)
     (``noahmp_dvic_capacity_base_floor``).  The Noah-MP v5.0 opt-in
     package's RP11 is the same correction.
FQ31 The same routine's infiltration capacity I_0 (:8205, :8233) raises
     the top layers' relative moisture TOP_MOIST/TOP_MAX_MOIST to
     1/(1+BDVIC).  A soil substep can leave TOP_MOIST negative (a very dry
     column under light rain): a negative base, a NaN I_0 and a NaN runoff.
     The key floors the moisture I_0 is computed from at 0, the floor the
     routine puts on TOP_MOIST after its infiltration (:8321, :8392)
     (``noahmp_dvic_i0_moisture_floor``).  The Noah-MP v5.0 opt-in
     package's RP12 is the same correction.
FQ33 Grell-Freitas scales the downdraft's mass-flux profile with a constant,
     gamma(a + 4) / (6 g), g from a table that stops at a = 3.7
     (module_cu_gfl_deep.F90, get_zu_zd_pdf_fim). In binary32 gamma(a + 4)
     overflows past a = 31.04, which layers near the downdraft's start thinner
     than about a tenth of the depth below them reach, and the column's
     tendencies are NaN. The profile is then divided by its maximum, so any
     finite constant gives the same one to rounding: the key takes
     a (a + 1) (a + 2) (a + 3) / 6 where WRF's is not finite, and nowhere
     else (``gf_thin_layer_downdraft``).
FQ24 The TEMF surface layer keeps its velocity scale at 0.01 m s-1 or
     more in the value it carries (module_sf_temfsfclay.F:340), but forms the
     exchange coefficients from the scale before that floor (:349-352,
     :374-375). In still air on a first call they are zero, the land surface
     divides by them, and the skin temperature and heat flux are NaN. The key
     takes the floored scale in the coefficients too
     (``temf_calm_exchange_floor``).
FQ25 WRF's aerosol-aware Morrison (mp_physics = 40) limits vapour
     deposition and ice nucleation only where the air is above ice saturation
     (module_mp_morr_two_moment_aero.F:3632-3658), but nucleates from 99.9% of
     water saturation (:3492). Below about 160 K water saturation is the lower
     of the two, ice saturation is set to it, and nucleation just below it
     takes more vapour than there is: vapour turns negative. The key scales
     nucleation and deposition, and the ice and heat they make, to the vapour
     in the cell, only where it would end the call negative
     (``morrison_aero_vapour_limit``).
FQ32 WRF 4.8.1's radiation_driver hands the eclipse obscuration to SWRAD,
     GSFCSWRAD, goddardrad and RRTMG_SWRAD only (module_radiation_driver.F
     :2343-2635); CAM (ra_sw_physics = 3), FLG (7), RRTMG-K (14) and GFDL
     Eta (99) take no obscur, so they radiate the full sun under the shadow
     while the other schemes and the published ECOBSC dim.  The key dims
     their shortwave outputs by 1 - obscur after the call, the
     transmission woof applied to them before the key existed
     (``eclipse_dims_every_shortwave``, woof.eclipse_windows; KEY_ABSENT_ON).

MY2  MYNN's vertical transport loses or makes column water on three of its
     four generations.  GSD MYNN 4.1 (bl_mynn_version gsd_41, the HRRR
     recipes') mixes TKE, heat, water and momentum per unit volume with no air
     density in its diffusion or its plume fluxes, so what leaves a dense
     layer arrives as less mass in a thinner one.  On 8,192 real columns of a
     3 km forecast, one call lost 2.8e-4 kg m-2 of water against 1.7e-3
     evaporated (Oklahoma, 20Z May; 16%) and 2.1e-5 against 4.9e-4 (Ohio
     Valley, 18Z December; 4%).  Correct mode compiles the fork's solve with
     the layer and interface densities WRF 4.x writes, closes the interface
     under the top layer, which the solve never updates, and turns the moved
     mass into mixing ratio with the starting state's dry-air factor
     (kernels/mynn_pbl.cu, MYNN_COLUMN_MASS).  WRF 4.7.1's and 4.8.0's wrapper
     returns cloud water and ice as s*(1 + sqv) where it divided by
     1/(1 - sqv), losing sqv**2 of them every call with no mixing at all, and
     vapour with the updated sqv; correct mode uses the same dry-air factor
     (mynn471_gpu.post_run_mass).  WRF 4.6.1's closes to 0.1% of the flux and
     does not read the key.

MY3  MYNN's moisture repair (moisture_check) fills a layer's negative cloud
     water, ice or snow from its vapour and adds the latent heat of the fill
     to the ``th`` it is handed.  WRF 4.6.1 hands it thl, then builds theta
     from that thl and the filled cloud water and ice, which carry the same
     heat again: every cloud-water or ice fill heats its layer twice
     NCAR/MYNN-EDMF e4476911 (v6.1.0, 7 Oct 2026)
     builds theta before the repair and lets the repair add its heat to the
     tendency; correct mode compiles the same order into the wrf_461 and
     gsd_41 tendency kernel (kernels/mynn_pbl.cu, MYNN_FILL_HEAT_ONCE), in its
     fast and WOOF-ArWen+ forms too.  The snow fill was already counted once (the
     theta rebuild has no snow term) and still is.  WRF 4.7.1's MYNN carries
     the same order and 4.8.0's builds theta from the pre-mixing cloud (the
     other half of the same upstream fix); both are their own generated
     sources and are listed as uncorrected (:data:`KEY_UNREAD`).

GF1  Grell-Freitas does not close the heat of its column.  WRF 4.8.0's
     Grell-Freitas-Li (cu_gf_version gfl_873b414) cools the melting layer by
     the heat that melts the precipitation formed as ice and never gives the
     heat that froze it, hands ice to the model with the heat of a liquid,
     and adds the heat of a loss of wind energy that neither WRF nor this
     engine takes from the wind.  Over an 11 h, 12 km May forecast the
     column was short by 15 W m-2 of 225 on the area mean (17 of freezing
     heat missing, 2 made from wind).  WRF 4.6.1's
     generation (wrf_461) carries the last two, and adds the rain that
     evaporated to the rain that reached the ground instead of taking it
     off (module_cu_gf_deep.F:3346, 3348).  Both cut the column at the mean
     pressure of neighbouring levels and hand the rates of those layers to
     the model's.  Correct mode closes all of them
     (woof/core/gf_closed_column.py, kernels/gf.cu GF_CLOSED_BUDGET).
     Grell-Devenyi (cu_physics 93) divides the change of a layer by the air
     of the layer below it (module_cu_gd.F:2187), starts its downdraft with
     heat it takes from nowhere, removes zu times the rain it reports, and
     changes its mass flux on the way up the column; correct mode closes
     these too (kernels/gd.cu GD_CLOSED_BUDGET). Grell 3D (cu_physics 5)
     has the same text and gives its detrained cloud water a second time as
     vapour (module_cu_g3.F:1614-1628; kernels/g3.cu G3_CLOSED_BUDGET).
TK1  The original Tiedtke (cu 6) rains more than its column loses: its
     downdraft's evaporation, worked out with the first guess of the cloud
     and scaled with the mass flux afterwards, can take more rain than the
     final cloud makes, and the negative rain is set to zero.  On 27,308 real
     columns of a 120 km globe that was 3.5% of its rain, all of it in 64 of
     the 1,512 deep columns.  The heat of freezing the cloud water its
     updraft lifts through 273.16 K had the wrong sign: 2.2 W m-2 of cooling
     in the deep columns' mean, 120 at worst.  Correct mode replaces those
     statements in the compiled source (woof/core/tiedtke_budget.py); water,
     rain and heat then close to rounding.
KF2  The Kain-Fritsch schemes (cu 1, 10, 11, 99) check their column's water
     and never its heat: the heat that melts their snow is charged to the
     downdraft by the updraft's mass flux, and the downdraft's air mixes at
     constant equivalent potential temperature.  2,672 raining columns of the
     same globe lost 4.7 W m-2 of 937 on average, 29 and more in one of
     twenty.  Correct mode gives the remainder to the air the downdraft
     leaves behind (woof/core/kernels/kf_closed_heat.cuh).

SA1  The Arakawa-Schubert schemes (cu 14, 94, 96 and NCEP's shallow
     convection, shcu 4) hand the air around a plume the plume's water after
     its condensate has left, not the water that air carried: 4 to 10 % more
     water leaves the column than rains (27,308 real columns of a 120 km
     globe).  They and the old GFS scheme (95) also hand over ice without
     the heat that froze it.  Correct mode runs the closed statements of
     their kernels (woof/core/sas_budget.py); water and heat then close to
     rounding.
UW1  WRF's driver of UW shallow convection (shcu 2) takes the rain rate its
     scheme returns in m s-1 for a depth and divides it by the time step
     (module_shcu_camuwshcu.F:642): at 60 s, 1/60 of the rain the column
     paid for reaches the ground.  Correct mode keeps the rate.

FIVE MORE HAVE NO KEY (:data:`TEXT_CORRECTIONS`): the repair is in the text a
plain run compiles.  A strict process (GPUWM_WRF_EXACT=1) and an exact run
(``physics.mode = 'exact'``) compile WRF's words to the byte
(:func:`matched_text`).

WB14 Thompson melts snow and graupel by the heat the air conducts to them less
     the heat their vapour takes, and gives the second as a difference of
     mixing ratios where a vapour density belongs (delQvs,
     module_mp_thompson.F:1977; RCON the same).  At 500 hPa ice stays dry in
     air that should melt it, at 1000 hPa it melts in air too dry for it: at
     3 C the air may be 0.63 and 1.25 times as dry as the balance allows.
     NCAR repaired it in TEMPO (24 Nov 2026).
WB15 Thompson's cloud water falls in one pass however long the step is: a thin
     layer of fog hands on more water than it holds and the floor at zero
     makes water of the rest (0.001 of 0.029 mm in one step of 300 s in 10 m
     layers; none at 60 s or less).  RCON also loses the water of a lowest
     layer that empties.  The fall is held at the layer's depth in the step.
MY7  MYNN of WRF 4.8.0 makes the temperature in its plumes and downdrafts from
     exner*thl + Lv/(cp*exner)*qc, one exner too many under the cloud water:
     1 K too warm at 700 hPa with 4 g/kg, so the plume keeps 6 % too little
     cloud and 0.6 K too little buoyancy (NCAR/MYNN-EDMF 552f748, 19 Nov
     2026).
MY8  The same source cuts the water-friendly aerosol over the sea to 6e8 per
     kg, whatever the wind brought, and leaves it alone over land
     (NCAR/MYNN-EDMF b7d8490, 20 Nov 2026).  It is read only where MYNN mixes
     the aerosol (bl_mynn_mixaerosols = 1), which no 4.8.0 run of this engine
     may ask for yet.
MY10 MYNN before WRF 4.8.0 (4.6.1, NOAA's 3.9 fork that HRRR runs, 4.7.1)
     weighs the cloud of a plume with thl + Lv/cp*qc where its potential
     temperature is thl + Lv/(cp*exner)*qc: with 1.3 g/kg at 850 hPa the
     plume is 0.16 K too heavy, with 2.4 g/kg at 700 hPa 0.64 K, so cumulus
     stops too low (NCAR/MYNN-EDMF 97a1392, 20 May 2025; WRF 4.8.0 has it).

WHICH SCHEMES CARRY EACH FINDING is data too (:attr:`Correction.carriers`),
separate from which schemes a key corrects (:data:`KEY_SCOPE`).  A domain
whose schemes carry a finding that no key in scope corrects is listed as
``uncorrected`` in the run receipt and named in one run-log line
(:func:`uncorrected`, :func:`uncorrected_notice`), so a receipt can never read
as a finding applied to a scheme that still runs the defect.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass, replace
from typing import Iterable, Mapping

#: ``physics.mode`` values.  Anything else is refused by name: a typo must
#: never silently mean either mode.
PHYSICS_MODE_EXACT = "exact"
PHYSICS_MODE_CORRECT = "correct"
PHYSICS_MODES = (PHYSICS_MODE_EXACT, PHYSICS_MODE_CORRECT)

#: What forces exact in a strict process, as the receipt names it.
STRICT_FORCED_BY = "GPUWM_WRF_EXACT=1"


def _strict() -> bool:
    from woof import wrf_exact
    return bool(wrf_exact.ENABLED)


#: Whether this process is a strict WRF proof (read once, at import, as
#: :mod:`woof.wrf_exact` itself is).
STRICT = _strict()

#: The mode an unnamed ``physics.mode`` resolves to in this process.
PHYSICS_MODE_DEFAULT = PHYSICS_MODE_EXACT if STRICT else PHYSICS_MODE_CORRECT

#: ``1`` once a run in this process (or the process that started it) names
#: ``physics.mode = 'exact'``: the hex forecast door and the WRF run-config
#: battery set it (:func:`mark_exact_run`).  Process-wide routes that do not
#: see the run's config read it (:func:`exact_run`): the Metal facade's
#: fast-mode binary64 routes, whose words differ from NumPy's, keep NumPy's
#: host words in an exact run (woof.backend.facade._ops._f64_fast).
EXACT_RUN_ENV = "WOOF_PHYSICS_EXACT"


_MARKED = False        # whether this module set the variable (it never clears one the user set)
_HELD: list[str] = []  # the modes of the forecasts now running in this process (woof.physics_repairs.running)


@contextlib.contextmanager
def hold_mode(mode: str):
    """Keep the process in ``mode`` while a forecast runs: :func:`mark_exact_run` changes nothing meanwhile."""
    _HELD.append(mode)
    try:
        yield
    finally:
        _HELD.pop()


def held_mode() -> str | None:
    return _HELD[-1] if _HELD else None


def mark_exact_run(mode) -> bool:
    """Record the run's mode for this process and the processes it starts: an
    exact ``mode`` sets ``WOOF_PHYSICS_EXACT=1``, and a later correct-mode run in
    the same process clears what an earlier exact run set here (a variable set
    from outside is left alone).  A forecast that is running keeps its own mode: the checks it makes on the way
    include default configurations.  Returns whether it set the variable."""
    import os
    global _MARKED
    if _HELD:
        return False
    if mode != PHYSICS_MODE_EXACT:
        if _MARKED:
            os.environ.pop(EXACT_RUN_ENV, None)
            _MARKED = False
        return False
    if os.environ.get(EXACT_RUN_ENV) != "1":
        _MARKED = True
    os.environ[EXACT_RUN_ENV] = "1"
    return True


def exact_run(environ=None) -> bool:
    """Whether a run in this process named exact mode (:func:`mark_exact_run`)."""
    import os
    env = os.environ if environ is None else environ
    return (env.get(EXACT_RUN_ENV) or "").strip() == "1"

#: The RunConfig default of every correction key in this process.
CORRECT_KEYS_DEFAULT = PHYSICS_MODE_DEFAULT == PHYSICS_MODE_CORRECT


@dataclass(frozen=True)
class Correction:
    """One registered correction: its finding id and the keys it sets."""

    finding: str
    keys: tuple[str, ...]
    summary: str
    #: ``((selector, values), ...)``: the scheme selections whose arithmetic
    #: carries the defect, whether or not a key corrects it there.
    carriers: tuple[tuple[str, tuple[int, ...]], ...] = ()

    @property
    def key(self) -> str:
        """The first (historically the only) key, kept for callers that
        read one key per finding."""
        return self.keys[0]


#: The Thompson schemes whose cloud number leaves the call (aerosol-aware 28
#: and hail-aware 38); RCON (29) is in THOMPSON_AEROSOL_FAMILY but not here.
#: RunConfig.thompson_lamc_updated_rc (FQ7) is read under these.
THOMPSON_CLOUD_BALANCE_MP = (28, 38)

#: The cumulus schemes besides New Tiedtke whose water does not close on the
#: dry mass the engine, like WRF, carries mixing ratios on, and the power of
#: (1+qv) that closes it, measured per scheme on real columns.  Kain-Fritsch
#: (1), Grell-Freitas (3), Grell 3D (5), KF-CuP (10), multi-scale KF (11) and
#: Grell-Devenyi (93) book their
#: rates per unit of moist air, rho*dz with rho = rho_dry*(1+qv): 1 % less
#: water left the column than rained.  Betts-Miller-Janjic (2) turns specific
#: humidity into mixing ratio with 1/(1-q)^2 where the fixed dry air of the
#: layer asks for 1/(1-q): 1 % more left than rained.  The Arakawa-Schubert
#: schemes have a layer mass of their own (:data:`SAS_CUMULUS_SCHEMES`).
CUMULUS_DRY_MASS_POWER: Mapping[int, int] = {1: 1, 2: -1, 3: 1, 5: 1, 10: 1, 11: 1, 93: 1}

#: Zhang-McFarlane from CAM (7) hands its cloud water and ice over with
#: (1+qv), which is right, and its vapour with (1+qv)^2 (module_cu_camzm_
#: driver.F:545, 605), the derivative of q/(1-q) at constant moist mass: the
#: vapour alone needs the inverse, 0.85 % of its rain on real columns.
CUMULUS_VAPOUR_DRY_MASS_POWER: Mapping[int, int] = {7: -1}

#: The original Tiedtke (6) is told on the same key what the winds and the
#: boundary layer bring per unit of moist air, and hands its vapour back as
#: the change of q/(1-q): its adapter scales each (woof/core/tiedtke.py).
TIEDTKE_DRY_MASS_SCHEMES: tuple[int, ...] = (6,)

#: The Arakawa-Schubert schemes weigh a layer as p dz/(R T): the driver maps
#: their heat, wind and water onto the model's (woof/core/sas_budget.py).
SAS_CUMULUS_SCHEMES: tuple[int, ...] = (14, 94, 95, 96)

#: The shallow schemes the engine scales: UW (2) hands its vapour over with
#: (1+qv)^2 like Zhang-McFarlane, GRIMS (3) closes on the moist mass, NCEP
#: (4) on the Arakawa-Schubert schemes'.  Deng (5) and SAMF (6) hand theirs
#: over on the dry mass.
SHALLOW_DRY_MASS_SCHEMES: tuple[int, ...] = (2, 3, 4)

#: The schemes that hold an event for NCA seconds: Kain-Fritsch (1), KF-CuP
#: (10), multi-scale KF (11) and the previous Kain-Fritsch (99).
CUMULUS_HOLD_SCHEMES: tuple[int, ...] = (1, 10, 11, 99)

#: FQ32: the shortwave schemes WRF 4.8.1's radiation_driver hands no
#: eclipse obscuration (CAM, FLG, RRTMG-K, GFDL Eta); woof.eclipse_windows
#: dims them after the call only under ``eclipse_dims_every_shortwave``.
ECLIPSE_UNHOOKED_SW: tuple[int, ...] = (3, 7, 14, 99)

#: Every correction this engine carries.  Order is the receipt order.
CORRECTIONS: tuple[Correction, ...] = (
    Correction(
        finding="WB1",
        keys=("thompson_cloud_surface_booking",),
        summary=(
            "Thompson cloud water settled out of the lowest level booked in "
            "its own accumulated total (CLOUDNC) instead of vanishing; rain "
            "and the atmosphere unchanged"),
        # Classic Thompson (8) and aerosol-aware Thompson (28) both drop the
        # cloud water their fallout takes out of the lowest level.
        carriers=(("mp_physics", (8, 28, 38)),),
    ),
    Correction(
        finding="WB4",
        keys=("ntiedtke_dry_mass_coupling", "cumulus_dry_mass_coupling",
              "cumulus_rain_ends_with_hold", "shallow_dry_mass_coupling"),
        summary=(
            "New Tiedtke water tendencies mapped from the scheme's moist "
            "frame mass dp/g = m_dry*(1+qv) onto dry mass (x(1+qv)); vapour "
             "forcing given per unit of the same moist mass (/(1+qv)); the "
             "Kain-Fritsch family's, Grell-Freitas's, Betts-Miller-"
             "Janjic's, CAM's Zhang-McFarlane's, the original Tiedtke's and "
             "the Arakawa-Schubert schemes' water tendencies mapped onto dry "
             "mass; Kain-Fritsch rain stops when its tendencies do; UW, GRIMS "
             "and NCEP shallow convection's water mapped onto dry mass"),
         carriers=(("cu_physics", (16, *CUMULUS_DRY_MASS_POWER,
                                   *CUMULUS_VAPOUR_DRY_MASS_POWER,
                                   *TIEDTKE_DRY_MASS_SCHEMES,
                                   *SAS_CUMULUS_SCHEMES, 99)),
                   ("shcu_physics", SHALLOW_DRY_MASS_SCHEMES)),
    ),
    Correction(
        finding="WB5",
        keys=("wsm6_conservative_surface", "wdm6_conservative_surface",
              "wsm3_conservative_surface", "wsm5_conservative_surface",
              "wsm7_conservative_surface"),
        summary=(
            "WSM3, WSM5, WSM6, WSM7 and WDM6 below-ground partial cell booked "
            "with the remap's own piecewise-linear profile instead of the "
            "flat cell mean"),
        # Every scheme with a port of WRF's nislfv_rain_plm.  WSM6R (106)
        # falls out by explicit flux, and TEMPO books the straddling cell
        # with its own profile already: neither carries it.
        carriers=(("mp_physics", (3, 4, 6, 16, 24)),),
    ),
    Correction(
        finding="HN1",
        keys=("hydrometeor_handover_numbers",),
        summary=(
            "Hydrometeor number handed over with its mass: a number at zero "
            "(or, for Morrison, far under its limiter) beside a handed-over "
            "mass is diagnosed from the mass with the child scheme's "
            "relations, and a specified ring forces the number back with "
            "its mass; P3 and ISHMAEL get the number of the mass a "
            "convection scheme feeds them alone, too"),
        # Thompson (8, 28): the ring force-back and the downscale closure;
        # Morrison (10, 40), CAM 5.1 Morrison-Gettelman (11), Thompson
        # graupel-hail (38) and TEMPO (900): the prep, downscale and ring
        # closure; P3 (50 to 53) and ISHMAEL (55):
        # those, and the number of the mass a convection scheme feeds them
        # (woof/core/fed_numbers.py).
        carriers=(("mp_physics", (8, 10, 11, 28, 38, 40, 50, 51, 52, 53, 55,
                                  900)),),
    ),
    Correction(
        finding="SN1",
        keys=("noahmp_melt_reset_esat",),
        summary=(
            "Noah-MP land snowmelt reset (snow deeper than 5 cm, ground "
            "solved above freezing, TG set to 273.16 K) evaluates the ground "
            "evaporation, and bare-ground QSFC, at the reset temperature, as "
            "WRF's own glacier reset does, instead of at the discarded warmer "
            "TG; that stale value overstated evaporation from sunlit melting "
            "snow and drove the vegetated 2 m mixing ratio to zero or below"),
        carriers=(("sf_surface_physics", (4,)),),
    ),
    Correction(
        finding="MY1",
        keys=("mynn_fixes_v61",),
        summary=(
            "MYNN dew and frost limited, not deleted: a downward surface "
            "vapour flux is kept unless it would take the lowest layer below "
            "1e-8 kg/kg (NCAR/MYNN-EDMF v6.1.1 f3c9d9e), with the other "
            "upstream MYNN v6.1 fixes of the WRF 4.6.1 lineage (surface "
            "density virtual-temperature factor, ground-Exner surface theta, "
            "PBL-height search start, no surface-layer cold-start reset on a "
            "cycled start)"),
        # Every MYNN generation but GSD 4.1 limits the flux this way
        # (CARRIER_GENERATIONS below).
        carriers=(("bl_pbl_physics", (5,)),),
    ),
    Correction(
        finding="ML1",
        keys=("mynn_boulac_down_sign", "pbl_boulac_down_sign"),
        summary=(
            "BouLac downward mixing length (MYNN, the BouLac PBL and the "
            "k-epsilon PBL): in a layer of exactly constant theta the last "
            "step of the sinking parcel takes the sign of the bbb -> 0 limit, "
            "(e - zdo_sup)/(beta*(theta(iz) - theta(izz))), as NCAR/MYNN-EDMF "
            "v6.1.1 (399f50f) and wrf-model/WRF PR 2431 do, instead of WRF's "
            "opposite sign, which made it negative and the downward length "
            "short by twice it"),
        # MYNN (5) through bl_mynn_mixlength = 1 (first key); WRF's BouLac
        # (8) and k-epsilon (17) PBL schemes carry the same downward loop
        # with the same sign (second key).
        carriers=(("bl_pbl_physics", (5, 8, 17)),),
    ),
    # The fork's quirk ledger on the WRF route (woof.quirk_corrections).
    Correction(
        finding="FQ1",
        keys=("gf_deep_rain_evaporation_booking",),
        summary=(
            "Grell-Freitas deep rain no longer counts the downdraft "
            "evaporation it returns to vapour"),
        carriers=(("cu_physics", (3,)),),
    ),
    Correction(
        finding="FQ2",
        keys=("ysu_surface_heat_exner",),
        summary=(
            "YSU takes the surface heat flux as HFX/pi(1), so the column "
            "gets HFX rather than HFX*pi"),
        carriers=(("bl_pbl_physics", (1,)),),
    ),
    Correction(
        finding="FQ3",
        keys=("mynn_sfclay_psih_zolzt",),
        summary=(
            "the MYNN surface layer's 2 m / 10 m heat profile is integrated "
            "from zt/L, as its log term is"),
        carriers=(("sf_sfclay_physics", (5,)),),
    ),
    Correction(
        finding="FQ4",
        keys=("noah_smc_floor_booking",),
        summary=(
            "Noah's 0.02 soil-moisture floor takes the water it adds from "
            "the layer below, or RUNOFF3"),
        carriers=(("sf_surface_physics", (2,)),),
    ),
    Correction(
        finding="FQ5",
        keys=("thompson_rain_snow_closure",),
        summary=(
            "Thompson's rain-snow collection below 0 C makes graupel only "
            "from what rain and snow lose after their limiters (floored at "
            "zero)"),
        carriers=(("mp_physics", (8, 28, 38)),),
    ),
    Correction(
        finding="FQ6",
        keys=("rrtmg_lw_model_top",),
        summary=(
            "WRF's RRTMG longwave keeps the model-top interface and top "
            "layer temperatures when it matches the standard profile above "
            "the model top"),
        carriers=(("ra_lw_physics", (4,)),),
    ),
    Correction(
        finding="FQ7",
        keys=("thompson_lamc_updated_rc",),
        summary=(
            "Thompson's cloud-water mass/number balance forms the cloud "
            "slope from the updated cloud mass, not the entry mass"),
        carriers=(("mp_physics", THOMPSON_CLOUD_BALANCE_MP),),
    ),
    Correction(
        finding="FQ8",
        keys=("noah_land_ice_rain_runoff",),
        summary=(
            "Noah books the liquid rain that falls on land ice as surface "
            "runoff, where WRF drops it"),
        carriers=(("sf_surface_physics", (2,)),),
    ),
    Correction(
        finding="FQ9",
        keys=("noah_snow_series_conductivity",),
        summary=(
            "Noah blends the series snow-soil conductivity into the soil "
            "heat flux, where WRF computes it and uses the arithmetic mean"),
        carriers=(("sf_surface_physics", (2,)),),
    ),
    Correction(
        finding="FQ10",
        keys=("mynn_sfclay_q2_land_cap",),
        summary=(
            "the MYNN surface layer caps its 2 m mixing ratio at 1.05 times "
            "the lowest level over land only, as the surface driver does, "
            "not over water"),
        carriers=(("sf_sfclay_physics", (5,)),),
    ),
    Correction(
        finding="FQ11",
        keys=("kf_capped_downdraft_rain_floor",),
        summary=(
            "Kain-Fritsch, KF-CuP and MSKF floor the capped downdraft's "
            "precipitation flux at zero, so convective rain is never a few "
            "ulp negative"),
        carriers=(("cu_physics", (1, 10, 11)),),
    ),
    Correction(
        finding="FQ12",
        keys=("diff_metrics_seam_slope",),
        summary=(
            "the diffusion metrics take the true terrain slope at a periodic "
            "axis's seam on the top w level, where WRF keeps a cold zero"),
        carriers=(("diff_opt", (1, 2)),),
    ),
    Correction(
        finding="FQ13",
        keys=("pd_adv_west_courant",),
        summary=(
            "the positive-definite transport's west face of a bounded x axis "
            "forms its Courant number in every other face's order, "
            "ru*dt/dx/mu, not WRF's (ru/mu)*dt/dx"),
        carriers=(("moist_adv_opt", (1,)),),
    ),
    Correction(
        finding="FQ16",
        keys=("eps_deng_w_factor",),
        summary=(
            "WRF-Solar EPS's Deng hook perturbs w with pert_deng_w on the way "
            "in, as it divides on the way out, not with the theta factor "
            "pert_deng_t"),
        carriers=(("shcu_physics", (5,)),),
    ),
    Correction(
        finding="FQ17",
        keys=("rhs_ph_specified_x_fourth",),
        summary=(
            "rhs_ph on a specified or nested domain gives x mass columns 2 "
            "and nx-3 the fourth-order geopotential advection y's rows get, "
            "where WRF gives them none"),
        carriers=(("h_sca_adv_order", (5, 6)),),
    ),
    Correction(
        finding="FQ18",
        keys=("afwa_ptype_cloud_top_intent",),
        summary=(
            "AFWA precipitation type takes the cloud top at the first moist "
            "level from the top (rh > 80 and not already saturated), where "
            "WRF's .and./.eqv. precedence re-takes it at every level that is "
            "not a saturated continuation"),
        carriers=(("afwa_ptype_opt", (1,)),),
    ),
    Correction(
        finding="FQ19",
        keys=("rrtm_lw_cold_cloud_ice",),
        summary=(
            "RRTM longwave radiates a scheme's cold cloud (WSM3, Eta "
            "Ferrier: no F_QI) as the ice its re-phasing branch meant, where "
            "WRF overwrites that ice with the zero dummy QI3D and radiates "
            "no cold cloud at all"),
        carriers=(("ra_lw_physics", (1,)),),
    ),
    Correction(
        finding="FQ20",
        keys=("diff_6th_rate_per_second",),
        summary=(
            "the sixth-order filter's factor is composed over WRF's step "
            "guideline (6 s per km), holding its damping per second fixed, "
            "where WRF's per-step fraction damps as 1/dt"),
        carriers=(("diff_6th_opt", (1, 2)),),
    ),
    Correction(
        finding="FQ21",
        keys=("wdm7_rain_fall_conserves_water",),
        summary=(
            "WDM7's rain fall hands each level the rain the level above gave "
            "up, where WRF 4.8.1 caps it by what that level still holds and "
            "loses the rest"),
        carriers=(("mp_physics", (26,)),),
    ),
    Correction(
        finding="FQ22",
        keys=("nest_keeps_parent_ice",),
        summary=(
            "a two-way Kessler nest leaves its Thompson parent's ice alone, "
            "and a WSM5 nest its parent's graupel and hail, with the "
            "parent's microphysics held on the columns it feeds back, where "
            "the zero of a species it lacks was written over the parent's"),
        carriers=(("mp_physics", (1, 4)),),
    ),
    Correction(
        finding="FQ23",
        keys=("bioemi_ket_added_once",),
        summary=(
            "WRF-Chem's simple Guenther biogenics add RADM2's ket flux once, "
            "where WRF's add_biogenics adds it in its common block and again "
            "in its CRIMECH block"),
        carriers=(("bio_emiss_opt", (1,)),),
    ),
    Correction(
        finding="FQ26",
        keys=("thompson_warm_rime_to_rain",),
        summary=(
            "Thompson's snow and graupel collecting cloud water at or above "
            "0 C send it to rain, as WRF's dt > 120 s branch does, instead "
            "of frozen mass that then melts with Lf cooling it never "
            "released; RCON's own twin charges that rime its heat of "
            "fusion instead"),
        carriers=(("mp_physics", (8, 28, 29, 38)),),
    ),
    Correction(
        finding="FQ27",
        keys=("kf_convective_snow_ratio",),
        summary=(
            "Kain-Fritsch's frozen convective precipitation reaches Noah as "
            "snow: the snow ratio Noah reads is the frozen share of RAINBL, "
            "KF's own share (0 where its downdraft melts it) weighted by its "
            "rain, where WRF types all of RAINBL with the microphysics' "
            "ratio"),
        carriers=(("cu_physics", (1, 10, 11)),),
    ),
    Correction(
        finding="FQ28",
        keys=("noahmp_dvic_defined_start",),
        summary=(
            "Noah-MP's dynamic VIC runoff (opt_run = 8) starts the depth it "
            "hands its first saturation-excess call at MIN(I_MAX - I_0, DP), "
            "the value the sibling branch sets, where WRF reads an unassigned "
            "local there and the port a quiet NaN"),
        carriers=(("sf_surface_physics", (4,)),),
    ),
    Correction(
        finding="FQ29",
        keys=("noahmp_dvic_capacity_base_floor",),
        summary=(
            "Noah-MP's dynamic VIC runoff (opt_run = 8) floors its iteration-3 "
            "infiltration-curve base at 0, the routine's own other branch, "
            "where WRF raises a negative base to BB+1 and the column's surface "
            "runoff turns NaN"),
        carriers=(("sf_surface_physics", (4,)),),
    ),
    Correction(
        finding="FQ31",
        keys=("noahmp_dvic_i0_moisture_floor",),
        summary=(
            "Noah-MP's dynamic VIC runoff (opt_run = 8) floors the top-layer "
            "moisture its infiltration capacity I_0 is computed from at 0, the "
            "floor the routine sets after infiltrating, where WRF raises a "
            "negative relative moisture to a fractional power and the column's "
            "runoff turns NaN"),
        carriers=(("sf_surface_physics", (4,)),),
    ),
    Correction(
        finding="FQ33",
        keys=("gf_thin_layer_downdraft",),
        summary=(
            "Grell-Freitas scales the downdraft's profile with a constant "
            "that does not overflow where WRF's gamma function does and "
            "returns NaN tendencies on thin layers"),
        carriers=(("cu_physics", (3,)),),
    ),
    Correction(
        finding="FQ24",
        keys=("temf_calm_exchange_floor",),
        summary=(
            "the TEMF surface layer's exchange coefficients take the "
            "velocity scale with its 0.01 m/s floor, where WRF floors only "
            "the carried value and still air gives zero coefficients and "
            "NaN over land"),
        carriers=(("sf_sfclay_physics", (10,)),),
    ),
    Correction(
        finding="FQ25",
        keys=("morrison_aero_vapour_limit",),
        summary=(
            "aerosol-aware Morrison scales ice nucleation and deposition "
            "to the vapour a cell holds where they would take more, where "
            "WRF leaves vapour negative in very cold air"),
        carriers=(("mp_physics", (40,)),),
    ),
    Correction(
        finding="FQ32",
        keys=("eclipse_dims_every_shortwave",),
        summary=(
            "an eclipse dims CAM, FLG, RRTMG-K and GFDL Eta shortwave by the "
            "transmission 1 - obscur after the call, where WRF's radiation "
            "driver hands those schemes no obscuration and they radiate the "
            "full sun under the shadow"),
        carriers=(("ra_sw_physics", ECLIPSE_UNHOOKED_SW),),
    ),
    Correction(
        finding="FQ44",
        keys=("shinhong_bep_rural_drag",),
        summary=(
            "Shin-Hong under BEP/BEP+BEM removes the whole of its own "
            "first-level drag, so the surface drag enters once, through the "
            "BEP couple's a_u/a_v, which already hold the rural share; WRF "
            "4.8's bl_shinhong.F90 removes only the urban share and applies "
            "the rural drag twice on every column that is not wholly urban"),
        carriers=(("bl_pbl_physics", (11,)),),
    ),
    Correction(
        finding="MY2",
        keys=("mynn_column_mass",),
        summary=(
            "MYNN transport that keeps the column's water: GSD MYNN 4.1's "
            "diffusion and plume fluxes of TKE, heat, water and momentum "
            "carry the air density, with no exchange into the top layer the "
            "solve never updates; WRF 4.7.1's and 4.8.0's water returns to "
            "mixing ratio with the dry-air factor the solve conserves"),
        # GSD 4.1 and the two generated WRF generations (CARRIER_GENERATIONS).
        carriers=(("bl_pbl_physics", (5,)),),
    ),
    Correction(
        finding="MY3",
        keys=("mynn_fill_heat_once",),
        summary=(
            "MYNN moisture repair heats its layer once: theta is built from "
            "the mixed thl and condensate before the repair, which adds the "
            "latent heat of its own cloud-water, ice or snow fill, as "
            "NCAR/MYNN-EDMF e4476911 (v6.1.0) does, instead of after it, "
            "where the heat of a cloud-water or ice fill was in both thl and "
            "the filled condensate"),
        # Every MYNN generation (CARRIER_GENERATIONS); the key is compiled
        # into wrf_461 and gsd_41 (KEY_UNREAD names the other two).
        carriers=(("bl_pbl_physics", (5,)),),
    ),
    Correction(
        finding="GF1",
        keys=("gf_closed_column",),
        summary=(
            "Grell-Freitas closes its column: the heat that froze the "
            "convection's ice is given to the air, as the heat that melts it "
            "is taken; no heat is made from wind energy the wind keeps; the "
            "older scheme's evaporated rain is taken from the rain, not "
            "added; each model layer receives what the scheme booked for it; "
            "Grell-Devenyi and Grell 3D weigh each layer with its own air, not the layer "
            "below's, and their downdraft and rain take what they carry"),
        # Both generations of cu_physics = 3 (cu_gf_version), Grell 3D and Grell-Devenyi.
        carriers=(("cu_physics", (3, 5, 93)),),
    ),
    Correction(
        finding="TK1",
        keys=("tiedtke_closed_budget",),
        summary=(
            "The original Tiedtke rains what it takes from the column: a "
            "downdraft evaporates no more rain than there is, rain and snow "
            "that run out are supplied by each other with the heat of "
            "fusion, and cloud water lifted through the freezing level "
            "warms the layer it freezes in instead of cooling it"),
        # New Tiedtke (16) is another code (module_cu_ntiedtke.F) and closes.
        carriers=(("cu_physics", (6,)),),
    ),
    Correction(
        finding="KF2",
        keys=("kf_closed_heat",),
        summary=(
            "The Kain-Fritsch schemes keep the heat of their column: what the "
            "melting of their snow and the mixing of their downdraft lose or "
            "make goes into the air the downdraft leaves behind"),
        carriers=(("cu_physics", CUMULUS_HOLD_SCHEMES),),
    ),
    Correction(
        finding="SA1",
        keys=("sas_closed_budget", "nscv_closed_budget"),
        summary=(
            "The Arakawa-Schubert schemes and NCEP's shallow convection keep "
            "the water and heat of their column: the air a plume gives up "
            "takes its condensate along, a downdraft evaporates with its own "
            "layer's mass flux, and ice left in the air brings the heat that "
            "froze it"),
        carriers=(("cu_physics", SAS_CUMULUS_SCHEMES),
                  ("shcu_physics", (4,))),
    ),
    Correction(
        finding="UW1",
        keys=("uwshcu_surface_rain",),
        summary=(
            "UW shallow convection's rain reaches the ground whole: WRF "
            "divides its rate by the time step a second time"),
        carriers=(("shcu_physics", (2,)),),
    ),
)


def _thompson_repaired(values: Mapping) -> bool:
    """RCON and WRF 4.4's Thompson take the repair in every process that is not strict; the others with the
    closed limiter's text (woof.core.thompson_closed)."""
    version = values.get("thompson_version")
    if version == "wrf_39_noaa":        # the fork's own column has neither repair
        return False
    if _selector_value(values, "mp_physics") == 29 or version == "wrf_44":
        return _not_strict(values)
    from woof.core import micro_w30, thompson_closed
    return thompson_closed.enabled() or micro_w30.enabled()


def matched_text() -> bool:
    """Whether this process compiles the reference's own words: strict numerics, or a run that named
    ``physics.mode = 'exact'`` (:func:`exact_run`, woof.physics_repairs), which leaves every correction out whether or
    not it has a key."""
    from woof.numerics import strict_promised
    from woof.physics_repairs import process_mode
    # physics_repairs.repairs_on, asked without fixing the numerics mode.
    return process_mode() == "exact" or strict_promised()


def _not_strict(values: Mapping) -> bool:
    return not matched_text()


def _plume_buoyancy(values: Mapping) -> bool:
    """WOOF_MYNN_W30=1 (experimental) replaces the statement in the 4.6.1 and gsd_41 texts by one that never had the fault."""
    from woof.core import mynn_w30
    return _not_strict(values) and not (mynn_w30.enabled() and values.get("bl_mynn_version") != "wrf_471")


#: Corrections that are part of the compiled text and have no key: the row,
#: the other selections a configuration needs to reach the statement (a value,
#: or any of several), and whether this process compiles it repaired.  TEMPO (900) has WB14 in its own
#: headers; its closed limiter always held the cloud fall.
TEXT_CORRECTIONS: tuple[tuple[Correction, tuple[tuple[str, object], ...], object], ...] = (
    (Correction(
        finding="WB14", keys=(),
        summary=(
            "Thompson snow and graupel melt by the vapour density of the air "
            "around them, not its mixing ratio"),
        carriers=(("mp_physics", (8, 28, 29, 38)),)), (), _thompson_repaired),
    (Correction(
        finding="WB15", keys=(),
        summary=(
            "Thompson cloud water falls no further than its layer in one "
            "step, so a thin fog hands on no more water than it holds"),
        carriers=(("mp_physics", (8, 28, 29, 38)),)), (), _thompson_repaired),
    (Correction(
        finding="MY7", keys=(),
        summary=(
            "WRF 4.8.0's MYNN gives the cloud in its plumes and downdrafts "
            "the temperature exner * theta"),
        carriers=(("bl_pbl_physics", (5,)),)), (("bl_mynn_version", "wrf_480"),), _not_strict),
    (Correction(
        finding="MY8", keys=(),
        summary=(
            "WRF 4.8.0's MYNN leaves the water-friendly aerosol over the sea "
            "at what the wind brought, as it does over land"),
        carriers=(("bl_pbl_physics", (5,)),)),
     (("bl_mynn_version", "wrf_480"), ("bl_mynn_mixaerosols", 1)), _not_strict),
    (Correction(
        finding="MY10", keys=(),
        summary=(
            "MYNN before WRF 4.8.0 weighs the cloud of its plumes with their "
            "potential temperature, thl + Lv/(cp*exner)*qc"),
        carriers=(("bl_pbl_physics", (5,)),)),
     (("bl_mynn_version", (None, "wrf_461", "gsd_41", "wrf_471")),), _plume_buoyancy),
)


def text_corrections(cfg) -> list[str]:
    """The findings of :data:`TEXT_CORRECTIONS` whose repaired statement this configuration's schemes run here."""
    names = ("mp_physics", "bl_pbl_physics", "thompson_version", "bl_mynn_version", "bl_mynn_mixaerosols")
    values = {n: cfg[n] for n in names if n in cfg} if isinstance(cfg, Mapping) else {
        n: getattr(cfg, n) for n in names if hasattr(cfg, n)}
    return [c.finding for c, also, repaired in TEXT_CORRECTIONS
            if any(_selector_value(values, selector) in schemes for selector, schemes in c.carriers)
            and all(values.get(n) in (v if isinstance(v, tuple) else (v,)) for n, v in also) and repaired(values)]


#: Finding -> ``(selector, absent value, values)``: a carrier that is a
#: scheme generation, not a scheme number.  The finding is carried only when
#: the run's generation selector is one of ``values`` (an absent selector
#: reads as ``absent value``, its RunConfig default, since the checkpoint
#: echo drops it there).
CARRIER_GENERATIONS: Mapping[str, tuple[str, str, tuple[str, ...]]] = {
    # MY1: wrf_461 (kernels/mynn_pbl.cu), wrf_471 and wrf_480
    # (data/mynn471, data/mynn480 model.cu) all hold the limiter;
    # gsd_41 adds dtz*flqv with its sign (kernels/mynn_pbl.cu MYNN_GSD41).
    "MY1": ("bl_mynn_version", "wrf_461", ("wrf_461", "wrf_471", "wrf_480")),
    # FQ3: the gsl_wrf39 surface layer integrates from z0/L throughout.
    "FQ3": ("mynn_sfclay_variant", "wrf_461", ("wrf_461",)),
    # FQ10: the gsl_wrf39 surface layer is another source.
    "FQ10": ("mynn_sfclay_variant", "wrf_461", ("wrf_461",)),
    # FQ1: WRF 4.6.1's Grell-Freitas; GFL books the evaporation itself.
    "FQ1": ("cu_gf_version", "wrf_461", ("wrf_461",)),
    # FQ6: only the legacy RRTMG longwave (rrtmg_legacy_prep) holds the
    # profile match; RTE+RRTMGP is another implementation.
    "FQ6": ("ra_rrtmg_variant", "rte-rrtmgp", ("rrtmg_legacy",)),
    # MY2: gsd_41's transport has no air density; wrf_471's and wrf_480's
    # wrapper does not close.  wrf_461's does.
    "MY2": ("bl_mynn_version", "wrf_461", ("gsd_41", "wrf_471", "wrf_480")),
    # MY3: wrf_461 and gsd_41 (its default cloud-tendency form) and wrf_471
    # repair into thl and rebuild theta after; wrf_480 rebuilds it from the
    # pre-mixing cloud.
    "MY3": ("bl_mynn_version", "wrf_461", ("wrf_461", "gsd_41", "wrf_471", "wrf_480")),
}

#: Key -> ``(selector, absent value, values)``: a key read only under one
#: scheme generation as well as under its :data:`KEY_SCOPE` scheme.
KEY_GENERATIONS: Mapping[str, tuple[str, str, tuple[str, ...]]] = {
    # The v6.1 fixes are marked edits of the wrf_461 unit; the other
    # generations are other sources and never read the key.
    "mynn_fixes_v61": ("bl_mynn_version", "wrf_461", ("wrf_461",)),
    "mynn_sfclay_psih_zolzt": ("mynn_sfclay_variant", "wrf_461", ("wrf_461",)),
    "rrtmg_lw_model_top": ("ra_rrtmg_variant", "rte-rrtmgp", ("rrtmg_legacy",)),
    "mynn_sfclay_q2_land_cap": ("mynn_sfclay_variant", "wrf_461", ("wrf_461",)),
    "mynn_column_mass": ("bl_mynn_version", "wrf_461", ("gsd_41", "wrf_471", "wrf_480")),
    "wdm7_rain_fall_conserves_water": ("wdm7_version", "wrf_461", ("wrf_481",)),
    "gf_deep_rain_evaporation_booking": ("cu_gf_version", "wrf_461", ("wrf_461",)),
    "gf_thin_layer_downdraft": ("cu_gf_version", "wrf_461", ("gfl_873b414",)),
}

#: Key -> ``(selector, values)``: the scheme selection under which the key is
#: read at all.  Outside it the key reaches nothing, so the checkpoint echo
#: and the configuration digest drop it (woof/io/restart.py) and a run whose
#: schemes never read it echoes and digests as it did before the key.
KEY_SCOPE: Mapping[str, tuple[str, tuple[int, ...]]] = {
    "ntiedtke_dry_mass_coupling": ("cu_physics", (16,)),
    "cumulus_dry_mass_coupling": (
        "cu_physics", (*CUMULUS_DRY_MASS_POWER, *CUMULUS_VAPOUR_DRY_MASS_POWER,
                       *TIEDTKE_DRY_MASS_SCHEMES, *SAS_CUMULUS_SCHEMES)),
    "shallow_dry_mass_coupling": ("shcu_physics", SHALLOW_DRY_MASS_SCHEMES),
    "cumulus_rain_ends_with_hold": ("cu_physics", CUMULUS_HOLD_SCHEMES),
    "wsm6_conservative_surface": ("mp_physics", (6,)),
    "wdm6_conservative_surface": ("mp_physics", (16,)),
    "wsm3_conservative_surface": ("mp_physics", (3,)),
    "wsm5_conservative_surface": ("mp_physics", (4,)),
    "wsm7_conservative_surface": ("mp_physics", (24,)),
    # Classic (8), aerosol-aware (28), and graupel-hail (38) Thompson
    # all book settled cloud. Scope must include every writer so restart
    # allocates and restores the carried total before the first step.
    "thompson_cloud_surface_booking": ("mp_physics", (8, 28, 38)),
    # HN1: the schemes whose number moments the handover closure writes.
    "hydrometeor_handover_numbers": (
        "mp_physics", (8, 10, 11, 28, 38, 40, 50, 51, 52, 53, 55, 900)),
    # SN1: VEGE_FLUX/BARE_FLUX (and GECROS's VEGE_FLUX) of Noah-MP.
    "noahmp_melt_reset_esat": ("sf_surface_physics", (4,)),
    # MY1: the MYNN PBL, at the wrf_461 generation (KEY_GENERATIONS).  The
    # surface-layer part (S1) runs only beside it.
    "mynn_fixes_v61": ("bl_pbl_physics", (5,)),
    # ML1: the two mixing-length kernels of the wrf_461/gsd_41 MYNN unit.
    "mynn_boulac_down_sign": ("bl_pbl_physics", (5,)),
    # ML1's second key: the BouLac (8) and k-epsilon (17) length kernels.
    "pbl_boulac_down_sign": ("bl_pbl_physics", (8, 17)),
    # FQ44: Shin-Hong's BEP arm (KEY_READ_WHEN: BEP/BEM on, a 4.8 generation).
    "shinhong_bep_rural_drag": ("bl_pbl_physics", (11,)),
    # FQ1-FQ13, the fork's quirk ledger (woof.quirk_corrections).
    "gf_deep_rain_evaporation_booking": ("cu_physics", (3,)),
    "ysu_surface_heat_exner": ("bl_pbl_physics", (1,)),
    "mynn_sfclay_psih_zolzt": ("sf_sfclay_physics", (5,)),
    "noah_smc_floor_booking": ("sf_surface_physics", (2,)),
    "thompson_rain_snow_closure": ("mp_physics", (8, 28, 38)),
    # FQ6: the longwave scheme (the aggregate ra_physics resolves to it,
    # _selector_int), at the legacy variant (KEY_GENERATIONS).
    "rrtmg_lw_model_top": ("ra_lw_physics", (4,)),
    # FQ7: the aerosol-aware Thompson, whose cloud number leaves the call.
    "thompson_lamc_updated_rc": ("mp_physics", THOMPSON_CLOUD_BALANCE_MP),
    # FQ8: Noah's glacial arm (sf_surface_physics = 2, land-ice points).
    "noah_land_ice_rain_runoff": ("sf_surface_physics", (2,)),
    # FQ9: Noah's land SFLX under snow (sf_surface_physics = 2).
    "noah_snow_series_conductivity": ("sf_surface_physics", (2,)),
    # FQ10: the MYNN surface layer, at wrf_461 (KEY_GENERATIONS), as FQ3.
    "mynn_sfclay_q2_land_cap": ("sf_sfclay_physics", (5,)),
    # FQ11: KF-eta (kf.cu), KF-CuP (kfcup.cu) and MSKF (mskf.cu); the old
    # KF (99) has no capped-downdraft subtraction.
    "kf_capped_downdraft_rain_floor": ("cu_physics", (1, 10, 11)),
    # FQ12: compute_diff_metrics runs under either diffusion option.
    "diff_metrics_seam_slope": ("diff_opt", (1, 2)),
    # FQ13: advect_scalar_pd, the positive-definite moisture transport.
    "pd_adv_west_courant": ("moist_adv_opt", (1,)),
    # FQ16: WRF-Solar EPS's Deng hook (read under pert_deng, KEY_READ_WHEN).
    "eps_deng_w_factor": ("shcu_physics", (5,)),
    # FQ17: rhs_ph's sixth-order branch (read on a forced domain,
    # KEY_READ_WHEN).
    "rhs_ph_specified_x_fourth": ("h_sca_adv_order", (5, 6)),
    # FQ18: AFWA's precipitation type (afwa_ptype_opt = 1).
    "afwa_ptype_cloud_top_intent": ("afwa_ptype_opt", (1,)),
    # FQ19: RRTM longwave (ra_lw_physics = 1); inert for a scheme with ice.
    "rrtm_lw_cold_cloud_ice": ("ra_lw_physics", (1,)),
    # FQ20: the sixth-order filter (diff_6th_opt = 1 or 2).
    "diff_6th_rate_per_second": ("diff_6th_opt", (1, 2)),
    # FQ21: WDM7, at wrf_481 (KEY_GENERATIONS).
    "wdm7_rain_fall_conserves_water": ("mp_physics", (26,)),
    # FQ22: a Kessler or WSM5 nest (KEY_READ_WHEN); inert unless the nest
    # feeds back to a parent whose ice it cannot hold.
    "nest_keeps_parent_ice": ("mp_physics", (1, 4)),
    # FQ23: the simple Guenther biogenics (bio_emiss_opt = 1, RADM2 sets).
    "bioemi_ket_added_once": ("bio_emiss_opt", (1,)),
    # FQ26: the Thompson schemes FQ5 corrects (classic, aerosol, hail), and
    # RCON, where the key switches RCON's own twin repair (woof.core.rcon).
    "thompson_warm_rime_to_rain": ("mp_physics", (8, 28, 29, 38)),
    # FQ27: the KF family, under Noah (KEY_READ_WHEN).
    "kf_convective_snow_ratio": ("cu_physics", (1, 10, 11)),
    # FQ28: Noah-MP's DYNAMIC_VIC (read under opt_run = 8, KEY_READ_WHEN).
    "noahmp_dvic_defined_start": ("sf_surface_physics", (4,)),
    # FQ29: Noah-MP's RR2, likewise.
    "noahmp_dvic_capacity_base_floor": ("sf_surface_physics", (4,)),
    # FQ31: Noah-MP's DYNAMIC_VIC I_0, likewise.
    "noahmp_dvic_i0_moisture_floor": ("sf_surface_physics", (4,)),
    # FQ33: Grell-Freitas' thin-layer downdraft.
    "gf_thin_layer_downdraft": ("cu_physics", (3,)),
    # FQ24: TEMF's calm-air exchange floor.
    "temf_calm_exchange_floor": ("sf_sfclay_physics", (10,)),
    # FQ25: Aerosol-aware Morrison's vapour limit.
    "morrison_aero_vapour_limit": ("mp_physics", (40,)),
    # FQ32: the shortwave schemes WRF hands no obscur (read under
    # ra_sw_eclipse = 1, KEY_READ_WHEN).
    "eclipse_dims_every_shortwave": ("ra_sw_physics", ECLIPSE_UNHOOKED_SW),
    # MY2: the MYNN PBL, off wrf_461 (KEY_GENERATIONS).
    "mynn_column_mass": ("bl_pbl_physics", (5,)),
    # MY3: the tendency kernel of the wrf_461/gsd_41 MYNN unit.
    "mynn_fill_heat_once": ("bl_pbl_physics", (5,)),
    # GF1: the Grell adapters (woof/core/gfl.py, woof/core/gf.py, woof/core/g3.py).
    "gf_closed_column": ("cu_physics", (3, 5, 93)),
    # TK1: the original Tiedtke's column kernel.
    "tiedtke_closed_budget": ("cu_physics", (6,)),
    # KF2: the column kernels of the four Kain-Fritsch schemes.
    "kf_closed_heat": ("cu_physics", CUMULUS_HOLD_SCHEMES),
    # SA1: the Arakawa-Schubert kernels, and the shallow one's.
    "sas_closed_budget": ("cu_physics", SAS_CUMULUS_SCHEMES),
    "nscv_closed_budget": ("shcu_physics", (4,)),
    # UW1: the rain UW shallow convection leaves at the ground.
    "uwshcu_surface_rain": ("shcu_physics", (2,)),
}

#: A launch setting, not a RunConfig field, that :data:`KEY_UNREAD` reads
#: as a selector: whether this process couples WRF-Hydro
#: (woof.wrf_hydro_route.configured).  It is stated only in the values
#: :func:`launch_values` builds (what ran: run_reads, :func:`uncorrected`);
#: identities and echoes read the configuration alone.
WRF_HYDRO_SELECTOR = "wrf_hydro_coupled"

#: Another launch setting: whether the process runs the reference's own words
#: (:func:`matched_text`), where Grell-Freitas publishes what WRF does.
MATCHED_SELECTOR = "matched_text"

#: Key -> ``(selector, values)``: selections inside :data:`KEY_SCOPE` under
#: which the key is still not read, because that code path has no build of
#: the correction.  A finding whose carrier runs there is listed as
#: uncorrected, never as applied.
KEY_UNREAD: Mapping[str, tuple[str, tuple[object, ...]]] = {
    "mynn_boulac_down_sign": ("bl_mynn_version", ("wrf_471", "wrf_480")),
    # With BEP/BEM, WRF's YSU takes its surface heat from the urban sources
    # (bepswitch = 1), so the HFX/pi(1) correction would reach only the PBL
    # diagnosis: the key is not read there.
    "ysu_surface_heat_exner": ("sf_urban_physics", (2, 3)),
    # A WRF-Hydro coupling does not carry Noah's floor booking (its
    # drainage may go negative): woof.core.physics keeps FQ4 off there, so
    # the receipt lists the finding as uncorrected and the echo does not
    # bind the key.
    "noah_smc_floor_booking": (WRF_HYDRO_SELECTOR, (True,)),
    "mynn_fill_heat_once": ("bl_mynn_version", ("wrf_471", "wrf_480")),
    # Strict numerics keeps WRF's column (woof.core.gf_closed_column.closes_column).
    "gf_closed_column": (MATCHED_SELECTOR, (True,)),
}


#: Key -> ``(selector, absent value, values)``: reference generations whose
#: own arithmetic already is the key's correction, because WRF fixed the
#: defect upstream.  Under them the key is not read (exact and correct mode
#: compile the same fixed form, the reference's own), the key's schemes do
#: not carry the finding (:func:`uncorrected`), and the key leaves the echo.
#: An absent selector is the older generation: a header written before the
#: selector ran it.
KEY_FIXED_UPSTREAM: Mapping[str, tuple[str, str, tuple[str, ...]]] = {
    # ML1's second key: WRF 4.8.1 (wrf-model/WRF PR 2431) fixed the BouLac
    # (8) and k-epsilon (17) downward length sign.  MYNN's copy is not fixed
    # in 4.8.1, so mynn_boulac_down_sign has no row.
    "pbl_boulac_down_sign": ("boulac_generation", "wrf_471", ("wrf_481",)),
}


def fixed_upstream(key: str, values: Mapping) -> bool:
    """Does the reference generation selected in ``values`` already carry
    correction ``key``'s arithmetic (:data:`KEY_FIXED_UPSTREAM`)?"""
    rule = KEY_FIXED_UPSTREAM.get(key)
    return rule is not None and _generation_matches(rule, values)


#: Launch settings, not RunConfig fields, that :data:`UPSTREAM_TWINS` reads
#: (stated by :func:`launch_values` alone, as :data:`WRF_HYDRO_SELECTOR` is):
#: whether woof.core.pbl_budget corrects the land heat flux of this launch,
#: and whether its Thompson runs the closed limiter.
LAND_HEAT_SELECTOR = "pbl_land_heat_closed"
THOMPSON_CLOSED_SELECTOR = "thompson_limiter_closed"

#: Key -> ``(selector, value, what acts instead)``: another repair of the
#: same fault.  Where it acts the key is not read and the finding is
#: repaired, so it is neither applied twice nor listed as uncorrected.
#: The keys stay readable: files and checkpoints written before the twin
#: existed name them (:func:`replaced_key_notices`).
UPSTREAM_TWINS: Mapping[str, tuple[str, object, str]] = {
    # Both take the evaporated rain off the deep rain in the same statement
    # of kernels/gf.cu; gfl_873b414 never had the fault.
    "gf_deep_rain_evaporation_booking": (
        "gf_closed_column", True, "gf_closed_column (GF1)"),
    # HFX/pi_s on land whose scheme gives up W/m2.  Over water and RUC land
    # HFX already is a flux of potential temperature.
    "ysu_surface_heat_exner": (
        LAND_HEAT_SELECTOR, True, "the land heat flux correction (WOOF_PBL_LAND_HEAT)"),
    # One bound for each process's mass and number, and the heat of the warm
    # rime.  The WRF 3.9 fork's column (thompson_version = "wrf_39_noaa") has
    # no closed form: there both keys are read.
    "thompson_rain_snow_closure": (
        THOMPSON_CLOSED_SELECTOR, True, "Thompson's closed limiter (WOOF_THOMPSON_CLOSED)"),
    "thompson_warm_rime_to_rain": (
        THOMPSON_CLOSED_SELECTOR, True, "Thompson's closed limiter (WOOF_THOMPSON_CLOSED)"),
}


def replaced_by(key: str, values: Mapping) -> str | None:
    """What repairs correction ``key``'s fault instead of it under
    ``values`` (:data:`UPSTREAM_TWINS`), or None."""
    twin = UPSTREAM_TWINS.get(key)
    if twin is None or values.get(twin[0]) != twin[1] or _key_unread(twin[0], values):
        return None
    return twin[2]


def _thompson_closed(values: Mapping) -> bool:
    """Does this launch's Thompson run a closed limiter?  mp_physics 28 with
    ``thompson_version = "wrf_39_noaa"`` has none, WRF 4.4's column has one in
    every process that corrects (kernels ``THOMPSON44_CLOSED_WATER``), the
    others with woof.core.thompson_closed, which WOOF_MICRO_W30 includes."""
    if _selector_value(values, "mp_physics") not in (8, 28, 38):
        return False
    version = values.get("thompson_version")
    if version == "wrf_39_noaa":
        return False
    if version == "wrf_44":
        return not matched_text()
    from woof.core import micro_w30, thompson_closed
    return thompson_closed.enabled() or micro_w30.enabled()


def _land_heat_closed(cfg) -> bool:
    """Does this launch's YSU take its heat from woof.core.pbl_budget?  Not with BEP/BEM, whose sources replace HFX."""
    view = _FieldView(cfg) if isinstance(cfg, Mapping) else cfg
    if (int(getattr(view, "bl_pbl_physics", 0) or 0) != 1
            or int(getattr(view, "sf_urban_physics", 0) or 0) in (2, 3)):
        return False
    from woof.core import pbl_budget
    return pbl_budget.land_heat_closed(view)


def replaced_key_notices(named: Mapping, cfg) -> list[str]:
    """One plain line for each key in ``named`` (the keys a user's file sets)
    that another repair stands in for in ``cfg``'s run."""
    values = launch_values(cfg)
    return [f"{key} is no longer read here: {what} repairs the same fault"
            for key in UPSTREAM_TWINS if key in named
            and (what := replaced_by(key, values)) is not None]


def _key_unread(key: str, values) -> bool:
    unread = KEY_UNREAD.get(key)
    if unread is None:
        return False
    selector, names = unread
    value = (values.get(selector) if isinstance(values, Mapping)
             else getattr(values, selector, None))
    return value in names


def _generation_matches(rule, values: Mapping) -> bool:
    selector, absent, allowed = rule
    value = values.get(selector, absent)
    return (absent if value is None else value) in allowed


#: Selectors whose absent value is not 0: an echo omits diff_opt at its
#: default 2 (woof.io.restart reads an absent diff_opt as 2), and an absent
#: moist_adv_opt is its RunConfig default 1.
_ABSENT_SELECTOR = {"diff_opt": 2, "moist_adv_opt": 1}

#: The fields :func:`_diff_metrics_seam_read` reads, beside diff_opt.
_SEAM_FIELDS = ("km_opt", "khdif", "kvdif", "bl_pbl_physics", "isfflx",
                "tke_heat_flux", "tke_drag_coefficient", "sf_sfclay_physics",
                "open_x", "open_y", "specified", "nested")


class _FieldView:
    """A mapping read as a RunConfig: an absent field is its default."""

    def __init__(self, values: Mapping):
        self._values = values

    def __getattr__(self, name):
        if name in self._values:
            return self._values[name]
        from woof.config import RunConfig
        return RunConfig.__dataclass_fields__[name].default


def _diff_metrics_seam_read(values: Mapping) -> bool:
    """FQ12 is read where the dycore builds WRF's mixing package
    (woof.config.wrf_mixing_package_active) on a periodic axis: a bounded
    axis never takes the seam slope."""
    from woof.config import wrf_mixing_package_active
    view = _FieldView(values)
    forced = bool(view.specified or view.nested)
    periodic = not (view.open_x or forced) or not (view.open_y or forced)
    return periodic and wrf_mixing_package_active(view)


def _pd_west_courant_read(values: Mapping) -> bool:
    """FQ13 is read where the PD transport meets a west boundary: a
    specified or nested domain.  A periodic x axis has no west face, and
    woof runs no PD transport on an open (radiative) axis
    (woof.core.moist: open domains take the unlimited stage plus clamp)."""
    view = _FieldView(values)
    return bool(view.specified or view.nested) and not (view.open_x or view.open_y)


def _eps_deng_read(values: Mapping) -> bool:
    """FQ16 is read where WRF-Solar EPS wraps Deng: multi_perturb = 1 with
    pert_deng."""
    view = _FieldView(values)
    try:
        return int(view.multi_perturb or 0) == 1 and bool(view.pert_deng)
    except (TypeError, ValueError):
        return True


def _rhs_ph_x_fourth_read(values: Mapping) -> bool:
    """FQ17 is read on a forced domain (specified or nested): rhs_ph's
    x pickup at ids+2 / ide-3 is skipped only there."""
    view = _FieldView(values)
    return bool(view.specified or view.nested)


def _nest_keeps_parent_ice_read(values: Mapping) -> bool:
    """FQ22 is read on a moist nest."""
    view = _FieldView(values)
    return bool(view.nested) and bool(view.moist)


def _kf_snow_ratio_read(values: Mapping) -> bool:
    """FQ27 is read where Noah types the precipitation by a snow ratio:
    sf_surface_physics = 2 (Noah, its mosaic and UA forms)."""
    view = _FieldView(values)
    try:
        return int(view.sf_surface_physics) == 2
    except (TypeError, ValueError):
        return True


def _ysu_heat_read(values: Mapping) -> bool:
    """FQ2 is read where HFX is energy.  RUC (sf_surface_physics = 3) hands it
    over already divided by the ground's Exner function."""
    try:
        return int(_FieldView(values).sf_surface_physics or 0) != 3
    except (TypeError, ValueError):
        return True


def _dvic_read(values: Mapping) -> bool:
    """FQ28, FQ29 and FQ31 are read where Noah-MP runs DYNAMIC_VIC: opt_run = 8."""
    view = _FieldView(values)
    try:
        return int(view.opt_run) == 8
    except (TypeError, ValueError):
        return True


def _eclipse_read(values: Mapping) -> bool:
    """FQ32 is read where the eclipse is on: ra_sw_eclipse = 1."""
    view = _FieldView(values)
    try:
        return int(view.ra_sw_eclipse) == 1
    except (TypeError, ValueError):
        return True


def _shinhong_bep_read(values: Mapping) -> bool:
    """FQ44 is read where Shin-Hong takes the BEP terms: sf_urban_physics 2
    or 3 (woof.config admits that only at shinhong_version "wrf_480" or
    "wrf_481"; the 4.6.1 scheme has no BEP arm)."""
    view = _FieldView(values)
    try:
        return int(view.sf_urban_physics or 0) in (2, 3)
    except (TypeError, ValueError):
        return True


#: Key -> predicate over the selection: a key read only where the predicate
#: holds, inside its :data:`KEY_SCOPE` scheme.
KEY_READ_WHEN = {"ysu_surface_heat_exner": _ysu_heat_read,
                 "nest_keeps_parent_ice": _nest_keeps_parent_ice_read,
                 "kf_convective_snow_ratio": _kf_snow_ratio_read,
                 "noahmp_dvic_defined_start": _dvic_read,
                 "noahmp_dvic_capacity_base_floor": _dvic_read,
                 "noahmp_dvic_i0_moisture_floor": _dvic_read,
                 "diff_metrics_seam_slope": _diff_metrics_seam_read,
                 "pd_adv_west_courant": _pd_west_courant_read,
                 "eps_deng_w_factor": _eps_deng_read,
                 "rhs_ph_specified_x_fourth": _rhs_ph_x_fourth_read,
                 "eclipse_dims_every_shortwave": _eclipse_read,
                 "shinhong_bep_rural_drag": _shinhong_bep_read}


def _selector_int(selector: str, values: Mapping) -> int:
    """``values[selector]`` as an int.  ``ra_lw_physics`` of -1 (or absent)
    is "not stated": the aggregate ``ra_physics`` names the longwave scheme
    (woof.config.radiation_scheme_ids)."""
    value = values.get(selector, _ABSENT_SELECTOR.get(selector, 0))
    if (selector in ("ra_lw_physics", "ra_sw_physics")
            and (value is None or value == -1)):
        value = values.get("ra_physics", 0)
    return int(value or 0)


def key_in_scope(key: str, values: Mapping) -> bool:
    """Is correction ``key`` read under the scheme selection in ``values``
    (a configuration echo or ``dataclasses.asdict`` of a RunConfig)?"""
    selector, schemes = KEY_SCOPE[key]
    try:
        if _selector_int(selector, values) not in schemes:
            return False
    except (TypeError, ValueError):
        return True
    if (_key_unread(key, values) or fixed_upstream(key, values)
            or replaced_by(key, values) is not None):
        return False
    read_when = KEY_READ_WHEN.get(key)
    if read_when is not None and not read_when(values):
        return False
    rule = KEY_GENERATIONS.get(key)
    return rule is None or _generation_matches(rule, values)


#: Every selector :func:`key_in_scope` and the carrier rules read.
SCOPE_SELECTORS: tuple[str, ...] = tuple(dict.fromkeys(
    [selector for selector, _ in KEY_SCOPE.values()]
    + [rule[0] for rule in KEY_GENERATIONS.values()]
    + [rule[0] for rule in CARRIER_GENERATIONS.values()]
    + [rule[0] for rule in KEY_FIXED_UPSTREAM.values()]
    + [selector for selector, _ in KEY_UNREAD.values()]
    + [twin[0] for twin in UPSTREAM_TWINS.values()] + ["thompson_version"]
    # the aggregate radiation selection stands for ra_lw_physics = -1
    + ["ra_physics"]
    # FQ12's, FQ13's, FQ16's, FQ17's, FQ27's, FQ28's, FQ29's, FQ31's, FQ32's and FQ44's read
    # predicates (KEY_READ_WHEN)
    + list(_SEAM_FIELDS) + ["multi_perturb", "pert_deng", "moist", "opt_run", "sf_surface_physics",
                            "ra_sw_eclipse"]))


def launch_values(cfg) -> dict:
    """:func:`_scope_values` with this launch's settings that decide what
    runs (:data:`WRF_HYDRO_SELECTOR`, :data:`MATCHED_SELECTOR`,
    :data:`LAND_HEAT_SELECTOR`, :data:`THOMPSON_CLOSED_SELECTOR`): for the questions "is the correction
    applied" (woof.quirk_corrections.run_reads) and the receipt
    (:func:`uncorrected`), never for a configuration's identity."""
    from woof.wrf_hydro_route import configured
    values = _scope_values(cfg)
    return {**values, WRF_HYDRO_SELECTOR: configured() is not None,
            MATCHED_SELECTOR: matched_text(), LAND_HEAT_SELECTOR: _land_heat_closed(cfg),
            THOMPSON_CLOSED_SELECTOR: _thompson_closed(values)}


def _scope_values(cfg) -> dict:
    """The scope selectors of a RunConfig, or of a mapping, as a mapping
    (an absent one is left out, so it reads as its absent value)."""
    if isinstance(cfg, Mapping):
        return {name: cfg[name] for name in SCOPE_SELECTORS if name in cfg}
    return {name: getattr(cfg, name) for name in SCOPE_SELECTORS
            if hasattr(cfg, name)}


#: Correction keys that change no prognostic word, only what the run books
#: (WB1 adds the CLOUDNC total; rain and the atmosphere are bit-identical).
#: They are output-only switches like woof.checkpoint_identity's
#: CONFIG_DIAGNOSTIC_FIELDS, of which they are members: a resume may change
#: them, they bind no checkpoint, digest, fingerprint or prepared cache, and
#: they leave the checkpoint echo and the public documents, so the 2.9.0
#: default moves no Thompson run's identity.  The run receipt's correct_mode
#: block still records them.
OUTPUT_ONLY_KEYS: tuple[str, ...] = ("thompson_cloud_surface_booking",)

#: Correct-mode keys whose scheme already carried the correction before the
#: key existed, by the selector values that did: a checkpoint header,
#: fingerprint or document without the key ran it ON there, and OFF under
#: every other scheme.  FQ11: kf.cu floored the capped-downdraft rain flux
#: unconditionally from d547dc8c3 and mskf.cu from 695ddf87a, while
#: kfcup.cu ran WRF's bare subtraction until the key gated all three.
KEY_ABSENT_ON: Mapping[str, tuple[str, tuple[int, ...]]] = {
    "kf_capped_downdraft_rain_floor": ("cu_physics", (1, 11)),
    # FQ32: the after-the-call eclipse transmission dimmed every shortwave
    # scheme without native dimming before the key gated these four.
    "eclipse_dims_every_shortwave": ("ra_sw_physics", ECLIPSE_UNHOOKED_SW),
}


def absent_value(key: str, values: Mapping) -> bool:
    """What a header, fingerprint or document without ``key`` ran under the
    scheme selection in ``values``: False (the matched arithmetic) except
    where :data:`KEY_ABSENT_ON` says the scheme carried the correction."""
    rule = KEY_ABSENT_ON.get(key)
    if rule is None:
        return False
    selector, schemes = rule
    try:
        return _selector_int(selector, values) in schemes
    except (TypeError, ValueError):
        return False


def key_echoes(key: str, values: Mapping) -> bool:
    """Is correction ``key`` written into a checkpoint echo, digest,
    fingerprint or experiment document?  Only where a selected scheme reads
    it and its value is not what absence means (:func:`absent_value`), so
    every record written before the key keeps its bytes."""
    if key in OUTPUT_ONLY_KEYS or not key_in_scope(key, values):
        return False
    absent = absent_value(key, values)
    return bool(values.get(key, absent)) != absent


CORRECTIONS_BY_FINDING: Mapping[str, Correction] = {
    c.finding: c for c in CORRECTIONS}
CORRECTION_KEYS: tuple[str, ...] = tuple(
    key for c in CORRECTIONS for key in c.keys)
#: Key -> the finding it belongs to.
FINDING_BY_KEY: Mapping[str, str] = {
    key: c.finding for c in CORRECTIONS for key in c.keys}


@dataclass(frozen=True)
class CorrectModeResolution:
    """The mode as one run resolved it."""

    mode: str
    skipped: tuple[str, ...]
    applied: tuple[str, ...]
    #: ``STRICT_FORCED_BY`` when a strict process forced exact; else None.
    forced_by: str | None = None
    #: The keys that are on, when read back from a configuration
    #: (:func:`resolution_of`); None means every key of every applied finding.
    keys_on: tuple[str, ...] | None = None

    @property
    def settings(self) -> dict[str, bool]:
        """RunConfig assignments for EVERY correction key: True for an
        applied finding, False otherwise.  Exact mode authors them all False,
        so the resolution is the same whatever the RunConfig defaults are."""
        return {key: c.finding in self.applied
                for c in CORRECTIONS for key in c.keys}

    def receipt(self) -> dict:
        keys_on = (self.keys_on if self.keys_on is not None else tuple(
            key for f in self.applied
            for key in CORRECTIONS_BY_FINDING[f].keys))
        receipt = {
            "schema": "gpuwm-correct-mode-v1",
            "physics.mode": self.mode,
            "physics.correct_skip": list(self.skipped),
            "applied_findings": list(self.applied),
            "keys": {key: True for key in keys_on},
        }
        if self.forced_by is not None:
            receipt["forced_by"] = self.forced_by
        return receipt


EXACT = CorrectModeResolution(mode=PHYSICS_MODE_EXACT, skipped=(), applied=())


def resolve(mode: str | None = None,
            correct_skip: Iterable[str] = (), *,
            source: str = "physics.mode") -> CorrectModeResolution:
    """Resolve ``physics.mode`` + ``physics.correct_skip``.

    ``mode=None`` is the default: correct, or exact (forced, recorded) in a
    strict process.  Refused (by name): an unknown mode, a skip list in exact
    mode (it would read as an arm that does something), an unknown finding
    id, a repeat, and a named ``correct`` in a strict process.
    """

    forced_by = None
    if mode is None:
        mode = PHYSICS_MODE_DEFAULT
        if STRICT:
            forced_by = STRICT_FORCED_BY
    if not isinstance(mode, str) or mode not in PHYSICS_MODES:
        raise ValueError(
            f"{source} = {mode!r} is not a physics mode; known modes: "
            f"{list(PHYSICS_MODES)}")
    if STRICT and mode == PHYSICS_MODE_CORRECT:
        raise ValueError(
            f"{source} = 'correct' in a strict WRF process "
            f"({STRICT_FORCED_BY}): strict mode is the 0 ULP proof of the "
            "matched arithmetic and forces physics.mode = 'exact', so a "
            "corrected run under it would carry a strict label it does not "
            "earn.  Name 'exact', or run without GPUWM_WRF_EXACT.")
    if isinstance(correct_skip, str):
        correct_skip = (correct_skip,)
    skipped: list[str] = []
    for finding in correct_skip:
        if finding in [c.finding for c, *_ in TEXT_CORRECTIONS]:
            raise ValueError(
                f"physics.correct_skip names {finding!r}, which has no key: "
                "it is part of the text every run compiles that is not "
                "strict.  GPUWM_WRF_EXACT=1 runs WRF's words"
                + ("; WOOF_THOMPSON_CLOSED=0 runs them for Thompson 8, 28 "
                   "and 38 alone" if finding in ("WB14", "WB15") else ""))
        if finding not in CORRECTIONS_BY_FINDING:
            raise ValueError(
                f"physics.correct_skip names {finding!r}, which is not a "
                "correction this engine carries; known: "
                f"{sorted(CORRECTIONS_BY_FINDING)}")
        if finding in skipped:
            raise ValueError(
                f"physics.correct_skip names {finding!r} twice")
        skipped.append(finding)
    if mode == PHYSICS_MODE_EXACT:
        if skipped:
            raise ValueError(
                "physics.correct_skip is set while physics.mode = 'exact', "
                "which applies no correction; name the skip list on a "
                "correct-mode arm")
        from woof.core import mac_native_libm
        mac_native_libm.refuse_exact_mode(mode)     # WOOF_MAC_NATIVE_LIBM=1 is not word-exact
        return (EXACT if forced_by is None else CorrectModeResolution(
            mode=PHYSICS_MODE_EXACT, skipped=(), applied=(),
            forced_by=forced_by))
    applied = tuple(c.finding for c in CORRECTIONS if c.finding not in skipped)
    return CorrectModeResolution(
        mode=mode, skipped=tuple(skipped), applied=applied)


#: What WOOF 1.2.13 added: whole findings, and keys of a finding that was there before.
FINDINGS_OF_1_2_13 = ("GF1", "TK1", "KF2", "SA1", "UW1")
KEYS_OF_1_2_13 = (
    "cumulus_dry_mass_coupling", "cumulus_rain_ends_with_hold",
    "shallow_dry_mass_coupling",
    *(key for finding in FINDINGS_OF_1_2_13
      for key in CORRECTIONS_BY_FINDING[finding].keys))


def before_1_2_13(resolution: CorrectModeResolution
                  ) -> tuple[CorrectModeResolution, dict[str, bool]]:
    """``resolution`` as a WOOF before 1.2.13 made it, and its settings: for a
    run that goes on from such a build's column checkpoint."""

    applied = tuple(finding for finding in resolution.applied
                    if finding not in FINDINGS_OF_1_2_13)
    settings = {key: on and key not in KEYS_OF_1_2_13
                for key, on in resolution.settings.items()}
    keys_on = tuple(key for key, on in settings.items() if on)
    return (replace(resolution, applied=applied, keys_on=keys_on),
            settings)


def config_before_1_2_13(cfg, named: Iterable[str] = ()):
    """``cfg`` on the defaults of a WOOF before 1.2.13, but for the settings
    ``named`` by the run.

    THE BREAKAGE THIS PREVENTS: each of these is on by default, and a selection
    that does not name them got this build's sun and corrections."""

    older = {**dict.fromkeys(KEYS_OF_1_2_13, False), "swint_opt": 0,
             "solar_generation": "wrf_480"}
    return replace(cfg, **{key: value for key, value in older.items()
                           if key not in set(named)})


def resolution_of(cfg) -> CorrectModeResolution:
    """The mode a :class:`woof.config.RunConfig` (or any object carrying
    the keys) resolves to, read back from its keys: the run receipt's record
    of what actually ran.  A finding with any key on is applied (``keys``
    in the receipt names exactly which keys were on, so a single-key arm of
    a finding that spans several schemes reads as what it is); a finding
    with every key off is skipped.  No finding applied is exact, with
    ``forced_by`` in a strict process."""

    applied: list[str] = []
    skipped: list[str] = []
    keys_on: list[str] = []
    for c in CORRECTIONS:
        on = [key for key in c.keys if getattr(cfg, key, False) is True]
        if on:
            applied.append(c.finding)
            keys_on.extend(on)
        else:
            skipped.append(c.finding)
    if not applied:
        return (CorrectModeResolution(
            mode=PHYSICS_MODE_EXACT, skipped=(), applied=(),
            forced_by=STRICT_FORCED_BY) if STRICT else EXACT)
    return CorrectModeResolution(
        mode=PHYSICS_MODE_CORRECT, skipped=tuple(skipped),
        applied=tuple(applied), keys_on=tuple(keys_on))


def _selector_value(cfg, selector: str) -> int | None:
    values = (cfg if isinstance(cfg, Mapping) else
              {name: getattr(cfg, name, _ABSENT_SELECTOR.get(name, 0))
               for name in (selector, "ra_physics")})
    try:
        return _selector_int(selector, values)
    except (TypeError, ValueError):
        return None


def uncorrected(cfg) -> list[str]:
    """Findings this configuration's schemes carry
    (:attr:`Correction.carriers`) that no key in scope for those schemes
    corrects, while the run is in correct mode and the finding is not
    skipped.

    Empty for every shipped scheme once each carrier has a key; a finding
    listed here ran its defect although the mode is correct.  An exact run,
    and a finding named in ``physics.correct_skip``, list nothing: there the
    defect is what the run asked for."""

    resolution = resolution_of(cfg)
    if resolution.mode != PHYSICS_MODE_CORRECT:
        return []
    out: list[str] = []
    values = launch_values(cfg)
    for c in CORRECTIONS:
        if c.finding in resolution.skipped:
            continue
        generation = CARRIER_GENERATIONS.get(c.finding)
        if generation is not None and not _generation_matches(generation, values):
            continue
        # A carrier whose defect is reached only under a read predicate
        # (FQ12: a periodic axis; FQ13: a bounded x axis) carries nothing
        # outside it.
        if any(key in KEY_READ_WHEN and not KEY_READ_WHEN[key](values)
               for key in c.keys):
            continue
        for selector, schemes in c.carriers:
            value = _selector_value(cfg, selector)
            if value not in schemes:
                continue
            # The scheme's reference generation carries the fix itself, or
            # another repair of the same fault acts.
            if any(KEY_SCOPE[key][0] == selector
                   and value in KEY_SCOPE[key][1]
                   and (fixed_upstream(key, values)
                        or replaced_by(key, values) is not None)
                   for key in c.keys):
                continue
            if not any(KEY_SCOPE[key][0] == selector
                       and value in KEY_SCOPE[key][1]
                       and key_in_scope(key, values) for key in c.keys):
                out.append(c.finding)
                break
    return out


def uncorrected_notice(configs: Mapping[int, object]) -> str | None:
    """One run-log line naming every correct-mode domain whose schemes carry
    a finding with no correction (:func:`uncorrected`), or None."""

    parts = []
    for grid_id, cfg in sorted(configs.items()):
        findings = uncorrected(cfg)
        if findings:
            parts.append(f"d{int(grid_id):02d} {'/'.join(findings)}")
    if not parts:
        return None
    return ("correct mode: no correction yet for " + ", ".join(parts)
            + " under the selected schemes; those findings run the matched "
            "WRF/MPAS arithmetic, and the run receipt lists them as "
            "uncorrected")


def in_effect(cfg) -> dict:
    """The corrections that reached this configuration's arithmetic or
    output: keys that are on AND read by its schemes (:data:`KEY_SCOPE`),
    with their findings.  A correct-mode run whose schemes read no key
    (no WSM3/5/6/7, WDM6, Thompson mp 8 or 28 or New Tiedtke) has none in
    effect and ran the matched arithmetic, though its mode is correct.
    The findings of :data:`TEXT_CORRECTIONS` that reached it follow."""

    selectors = {selector: getattr(cfg, selector, 0)
                 for selector, _ in KEY_SCOPE.values()}
    selectors.update({name: value for name, value in launch_values(cfg).items()
                      if name not in selectors})
    keys = [key for c in CORRECTIONS for key in c.keys
            if getattr(cfg, key, False) is True and key_in_scope(key, selectors)]
    return {"findings": [c.finding for c in CORRECTIONS
                         if any(key in keys for key in c.keys)]
            + text_corrections(cfg),
            "keys": keys}


def run_receipt(configs: Mapping[int, object]) -> dict:
    """The run receipt's ``correct_mode`` block: per domain, the mode its
    RunConfig resolved to (:func:`resolution_of`), the corrections in
    effect under its schemes (:func:`in_effect`), plus this process's
    default.  Every forecast receipt carries it, so a run says which
    arithmetic it ran rather than leaving it to the defaults of the build
    that reads it later (and a strict run says exact was forced)."""

    from woof.core import mac_native_libm, metal_cuda_libm
    native = mac_native_libm.receipt()
    cuda_libm = metal_cuda_libm.receipt()
    from woof.ocean.seaice import thickness_prior_receipt
    ice_thickness = thickness_prior_receipt()
    return {
        "schema": "gpuwm-correct-mode-run-v2",
        "default": PHYSICS_MODE_DEFAULT,
        **({"forced_by": STRICT_FORCED_BY} if STRICT else {}),
        "domains": {str(int(grid_id)): _domain_receipt(cfg)
                    for grid_id, cfg in sorted(configs.items())},
        # WOOF_MAC_NATIVE_LIBM=1 only: "not exact: native macOS libm"
        **({"mac_native_libm": native} if native is not None else {}),
        # WOOF_METAL_CUDA_LIBM=1 only: CUDA's binary64 libm words in woof.ad's units on Metal
        **({"metal_cuda_libm": cuda_libm} if cuda_libm is not None else {}),
        # WOOF_SEA_ICE_THICKNESS=hemisphere only: the hemisphere thickness prior on ocean ice
        **({"sea_ice_thickness_prior": ice_thickness} if ice_thickness is not None else {}),
    }


def _domain_receipt(cfg) -> dict:
    """One domain's block.  ``applied_findings`` names only the findings
    whose correction reached this domain's schemes (v2; v1 listed every
    finding with a key on, so a WSM5 domain read as WB1/WB4/WB5 applied),
    and ``uncorrected`` the findings its schemes carry with no correction."""

    effect = in_effect(cfg)
    block = {**resolution_of(cfg).receipt(), "in_effect": effect,
             "uncorrected": uncorrected(cfg)}
    block["applied_findings"] = [f for f in block["applied_findings"]
                                 if f in effect["findings"]]
    return block


__all__ = [
    "CARRIER_GENERATIONS", "CORRECTIONS", "CORRECTIONS_BY_FINDING",
    "CORRECTION_KEYS",
    "CORRECT_KEYS_DEFAULT", "Correction", "CorrectModeResolution", "EXACT",
    "FINDING_BY_KEY", "KEY_ABSENT_ON", "KEY_FIXED_UPSTREAM",
    "KEY_GENERATIONS", "KEY_SCOPE", "KEY_UNREAD",
    "OUTPUT_ONLY_KEYS", "PHYSICS_MODES", "SCOPE_SELECTORS",
    "PHYSICS_MODE_CORRECT",
    "PHYSICS_MODE_DEFAULT", "PHYSICS_MODE_EXACT", "STRICT",
    "STRICT_FORCED_BY", "TEXT_CORRECTIONS", "UPSTREAM_TWINS", "absent_value",
    "fixed_upstream", "in_effect", "key_echoes", "key_in_scope", "replaced_by",
    "replaced_key_notices", "resolution_of", "resolve",
    "run_receipt", "text_corrections", "uncorrected", "uncorrected_notice",
]
