# SMS-3DTKE (`km_opt=5`) on the hex mesh: design

Status: wired (opt-in). Correct mode only. A woof extension, not an
MPAS-A option.

MPAS-A v8.4.2 has no SMS-3DTKE. Its `config_les_model` offers
`3d_smagorinsky` and `prognostic_1.5_order`. On hex, `km_opt=5` is therefore
a woof extension: it is offered in correct mode (the default), labelled
non-MPAS in the receipt, the history attributes and these docs, and exact
mode keeps refusing it by name (there is no MPAS oracle to be word-exact
against).

The reference is WRF 4.8.1 `module_diffusion_em.F`, as woof's WRF route
carries it (`woof/core/km5.py`, `woof/core/kernels/km5.cu`). 4.8.1 differs
from 4.7.1 in three km_opt=5 places (change R3): the downward linear step of
`free_atmos_length` takes theta(k) - theta(izz), `nonlocal_flux` clears
GAMU/GAMV in a column that is not convective, and P_NL scales the
entrainment flux once. Hex takes 4.8.1 by default and keeps `wrf_471`
selectable through the same `gen481` switch the WRF kernels carry.

## What runs where

The closure replaces the PBL scheme (WRF refuses `km_opt=5` with
`bl_pbl_physics != 0`, `module_check_a_mundo.F`). On hex it sits where MPAS's
LES does: the resident LES frame at the RK boundary
(`woof/hex/cuda_les_v842.py`, `mpas_atm_time_integration.F:6331-6390`),
computed at RK stage 1 and held through stages 2 and 3, with
`config_pbl_scheme = off`, a compatible surface layer and TKE carried as a
transported scalar (the `prognostic_1.5_order` carrier).

| WRF routine (4.8.1) | Hex operator | Reuse |
| --- | --- | --- |
| `phy_prep`, `compute_diff_metrics` (theta, rho, u_phy/v_phy, rdzw, rdz, zx/zy, p8w/t8w) | `km5h_prep`: dry theta from theta_m and qv, dry density rho_zz*zz, the cell-reconstructed zonal/meridional wind, physical 1/dz from zgrid, surface and top theta by linear extrapolation (handed to the column kernels as t8w with p8w = P0) | new, per column |
| grid length `sqrt(dx/msftx * dy/msfty)` | equal-area cell length `sqrt(areaCell)` per cell (passed as dx = dy = 1, msft = 1/sqrt(areaCell)) | -- |
| `km5_heights_gradient`, `nonlocal_flux`, `free_atmos_length`, `meso_length_scale` | the WRF route's own kernels, unchanged, on a level-major `(nz+1, 1, nCells)` workspace | `km5.cu` verbatim |
| `cal_deform_and_div` (d11..d23 on C-grid points) | MPAS LES's cell deformation (`les_models`, least-squares `deformation_coef_*`): d11, d22, d33, d12 at cell centres on mass levels; d13, d23 at cell centres on w-planes as WRF's defor13/defor23 (dw/dx from w on the plane, du/dz from the cell winds of the two mass levels either side, zero at the surface and top planes), not MPAS's mass-level centred form | MPAS LES formula (d11..d12) |
| terrain slopes zx, zy in `tke_km`'s alpha | per-cell `|grad z|` from edge differences of zgrid: `|g|^2 = (2/n) sum_e ((z2-z1)/dcEdge)^2`, exact for a linear surface on a regular hexagon; averaged over the two w-levels. WRF averages |zx| and |zy| over four faces and then takes the magnitude; hex averages the magnitude over the two planes (equal for a plane surface) | new, deviation stated |
| `tke_km` (Smagorinsky/TKE blend by pthl, LES/meso vertical K by pu) | `km5h_coefficients`: WRF's formulas; the horizontal deformation 0.25(d11-d22)^2 + d12^2 at the cell instead of WRF's four-corner d12 average | maths of `km5_coefficients` |
| `calc_n2` | MPAS LES `calculate_n2` (the frame's bn2) | MPAS LES |
| `tke_rhs` (shear, buoyancy with NLFLUX, L_DISS) | `km5h_tke_source`: WRF's terms with d11..d12 at the cell and d13, d23 on the w-planes either side (WRF's two-plane average), mass coupling mu -> rho_zz, the k=0 drag term with the cell wind, WRF's floor `-rho_zz*max(0,tke)/dt` | maths of `km5_tke_source` |
| `vertical_diffusion_implicit` scalars, theta (NLFLUX, HFX, theta_m factors), qv (QFX), TKE (2K, implicit 1.5 sqrt(e)/L_DISS) | `km5h_implicit_scalar`, one column per cell: the WRF tridiagonal with WRF's face weights (fzm/fzp for fnm/fnp), physical rdz, and `rw = rdzw/rho_zz = 1/(rho dz)`; the coupled tendency is `rho_zz (x_new - x)/dt`, so the MPAS column budget `sum tend/rdzw` equals the surface flux | maths of `km5_implicit_scalar` |
| implicit w (with xkmh, WRF's choice) | `km5h_implicit_w` at w-levels, coupled by `fzm rho_zz(k) + fzp rho_zz(k-1)` | maths of `km5_implicit_w` |
| implicit u, v on u/v faces (GAMU/GAMV, ust stress) | `km5h_implicit_u` on edges for the normal velocity: K, rho and rdz from the two cells as WRF averages its two mass points; the gamma projected on the edge normal, `gam_n = gamu cos(angleEdge) + gamv sin(angleEdge)`; the stress speed from the normal and tangential velocity | maths of `km5_implicit_momentum` |
| horizontal stress and scalar diffusion (`horizontal_diffusion_*` with xkmh, xkhh; TKE with 2 xkmh) | momentum and w: MPAS LES `u_dissipation_3d`, `w_dissipation_3d` with eddy_visc_horz = Kmh and eddy_visc_vert = 0, surface off (the vertical part is implicit above); scalars: the MPAS del2 edge form with Khh = Kmh/Pr (= 3 Kmh) and 2 Kmh for TKE | MPAS LES |
| PBLH, KPBL overwritten by `nonlocal_flux` | written back to the run's hpbl, kpbl | -- |
| `tke_upper_bound` clamp after each RK stage | clamp to [0, tke_upper_bound] at RK stage 1 of each dynamics substep, before the closure (the closure and K run there too; scalar and TKE tendencies are formed at substep 1 and held) | deviation, stated |

Like WRF, the implicit solves leave the top mass level out (rows
k < nz - 1), so the face below it exchanges with a fixed value.

The mesh must be closed (global or doubly periodic): every edge of a solved
cell has two cells. A limited-area mesh is refused at construction.

Only the closure's own column maths is shared word for word with the WRF
route. The C-grid averaging (four-corner d12, two-face d13/d23, the u/v face
pairs) becomes cell-centred or two-cell edge averaging, and eta-level
coupling becomes height-coordinate coupling.

## Selecting it

WOOF-ArWen route: `woof hex forecast --physics km_opt=5 --pbl off`, or
`--physics-suite arwen_* --les-model sms_3dtke --pbl off`. MPAS suite route:
a `--physics-namelist` with `&nhyd_model config_les_model = 'sms_3dtke'` and
`&physics config_pbl_scheme = 'off'`, `config_convection_scheme = 'off'`,
`config_gwdo_scheme = 'off'` (both read the PBL scheme's fields); that route
refuses `--les-model` and `--pbl off`, which it never read. Exact mode refuses it at the door and in the
runtime. The PBL height and top level are held by the frame
(`Sms3dtkeLesV842.boundary_layer()`) and written to history:
- `kpbl` is the one-based level, as every PBL scheme writes it to MPAS and
  WRF history (the kernel stores it one-based, as WRF's does);
  `hpbl` (MPAS) and `pblh` (ArWen route) are metres above the surface;
- the values are the step's last substep's (step 0 keeps the placeholder the
  other runs write; on the ArWen route the initial `kpbl` is zero);
- `hpbl` is allocated by the run's surface-layer and PBL packages, not by
  SMS-3DTKE's: with `config_sfclayer_scheme = 'off'` the MPAS suite route
  writes `kpbl` alone (no field reads `hpbl` there);
- MPAS suite route: copied on the device into the `diag_physics` `hpbl` and
  `kpbl` fields every step once the closure has run, as WRF km_opt = 5 writes
  PBLH and KPBL each step; the next step's surface layer reads this `hpbl`
  (WRF sfclay's convective velocity reads km_opt = 5's PBLH the same way).
  `kpbl` exists only in an SMS-3DTKE run (registry package `sms_3dtke_pbl`; a
  PBL-off run has no `kpbl` otherwise), so every other run's fields and values
  are unchanged;
- ArWen driver route: the frame's values replace `pblh` and add `kpbl` in the
  frame; every history array on that route is written as float32, so `kpbl`
  is a float32 level index there. That route's surface layer takes no PBL
  height, so there the values are history only.

Also refused: `--les-surface specified` / `config_les_surface = 'specified'`
(the closure reads ust, hfx, qfx, br, rmol and wspd from the run's surface
layer) and a partitioned run (the implicit and scalar tendencies are not
exchanged across a halo). Scalars are always mixed, as WRF mixes them under
`km_opt = 5`; `config_mix_scalars` is not read. Scalar tendencies follow
MPAS LES (`les_models` and `scalar_dissipation_3d_les` act at dynamics
substep 1 only): the scalar and TKE tendencies are formed at substep 1 on
top of the physics tendency and held through the step; u, w and theta_m
mixing is formed at every substep's RK stage 1.

No test yet runs the frame's constructor or a forecast through the door,
the ArWen driver or the MPAS suite runtime; the frame tests stub MPAS's
dissipation routines.

## Verification

No MPAS oracle exists, so nothing here is word-exact against a reference.

1. Shared column kernels. The four WRF column kernels are the WRF route's
   compiled kernels (module `km5`), so a hex column and a WRF column with
   the same inputs give the same words; what is tested is the hex
   preparation that feeds them (the mixed-layer top and nonlocal flux of a
   convective column).
2. Horizontally uniform columns. With no horizontal gradients the C-grid
   averages equal the cell values, so the hex coefficients, TKE source and
   implicit solves must match the WRF kernels on the same column to float32
   rounding of the metric (rtol 2e-5 for coefficients and the TKE source,
   1e-4 for the implicit solves), given the same rho dz per layer.
3. Analytic operators. Deformation of linear winds on a planar hexagonal
   mesh is exact; `|grad z|` of a tilted plane is exact; the implicit
   tridiagonal solves preserve a uniform profile with zero fluxes, conserve
   the column integral to rounding with a surface flux
   (`sum tend/rdzw = flux`), stay bounded for large dt (diagonally dominant
   M-matrix) and keep TKE non-negative.
4. Planar comparison (run 2026-12-24, aero RTX 3070, CUDA):
   `woof/verify/cases/hex_km5_cbl.py`. Hex has no planar periodic mesh, so
   the hex arm is a small non-rotating sphere (icosahedral level 5, 10242
   cells, radius set for a mean cell area of dx^2; dcEdge 0.69-1.29 dx), the
   WRF arm a doubly periodic 32 x 32 grid at dx. Both: dry, at rest, theta
   300 K + 3 K/km on 40 levels of 100 m, the same seed and distribution of
   +-0.25 K perturbations in the lowest 4 levels (not the same realisation:
   the meshes differ), the same prescribed uniform surface (hfx 100 W m-2,
   ust 0.25 m/s, rmol -0.05, no surface layer), w damping in the top 40 %,
   no Coriolis, 2 h. Horizontally (area-)averaged at 2 h, hex / WRF:

   | | dx 4 km, dt 10 s | dx 1 km, dt 5 s |
   |---|---|---|
   | max abs theta difference below 2 km | 0.012 K | 0.010 K |
   | surface-level theta | 302.137 / 302.135 K | 302.138 / 302.132 K |
   | inversion height (largest dtheta/dz, quantised to the 100 m levels) | 900 / 900 m | 900 / 900 m |
   | closure PBL height | 907.7 / 906.6 m | 905.7 / 905.3 m |
   | max TKE | 0.653 / 0.656 m2 s-2 | 0.628 / 0.632 m2 s-2 |
   | column TKE below 2 km | 350.5 / 350.6 m3 s-2 | 335.2 / 337.1 m3 s-2 |
   | max vertical diffusivity | 61.8 / 61.6 m2/s | 62.9 / 63.0 m2/s |
   | heat gain (integral of theta - theta0 dz from the ground) | 616.2 / 627.1 K m | 614.9 / 627.2 K m |

   At 30, 60 and 90 min the PBL heights agree within 1.3 m and the TKE
   maxima within 4 %. The stated tolerances (theta 0.05 K, PBL height 2 %, TKE
   and K maxima 5 %) are met. Heat gain is outside that set. The 100 W m-2
   flux over 2 h gives hfx t / (cp rho) = 620 K m at the lowest level's
   density (1.156 kg m-3). Hex gains 616 K m (-0.6 %) and WRF 627 K m
   (+1.1 %), a gap of 1.8 % (2.0 % at 1 km). The gap is not resolved.
   Candidates:
   - the surface flux enters rho*theta_m on hex and mu*theta on WRF;
   - the WRF eta levels sit only approximately at the hex heights;
   - the filter length differs (hex config_len_disp is the smallest cell's
     sqrt(area), WRF uses dx), and hex cells span 0.69-1.29 dx.
   Each arm is one realisation on a 32-column-wide domain (32 km at 1 km
   against a 900 m PBL), so differences under about 1 % in TKE are within
   sampling noise. The mean state agrees; nothing here is point-wise.
   Reproduce: `python -m woof.verify.cases.hex_km5_cbl --route hex --level 5
   --dx 4000 --dt 10 --out hex.npz`, `--route wrf --nx 32 --dx 4000 --dt 10
   --out wrf.npz`, then `--route compare --hex hex.npz --wrf wrf.npz --out
   cmp.json`.
5. CUDA and Metal both: the operator tests run on each backend (Metal
   through the lock); results are compared across backends with a
   tolerance, not for words.

Not proven: that the hex closure equals WRF on a sloped or variable
resolution mesh (only the slope operator is checked analytically), and any
equality of whole forecasts.

## Phases

1. This note.
2. Operators: `woof/core/kernels/km5_hex.cu`, `woof/hex/sms3dtke_hex.py`,
   tests 1-3 and 5.
3. Wiring: the frame mode, `km_opt=5` lifted in correct mode (exact mode
   refuses by name), the PBL pairing and surface-layer rule, receipt and
   history labels, test 4, docs and `docs/public/FORK.md`.
