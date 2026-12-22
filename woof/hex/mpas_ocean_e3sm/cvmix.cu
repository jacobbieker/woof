// E3SM v3.2.0 MPAS-Ocean: what its CVMix/KPP lane needs beside
// ../mpas_ocean/cvmix_v842.cu, which is prepended with WOOF_E3SM_OCEAN
// (RKIND 8).
//
// A modified derivative of E3SM v3.2.0 (E3SM-Project/E3SM,
// 648b167b7f95267a159a9fdee25faf604c2bfc4f), transcribed from
// components/mpas-ocean/src/shared/
//   mpas_ocn_diagnostics.F (ocn_compute_mixing_input_fields,
//     ocn_diagnostic_solve_surfaceLayer)
//   mpas_ocn_vmix.F (ocn_vmix_implicit's average to the edges)
// Copyright (c) 2013-2019, Los Alamos National Security, LLC (LANS) and the
// University Corporation for Atmospheric Research (UCAR); BSD-3-Clause, the
// terms in licenses/LICENSE-MPAS-BSD-3-Clause.txt. This is not the version
// available from LANS and UCAR.
//
// and mpas_ocn_vmix_cvmix.F (the latitude-dependent background). tanh is
// cr_tanh (cr_tanh_flt64.cuh, glibc 2.44's words).
//
// and cvmix_kpp.F90 (cvmix_kpp_EFactor_model, cvmix_kpp_ustokes_SL_model),
// CVMix's, under the terms cvmix_v842.cu names, and mpas_ocn_stokes_drift.F
// (E3SM's). The waves of a wave model need g239::'s sin, cos, atan and atan2,
// prepended for them only: glibc's with the opt-in WOOF_GLIBC239_LIBM64=1. erfc is cr_erfc
// (cr_erfc_flt64.cuh, glibc 2.44's words).
//
// The rules and the layout are cvmix_v842.cu's. Columns start at the top level.

// ocn_vmix_coefs_cvmix_build's 'latitude-dependent' background, cells
// 1..nCellsArray(3), every interface: the diffusivity tapers to zero over a
// few degrees up to maxLatitude (signed) and is zero beyond; the viscosity
// does not depend on latitude
extern "C" __global__ void ocn_cvmix_latitude_background_e3sm(
    rk *vertViscTopOfCell, rk *vertDiffTopOfCell, const rk *latCell, int nCells, int nl, rk viscosity, rk diffusion,
    rk maxLatitude, rk pi)
{
    const int c = cv_thread();
    if (c >= nCells) return;
    const rk width = 2.0, lat = D(M(latCell[c], 180.0), pi);
    rk diff = 0.0;
    if (lat < maxLatitude)
        diff = M(M(0.5, A(1.0, g64_tanh::cr_tanh(D(S(S(maxLatitude, M(2.0, width)), lat), width)))), diffusion);
    for (int k = 0; k <= nl; ++k) {
        vertViscTopOfCell[(size_t)c * (nl + 1) + k] = viscosity;
        vertDiffTopOfCell[(size_t)c * (nl + 1) + k] = diff;
    }
}

// the boundary layer the waves act over: the last step's in stage 1, this
// step's in stage 2, limited to the column as stage 2 limits it
__device__ __forceinline__ rk cv_stage_depth(rk depth, const rk *h, int mlc, int stage)
{
    if (stage == 1) return depth;
    rk zw = 0.0;
    for (int k = 0; k < mlc - 1; ++k) zw = S(zw, h[k]);
    return cv_min(cv_max(depth, D(h[0], 2.0)), fabs(S(zw, D(h[mlc - 1], 2.0))));
}

// ocn_stokes_drift_evaluate at the surface, over 1..nCells: the sum of the
// wave model's wavenumber partitions
extern "C" __global__ void ocn_surface_stokes_drift_e3sm(
    rk *surfaceZonal, rk *surfaceMeridional, const rk *zonalWavenumber, const rk *meridionalWavenumber, int nCells,
    int partitions)
{
    const int c = cv_thread();
    if (c >= nCells) return;
    rk zonal = 0.0, meridional = 0.0;
    for (int i = 0; i < partitions; ++i) {
        zonal = A(zonal, zonalWavenumber[(size_t)c * partitions + i]);
        meridional = A(meridional, meridionalWavenumber[(size_t)c * partitions + i]);
    }
    surfaceZonal[c] = zonal;
    surfaceMeridional[c] = meridional;
}

#ifdef WOOF_GLIBC239_TRIG64
__device__ __forceinline__ rk cv_speed(rk u, rk v) { return cv_max(SQRT(A(M(u, u), M(v, v))), 1e-10); }

// the 'active wave' Langmuir number, projected on the Langmuir cells' axis,
// and the enhancement factor (Van Roekel et al. 2012), from a wave model's
// Stokes drift; otherwise as ocn_cvmix_theory_wave_e3sm. E3SM's cap of 2
// holds the axis's cosine alone, so it never acts.
extern "C" __global__ void ocn_cvmix_active_wave_e3sm(
    rk *langmuirNumber, rk *langmuirFactor, const rk *boundaryLayerDepth, const rk *zonalWavenumber,
    const rk *meridionalWavenumber, const rk *wavenumbers, const rk *significantWaveHeight,
    const rk *windStressZonal, const rk *windStressMeridional, const rk *surfaceFrictionVelocity,
    const rk *iceFraction, const int *landIceMask, const rk *layerThickness, const int *maxLevelCell, int nCells,
    int nl, int partitions, int hasLandIce, int stage, int calmHasNoWaves)
{
    const int c = cv_thread();
    if (c >= nCells) return;
    const rk ustar = surfaceFrictionVelocity[c];
    const bool open = (!hasLandIce || landIceMask[c] == 0) && iceFraction[c] < 0.05;
    if (!open || (calmHasNoWaves && ustar == 0.0)) {
        langmuirFactor[c] = 1.0;
        if (stage == 1 || open) langmuirNumber[c] = 1.0e10;
        return;
    }
    const rk hbl = cv_stage_depth(boundaryLayerDepth[c], layerThickness + (size_t)c * nl, maxLevelCell[c], stage);
    const rk *zonal = zonalWavenumber + (size_t)c * partitions, *meridional = meridionalWavenumber + (size_t)c * partitions;
    const rk depth = M(0.2, hbl);
    rk us = 0.0, vs = 0.0, um = 0.0, vm = 0.0;  // at the surface, and over the surface layer
    for (int i = 0; i < partitions; ++i) {
        const rk k2 = M(2.0, wavenumbers[i]);
        const rk decay = D(S(1.0, glibc_exp(-M(k2, depth))), k2);
        us = A(us, zonal[i]);
        vs = A(vs, meridional[i]);
        um = A(um, M(zonal[i], decay));
        vm = A(vm, M(meridional[i], decay));
    }
    um = D(um, depth);
    vm = D(vm, depth);
    const rk turbulent = SQRT(D(ustar, cv_speed(us, vs))), mean = SQRT(D(ustar, cv_speed(um, vm)));
    const rk theta = S(g239::g239_atan2(vm, um), g239::g239_atan2(windStressMeridional[c], windStressZonal[c]));
    const rk z0 = M(4.0, cv_max(significantWaveHeight[c], 1e-10));
    const rk below = A(M(D(M(turbulent, turbulent), 0.4), glibc_log(cv_max(fabs(D(hbl, z0)), 1.0))),
                       g239::g239_cos(theta));
    const rk alpha = g239::g239_atan(D(g239::g239_sin(theta), below));
    const rk axis = fabs(g239::g239_cos(alpha));
    const rk number = M(mean, SQRT(D(axis, A(fabs(g239::g239_cos(S(theta, alpha))), 1e-10))));
    langmuirNumber[c] = number;
    langmuirFactor[c] = M(cv_min(2.0, axis), SQRT(A(A(1.0, cv_powi(M(1.5, number), -2)), cv_powi(M(5.4, number), -4))));
}
#endif

// CVMix's folded constants: 2 pi 1.075, pi/8 0.667, 1/1.5**2, 1/5.4**4
#define CV_TWOPI_U19 0x1.b0487c762e3adp+2
#define CV_PI8_LOSS 0x1.0c37740a7545ap-2
#define CV_LA2 0x1.c71c71c71c71cp-2
#define CV_LA4 0x1.344b3abf701e7p-10

// cvmix_kpp_ustokes_SL_model: the Stokes drift of a wind sea in equilibrium
// with the wind u10, averaged over the surface layer (a fifth) of a boundary
// layer hbl deep (Li et al. 2017, Breivik et al. 2016)
__device__ rk cv_stokes_surface_layer(rk u10, rk hbl, rk gravity)
{
    if (!(u10 > 0.0)) return 0.0;
    const rk twoPi = 0x1.921fb54442d18p+2;
    const rk us = M(0.0162, u10), hm0 = M(0.0246, M(u10, u10));
    const rk fp = D(M(0.877, gravity), M(CV_TWOPI_U19, u10)), fm = M(1.296, fp);
    const rk transport = M(M(CV_PI8_LOSS, fm), M(hm0, hm0));
    const rk kphil = D(M(0.176, us), transport), kstar = M(kphil, 2.56);
    const rk z0 = M(0.2, fabs(hbl)), z0i = D(1.0, z0);
    const rk phil = M(M(2.0, kphil), z0), star = M(M(2.0, kstar), z0);
    const rk r1 = M(S(M(D(0.151, kphil), z0i), 0.84), S(1.0, glibc_exp(-phil)));
    const rk r2 = -M(M(A(0.84, M(D(0.0591, kphil), z0i)), SQRT(M(M(twoPi, kphil), z0))),
                     g64_erfc::cr_erfc(SQRT(phil)));
    const rk r3 = M(A(M(D(0.0632, kstar), z0i), 0.125), S(1.0, glibc_exp(-star)));
    const rk r4 = M(M(A(0.125, M(D(0.0946, kstar), z0i)), SQRT(M(M(twoPi, kstar), z0))),
                    g64_erfc::cr_erfc(SQRT(star)));
    return M(us, A(A(A(A(0.715, r1), r2), r3), r4));
}

// the 'theory wave' Langmuir number (stage 1) and the enhancement factor
// (Li et al. 2016) of cells 1..nCells, on the boundary layer the stage
// starts from (cv_stage_depth). None under land ice or 5 % sea ice.
// calmHasNoWaves: a cell without friction velocity has none either.
extern "C" __global__ void ocn_cvmix_theory_wave_e3sm(
    rk *langmuirNumber, rk *langmuirFactor, const rk *boundaryLayerDepth, const rk *windSpeed10m,
    const rk *surfaceFrictionVelocity, const rk *iceFraction, const int *landIceMask, const rk *layerThickness,
    const int *maxLevelCell, int nCells, int nl, int hasLandIce, int stage, int calmHasNoWaves, rk gravity)
{
    const int c = cv_thread();
    if (c >= nCells) return;
    const rk u10 = windSpeed10m[c], ustar = surfaceFrictionVelocity[c];
    const bool open = (!hasLandIce || landIceMask[c] == 0) && iceFraction[c] < 0.05;
    rk factor = 1.0, number = 1.0e10;
    if (open && !(calmHasNoWaves && ustar == 0.0)) {
        const rk hbl = cv_stage_depth(boundaryLayerDepth[c], layerThickness + (size_t)c * nl, maxLevelCell[c], stage);
        const rk stokes = cv_stokes_surface_layer(u10, hbl, gravity);
        number = SQRT(D(ustar, A(stokes, 1.0e-15)));
        if (u10 > 0.0 && ustar > 0.0) {
            const rk x = D(stokes, ustar);  // the Langmuir number to the power -2
            factor = SQRT(A(A(1.0, M(CV_LA2, x)), M(CV_LA4, M(x, x))));
        }
    }
    langmuirFactor[c] = factor;
    if (stage == 1) langmuirNumber[c] = number;
}

// the share of the subglacial runoff the top layer takes: location 1 'top',
// 2 'uniform', 3 'bottom', 0 none (config_use_sgr_opt_kpp off)
__device__ __forceinline__ rk cv_top_fraction(const rk *h, int bottom, int location, rk attenuation)
{
    if (location == 1) return S(1.0, glibc_exp(cv_max(-100.0, D(-h[0], attenuation))));
    if (location == 0) return 0.0;
    rk zTop = 0.0;
    if (location == 2) {
        for (int k = 0; k < bottom; ++k) zTop = A(zTop, h[k]);
        return D(h[0], zTop);
    }
    for (int k = bottom - 1; k > 0; --k) zTop = S(zTop, h[k]);
    return S(glibc_exp(cv_max(D(zTop, attenuation), -100.0)),
             glibc_exp(cv_max(D(S(zTop, h[0]), attenuation), -100.0)));
}

// ocn_compute_mixing_input_fields' cell loop, cells 1..nCells
// (nCellsHalo(2)): KPP's non-local surface fluxes, the surface buoyancy
// forcing and the friction velocity. alpha/beta are the top layer's
// expansion and contraction coefficients at the surface tracers.
extern "C" __global__ void ocn_mixing_inputs_e3sm(
    rk *nonLocalSurfaceTracerFlux, rk *surfaceBuoyancyForcing, rk *surfaceFrictionVelocity,
    const rk *activeTracersSurfaceFlux, const rk *penetrativeTemperatureFlux, const rk *penetrativeTemperatureFluxOBL,
    const rk *surfaceThicknessFlux, const rk *surfaceThicknessFluxRunoff, const rk *activeTracers,
    const rk *layerThickness, const rk *alpha, const rk *beta, const rk *surfaceStressMagnitude, int nCells, int nl,
    int nTracers, int iT, int iS, rk attenuation, rk attenuationRunoff, rk gravity, rk rhoSw,
    const rk *surfaceThicknessFluxSubglacialRunoff, const int *maxLevelCell, int withSubglacialRunoff,
    int subglacialLocation, rk attenuationSubglacial)
{
    const int c = cv_thread();
    if (c >= nCells) return;
    const rk h = layerThickness[(size_t)c * nl];
    const rk absorbed = S(1.0, glibc_exp(cv_max(-100.0, D(-h, attenuation))));
    const rk absorbedRunoff = S(1.0, glibc_exp(cv_max(-100.0, D(-h, attenuationRunoff))));
    const rk *flux = activeTracersSurfaceFlux + (size_t)c * nTracers;
    const rk *tr = activeTracers + (size_t)c * nl * nTracers;
    const rk volume = M(absorbed, surfaceThicknessFlux[c]);
    const rk t = S(S(A(flux[iT - 1], penetrativeTemperatureFlux[c]), penetrativeTemperatureFluxOBL[c]),
                   M(volume, tr[iT - 1]));
    rk s = S(S(flux[iS - 1], M(volume, tr[iS - 1])),
             M(M(absorbedRunoff, surfaceThicknessFluxRunoff[c]), tr[iS - 1]));
    if (withSubglacialRunoff)
        s = S(s, M(M(cv_top_fraction(layerThickness + (size_t)c * nl, maxLevelCell[c], subglacialLocation,
                                     attenuationSubglacial), surfaceThicknessFluxSubglacialRunoff[c]), tr[iS - 1]));
    nonLocalSurfaceTracerFlux[(size_t)c * nTracers + iT - 1] = t;
    nonLocalSurfaceTracerFlux[(size_t)c * nTracers + iS - 1] = s;
    surfaceBuoyancyForcing[c] = M(S(M(alpha[c], t), M(beta[c], s)), gravity);
    surfaceFrictionVelocity[c] = SQRT(D(surfaceStressMagnitude[c], rhoSw));
}

// where the running depth passes surfaceLayerDepth, in layers (rSfcLayer), or `none`
__device__ __forceinline__ rk cv_surface_layers(const rk *h, int bottom, rk surfaceLayerDepth, rk none)
{
    rk sum = 0.0;
    for (int k = 1; k <= bottom; ++k) {
        sum = A(sum, h[k - 1]);
        if (sum > surfaceLayerDepth) {
            sum = S(sum, h[k - 1]);
            return A((rk)(k - 1), D(S(surfaceLayerDepth, sum), h[k - 1]));
        }
    }
    return none;
}

// ocn_diagnostic_solve_surfaceLayer with KPP: the tracers averaged over the
// surface layer, cells 1..nCellsOwned
extern "C" __global__ void ocn_kpp_surface_tracers_e3sm(
    rk *tracersSurfaceLayerValue, rk *indexSurfaceLayerDepth, const rk *tracers, const rk *layerThickness,
    const int *maxLevelCell, int nCells, int nl, int nTracers, rk surfaceLayerDepth)
{
    const int c = cv_thread();
    if (c >= nCells) return;
    const rk *h = layerThickness + (size_t)c * nl, *tr = tracers + (size_t)c * nl * nTracers;
    const int bottom = maxLevelCell[c];
    const rk layers = cv_surface_layers(h, bottom, surfaceLayerDepth, (rk)bottom);
    const int whole = (int)layers, next = whole + 1 < bottom ? whole + 1 : bottom;
    const rk part = S(layers, (rk)whole);
    indexSurfaceLayerDepth[c] = layers;
    for (int n = 0; n < nTracers; ++n) {
        rk sum = 0.0;
        for (int k = 0; k < whole; ++k) sum = A(sum, M(tr[k * nTracers + n], h[k]));
        tracersSurfaceLayerValue[(size_t)c * nTracers + n] =
            D(A(sum, M(M(part, tr[(next - 1) * nTracers + n]), h[next - 1])), surfaceLayerDepth);
    }
}

// and the normal velocity, edges 1..nEdgesOwned: an edge no deeper than the
// surface layer takes its top layer alone, as E3SM's
extern "C" __global__ void ocn_kpp_surface_velocity_e3sm(
    rk *normalVelocitySurfaceLayer, const rk *normalVelocity, const rk *layerThicknessEdgeFlux,
    const int *maxLevelEdgeTop, int nEdges, int nl, rk surfaceLayerDepth)
{
    const int e = cv_thread();
    if (e >= nEdges) return;
    const rk *h = layerThicknessEdgeFlux + (size_t)e * nl, *u = normalVelocity + (size_t)e * nl;
    const int bottom = maxLevelEdgeTop[e];
    const rk layers = cv_surface_layers(h, bottom, surfaceLayerDepth, (rk)(bottom < 1 ? bottom : 1));
    const int whole = (int)layers;
    const rk part = S(layers, (rk)whole);
    rk sum = 0.0;
    for (int k = 0; k < whole; ++k) sum = A(sum, M(u[k], h[k]));
    if (whole + 1 <= bottom) sum = D(A(sum, M(M(part, u[whole]), h[whole])), surfaceLayerDepth);
    normalVelocitySurfaceLayer[e] = sum;
}

// ocn_vmix_implicit with config_use_cvmix: the viscosity averaged to edges
// 1..nEdgesOwned, levels 1..nVertLevels (the bottom interface is kept)
extern "C" __global__ void ocn_cvmix_visc_edge_e3sm(
    rk *vertViscTopOfEdge, const rk *vertViscTopOfCell, const int *cellsOnEdge, const int *maxLevelEdgeTop,
    int nEdges, int nl)
{
    const int t = cv_thread();
    if (t >= nEdges * nl) return;
    const int e = t / nl, k = t % nl;
    const size_t c1 = cellsOnEdge[2 * e] - 1, c2 = cellsOnEdge[2 * e + 1] - 1;
    vertViscTopOfEdge[(size_t)e * (nl + 1) + k] = k < maxLevelEdgeTop[e]
        ? M(0.5, A(vertViscTopOfCell[c2 * (nl + 1) + k], vertViscTopOfCell[c1 * (nl + 1) + k]))
        : 0.0;
}
