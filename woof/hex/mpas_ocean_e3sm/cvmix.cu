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
