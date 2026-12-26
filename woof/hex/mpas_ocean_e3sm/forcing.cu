// E3SM v3.2.0 MPAS-Ocean: the bulk surface forcing and what E3SM adds to the
// short-wave absorption (its fractions are woof/hex/mpas_ocean/tend_tracer_v842.cu's).
//
// A modified derivative of E3SM v3.2.0 (E3SM-Project/E3SM,
// 648b167b7f95267a159a9fdee25faf604c2bfc4f), transcribed from
//   components/mpas-ocean/src/shared/mpas_ocn_surface_bulk_forcing.F
//     (ocn_surface_bulk_forcing_vel, _thick, _active_tracers)
//   components/mpas-ocean/src/shared/mpas_ocn_tracer_short_wave_absorption_jerlov.F
//   components/mpas-ocean/src/shared/mpas_ocn_tracer_short_wave_absorption_variable.F
//     (bottomLayerShortwaveTemperatureFlux, the energy fixer)
//   components/mpas-ocean/src/shared/mpas_ocn_tracer_ideal_age.F
//   components/mpas-framework/src/operators/mpas_vector_operations.F
//     (mpas_vector_cell_to_edge_isotropic, _anisotropic)
// E3SM: Copyright 2024, UChicago Argonne, LLC, BSD-3-Clause, the terms in
// licenses/LICENSE-E3SM-BSD-3-Clause.txt; MPAS-Ocean:
// Copyright (c) 2013-2019, Los Alamos National Security, LLC (LANS) and the
// University Corporation for Atmospheric Research (UCAR); BSD-3-Clause, the
// terms in licenses/LICENSE-MPAS-BSD-3-Clause.txt. This is not the version
// available from LANS and UCAR.
//
// Appended to split_step.cu (its rk type, A/S/M/D, E3_COS/E3_SIN): the same
// conventions.

// edges 1..nEdgesHalo(3): the wind stress averaged to the edge (the two cells'
// mean, or the kite-area mean about its two vertices), its normal component
// added, then the eddy-killing correction where both cells hold under 5 % ice
extern "C" __global__ void ocn_bulk_wind_stress_edges_e3sm(
    rk *surfaceStress, rk *ekeCorrection, const rk *windStressZonal, const rk *windStressMeridional,
    const rk *windSpeed10m, const rk *iceFraction, const rk *normalVelocity, const rk *angleEdge,
    const rk *kiteAreasOnVertex, const int *cellsOnEdge, const int *verticesOnEdge, const int *cellsOnVertex,
    const int *minLevelEdgeBot, int nEdges, int nl, int vertexDegree, int isotropic, int eke, rk ekeAlpha, rk ekeBeta)
{
    const int e = e3_thread();
    if (e >= nEdges) return;
    const int c1 = cellsOnEdge[e * 2] - 1, c2 = cellsOnEdge[e * 2 + 1] - 1;
    rk zonal = 0.0, meridional = 0.0;
    if (isotropic) {
        rk areaSum = 0.0;
        for (int v = 0; v < 2; ++v) {
            const int row = (verticesOnEdge[e * 2 + v] - 1) * vertexDegree;
            for (int c = 0; c < vertexDegree; ++c) {
                const int cell = cellsOnVertex[row + c] - 1;
                const rk area = kiteAreasOnVertex[row + c];
                zonal = A(zonal, M(windStressZonal[cell], area));
                meridional = A(meridional, M(windStressMeridional[cell], area));
                areaSum = A(areaSum, area);
            }
        }
        zonal = D(zonal, areaSum);
        meridional = D(meridional, areaSum);
    } else {
        zonal = M(0.5, A(windStressZonal[c1], windStressZonal[c2]));
        meridional = M(0.5, A(windStressMeridional[c1], windStressMeridional[c2]));
    }
    rk stress = A(A(surfaceStress[e], M(E3_COS(angleEdge[e]), zonal)), M(E3_SIN(angleEdge[e]), meridional));
    if (eke) {
        const rk u10m = M(0.5, A(windSpeed10m[c1], windSpeed10m[c2]));
        ekeCorrection[e] = 0.0;
        if (iceFraction[c1] < 0.05 && iceFraction[c2] < 0.05) {
            const rk leading = -A(M(ekeAlpha, u10m), ekeBeta);
            ekeCorrection[e] = M(leading, normalVelocity[(size_t)e * nl + minLevelEdgeBot[e] - 1]);
            stress = A(stress, ekeCorrection[e]);
        }
    }
    surfaceStress[e] = stress;
}

// cells 1..nCellsHalo(2): the stress magnitude (with the correction on, on
// the cell's reconstructed velocity, none above 5 % ice)
extern "C" __global__ void ocn_bulk_wind_stress_cells_e3sm(
    rk *surfaceStressMagnitude, const rk *windStressZonal, const rk *windStressMeridional, const rk *windSpeed10m,
    const rk *iceFraction, const rk *velocityZonal, const rk *velocityMeridional, const int *minLevelCell, int nCells,
    int nl, int eke, rk ekeAlpha, rk ekeBeta)
{
    const int c = e3_thread();
    if (c >= nCells) return;
    rk tz = windStressZonal[c], tm = windStressMeridional[c];
    if (eke) {
        const size_t top = (size_t)c * nl + minLevelCell[c] - 1;
        const rk leading = -A(M(ekeAlpha, windSpeed10m[c]), ekeBeta);
        const int ice = iceFraction[c] > 0.05;
        tz = A(tz, ice ? 0.0 : M(leading, velocityZonal[top]));
        tm = A(tm, ice ? 0.0 : M(leading, velocityMeridional[top]));
    }
    surfaceStressMagnitude[c] = A(surfaceStressMagnitude[c], __dsqrt_rn(A(M(tz, tz), M(tm, tm))));
}

// ocn_surface_bulk_forcing_thick, cells 1..nCellsHalo(2)
extern "C" __global__ void ocn_bulk_thickness_flux_e3sm(
    rk *surfaceThicknessFlux, rk *surfaceThicknessFluxRunoff, const rk *snowFlux, const rk *rainFlux,
    const rk *evaporationFlux, const rk *seaIceFreshWaterFlux, const rk *icebergFreshWaterFlux,
    const rk *iceRunoffFlux, const rk *riverRunoffFlux, int nCells, rk rhoSw)
{
    const int c = e3_thread();
    if (c >= nCells) return;
    const rk sum = A(A(A(A(A(snowFlux[c], rainFlux[c]), evaporationFlux[c]), seaIceFreshWaterFlux[c]),
                       icebergFreshWaterFlux[c]), iceRunoffFlux[c]);
    surfaceThicknessFlux[c] = A(surfaceThicknessFlux[c], D(sum, rhoSw));
    surfaceThicknessFluxRunoff[c] = D(riverRunoffFlux[c], rhoSw);
}

// ocn_surface_bulk_forcing_active_tracers, cells 1..nCellsArray(3): the heat
// and salt fluxes (a salt flux out limited to the top layer's salt, 4 at most),
// the fresh water's temperature fluxes, the penetrating flux. The sea ice's
// temperature flux is zero in E3SM
extern "C" __global__ void ocn_bulk_active_tracers_e3sm(
    rk *surfaceFlux, rk *surfaceFluxRunoff, rk *surfaceFluxRemoved, rk *penetrativeTemperatureFlux,
    rk *rainTemperatureFlux, rk *evapTemperatureFlux, rk *seaIceTemperatureFlux, rk *totalFreshWaterTemperatureFlux,
    const rk *tracers, const rk *layerThickness, const rk *latentHeatFlux, const rk *sensibleHeatFlux,
    const rk *longWaveHeatFluxUp, const rk *longWaveHeatFluxDown, const rk *seaIceHeatFlux, const rk *icebergHeatFlux,
    const rk *rainFlux, const rk *snowFlux, const rk *shortWaveHeatFlux, const rk *evaporationFlux,
    const rk *seaIceSalinityFlux, const rk *iceRunoffFlux, const rk *riverRunoffFlux, const int *minLevelCell,
    int nCells, int nl, int nt, int indexT, int indexS, int thicknessFluxOn, rk dt, rk hfluxFactor, rk sfluxFactor,
    rk latentHeatFusion, rk rhoSw)
{
    const int c = e3_thread();
    if (c >= nCells) return;
    const size_t top = (size_t)c * nl + minLevelCell[c] - 1;
    const size_t it = (size_t)c * nt + indexT - 1, is = (size_t)c * nt + indexS - 1;
    const rk T1 = tracers[top * nt + indexT - 1], S1 = tracers[top * nt + indexS - 1];
    const rk heat = A(A(A(A(A(latentHeatFlux[c], sensibleHeatFlux[c]), longWaveHeatFluxUp[c]),
                          longWaveHeatFluxDown[c]), seaIceHeatFlux[c]), icebergHeatFlux[c]);
    surfaceFlux[it] = A(surfaceFlux[it],
                        M(S(heat, M(A(snowFlux[c], iceRunoffFlux[c]), latentHeatFusion)), hfluxFactor));
    const rk salt = seaIceSalinityFlux[c];
    const rk required = D(M(M(-salt, sfluxFactor), dt), layerThickness[top]);
    const rk allowed = 4.0 < S1 ? 4.0 : S1;
    if (allowed < required) {
        surfaceFluxRemoved[is] = A(surfaceFluxRemoved[is], M(M(S(1.0, D(allowed, required)), salt), sfluxFactor));
        surfaceFlux[is] = A(surfaceFlux[is], M(M(D(allowed, required), salt), sfluxFactor));
    } else {
        surfaceFlux[is] = A(surfaceFlux[is], M(salt, sfluxFactor));
    }
    if (thicknessFluxOn) {
        rainTemperatureFlux[c] = D(M(rainFlux[c], T1), rhoSw);
        evapTemperatureFlux[c] = D(M(evaporationFlux[c], T1), rhoSw);
        surfaceFluxRunoff[it] = D(M(riverRunoffFlux[c], T1 > 0.0 ? T1 : 0.0), rhoSw);
        seaIceTemperatureFlux[c] = 0.0;
        const rk without = A(A(rainTemperatureFlux[c], evapTemperatureFlux[c]), seaIceTemperatureFlux[c]);
        surfaceFlux[it] = A(surfaceFlux[it], without);
        totalFreshWaterTemperatureFlux[c] = A(without, surfaceFluxRunoff[it]);
    }
    penetrativeTemperatureFlux[c] = M(shortWaveHeatFlux[c], hfluxFactor);
}

// ocn_tracer_ideal_age_compute, cells 1..nCellsAll: every level ages at one
// second per second, the top one times the mask
extern "C" __global__ void ocn_ideal_age_e3sm(rk *tend, const rk *idealAgeMask, const rk *layerThickness,
                                             const int *minLevelCell, const int *maxLevelCell, int nCells, int nl,
                                             int nt)
{
    const int c = e3_thread();
    if (c >= nCells) return;
    for (int k = minLevelCell[c] - 1; k < maxLevelCell[c]; ++k) {
        const rk h = layerThickness[(size_t)c * nl + k];
        for (int n = 0; n < nt; ++n) {
            const size_t j = ((size_t)c * nl + k) * nt + n;
            tend[j] = A(tend[j], k == minLevelCell[c] - 1 ? M(idealAgeMask[(size_t)c * nt + n], h) : h);
        }
    }
}

// both short-wave routines, cells 1..nCellsArray(3): the flux left at the
// bottom of the column, from the fractions at the layers' interfaces
// (weights(nVertLevels+1), 1 at the surface), and with the energy fixer that
// flux added to the bottom level's temperature tendency
extern "C" __global__ void ocn_shortwave_bottom_e3sm(
    rk *tend, rk *bottomLayerFlux, const rk *weights, const rk *penetrativeTemperatureFlux, const int *minLevelCell,
    const int *maxLevelCell, int nCells, int nl, int nt, int indexT, int fixer)
{
    const int c = e3_thread();
    if (c >= nCells) return;
    const rk *w = weights + (size_t)c * (nl + 1);
    const int bottom = maxLevelCell[c];
    rk remaining = 1.0;
    for (int k = minLevelCell[c]; k <= bottom; ++k) remaining = S(remaining, S(w[k - 1], w[k]));
    bottomLayerFlux[c] = (bottom > 0 && remaining > 0.0) ? M(penetrativeTemperatureFlux[c], remaining) : 0.0;
    if (fixer && bottom > 0) {
        const size_t j = ((size_t)c * nl + bottom - 1) * nt + indexT - 1;
        tend[j] = A(tend[j], bottomLayerFlux[c]);
    }
}
