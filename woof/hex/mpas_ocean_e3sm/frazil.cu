// E3SM v3.2.0 MPAS-Ocean: the frazil ice arrays, beside
// ../mpas_ocean/frazil_v842.cu, which is prepended (RKIND 8).
//
// A modified derivative of E3SM v3.2.0 (E3SM-Project/E3SM,
// 648b167b7f95267a159a9fdee25faf604c2bfc4f), transcribed from
// components/mpas-ocean/src/shared/
//   mpas_ocn_frazil_forcing.F (ocn_frazil_forcing_build_arrays)
//   mpas_ocn_equation_of_state.F (ocn_freezing_temperature)
// Copyright (c) 2013-2019, Los Alamos National Security, LLC (LANS) and the
// University Corporation for Atmospheric Research (UCAR); BSD-3-Clause, the
// terms in licenses/LICENSE-MPAS-BSD-3-Clause.txt. This is not the version
// available from LANS and UCAR.
//
// The rules and the layout are frazil_v842.cu's. Columns start at the top level.

// ocn_freezing_temperature: c = coeff_0, coeff_S, coeff_p, coeff_pS, coeff_mushy
__device__ __forceinline__ rk fz_freezing_e3sm(rk salinity, rk pressure, const rk *c)
{
    const rk linear = A(A(A(c[0], M(c[1], salinity)), M(c[2], pressure)), M(M(c[3], pressure), salinity));
    return A(linear, D(M(c[4], salinity), S(1.0, D(salinity, 1.0e3))));
}

// ocn_frazil_forcing_build_arrays' column loop, cells 1..nCellsArray(2). The
// three tendencies and lowSalinityFrazilIce are zeroed over the whole array
// first (the caller).
// p = heat_of_fusion, ice_density, fractional_thickness_limit, maximum_depth,
//     specific_heat_sea_water, sea_ice_reference_salinity,
//     maximum_freezing_temperature, rho_sw, dt, ice_porosity;
// freeze = the open ocean's five coefficients, then the land-ice cavity's.
// carry: a skipped column keeps its accumulated ice and has no flux (E3SM
// leaves time level 2 and the flux as they were). closeHeat: melted frazil
// gives back what forming it took, latent heat alone (E3SM adds the melted
// water's freezing point, which no term took out).
extern "C" __global__ void ocn_frazil_build_arrays_e3sm(
    rk *frazilLayerThicknessTendency, rk *frazilTemperatureTendency, rk *frazilSalinityTendency,
    rk *lowSalinityFrazilIce, rk *frazilIceFreshwaterFlux, rk *accumulatedFrazilIceMassNew,
    rk *accumulatedFrazilIceSalinityNew, rk *accumulatedLandIceFrazilMassNew, const rk *accumulatedFrazilIceMassOld,
    const rk *accumulatedFrazilIceSalinityOld, const rk *accumulatedLandIceFrazilMassOld, const rk *layerThickness,
    const rk *ssh, const rk *activeTracers, const rk *zMid, const rk *density, const rk *pressure,
    const int *landIceMask, const int *landIceFloatingMask, const int *maxLevelCell, const rk *p, const rk *freeze,
    int nCells, int nl, int nTracers, int indexT, int indexS, int inOpenOcean, int underLandIceOn, int withLandIce,
    int usePorosity, int carry, int closeHeat)
{
    const int iCell = fz_thread();
    if (iCell >= nCells) return;
    if (carry) {
        accumulatedFrazilIceMassNew[iCell] = accumulatedFrazilIceMassOld[iCell];
        accumulatedFrazilIceSalinityNew[iCell] = accumulatedFrazilIceSalinityOld[iCell];
        accumulatedLandIceFrazilMassNew[iCell] = accumulatedLandIceFrazilMassOld[iCell];
        frazilIceFreshwaterFlux[iCell] = 0.0;
    }
    const rk heatOfFusion = p[0], iceDensity = p[1], thicknessLimit = p[2], maximumDepth = p[3];
    const rk cpSw = p[4], seaIceSalinity = p[5], maximumFreezing = p[6], rhoSw = p[7], dt = p[8];
    const rk porosity = M((rk)usePorosity, p[9]), solid = (rk)(1 - usePorosity);
    const bool underLandIce = withLandIce && landIceMask[iCell] == 1;
    const bool underFloatingLandIce = withLandIce && landIceFloatingMask[iCell] == 1;
    if (underFloatingLandIce && !underLandIceOn) return;
    if (!underLandIce && !inOpenOcean) return;
    if (underLandIce && !underFloatingLandIce) return;
    const int mlc = maxLevelCell[iCell];
    const rk *T = activeTracers + (size_t)iCell * nl * nTracers + (indexT - 1);
    const rk *Sal = activeTracers + (size_t)iCell * nl * nTracers + (indexS - 1);
    const rk *h = layerThickness + (size_t)iCell * nl;

    // the deepest level shallower than the maximum depth below the surface
    int kBottomFrazil = mlc;
    const rk depthLimit = A(-ssh[iCell], maximumDepth);
    for (int k = mlc; k >= 1; --k) {
        if (-zMid[(size_t)iCell * nl + k - 1] < depthLimit) {
            kBottomFrazil = k;
            break;
        }
    }
    rk columnTemperatureMin = 1.0e30;
    for (int k = 1; k <= kBottomFrazil; ++k) {
        const rk t = T[(size_t)(k - 1) * nTracers];
        if (t < columnTemperatureMin) columnTemperatureMin = t;
    }
    if (columnTemperatureMin > maximumFreezing) return;

    const rk *coeffs = underLandIce ? freeze + 5 : freeze;
    const rk fusionIce = M(heatOfFusion, iceDensity), cpRho = M(cpSw, rhoSw);
    rk sumThickness = 0.0, sumSalt = 0.0;
    for (int k = kBottomFrazil; k >= 1; --k) {
        const size_t at = (size_t)iCell * nl + k - 1;
        const rk t = T[(size_t)(k - 1) * nTracers], s = Sal[(size_t)(k - 1) * nTracers];
        const rk freezing = fz_freezing_e3sm(s, pressure[at], coeffs);
        const rk potential = M(M(M(h[k - 1], cpSw), rhoSw), S(t, freezing));
        const rk freezingEnergy = fz_max(0.0, -potential);
        const rk meltingEnergy = fz_max(0.0, potential);
        if (freezingEnergy > 0.0) {
            rk frazilSalinity = M(porosity, s);
            if (!underLandIce) frazilSalinity = A(frazilSalinity, M(seaIceSalinity, solid));
            frazilSalinity = fz_min(frazilSalinity, s);
            rk newThickness = D(freezingEnergy, fusionIce);
            newThickness = fz_min(newThickness, M(h[k - 1], thicknessLimit));
            const rk newSalt = M(newThickness, frazilSalinity);
            frazilLayerThicknessTendency[at] = D(D(-M(newThickness, iceDensity), density[at]), dt);
            frazilSalinityTendency[at] = D(-newSalt, dt);
            frazilTemperatureTendency[at] = D(D(M(M(newThickness, heatOfFusion), iceDensity), cpRho), dt);
            sumThickness = A(sumThickness, newThickness);
            sumSalt = A(sumSalt, newSalt);
        } else if (sumThickness > 0.0) {
            rk melted = D(meltingEnergy, fusionIce);
            melted = fz_min(melted, sumThickness);
            melted = fz_min(melted, M(h[k - 1], thicknessLimit));
            const rk meltedSalt = M(melted, D(sumSalt, sumThickness));
            frazilLayerThicknessTendency[at] = D(D(M(melted, iceDensity), density[at]), dt);
            frazilSalinityTendency[at] = D(meltedSalt, dt);
            const rk latent = -D(D(M(M(melted, heatOfFusion), iceDensity), cpRho), dt);
            frazilTemperatureTendency[at] = closeHeat ? latent : A(latent, D(M(melted, freezing), dt));
            sumSalt = fz_max(0.0, S(sumSalt, meltedSalt));
            sumThickness = fz_max(0.0, S(sumThickness, melted));
        }
    }
    const rk mass = M(sumThickness, iceDensity);
    accumulatedFrazilIceMassNew[iCell] = A(accumulatedFrazilIceMassOld[iCell], mass);
    accumulatedFrazilIceSalinityNew[iCell] = A(accumulatedFrazilIceSalinityOld[iCell], M(solid, sumSalt));
    if (underLandIce) {
        frazilIceFreshwaterFlux[iCell] = D(-mass, dt);
        accumulatedLandIceFrazilMassNew[iCell] = A(accumulatedLandIceFrazilMassOld[iCell], mass);
    }
    if (sumThickness > 0.0 && usePorosity >= 1) {
        // the brine beyond the ice's reference salinity goes to the top level
        const rk iceSalt = M(sumThickness, underLandIce ? 0.0 : seaIceSalinity);
        if (iceSalt > sumSalt) {
            lowSalinityFrazilIce[iCell] = S(iceSalt, sumSalt);
            accumulatedFrazilIceSalinityNew[iCell] = A(accumulatedFrazilIceSalinityOld[iCell], fz_max(0.0, sumSalt));
        } else {
            const size_t top = (size_t)iCell * nl;
            frazilSalinityTendency[top] = A(frazilSalinityTendency[top], D(fz_max(0.0, S(sumSalt, iceSalt)), dt));
            accumulatedFrazilIceSalinityNew[iCell] = A(accumulatedFrazilIceSalinityOld[iCell], iceSalt);
        }
    }
}

// config_frazil_use_surface_pressure, with E3SM's gravity
extern "C" __global__ void ocn_frazil_surface_pressure_e3sm(
    rk *frazilSurfacePressure, const rk *accumulatedFrazilIceMassNew, int nCells, rk gravity)
{
    const int iCell = fz_thread();
    if (iCell >= nCells) return;
    frazilSurfacePressure[iCell] = M(accumulatedFrazilIceMassNew[iCell], gravity);
}

// landIceFreshwaterFluxTotal with the frazil under the floating ice, cells 1..nCells
extern "C" __global__ void ocn_frazil_land_ice_total_e3sm(
    rk *landIceFreshwaterFluxTotal, const rk *landIceFreshwaterFlux, const int *landIceFloatingMask,
    const rk *frazilIceFreshwaterFlux, int nCells)
{
    const int c = fz_thread();
    if (c >= nCells) return;
    landIceFreshwaterFluxTotal[c] = A(landIceFreshwaterFlux[c], M((rk)landIceFloatingMask[c],
                                                                  frazilIceFreshwaterFlux[c]));
}
