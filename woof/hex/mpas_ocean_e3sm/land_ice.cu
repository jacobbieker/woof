// E3SM v3.2.0 MPAS-Ocean: what its land-ice fluxes and subglacial runoff need
// beside ../mpas_ocean/land_ice_v842.cu, which is prepended with
// WOOF_E3SM_OCEAN (RKIND 8).
//
// A modified derivative of E3SM v3.2.0 (E3SM-Project/E3SM,
// 648b167b7f95267a159a9fdee25faf604c2bfc4f), transcribed from
// components/mpas-ocean/src/shared/
//   mpas_ocn_diagnostics.F (ocn_compute_land_ice_flux_input_fields)
//   mpas_ocn_surface_land_ice_fluxes.F (build_arrays, _thick, _active_tracers)
//   mpas_ocn_surface_bulk_forcing.F (the subglacial runoff's fluxes)
//   mpas_ocn_thick_surface_flux.F (its thickness tendency)
//   mpas_ocn_forcing.F (ocn_forcing_build_fraction_absorbed_array)
//   mpas_ocn_effective_density_in_land_ice.F
// Copyright (c) 2013-2019, Los Alamos National Security, LLC (LANS) and the
// University Corporation for Atmospheric Research (UCAR); BSD-3-Clause, the
// terms in licenses/LICENSE-MPAS-BSD-3-Clause.txt. This is not the version
// available from LANS and UCAR.
//
// The rules and the layout are land_ice_v842.cu's. Columns start at the top level.

// landIceDraftForSsh, cells 1..nCells: the draft that floats the ice's
// pressure ('pressure-dependent'), or the given one ('data')
extern "C" __global__ void ocn_li_draft_e3sm(
    rk *landIceDraftForSsh, const rk *landIcePressure, const rk *landIceDraft, int nCells, int fromPressure,
    rk rhoGravity)
{
    const int c = li_thread();
    if (c >= nCells) return;
    landIceDraftForSsh[c] = fromPressure ? D(-landIcePressure[c], rhoGravity) : landIceDraft[c];
}

// the top drag's magnitude, cells 1..nCells
extern "C" __global__ void ocn_li_top_drag_magnitude_e3sm(
    rk *topDragMagnitude, const rk *kineticEnergyCell, const rk *landIceFraction, int nCells, int nl, rk rhoSw,
    rk topDragCoeff)
{
    const int c = li_thread();
    if (c >= nCells) return;
    topDragMagnitude[c] = M(M(M(M(rhoSw, landIceFraction[c]), 2.0), topDragCoeff), kineticEnergyCell[(size_t)c * nl]);
}

// the friction velocity with Jourdain et al.'s tidal term, cells 1..nCells
extern "C" __global__ void ocn_li_friction_velocity_e3sm(
    rk *landIceFrictionVelocity, const rk *kineticEnergyCell, const rk *velocityTidalRMS, int nCells, int nl,
    rk topDragCoeff, rk alpha, rk a0, rk u0)
{
    const int c = li_thread();
    if (c >= nCells) return;
    const rk tide = A(M(a0, velocityTidalRMS[c]), u0);
    landIceFrictionVelocity[c] = SQRT(M(topDragCoeff, A(M(2.0, kineticEnergyCell[(size_t)c * nl]),
                                                        M(M(alpha, alpha), M(tide, tide)))));
}

// 'data': a prescribed flux taken into the pool's (scaling 1), cells 1..nCells
extern "C" __global__ void ocn_li_data_flux_e3sm(rk *flux, const rk *data, int nCells)
{
    const int c = li_thread();
    if (c >= nCells) return;
    flux[c] = M(1.0, data[c]);
}

// accumulated mass (new = old - dt*flux) or heat (new = old + dt*flux), cells 1..nCells
extern "C" __global__ void ocn_li_accumulate_e3sm(
    rk *accumulatedNew, const rk *accumulatedOld, const rk *flux, int nCells, int subtract, rk dt)
{
    const int c = li_thread();
    if (c >= nCells) return;
    const rk change = M(dt, flux[c]);
    accumulatedNew[c] = subtract ? S(accumulatedOld[c], change) : A(accumulatedOld[c], change);
}

// the subglacial runoff's thickness flux, cells 1..nCells
extern "C" __global__ void ocn_li_runoff_thickness_flux_e3sm(
    rk *surfaceThicknessFluxSubglacialRunoff, const rk *subglacialRunoffFlux, int nCells, rk rhoSw)
{
    const int c = li_thread();
    if (c >= nCells) return;
    surfaceThicknessFluxSubglacialRunoff[c] = D(subglacialRunoffFlux[c], rhoSw);
}

// its temperature and salinity fluxes, cells 1..nCells: the prescribed values,
// or fresh water at its freezing point under the ice; the temperature flux
// joins the coupler's fresh-water total
extern "C" __global__ void ocn_li_runoff_tracer_flux_e3sm(
    rk *flux, rk *totalFreshWaterTemperatureFlux, const rk *subglacialRunoffFlux, const rk *landIcePressure,
    const rk *cavity, int nCells, int nTracers, int iT, int iS, int givenT, int givenS, rk temperature, rk salinity,
    rk rhoSw)
{
    const int c = li_thread();
    if (c >= nCells) return;
    const rk t = givenT ? temperature : li_freezing(0.0, landIcePressure[c], cavity);
    rk *f = flux + (size_t)c * nTracers;
    f[iT - 1] = D(M(subglacialRunoffFlux[c], t), rhoSw);
    f[iS - 1] = givenS ? D(M(subglacialRunoffFlux[c], salinity), rhoSw) : 0.0;
    totalFreshWaterTemperatureFlux[c] = A(totalFreshWaterTemperatureFlux[c], f[iT - 1]);
}

// the runoff's flux into the thickness tendency by its fractions, cells
// 1..nCells: what they leave goes to the bottom layer
extern "C" __global__ void ocn_li_runoff_thickness_tend_e3sm(
    rk *tend, const rk *fraction, const rk *flux, const int *maxLevelCell, int nCells, int nl)
{
    const int c = li_thread();
    if (c >= nCells) return;
    const int bottom = maxLevelCell[c];
    rk remaining = 1.0;
    for (int k = 0; k < bottom; ++k) {
        const size_t at = (size_t)c * nl + k;
        remaining = S(remaining, fraction[at]);
        tend[at] = A(tend[at], M(flux[c], fraction[at]));
    }
    if (bottom > 0 && remaining > 0.0) {
        const size_t at = (size_t)c * nl + bottom - 1;
        tend[at] = A(tend[at], M(remaining, flux[c]));
    }
}

__device__ __forceinline__ rk li_transmission(rk z, rk attenuation)
{
    return glibc_exp(li_max(D(z, attenuation), -100.0));
}

// fractionAbsorbedSubglacialRunoff, cells 1..nCells. location: 1 'top',
// 2 'uniform' (by thickness), 3 'bottom' (the depth from the sea bed up)
extern "C" __global__ void ocn_li_runoff_fraction_e3sm(
    rk *fraction, const rk *layerThickness, const rk *attenuation, const int *maxLevelCell, int nCells, int nl,
    int location)
{
    const int c = li_thread();
    if (c >= nCells) return;
    const rk *h = layerThickness + (size_t)c * nl;
    rk *f = fraction + (size_t)c * nl;
    const int bottom = maxLevelCell[c];
    rk zTop = 0.0;
    if (location == 2) {
        for (int k = 0; k < bottom; ++k) zTop = A(zTop, h[k]);
        for (int k = 0; k < bottom; ++k) f[k] = D(h[k], zTop);
        return;
    }
    rk above = li_transmission(zTop, attenuation[c]);
    for (int i = 0; i < bottom; ++i) {
        const int k = location == 1 ? i : bottom - 1 - i;
        zTop = S(zTop, h[k]);
        const rk below = li_transmission(zTop, attenuation[c]);
        f[k] = S(above, below);
        above = below;
    }
}

// ocn_effective_density_in_land_ice_update's scratch, cells 1..nCells
extern "C" __global__ void ocn_li_effective_density_scratch_e3sm(
    rk *scratch, const rk *landIcePressure, const rk *sshNew, const rk *effectiveDensityCur,
    const int *landIceFloatingMask, int nCells, rk gravity)
{
    const int c = li_thread();
    if (c >= nCells) return;
    scratch[c] = landIceFloatingMask[c] == 1 ? D(-landIcePressure[c], M(sshNew[c], gravity)) : effectiveDensityCur[c];
}
// and its mean over the neighbours that exist, cells 1..nCells (owned)
extern "C" __global__ void ocn_li_effective_density_e3sm(
    rk *effectiveDensityNew, const rk *scratch, const int *cellsOnCell, const int *nEdgesOnCell, const int *cellMask,
    int nCells, int nCellsAll, int nl, int maxEdges)
{
    const int c = li_thread();
    if (c >= nCells) return;
    rk weightSum = 1.0, value = scratch[c];
    for (int i = 0; i < nEdgesOnCell[c]; ++i) {
        const int cell2 = cellsOnCell[(size_t)c * maxEdges + i] - 1;
        if (cell2 >= nCellsAll) continue;
        const rk mask = (rk)cellMask[(size_t)cell2 * nl];
        value = A(value, M(mask, scratch[cell2]));
        weightSum = A(weightSum, mask);
    }
    effectiveDensityNew[c] = D(value, weightSum);
}
