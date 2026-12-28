// MALI in E3SM: melting under ice shelves from ocean temperature or thermal
// forcing ('temperature_profile', 'ismip6' and 'ismip7').
//
// A modified derivative of E3SM's MALI (E3SM-Project/E3SM,
// f5749c3cb458d5501309bf31148ff08ce2136696), transcribed from
//   components/mpas-albany-landice/src/mode_forward/
//     mpas_li_iceshelf_melt.F:205-581    li_basal_melt_floating_ice
//                            :724-948    iceshelf_melt_param_from_temp_profile, ocean_freezing_temperature
//                            :968-1151   calc_iceshelf_draft_info
//                            :1170-1386  iceshelf_melt_ismip6
//                            :1464-1691  iceshelf_melt_ismip7
//     mpas_li_calving.F:5243-5348        li_flood_fill
//     mpas_li_ocean_extrap.F:1059-1071   li_is_tf_invalid
//   components/mpas-albany-landice/src/shared/mpas_li_constants.F
//     scyr and oceanFreezingTempDepthDependence
// Copyright (c) 2013-2018, Los Alamos National Security, LLC (LANS) and the
// University Corporation for Atmospheric Research (UCAR); BSD-3-Clause, the
// terms in licenses/LICENSE-MPAS-BSD-3-Clause.txt. This is not the version
// available from LANS and UCAR.
//
// Every operation is an explicit round-to-nearest intrinsic in the Fortran's
// evaluation order (gfortran -O0 -ffp-contract=off). RKIND = 4 unless
// MPAS_RKIND8 is defined; exp and sin are the shared glibc transcriptions
// the unit is prepended with (an RKIND 8 unit has sin only with the opt-in
// WOOF_GLIBC239_TRIG64). A sum over cells is one thread's, in cell order.
//
// Layout: a(nOceanLayers, nCells) is a[iCell*nOceanLayers + k]; connectivity
// is 1-based and a cell outside the block has no ice.

#ifdef MPAS_RKIND8
typedef double rk;
#define A(a,b) __dadd_rn((a),(b))
#define S(a,b) __dsub_rn((a),(b))
#define M(a,b) __dmul_rn((a),(b))
#define D(a,b) __ddiv_rn((a),(b))
#define LM_SQRT(x) __dsqrt_rn(x)
#define LM_ABS(x) fabs(x)
#define LM_FLOOR(x) floor(x)
#define LM_CEIL(x) ceil(x)
#define LM_EXP(x) glibc_exp(x)
#ifdef WOOF_GLIBC239_TRIG64
#define LM_SIN(x) g239::g239_sin(x)
#endif
#define LM_C(x) x
#define LM_EPSILON 2.220446049250313e-16
#else
typedef float rk;
#define A(a,b) __fadd_rn((a),(b))
#define S(a,b) __fsub_rn((a),(b))
#define M(a,b) __fmul_rn((a),(b))
#define D(a,b) __fdiv_rn((a),(b))
#define LM_SQRT(x) __fsqrt_rn(x)
#define LM_ABS(x) fabsf(x)
#define LM_FLOOR(x) floorf(x)
#define LM_CEIL(x) ceilf(x)
#define LM_EXP(x) gfk_exp(x)
#define LM_SIN(x) glibc_sinf(x)
#define LM_C(x) x##f
#define LM_EPSILON 1.1920929e-07f
#endif

#define LM_SCYR LM_C(31536000.0)
#define LM_PII LM_C(3.141592653589793)
#define LM_FREEZING_DEPTH LM_C(-7.53e-4)     // oceanFreezingTempDepthDependence
#define LM_E0 LM_C(0.036)
#define LM_STANTON LM_C(5.9e-4)
#define LM_BIN_WIDTH LM_C(10.0)
#define LM_BIN_MINIMUM LM_C(-4000.0)
#define LM_BINS 500
#define LM_BASINS 32

#define LM_MASK_DYNAMIC 2
#define LM_MASK_FLOATING 4
#define LM_MASK_DYNAMIC_MARGIN 16
#define LM_MASK_ICE 32

// the status word's bits: what the model stops on
#define LM_BELOW_BINS 1
#define LM_ABOVE_SEA 2
#define LM_NO_GROUNDING_LINE 4
#define LM_FLOATING 8
#define LM_NO_LEVELS 16
#define LM_INVALID_TF 32
#define LM_BAD_BASIN 64
#define LM_BAD_Z_OCEAN 128

__device__ __forceinline__ rk lm_max(rk a, rk b) { return a > b ? a : b; }
__device__ __forceinline__ rk lm_min(rk a, rk b) { return a < b ? a : b; }
__device__ __forceinline__ bool lm_has(int mask, int bit) { return (mask & bit) == bit; }

// ---------------------------------------------------------------- the connected ocean

// seedMask: open ocean; growMask: floating ice.
extern "C" __global__ void li_ocean_seed_e3sm(
    int *seedMask, int *growMask, const int *cellMask, const rk *bedTopography, rk seaLevel, int nCells)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= nCells) return;
    const bool seed = !lm_has(cellMask[c], LM_MASK_ICE) && bedTopography[c] < seaLevel;
    seedMask[c] = seed ? 1 : 0;
    growMask[c] = !seed && lm_has(cellMask[c], LM_MASK_FLOATING) ? 1 : 0;
}

// One sweep of the flood, in place: the set only grows, so its end does not
// depend on the order of the cells.
extern "C" __global__ void li_ocean_grow_e3sm(
    int *seedMask, int *changed, const int *growMask, const int *nEdgesOnCell, const int *cellsOnCell, int nCells,
    int maxEdges)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= nCells || growMask[c] == 0 || seedMask[c] == 1) return;
    for (int i = 0; i < nEdgesOnCell[c]; ++i) {
        const int nb = cellsOnCell[c * maxEdges + i];
        if (nb >= 1 && nb <= nCells && seedMask[nb - 1] == 1) {
            seedMask[c] = 1;
            changed[0] = 1;
            return;
        }
    }
}

// ---------------------------------------------------------------- 'temperature_profile'

__device__ __forceinline__ rk lm_freezing(rk depth)
{
    return A(S(LM_C(0.0901), M(LM_C(0.0575), LM_C(34.4))), M(LM_C(7.61e-4), depth));
}

// The profile's temperature between the two depths of the thermocline.
__device__ __forceinline__ rk lm_thermocline(rk z, rk top, rk bottom, rk tTop, rk tBottom)
{
    if (z >= top) return tTop;
    if (z <= bottom) return tBottom;
    return A(D(M(S(tTop, tBottom), S(z, bottom)), S(top, bottom)), tBottom);
}

// p: melt scale factor, sill elevation, plume thickness, draft slope, upper depth and
// temperature, lower depth and temperature, variability amplitude, period, phase.
// profile: GLdepth, CFdepth, thermocline top and bottom, TSill, TGL, zeta, TFmean.
__device__ __forceinline__ rk lm_plume_forcing(rk z, const rk *p, const rk *profile)
{
    const rk tCavity = z < p[1] ? profile[4] : lm_thermocline(z, profile[2], profile[3], p[5], p[7]);
    const rk tFreeze = lm_freezing(z);
    const rk entrained = M(LM_E0, p[3]);
    const rk tInfinity = D(A(M(entrained, tCavity), M(LM_STANTON, tFreeze)), A(entrained, LM_STANTON));
    const rk tPlume = A(tInfinity, M(S(profile[5], tInfinity),
                                     LM_EXP(lm_min(D(M(LM_C(-1.0), S(z, profile[0])), profile[6]), LM_C(0.0)))));
    return S(tPlume, tFreeze);
}

// The shelves' mean grounding line and calving front depths, then the plume's
// mean thermal forcing between them. One thread.
extern "C" __global__ void li_temperature_profile_e3sm(
    rk *profile, int *status, rk *binDepthSum, rk *binWeight, const int *cellMask, const rk *lowerSurface,
    const rk *areaCell, const int *nEdgesOnCell, const int *cellsOnCell, const rk *p, rk glFraction, rk seaLevel,
    rk daysSinceStart, int nCells, int maxEdges)
{
    const int nBins = (int)LM_CEIL(D(S(seaLevel, LM_BIN_MINIMUM), LM_BIN_WIDTH));
    for (int b = 0; b < LM_BINS; ++b) { binDepthSum[b] = LM_C(0.0); binWeight[b] = LM_C(0.0); }
    int flags = 0;
    rk frontDepth = LM_C(0.0), frontArea = LM_C(0.0);
    for (int c = 0; c < nCells; ++c) {
        const int mask = cellMask[c];
        if (!lm_has(mask, LM_MASK_FLOATING)) continue;
        flags |= LM_FLOATING;
        if (lm_has(mask, LM_MASK_DYNAMIC)) {
            for (int i = 0; i < nEdgesOnCell[c]; ++i) {
                const int nb = cellsOnCell[c * maxEdges + i];
                if (nb < 1 || nb > nCells) continue;
                const int other = cellMask[nb - 1];
                if (lm_has(other, LM_MASK_FLOATING) || !lm_has(other, LM_MASK_ICE)) continue;
                if (lowerSurface[c] < LM_BIN_MINIMUM) { status[0] = flags | LM_BELOW_BINS; return; }
                if (lowerSurface[c] > seaLevel) { status[0] = flags | LM_ABOVE_SEA; return; }
                const int bin = (int)LM_FLOOR(D(S(lowerSurface[c], LM_BIN_MINIMUM), LM_BIN_WIDTH));
                const rk weight = LM_SQRT(areaCell[c]);
                if (bin < LM_BINS) {
                    binDepthSum[bin] = A(binDepthSum[bin], M(lowerSurface[c], weight));
                    binWeight[bin] = A(binWeight[bin], weight);
                }
                break;
            }
        }
        if (lm_has(mask, LM_MASK_DYNAMIC_MARGIN)) {
            frontDepth = A(frontDepth, M(lowerSurface[c], areaCell[c]));
            frontArea = A(frontArea, areaCell[c]);
        }
    }
    rk total = LM_C(0.0);
    for (int b = 0; b < nBins; ++b) total = A(total, binWeight[b]);
    bool found = false;
    rk depthSum = LM_C(0.0), weightSum = LM_C(0.0);
    for (int b = 0; b < nBins && total > LM_C(0.0); ++b) {
        depthSum = A(depthSum, binDepthSum[b]);
        weightSum = A(weightSum, binWeight[b]);
        if (D(weightSum, total) > glFraction) { found = true; break; }
    }
    if (!found) { status[0] = flags | LM_NO_GROUNDING_LINE; return; }
    const rk zGL = D(depthSum, weightSum);
    const rk zFront = frontArea > LM_C(0.0) ? D(frontDepth, frontArea) : LM_C(0.0);

    rk offset = LM_C(0.0);
#ifdef LM_SIN
    if (p[8] != LM_C(0.0))
        offset = M(p[8], LM_SIN(A(M(D(M(LM_C(2.0), LM_PII), p[9]), D(daysSinceStart, LM_C(365.0))),
                                  M(M(LM_C(2.0), LM_PII), p[10]))));
#endif
    const rk top = A(p[4], offset), bottom = A(p[6], offset);
    profile[0] = zGL;
    profile[1] = zFront;
    profile[2] = top;
    profile[3] = bottom;
    profile[4] = lm_thermocline(p[1], top, bottom, p[5], p[7]);
    profile[5] = zGL < p[1] ? profile[4] : lm_thermocline(zGL, top, bottom, p[5], p[7]);
    profile[6] = D(M(p[3], p[2]), A(M(LM_E0, p[3]), LM_STANTON));
    rk sum = LM_C(0.0);
    int levels = 0;
    for (int z = (int)LM_CEIL(zGL); z <= (int)LM_FLOOR(zFront); ++z) {
        ++levels;
        sum = A(sum, lm_plume_forcing((rk)z, p, profile));
    }
    if (levels == 0) { status[0] = flags | LM_NO_LEVELS; return; }
    profile[7] = D(sum, (rk)levels);
    status[0] = flags;
}

extern "C" __global__ void li_temperature_profile_melt_e3sm(
    rk *floatingBasalMassBal, const rk *profile, const int *cellMask, const int *connectedOceanMask,
    const rk *lowerSurface, const rk *p, rk seaLevel, rk rhoi, int nCells)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= nCells) return;
    rk melt = LM_C(0.0);
    if (lm_has(cellMask[c], LM_MASK_FLOATING) && !(lowerSurface[c] > LM_C(-20.0)))
        melt = M(M(p[0], profile[7]), lm_plume_forcing(S(lowerSurface[c], seaLevel), p, profile));
    floatingBasalMassBal[c] = M(D(M(M(melt, LM_C(-1.0)), rhoi), LM_SCYR), (rk)connectedOceanMask[c]);
}

// ---------------------------------------------------------------- 'ismip6' and 'ismip7'

// The thermal forcing (and, for 'ismip7', the salinity) at the ice draft.
// The two routines interpolate in different orders. An error sets its bit's
// own word of status, so that no two threads write different values to one.
extern "C" __global__ void li_ocean_at_draft_e3sm(
    rk *TFdraft, rk *Sdraft, int *status, const int *cellMask, const int *connectedOceanMask, const rk *lowerSurface,
    const rk *bedTopography, const int *basin, const rk *zOcean, const rk *TFocean, const rk *Socean, rk invalidTF,
    rk constantSalinity, int ismip7, int dataSalinity, int nCells, int nLayers)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= nCells) return;
    if (c == 0) {
        bool negative = false, positive = false;
        for (int k = 0; k < nLayers; ++k) {
            if (zOcean[k] < LM_C(0.0)) negative = true;
            if (zOcean[k] > LM_C(0.0)) positive = true;
        }
        if (!negative || (positive && !ismip7)) status[2] = LM_BAD_Z_OCEAN;
    }
    rk tf = LM_C(0.0), salinity = LM_C(0.0);
    if (lm_has(cellMask[c], LM_MASK_FLOATING) && connectedOceanMask[c] == 1) {
        const rk draft = lowerSurface[c];
        const rk *t = TFocean + (size_t)c * nLayers;
        const rk *s = Socean + (size_t)c * nLayers;
        int above = 0;                                  // ksup, 1-based
        for (int k = 1; k <= nLayers; ++k) if (zOcean[k - 1] >= draft) above = k;
        if (above >= 1) {
            const rk eps = M(M(LM_C(10.0), LM_EPSILON), lm_max(LM_ABS(t[above - 1]), LM_ABS(invalidTF)));
            if (LM_ABS(S(t[above - 1], invalidTF)) < eps) status[0] = LM_INVALID_TF;
        }
        if (above == 0) {
            tf = t[0];
            if (dataSalinity) salinity = s[0];
        } else if (above == nLayers || zOcean[above] < bedTopography[c]) {
            tf = S(t[above - 1], M(S(zOcean[above - 1], draft), LM_FREEZING_DEPTH));
            if (dataSalinity) salinity = s[above - 1];
        } else {
            const rk zUp = zOcean[above - 1], zLow = zOcean[above];
            if (ismip7) {
                const rk deep = D(S(zUp, draft), S(zUp, zLow)), shallow = D(S(draft, zLow), S(zUp, zLow));
                tf = A(M(deep, t[above]), M(shallow, t[above - 1]));
                if (dataSalinity) salinity = A(M(deep, s[above]), M(shallow, s[above - 1]));
            } else {
                tf = D(A(M(S(zUp, draft), t[above]), M(S(draft, zLow), t[above - 1])), S(zUp, zLow));
            }
        }
        if (ismip7 && !dataSalinity) salinity = constantSalinity;
        if (!ismip7 && (basin[c] < 0 || basin[c] >= LM_BASINS)) status[1] = LM_BAD_BASIN;
    }
    TFdraft[c] = tf;
    if (ismip7) Sdraft[c] = salinity;
}

// Each basin's mean thermal forcing: one thread a basin.
extern "C" __global__ void li_basin_mean_e3sm(
    rk *meanTF, const rk *TFdraft, const rk *areaCell, const int *basin, const int *cellMask,
    const int *connectedOceanMask, int nCells)
{
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= LM_BASINS) return;
    rk sum = LM_C(0.0), area = LM_C(0.0);
    for (int c = 0; c < nCells; ++c) {
        if (basin[c] != b || !lm_has(cellMask[c], LM_MASK_FLOATING) || connectedOceanMask[c] != 1) continue;
        sum = A(sum, M(areaCell[c], TFdraft[c]));
        area = A(area, areaCell[c]);
    }
    meanTF[b] = area > LM_C(0.0) ? D(sum, area) : LM_C(0.0);
}

extern "C" __global__ void li_ismip6_melt_e3sm(
    rk *floatingBasalMassBal, const rk *TFdraft, const rk *meanTF, const rk *deltaT, const rk *offset,
    const int *basin, const int *cellMask, const int *connectedOceanMask, rk coef, int nCells)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= nCells) return;
    rk melt = LM_C(0.0);
    if (lm_has(cellMask[c], LM_MASK_FLOATING) && connectedOceanMask[c] == 1) {
        // a basin number outside the table is refused once the status is read
        const rk mean = basin[c] >= 0 && basin[c] < LM_BASINS ? meanTF[basin[c]] : LM_C(0.0);
        melt = A(M(M(M(LM_C(-1.0), coef), A(TFdraft[c], deltaT[c])), LM_ABS(A(mean, deltaT[c]))), offset[c]);
    }
    floatingBasalMassBal[c] = M(melt, (rk)connectedOceanMask[c]);
}

extern "C" __global__ void li_ismip7_melt_e3sm(
    rk *floatingBasalMassBal, const rk *TFdraft, const rk *Sdraft, const rk *deltaT, const int *cellMask,
    const int *connectedOceanMask, rk coef, int nCells)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= nCells) return;
    rk melt = LM_C(0.0);
    if (lm_has(cellMask[c], LM_MASK_FLOATING) && connectedOceanMask[c] == 1) {
        const rk tf = A(TFdraft[c], deltaT[c]);
        melt = M(M(M(M(LM_C(-1.0), coef), Sdraft[c]), LM_ABS(tf)), tf);
    }
    floatingBasalMassBal[c] = M(melt, (rk)connectedOceanMask[c]);
}
