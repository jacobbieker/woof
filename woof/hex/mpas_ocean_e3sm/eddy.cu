// E3SM v3.2.0 MPAS-Ocean: the eddy fields ocn_forward_mode_run computes
// before each step, and the GM / submesoscale pieces of the step.
//
// A modified derivative of E3SM v3.2.0 (E3SM-Project/E3SM,
// 648b167b7f95267a159a9fdee25faf604c2bfc4f), transcribed from
//   components/mpas-ocean/src/shared/mpas_ocn_eddy_parameterization_helpers.F
//     (ocn_eddy_compute_mixed_layer_depth, ocn_eddy_compute_buoyancy_gradient)
//   components/mpas-ocean/src/shared/mpas_ocn_submesoscale_eddies.F
//     (ocn_submesoscale_init, ocn_submesoscale_compute_velocity)
//   components/mpas-ocean/src/shared/mpas_ocn_gm.F (ocn_GM_init,
//     ocn_GM_compute_Bolus_velocity's GM part, tridiagonal_solve)
//   components/mpas-ocean/src/shared/mpas_ocn_diagnostics.F
//     (ocn_diagnostic_solve_GMvel, ocn_diagnostic_solve_MLEvel)
// E3SM: Copyright 2024, UChicago Argonne, LLC, BSD-3-Clause, the terms in
// licenses/LICENSE-E3SM-BSD-3-Clause.txt; MPAS-Ocean:
// Copyright (c) 2013-2019, Los Alamos National Security, LLC (LANS) and the
// University Corporation for Atmospheric Research (UCAR); BSD-3-Clause, the
// terms in licenses/LICENSE-MPAS-BSD-3-Clause.txt. This is not the version
// available from LANS and UCAR.
//
// Appended to split_step.cu (its rk type, A/S/M/D round-to-nearest
// intrinsics, e3_max/e3_min, E3_COS and the binary64 glibc_pow): the same
// conventions, k 0-based, a(nVertLevels, nCells+1) is a[iCell*nl + k],
// a(nVertLevels+1, ...) a[i*(nl+1) + k]. x**2.0 (a real exponent) is
// glibc's pow, as gfortran calls it; x**2 (an integer one) x*x. A default
// real literal (1.0E-15 in the Visbeck kappa) is its binary32 word widened.

// ocn_GM_init, edges 1..nEdges: betaEdge, the closure's starting
// gmBolusKappa (kappaInit) and the horizontal taper (taper 0 'none' or
// 'RossbyRadius': 1; 1 'ramp')
extern "C" __global__ void ocn_gm_init_e3sm(
    rk *betaEdge, rk *gmBolusKappa, rk *gmHorizontalTaper, const rk *latEdge, const rk *dcEdge, int nEdges,
    rk omega, rk sphereRadius, rk kappaInit, int taper, rk rampMin, rk rampMax)
{
    const int e = e3_thread();
    if (e >= nEdges) return;
    betaEdge[e] = D(M(M(2.0, omega), E3_COS(latEdge[e])), sphereRadius);
    gmBolusKappa[e] = kappaInit;
    if (taper == 0) {
        gmHorizontalTaper[e] = 1.0;
    } else {
        const rk coef = D(1.0, S(rampMax, rampMin));
        const rk dc = dcEdge[e];
        if (dc <= rampMin) gmHorizontalTaper[e] = 0.0;
        else if (dc >= rampMax) gmHorizontalTaper[e] = 1.0;
        else gmHorizontalTaper[e] = M(coef, S(dc, rampMin));
    }
}

// ocn_eddy_compute_mixed_layer_depth, config_eddyMLD_use_old, cells
// 1..nCellsAll: the reference density interpolated in pressure (less the
// land ice's, and the depth then less its draft), the depth where the potential density
// departs from it by the threshold
extern "C" __global__ void ocn_eddy_mld_old_e3sm(
    rk *dThreshMLD, int *indMLD, const rk *pressure, const rk *potentialDensity, const rk *zMid,
    const int *maxLevelCell, int nCells, int nl, rk refPressure, rk threshold,
    const rk *landIcePressure, const rk *landIceDraftForSsh, int withLandIce)
{
    const int c = e3_thread();
    if (c >= nCells) return;
    const int b = c * nl, kmax = maxLevelCell[c];
    const rk ice = withLandIce ? landIcePressure[c] : 0.0, draft = withLandIce ? fabs(landIceDraftForSsh[c]) : 0.0;
    int refIndex = kmax;
    rk den = 0.0;
    for (int k = 1; k <= kmax - 1; ++k) {
        const rk below = withLandIce ? S(pressure[b + k], ice) : pressure[b + k];
        if (below > refPressure) {
            const rk above = withLandIce ? S(pressure[b + k - 1], ice) : pressure[b + k - 1];
            const rk c2 = D(S(potentialDensity[b + k], potentialDensity[b + k - 1]),
                            S(below, above));
            const rk c1 = S(potentialDensity[b + k - 1], M(c2, above));
            den = A(M(c2, refPressure), c1);
            refIndex = k;
            break;
        }
    }
    for (int k = refIndex; k <= kmax - 1; ++k) {
        if (fabs(S(potentialDensity[b + k], den)) >= threshold) {
            const rk dVp1 = fabs(S(potentialDensity[b + k], den));
            const rk dV = fabs(S(potentialDensity[b + k - 1], den));
            const rk c2 = D(S(zMid[b + k], zMid[b + k - 1]), S(dVp1, dV));
            const rk c1 = S(zMid[b + k - 1], M(c2, dV));
            rk mld = A(M(c2, threshold), c1);
            mld = e3_max(mld, zMid[b + k]);
            dThreshMLD[c] = fabs(e3_min(mld, zMid[b + k - 1]));
            if (withLandIce) dThreshMLD[c] = S(dThreshMLD[c], draft);
            indMLD[c] = k + 1;
            return;
        }
    }
    dThreshMLD[c] = fabs(zMid[b + kmax - 1]);
    if (withLandIce) dThreshMLD[c] = S(dThreshMLD[c], draft);
    indMLD[c] = kmax;
}

// the fixed-depth mixed layer depth (config_eddyMLD_use_old false), cells
// 1..nCellsAll, in two passes. Pass 1: each column's reference level and
// density where depth(k+1) reaches refDepth (found[c] = 0 when the column is
// shallower). Pass 2: E3SM's loop keeps the last reference it found when a
// column finds none, so a shallow column takes the nearest earlier column's
// (carry != 0, exact mode; with none earlier the value is uninitialised and
// the column is flagged, refIndex -1); correct mode (carry 0) starts it at
// maxLevelCell: the mixed layer is the whole column (depth(maxLevelCell)).
__device__ __forceinline__ rk e3_mld_depth(const rk *h, int k)
{
    // depth(k) (1-based k): half the first layer, then the mean of each pair
    rk d = M(0.5, h[0]);
    for (int j = 2; j <= k; ++j) d = A(d, M(0.5, A(h[j - 2], h[j - 1])));
    return d;
}

extern "C" __global__ void ocn_eddy_mld_fixed_ref_e3sm(
    int *found, int *refLevel, rk *refDensity, const rk *layerThickness, const rk *potentialDensity,
    const int *maxLevelCell, int nCells, int nl, rk refDepth)
{
    const int c = e3_thread();
    if (c >= nCells) return;
    const int b = c * nl, kmax = maxLevelCell[c];
    const rk *h = layerThickness + b;
    found[c] = 0;
    rk dk = M(0.5, h[0]);
    for (int k = 1; k <= kmax - 1; ++k) {
        const rk dk1 = A(dk, M(0.5, A(h[k - 1], h[k])));
        if (dk1 >= refDepth) {
            const rk c2 = D(S(potentialDensity[b + k], potentialDensity[b + k - 1]), S(dk1, dk));
            const rk c1 = S(potentialDensity[b + k - 1], M(c2, dk));
            refDensity[c] = A(M(c2, refDepth), c1);
            refLevel[c] = k;
            found[c] = 1;
            return;
        }
        dk = dk1;
    }
}

extern "C" __global__ void ocn_eddy_mld_fixed_e3sm(
    rk *dThreshMLD, int *indMLD, int *flag, const int *found, const int *refLevel, const rk *refDensity,
    const rk *layerThickness, const rk *potentialDensity, const int *maxLevelCell, int nCells, int nl,
    rk threshold, int carry)
{
    const int c = e3_thread();
    if (c >= nCells) return;
    const int b = c * nl, kmax = maxLevelCell[c];
    const rk *h = layerThickness + b;
    int refIndex = kmax;
    rk den = 0.0;
    flag[c] = 0;
    if (found[c]) {
        refIndex = refLevel[c];
        den = refDensity[c];
    } else if (carry) {
        int j = c - 1;
        while (j >= 0 && !found[j]) --j;
        if (j < 0) {
            flag[c] = 1;
            return;
        }
        refIndex = refLevel[j];
        den = refDensity[j];
    }
    for (int k = refIndex; k <= kmax - 1; ++k) {
        if (S(potentialDensity[b + k], den) >= threshold) {
            const rk dVp1 = S(potentialDensity[b + k], den);
            const rk dV = S(potentialDensity[b + k - 1], den);
            const rk dk = e3_mld_depth(h, k), dk1 = e3_mld_depth(h, k + 1);
            const rk c2 = D(S(dk1, dk), S(dVp1, dV));
            const rk c1 = S(dk, M(c2, dV));
            rk mld = A(M(c2, threshold), c1);
            mld = e3_min(mld, dk1);
            dThreshMLD[c] = fabs(e3_max(mld, dk));
            indMLD[c] = k + 1;
            return;
        }
    }
    dThreshMLD[c] = e3_mld_depth(h, kmax);
    indMLD[c] = kmax;
}

// ocn_eddy_compute_buoyancy_gradient: dDensityDzTopOfCell, cells 1..nCellsAll
// (levels 1..minLevelCell zero, minLevelCell+1..maxLevelCell the displaced
// density's vertical gradient, at most -epsGM)
extern "C" __global__ void ocn_eddy_ddz_cell_e3sm(
    rk *ddz, const rk *displacedDensity, const rk *density, const rk *zMid, const int *minLevelCell,
    const int *maxLevelCell, int nCells, int nl)
{
    const int c = e3_thread();
    if (c >= nCells) return;
    const int b = c * nl;
    for (int k = minLevelCell[c]; k < maxLevelCell[c]; ++k) {
        const rk r = D(S(displacedDensity[b + k - 1], density[b + k]), S(zMid[b + k - 1], zMid[b + k]));
        ddz[b + k] = e3_min(r, -1.0e-12);
    }
    for (int k = 0; k < minLevelCell[c]; ++k) ddz[b + k] = 0.0;
}

// the buoyancy gradient on edges 1..nEdgesHalo(2): gradDensityEddy, levels
// minLevelEdgeBot..maxLevelEdgeTop, the along-layer density gradient minus
// the slope correction (the thickness-weighted top-of-edge interpolations)
extern "C" __global__ void ocn_eddy_buoyancy_gradient_e3sm(
    rk *gradDensityEddy, const rk *ddz, const rk *density, const rk *zMid, const rk *layerThickEdgeMean,
    const int *cellsOnEdge, const rk *dcEdge, const int *minLevelEdgeBot, const int *maxLevelEdgeTop,
    int nEdges, int nl)
{
    const int e = e3_thread();
    if (e >= nEdges) return;
    const int lo = minLevelEdgeBot[e], top = maxLevelEdgeTop[e];
    if (top < lo) return;
    const int c1 = cellsOnEdge[e * 2] - 1, c2 = cellsOnEdge[e * 2 + 1] - 1, b = e * nl;
    const rk dc = dcEdge[e];
    rk gPrev = 0.0, zPrev = 0.0;
    for (int k = lo - 1; k < top; ++k) {
        const rk dz = M(0.5, A(ddz[c1 * nl + k], ddz[c2 * nl + k]));
        const rk g = D(S(density[c2 * nl + k], density[c1 * nl + k]), dc);
        const rk z = D(S(zMid[c2 * nl + k], zMid[c1 * nl + k]), dc);
        rk gTop = g, zTop = z;
        if (k > lo - 1) {
            const rk h1 = layerThickEdgeMean[b + k - 1], h2 = layerThickEdgeMean[b + k];
            gTop = D(A(M(h2, gPrev), M(h1, g)), A(h1, h2));
            zTop = D(A(M(h2, zPrev), M(h1, z)), A(h1, h2));
        }
        gradDensityEddy[b + k] = S(gTop, M(dz, zTop));
        gPrev = g;
        zPrev = z;
    }
}

// ocn_submesoscale_compute_velocity, edges 1..nEdgesHalo(2): the
// Fox-Kemper et al. (2011) mixed-layer eddy streamfunction and
// normalMLEvelocity (levels minLevelEdgeTop..maxLevelEdgeTop); time_scale is
// ocn_submesoscale_init's sqrt(f**2 + tau**(-2.0)). zEdge holds nl+1 per edge.
extern "C" __global__ void ocn_submeso_velocity_e3sm(
    rk *normalMLEvelocity, rk *zEdgeWork, const rk *BruntVaisalaFreqTop, const rk *layerThickEdgeMean,
    const rk *gradDensityEddy, const rk *dThreshMLD, const int *indMLD, const int *cellsOnEdge,
    const int *minLevelCell, const int *minLevelEdgeTop, const int *minLevelEdgeBot, const int *maxLevelEdgeTop,
    const rk *fEdge, const rk *dcEdge, int nEdges, int nl, rk gravity, rk rhoSw, rk tau, rk Ce, rk Lfmin, rk dsMax)
{
    const int e = e3_thread();
    if (e >= nEdges) return;
    const int c1 = cellsOnEdge[e * 2] - 1, c2 = cellsOnEdge[e * 2 + 1] - 1, b = e * nl;
    rk *zEdge = zEdgeWork + e * (nl + 1);
    for (int k = 0; k <= nl; ++k) zEdge[k] = 0.0;
    const rk ts = __dsqrt_rn(A(M(fEdge[e], fEdge[e]), glibc_pow(tau, -2.0)));
    const int mlc1 = minLevelCell[c1], mlc2 = minLevelCell[c2];
    rk bvfAv = __dsqrt_rn(M(0.5, A(e3_max(BruntVaisalaFreqTop[c1 * nl + mlc1], 1.0e-20),
                                   e3_max(BruntVaisalaFreqTop[c2 * nl + mlc2], 1.0e-20))));
    const int mleb = minLevelEdgeBot[e], mlet = minLevelEdgeTop[e], top = maxLevelEdgeTop[e];
    if (mlet < 1) return;  // the Fortran's cycle
    rk hML = M(0.5, layerThickEdgeMean[b + mleb - 1]);
    rk gradBuoyML = M(hML, gradDensityEddy[b + mlet]);
    rk bvfML = M(hML, bvfAv);
    const int indEdge = indMLD[c2] < indMLD[c1] ? indMLD[c2] : indMLD[c1];
    for (int k = mleb + 1; k <= indEdge; ++k) {
        const rk hAv = M(0.5, A(layerThickEdgeMean[b + k - 1], layerThickEdgeMean[b + k - 2]));
        bvfAv = __dsqrt_rn(M(0.5, A(e3_max(BruntVaisalaFreqTop[c1 * nl + k - 1], 1.0e-20),
                                    e3_max(BruntVaisalaFreqTop[c2 * nl + k - 1], 1.0e-20))));
        bvfML = A(bvfML, M(hAv, bvfAv));
        hML = A(hML, hAv);
        gradBuoyML = A(gradBuoyML, M(hAv, gradDensityEddy[b + k - 1]));
    }
    bvfML = D(bvfML, A(1.0e-20, hML));
    gradBuoyML = D(gradBuoyML, A(1.0e-20, hML));
    gradBuoyML = D(M(gravity, gradBuoyML), rhoSw);
    // zEdge(k), 1-based k = minLevelEdgeTop+1..maxLevelEdgeTop+1, at zEdge[k-1]
    for (int k = mlet + 1; k <= top + 1; ++k) zEdge[k - 1] = S(zEdge[k - 2], layerThickEdgeMean[b + k - 2]);
    const rk zMLD = M(0.5, A(dThreshMLD[c1], dThreshMLD[c2]));
    const rk Lf = e3_max(e3_max(Lfmin, D(M(fabs(gradBuoyML), zMLD), glibc_pow(ts, 2.0))), D(M(bvfML, zMLD), ts));
    const rk ds = e3_min(dcEdge[e], dsMax);
    // streamFunction(k) for k = minLevelEdgeTop+1..maxLevelEdgeTop (the rest
    // 0) overwrites zEdge(k) once mu has read it
    rk stream_hi = 0.0;  // streamFunction(k+1) in the upward sweep below
    for (int k = mlet + 1; k <= top; ++k) {
        const rk x = A(D(M(2.0, zEdge[k - 1]), zMLD), 1.0);
        const rk px = glibc_pow(x, 2.0);
        const rk mu = e3_max(0.0, M(S(1.0, px), A(1.0, M(D(5.0, 21.0), px))));
        zEdge[k - 1] = M(D(M(M(D(M(Ce, ds), Lf), glibc_pow(zMLD, 2.0)), gradBuoyML), ts), mu);
    }
    // zEdge[k-1] now holds streamFunction(k) for k in mlet+1..top; levels
    // outside are 0 (streamFunction's initial value)
    for (int k = top; k >= mlet; --k) {
        const rk sk = (k >= mlet + 1) ? zEdge[k - 1] : 0.0;
        if (k >= 1) normalMLEvelocity[b + k - 1] = D(-S(sk, stream_hi), layerThickEdgeMean[b + k - 1]);
        stream_hi = sk;
    }
}

// ocn_GM_compute_Bolus_velocity's resets: normalGMBolusVelocity on edges
// 1..nEdges (every level), k33 on cells 1..nCells+1 (levels 1..nl),
// RediKappaSfcTaper 1 on cells 1..nCells (every level); with
// config_disable_redi_k33, k33's every level on cells 1..nCells
extern "C" __global__ void ocn_gm_reset_edges_e3sm(rk *bolus, int nEdges, int nl)
{
    const int i = e3_thread();
    if (i >= nEdges * nl) return;
    bolus[i] = 0.0;
}

extern "C" __global__ void ocn_gm_reset_cells_e3sm(rk *k33, rk *sfcTaper, int nCells, int nl, int disableK33)
{
    const int c = e3_thread();
    if (c > nCells) return;
    for (int k = 0; k < nl; ++k) k33[c * (nl + 1) + k] = 0.0;
    if (c == nCells) return;
    for (int k = 0; k <= nl; ++k) sfcTaper[c * (nl + 1) + k] = 1.0;
    if (disableK33)
        for (int k = 0; k <= nl; ++k) k33[c * (nl + 1) + k] = 0.0;
}

// the GM part of ocn_GM_compute_Bolus_velocity, edges 1..nEdgesHalo(2), each
// edge's loops in the routine's order: the N2-dependent kappa scaling, the
// baroclinic phase speed, the Visbeck or Eden-Greatbatch kappa, the
// Rossby-radius taper and the Redi kappa it sets, the streamfunction's
// tridiagonal solve and the bolus velocity.
//   closure: lat_variable_c2 (bit 0), kappa_lat_depth_variable (bit 1),
//   Visbeck (bit 2), Eden-Greatbatch (bit 3); rossby: bit 0 the GM taper,
//   bit 1 the Redi taper is 'RossbyRadius'; rediClosure 1 'equalGM',
//   2 'constant' with the Redi Rossby taper, 0 neither.
// work holds 4*nl per edge (tridiagA, B, C and the right-hand side; they
// persist over the edge's loops as the Fortran's allocatables do, and the
// solve reads only what this edge wrote).
extern "C" __global__ void ocn_gm_bolus_e3sm(
    rk *bolus, rk *streamFunc, rk *gmKappaScaling, rk *cGMphaseSpeed, rk *gmBolusKappa, rk *gmHorizontalTaper,
    rk *RediHorizontalTaper, rk *RediKappa, rk *RossbyRadius, rk *work, const rk *layerThickness,
    const rk *normalVelocity, const rk *tangentialVelocity, const rk *BruntVaisalaFreqTop, const rk *RiTopOfCell,
    const rk *layerThickEdgeMean, const rk *gradDensityEddy, const rk *betaEdge, const rk *fEdge,
    const rk *dcEdge, const int *cellsOnEdge, const int *minLevelEdgeBot, const int *maxLevelEdgeTop,
    int nEdges, int nl, int closure, int rossby, int rediClosure, rk gravity, rk rhoSw, rk pi,
    rk minKappa, rk maxKappa, rk bclMode, rk minSpeedConstant, rk minSpeedComputeOn, rk constantSpeed,
    rk visbeckAlpha, rk visbeckMaxDepth, rk egRiMin, rk egKappaFactor, rk egRossbyFactor, rk egRhinesFactor,
    rk rossbyRampMin, rk rossbyRampMax, rk rediConstantKappa)
{
    const int e = e3_thread();
    if (e >= nEdges) return;
    const int c1 = cellsOnEdge[e * 2] - 1, c2 = cellsOnEdge[e * 2 + 1] - 1;
    const int b = e * nl, bp = e * (nl + 1), lo = minLevelEdgeBot[e], top = maxLevelEdgeTop[e];
    const rk *N1 = BruntVaisalaFreqTop + c1 * nl, *N2 = BruntVaisalaFreqTop + c2 * nl;
    const rk *h1c = layerThickness + c1 * nl, *h2c = layerThickness + c2 * nl;
    const rk *hm = layerThickEdgeMean + b;
    const rk f = fEdge[e], beta = betaEdge[e];
    // 1-based level accessors
#define E3_N1(k) N1[(k) - 1]
#define E3_N2(k) N2[(k) - 1]
#define E3_HM(k) hm[(k) - 1]
    if (closure & 2) {
        rk maxN = e3_max(M(0.5, A(E3_N1(lo), E3_N2(lo))), 0.0);
        for (int k = lo + 1; k <= top; ++k) maxN = e3_max(maxN, e3_max(M(0.5, A(E3_N1(k), E3_N2(k))), 0.0));
        for (int k = lo + 1; k <= top; ++k) {
            const rk bv = e3_max(M(0.5, A(E3_N1(k), E3_N2(k))), 0.0);
            gmKappaScaling[bp + k - 1] = e3_min(e3_max(D(minKappa, maxKappa), D(bv, A(maxN, 1.0e-10))), 1.0);
        }
    }
    if (closure & 1) {
        rk sum = 0.0, lt1 = 0.0, lt2 = 0.0, ltSum = 1.0e-12;
        for (int k = lo + 1; k <= top - 1; ++k) {
            lt1 = M(0.5, A(h1c[k - 1], h1c[k - 2]));
            lt2 = M(0.5, A(h2c[k - 1], h2c[k - 2]));
            sum = A(sum, M(0.5, A(M(lt1, __dsqrt_rn(e3_max(E3_N1(k), 0.0))), M(lt2, __dsqrt_rn(e3_max(E3_N2(k), 0.0))))));
            ltSum = A(ltSum, M(0.5, A(lt1, lt2)));
        }
        const rk cMin = A(minSpeedConstant,
                          M(minSpeedComputeOn, e3_max(0.01, M(D(sum, ltSum), M(0.5, A(lt1, lt2))))));
        cGMphaseSpeed[e] = e3_max(cMin, D(sum, M(bclMode, pi)));
    } else {
        cGMphaseSpeed[e] = constantSpeed;
    }
    const rk cg = cGMphaseSpeed[e];
    if (closure & 4) {
        rk sum = 0.0, ltSum = 0.0, sumRi = 0.0;
        int count = 0;
        int k = lo + 1;
        rk zEdge = -E3_HM(k - 1);
        while (zEdge > -visbeckMaxDepth && k < top) {
            const rk lt1 = M(0.5, A(h1c[k - 1], h1c[k - 2]));
            const rk lt2 = M(0.5, A(h2c[k - 1], h2c[k - 2]));
            sum = A(sum, M(0.5, A(M(lt1, e3_max(E3_N1(k), 0.0)), M(lt2, e3_max(E3_N2(k), 0.0)))));
            sumRi = A(sumRi, M(0.5, A(M(lt1, e3_max(RiTopOfCell[c1 * (nl + 1) + k - 1], 0.0)),
                                      M(lt2, e3_max(RiTopOfCell[c2 * (nl + 1) + k - 1], 0.0)))));
            ltSum = A(ltSum, M(0.5, A(lt1, lt2)));
            ++count;
            ++k;
            zEdge = S(zEdge, E3_HM(k - 1));
        }
        if (count > 0) {
            const rk cv = __dsqrt_rn(M(sum, ltSum));
            sumRi = D(sumRi, A(ltSum, 1.0e-11));
            const rk eddyLength = e3_max(dcEdge[e], e3_min(D(cv, A(1.0e-15, fabs(f))),
                                                           __dsqrt_rn(D(cv, M(2.0, beta)))));
            const rk eddyTime = D(1.0, A(1.0e-11, D(e3_max(fabs(f), __dsqrt_rn(M(M(2.0, cv), beta))),
                                                    A(1.0e-11, __dsqrt_rn(sumRi)))));
            // 1.0E-15 is a default-real literal: its binary32 word
            const rk kappa = D(M(visbeckAlpha, glibc_pow(eddyLength, 2.0)), A((rk)1.0e-15f, eddyTime));
            gmBolusKappa[e] = e3_max(minKappa, e3_min(kappa, maxKappa));
        } else {
            gmBolusKappa[e] = minKappa;
        }
    }
    if (closure & 8) {
        const rk Lr = e3_min(D(cg, A(1.0e-15, fabs(f))), __dsqrt_rn(D(cg, M(2.0, beta))));
        const rk *u = normalVelocity + b, *t = tangentialVelocity + b;
        for (int k = lo + 1; k <= top; ++k) {
            const rk bv = M(0.5, A(e3_max(E3_N1(k), 0.0), e3_max(E3_N2(k), 0.0)));
            const rk du = S(u[k - 2], u[k - 1]), dt = S(t[k - 2], t[k - 1]);
            const rk shearInv = D(glibc_pow(M(0.5, A(E3_HM(k - 1), E3_HM(k))), 2.0),
                                  A(A(glibc_pow(du, 2.0), glibc_pow(dt, 2.0)), 1.0e-18));
            const rk ri = M(bv, shearInv);
            const rk sigma = D(e3_max(fabs(f), __dsqrt_rn(M(M(2.0, beta), cg))), __dsqrt_rn(A(ri, egRiMin)));
            const rk rhines = D(sigma, A(1.0e-18, beta));
            const rk len = e3_min(M(egRossbyFactor, Lr), M(egRhinesFactor, rhines));
            gmKappaScaling[bp + k - 1] = D(e3_max(minKappa, e3_min(M(M(egKappaFactor, glibc_pow(len, 2.0)), sigma),
                                                                   maxKappa)), gmBolusKappa[e]);
        }
    }
    if (rossby) {
        rk sum = 0.0;
        for (int k = lo + 1; k <= top - 1; ++k) {
            const rk lt1 = M(0.5, A(h1c[k - 1], h1c[k - 2]));
            const rk lt2 = M(0.5, A(h2c[k - 1], h2c[k - 2]));
            sum = A(sum, M(0.5, A(M(lt1, __dsqrt_rn(e3_max(E3_N1(k), 0.0))), M(lt2, __dsqrt_rn(e3_max(E3_N2(k), 0.0))))));
        }
        const rk cm = e3_max(1.0e-5, D(sum, pi));
        const rk radius = M(cm, __dsqrt_rn(D(1.0, A(A(M(f, f), M(M(2.0, beta), cm)), 1.0e-15))));
        RossbyRadius[e] = radius;
        const rk dcLr = D(dcEdge[e], radius);
        rk taper;
        if (dcLr <= rossbyRampMin) taper = 0.0;
        else if (dcLr >= rossbyRampMax) taper = 1.0;
        else taper = D(S(dcLr, rossbyRampMin), S(rossbyRampMax, rossbyRampMin));
        if (rossby & 1) gmHorizontalTaper[e] = taper;
        if (rossby & 2) RediHorizontalTaper[e] = taper;
    }
    if (rediClosure == 1) RediKappa[e] = M(gmHorizontalTaper[e], gmBolusKappa[e]);
    else if (rediClosure == 2) RediKappa[e] = M(RediHorizontalTaper[e], rediConstantKappa);
    // the streamfunction
    for (int k = 0; k <= nl; ++k) streamFunc[bp + k] = 0.0;
    if (top - lo >= 2) {
        rk *ta = work + e * 4 * nl, *tb = ta + nl, *tc = tb + nl, *rhs = tc + nl;  // 1-based: x[k-1]
        const rk kappa = gmBolusKappa[e];
        const rk c2g = M(cg, cg);
        for (int k = lo + 1; k <= top; ++k) {
            const rk bv = e3_max(M(0.5, A(E3_N1(k), E3_N2(k))), 0.0);
            if (k > lo + 1) ta[k - 3] = D(D(M(2.0, c2g), E3_HM(k - 1)), A(E3_HM(k - 1), E3_HM(k)));
            tb[k - 2] = S(-D(M(2.0, c2g), M(E3_HM(k - 1), E3_HM(k))), bv);
            if (k < top) tc[k - 2] = D(D(M(2.0, c2g), E3_HM(k)), A(E3_HM(k - 1), E3_HM(k)));
            rhs[k - 2] = M(D(M(M(kappa, gmKappaScaling[bp + k - 1]), gravity), rhoSw), gradDensityEddy[b + k - 1]);
        }
        // tridiagonal_solve on the slices from minLevelEdgeBot, n = top - lo,
        // into streamFunc(lo+1..top); bTemp and rTemp overwrite b and r
        const int n = top - lo;
        rk *a = ta + lo - 1, *bb = tb + lo - 1, *cc = tc + lo - 1, *r = rhs + lo - 1;
        for (int i = 1; i < n; ++i) {
            const rk m = D(a[i - 1], bb[i - 1]);
            bb[i] = S(bb[i], M(m, cc[i - 1]));
            r[i] = S(r[i], M(m, r[i - 1]));
        }
        rk *x = streamFunc + bp + lo;  // x(1) is streamFunc(lo+1)
        x[n - 1] = D(r[n - 1], bb[n - 1]);
        for (int i = n - 2; i >= 0; --i) x[i] = D(S(r[i], M(cc[i], x[i + 1])), bb[i]);
    }
    for (int k = lo; k <= top; ++k)
        bolus[b + k - 1] = D(M(gmHorizontalTaper[e], S(streamFunc[bp + k - 1], streamFunc[bp + k])), E3_HM(k));
#undef E3_N1
#undef E3_N2
#undef E3_HM
}

// ocn_diagnostic_solve_GMvel / _MLEvel, cells 1..nCellsOwned: the vertical
// velocity at the top of each level from the bolus (or mixed-layer eddy)
// velocity's thickness-flux divergence, integrated up from the bottom;
// levels above minLevelCell take the integral on (div is 0 there).
extern "C" __global__ void ocn_eddy_vert_velocity_e3sm(
    rk *vertTop, rk *div, const rk *normalEddy, const rk *layerThickEdgeFlux, const int *nEdgesOnCell,
    const int *edgesOnCell, const int *edgeSignOnCell, const rk *dvEdge, const rk *areaCell,
    const int *minLevelCell, const int *maxLevelCell, int nCells, int nl, int maxEdges)
{
    const int c = e3_thread();
    if (c >= nCells) return;
    rk *dv = div + c * nl;
    for (int k = 0; k < nl; ++k) dv[k] = 0.0;
    const rk inv = D(1.0, areaCell[c]);
    const int kmin = minLevelCell[c], kmax = maxLevelCell[c];
    for (int i = 0; i < nEdgesOnCell[c]; ++i) {
        const int e = edgesOnCell[c * maxEdges + i] - 1;
        const rk sign = (rk)edgeSignOnCell[c * maxEdges + i], dvE = dvEdge[e];
        for (int k = kmin - 1; k < kmax; ++k)
            dv[k] = S(dv[k], M(M(M(M(layerThickEdgeFlux[e * nl + k], sign), dvE), normalEddy[e * nl + k]), inv));
    }
    rk *w = vertTop + c * (nl + 1);
    for (int k = 0; k < kmin - 1; ++k) w[k] = 0.0;
    w[kmax] = 0.0;
    for (int k = kmax - 1; k >= 0; --k) w[k] = S(w[k + 1], dv[k]);
}
