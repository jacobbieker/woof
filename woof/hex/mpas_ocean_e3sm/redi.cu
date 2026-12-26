// E3SM v3.2.0 MPAS-Ocean: Redi isoneutral mixing (the slopes, k33, the
// tracer tendency with its quasi-monotone limiter, the vertical diffusivity).
//
// A modified derivative of E3SM v3.2.0 (E3SM-Project/E3SM,
// 648b167b7f95267a159a9fdee25faf604c2bfc4f), transcribed from
//   components/mpas-ocean/src/shared/mpas_ocn_tracer_hmix_redi.F
//     (ocn_tracer_hmix_Redi_init, ocn_tracer_hmix_Redi_tend)
//   components/mpas-ocean/src/shared/mpas_ocn_gm.F
//     (ocn_GM_compute_Bolus_velocity's Redi part, safe_slope)
//   components/mpas-ocean/src/shared/mpas_ocn_vmix_coefs_redi.F
//     (ocn_tracer_vmix_coefs_redi)
// E3SM: Copyright 2024, UChicago Argonne, LLC, BSD-3-Clause, the terms in
// licenses/LICENSE-E3SM-BSD-3-Clause.txt; MPAS-Ocean:
// Copyright (c) 2013-2019, Los Alamos National Security, LLC (LANS) and the
// University Corporation for Atmospheric Research (UCAR); BSD-3-Clause, the
// terms in licenses/LICENSE-MPAS-BSD-3-Clause.txt. This is not the version
// available from LANS and UCAR.
//
// Appended to split_step.cu (its rk type, A/S/M/D, e3_max/e3_min): the same
// conventions. Loops below run over 1-based levels k (index k - 1);
// a(nVertLevels, nCells+1) is a[iCell*nl + k-1], a(nVertLevels+1, ...)
// a[i*(nl+1) + k-1], tracers (nTracers, nVertLevels, nCells+1)
// t[(iCell*nl + k-1)*nt + iTr], the triads (nVertLevels, 2, nEdges+1)
// s[(iEdge*2 + side)*nl + k-1]. Fortran MIN/MAX of three or four arguments
// is the pairwise chain from the left; SIGN(1, x) is copysign(1, x); an
// integer edge sign multiplies as its real value.
//
// The mesh is one whose edgesOnCell agree with cellsOnEdge (redi.check_mesh
// refuses the rest): each (edge, side) triad is then written by one cell. Its
// ocean edges have two levels or more next to a column with diagonal terms
// (one or more elsewhere), or the terms run with shortEdges: no loop leaves
// its column.

__device__ __forceinline__ rk e3_safe_slope(rk num, rk den)
{
    return fabs(den) > fabs(num) ? D(num, den) : copysign(1.0, M(den, num));
}

// the slope taper (ocn_GM_compute_Bolus_velocity): 0 above 0.6 of the
// maximum slope, 1 below 0.2 of it, a cubic between
__device__ __forceinline__ rk e3_slope_taper(rk s, rk maxSlope)
{
    const rk as = fabs(s);
    if (as > M(0.6, maxSlope)) return 0.0;
    if (as < M(0.2, maxSlope)) return 1.0;
    return M(0.5, S(1.0, M(S(D(M(2.5, as), maxSlope), 1.0), S(4.0, fabs(S(D(M(10.0, as), maxSlope), 4.0))))));
}

// ocn_tracer_hmix_Redi_init, edges 1..nEdges: RediKappa ('constant' and
// 'equalGM': the constant; 'data': as given) and the horizontal taper
// (taper 0 'none' or 'RossbyRadius': 1; 1 'ramp', which also ramps RediKappa)
extern "C" __global__ void ocn_redi_init_e3sm(
    rk *RediKappa, rk *RediHorizontalTaper, const rk *dcEdge, int nEdges, int setKappa, rk kappa, int ramp,
    rk rampMin, rk rampMax)
{
    const int e = e3_thread();
    if (e >= nEdges) return;
    if (setKappa) RediKappa[e] = kappa;
    if (!ramp) {
        RediHorizontalTaper[e] = 1.0;
        return;
    }
    const rk coef = D(1.0, S(rampMax, rampMin));
    const rk dc = dcEdge[e];
    if (dc <= rampMin) {
        RediKappa[e] = 0.0;
        RediHorizontalTaper[e] = 0.0;
    } else if (dc >= rampMax) {
        RediHorizontalTaper[e] = 1.0;
    } else {
        RediKappa[e] = D(M(RediKappa[e], S(dc, rampMin)), S(rampMax, rampMin));
        RediHorizontalTaper[e] = M(coef, S(dc, rampMin));
    }
}

// ocn_GM_compute_Bolus_velocity with config_Redi_use_surface_taper, cells
// 1..nCellsAll: RediKappaSfcTaper down to the mixed layer's level
extern "C" __global__ void ocn_redi_sfc_taper_e3sm(
    rk *sfcTaper, const rk *ssh, const rk *zMid, const int *indMLD, const int *minLevelCell, int nCells, int nl)
{
    const int c = e3_thread();
    if (c >= nCells) return;
    const int kTop = minLevelCell[c] > indMLD[c] ? minLevelCell[c] : indMLD[c];
    const rk zMLD = S(ssh[c], zMid[c * nl + kTop - 1]);
    for (int k = minLevelCell[c]; k <= indMLD[c]; ++k)
        sfcTaper[c * (nl + 1) + k - 1] = fabs(D(S(ssh[c], zMid[c * nl + k - 1]), zMLD));
}

// ocn_GM_compute_Bolus_velocity's Redi part, cells 1..nCellsArray(3): the
// interface T and S gradients, per edge of the cell its side's slope triads
// (tapered by the slope and by the mixed layer), their limiters, and k33.
// work holds 4*(nl+1) per cell (dzTop, dTdzTop, dSdzTop, k33Norm).
extern "C" __global__ void ocn_redi_slopes_e3sm(
    rk *k33, rk *slopeUp, rk *slopeDown, rk *limiterUp, rk *limiterDown, rk *work, const rk *layerThickness,
    const rk *tracers, const rk *thermExpCoeff, const rk *salineContractCoeff, const int *indMLD,
    const rk *dcEdge, const rk *dvEdge, const int *nEdgesOnCell, const int *edgesOnCell, const int *cellsOnEdge,
    const int *minLevelCell, const int *maxLevelCell, const int *minLevelEdgeBot, const int *maxLevelEdgeTop,
    int nCells, int nl, int nt, int maxEdges, int iT, int iS, rk maxSlope, rk slopeTaperFactor,
    rk sfcTaperFactor)
{
    const int c = e3_thread();
    if (c >= nCells) return;
    rk *dzTop = work + c * 4 * (nl + 1), *dTdzTop = dzTop + nl + 1, *dSdzTop = dTdzTop + nl + 1;
    rk *k33Norm = dSdzTop + nl + 1;  // 1-based: x[k-1]
    rk *kc = k33 + c * (nl + 1);
    const int kmin = minLevelCell[c], kmax = maxLevelCell[c];
    const rk *h = layerThickness + c * nl;
#define E3_T(k, cell, i) tracers[((cell) * nl + (k) - 1) * nt + (i)]
    for (int k = 1; k <= kmax + 1; ++k) {
        kc[k - 1] = 0.0;
        k33Norm[k - 1] = 1.0e-12;
    }
    for (int k = kmin + 1; k <= kmax; ++k) {
        dzTop[k - 1] = M(0.5, A(h[k - 2], h[k - 1]));
        dTdzTop[k - 1] = D(S(E3_T(k - 1, c, iT), E3_T(k, c, iT)), dzTop[k - 1]);
        dSdzTop[k - 1] = D(S(E3_T(k - 1, c, iS), E3_T(k, c, iS)), dzTop[k - 1]);
    }
    for (int k = 1; k <= kmin; ++k) dzTop[k - 1] = dTdzTop[k - 1] = dSdzTop[k - 1] = -1e-15;
    dzTop[kmax] = dTdzTop[kmax] = dSdzTop[kmax] = -1e-15;
    for (int i = 0; i < nEdgesOnCell[c]; ++i) {
        const int e = edgesOnCell[c * maxEdges + i] - 1;
        const int c1 = cellsOnEdge[e * 2] - 1, c2 = cellsOnEdge[e * 2 + 1] - 1;
        const int self = c1 == c ? 0 : 1;
        const rk dcInv = D(1.0, dcEdge[e]);
        const rk areaEdge = M(dcEdge[e], dvEdge[e]);
        const int mld = indMLD[c1] < indMLD[c2] ? indMLD[c1] : indMLD[c2];
        const int s = (e * 2 + self) * nl;
        for (int k = minLevelEdgeBot[e]; k <= maxLevelEdgeTop[e]; ++k) {
            const rk drhoDT = -thermExpCoeff[c * nl + k - 1];
            const rk drhoDS = salineContractCoeff[c * nl + k - 1];
            const rk dTdx = M(S(E3_T(k, c2, iT), E3_T(k, c1, iT)), dcInv);
            const rk dSdx = M(S(E3_T(k, c2, iS), E3_T(k, c1, iS)), dcInv);
            const rk drhoDx = A(M(drhoDT, dTdx), M(drhoDS, dSdx));
            const rk denUp = A(M(drhoDT, dTdzTop[k - 1]), M(drhoDS, dSdzTop[k - 1]));
            const rk denDown = A(M(drhoDT, dTdzTop[k]), M(drhoDS, dSdzTop[k]));
            const rk triadUp = e3_safe_slope(-drhoDx, denUp);
            const rk triadDown = e3_safe_slope(-drhoDx, denDown);
            const rk taperDown = A(1.0, M(slopeTaperFactor, S(e3_slope_taper(triadDown, maxSlope), 1.0)));
            const rk taperUp = A(1.0, M(slopeTaperFactor, S(e3_slope_taper(triadUp, maxSlope), 1.0)));
            // the mixed layer's step (the routine's min of RediKappaSfcTaper is overwritten)
            const rk sfc = k < mld ? 0.0 : 1.0;
            const rk sfcUp = A(1.0, M(sfcTaperFactor, S(sfc, 1.0)));
            const rk sfcDown = sfcUp;
            if (k > kmin) {
                kc[k - 1] = A(kc[k - 1], M(M(M(M(taperUp, sfcUp), areaEdge), dzTop[k - 1]), M(triadUp, triadUp)));
                k33Norm[k - 1] = A(k33Norm[k - 1], M(areaEdge, dzTop[k - 1]));
            }
            kc[k] = A(kc[k], M(M(M(M(taperDown, sfcDown), areaEdge), dzTop[k]), M(triadDown, triadDown)));
            k33Norm[k] = A(k33Norm[k], M(areaEdge, dzTop[k]));
            limiterUp[s + k - 1] = M(taperUp, sfcUp);
            limiterDown[s + k - 1] = M(taperDown, sfcDown);
            slopeUp[s + k - 1] = M(M(taperUp, sfcUp), triadUp);
            slopeDown[s + k - 1] = M(M(taperDown, sfcDown), triadDown);
        }
    }
    for (int k = kmin + 1; k <= kmax; ++k) kc[k - 1] = D(kc[k - 1], k33Norm[k - 1]);
    for (int k = 1; k <= kmin; ++k) kc[k - 1] = 0.0;
    kc[kmax] = 0.0;
#undef E3_T
}

// ocn_tracer_hmix_Redi_tend's first two cell loops, cells 1..nCellsArray(2),
// for one tracer group: rediKappaCell, the quasi-monotone bounds, the three
// terms (term2's edge fluxes and term3's interface fluxes kept for the
// tendency), then the limiter's flux scale and count. Scratch per cell
// (nt per level): term1, term2, term3, minB, maxB (nl levels), term3Top and
// fluxZTop (nl+1); term2Edge per edge; fluxScale (1 everywhere on entry)
// over every cell. isActive: the group is activeTracers (its first tracer's
// floor is -2, the count is kept).
extern "C" __global__ void ocn_redi_terms_e3sm(
    rk *rediKappaCell, rk *term1, rk *term2, rk *term3, rk *minB, rk *maxB, rk *term3Top, rk *fluxZTop,
    rk *term2Edge, rk *fluxScale, int *rediLimiterCount, const rk *tracers, const rk *layerThickness,
    const rk *layerThickEdgeMean, const rk *zMid, const rk *RediKappa, const rk *slopeUp, const rk *slopeDown,
    const rk *limiterUp, const rk *limiterDown, const rk *areaCell, const rk *dvEdge, const rk *dcEdge,
    const int *nEdgesOnCell, const int *edgesOnCell, const int *cellsOnCell, const int *cellsOnEdge,
    const int *edgeSignOnCell, const int *minLevelCell, const int *maxLevelCell, const int *minLevelEdgeBot,
    const int *maxLevelEdgeTop, int nCells, int nCellsP1, int nl, int nt, int maxEdges, int minLayersDiag,
    int quasiMonotone, rk safetyFactor, rk term1TaperFactor, int isActive, rk dt, int shortEdges, int oneLevelOnce)
{
    const int c = e3_thread();
    if (c >= nCells) return;
#define E3_T(k, cell, i) tracers[((cell) * nl + (k) - 1) * nt + (i)]
#define E3_C(a, k, i) a[(c * nl + (k) - 1) * nt + (i)]
#define E3_CP(a, k, i) a[(c * (nl + 1) + (k) - 1) * nt + (i)]
#define E3_Z(k, cell) zMid[(cell) * nl + (k) - 1]
#define E3_SL(a, k, side) a[(e * 2 + (side)) * nl + (k) - 1]
    rk kappaCell = 0.0;
    for (int i = 0; i < nEdgesOnCell[c]; ++i) {
        const int e = edgesOnCell[c * maxEdges + i] - 1;
        kappaCell = A(kappaCell, M(M(M(0.25, RediKappa[e]), dvEdge[e]), dcEdge[e]));
    }
    kappaCell = D(kappaCell, areaCell[c]);
    rediKappaCell[c] = kappaCell;
    const int kmin = minLevelCell[c], kmax = maxLevelCell[c];
    const bool diag = kmax >= minLayersDiag;
    for (int k = 1; k <= nl; ++k)
        for (int t = 0; t < nt; ++t) E3_C(minB, k, t) = E3_C(maxB, k, t) = 0.0;
    if (quasiMonotone) {
        for (int k = kmin; k <= kmax; ++k) {
            const int kUp = kmin > k - 1 ? kmin : k - 1;
            const int kDn = kmax < k + 1 ? kmax : k + 1;
            for (int t = 0; t < nt; ++t) {
                E3_C(minB, k, t) = e3_min(e3_min(E3_T(kUp, c, t), E3_T(k, c, t)), E3_T(kDn, c, t));
                E3_C(maxB, k, t) = e3_max(e3_max(E3_T(kUp, c, t), E3_T(k, c, t)), E3_T(kDn, c, t));
            }
        }
    }
    for (int k = 1; k <= nl; ++k)
        for (int t = 0; t < nt; ++t) E3_C(term1, k, t) = E3_C(term2, k, t) = E3_C(term3, k, t) = 0.0;
    for (int k = 1; k <= nl + 1; ++k)
        for (int t = 0; t < nt; ++t) E3_CP(fluxZTop, k, t) = 0.0;
    const rk invArea = D(1.0, areaCell[c]);
    for (int i = 0; i < nEdgesOnCell[c]; ++i) {
        if (cellsOnCell[c * maxEdges + i] == nCellsP1) continue;
        const int e = edgesOnCell[c * maxEdges + i] - 1;
        const int j = cellsOnCell[c * maxEdges + i] - 1;
        const int c1 = cellsOnEdge[e * 2] - 1, c2 = cellsOnEdge[e * 2 + 1] - 1;
        const int self = c1 == c ? 0 : 1;
        const int lo = minLevelEdgeBot[e], top = maxLevelEdgeTop[e];
        // woof_e3sm_redi_short_edges 'column' (shortEdges): an edge without a
        // level carries nothing; a one-level edge carries only the triads
        // inside its cells' columns, once (the bottom level's block below)
        if (shortEdges && top < lo) continue;
        const bool oneLevel = shortEdges && top == lo;
        // woof_e3sm_redi_one_level_edges 'once': a one-level edge's top level is
        // its bottom one, so term1 comes from the bottom level's block alone
        const bool topTerm1 = !(oneLevelOnce && top == lo);
        // its slope flux needs both cells' diagonal terms: a cell without them
        // applies no term2, and the other's share would come from nowhere
        const bool oneSided = oneLevel && (maxLevelCell[c1] < minLayersDiag || maxLevelCell[c2] < minLayersDiag);
        const rk sign = (rk)edgeSignOnCell[c * maxEdges + i];
        const rk kappa = RediKappa[e];
        if (quasiMonotone) {
            for (int k = lo; k <= top; ++k) {
                const int kUp = lo > k - 1 ? lo : k - 1;
                const int kDn = top < k + 1 ? top : k + 1;
                for (int t = 0; t < nt; ++t) {
                    E3_C(minB, k, t) = e3_min(e3_min(e3_min(E3_C(minB, k, t), E3_T(kUp, j, t)), E3_T(k, j, t)),
                                              E3_T(kDn, j, t));
                    E3_C(maxB, k, t) = e3_max(e3_max(e3_max(E3_C(maxB, k, t), E3_T(kUp, j, t)), E3_T(k, j, t)),
                                              E3_T(kDn, j, t));
                }
            }
        }
        const rk rTmp = D(dvEdge[e], dcEdge[e]);
        const rk coef = dvEdge[e];
        // term1 at level k for every tracer
#define E3_TERM1(k, t)                                                                                         \
        {                                                                                                     \
            const rk flux = M(M(M(layerThickEdgeMean[e * nl + (k) - 1], S(E3_T(k, c2, t), E3_T(k, c1, t))),   \
                                rTmp), kappa);                                                                \
            E3_C(term1, k, t) = S(E3_C(term1, k, t),                                                           \
                                  M(M(M(A(1.0, M(term1TaperFactor, S(kv, 1.0))), sign), flux), invArea));     \
        }
#define E3_LIM(k) M(0.25, A(A(A(E3_SL(limiterUp, k, 0), E3_SL(limiterUp, k, 1)), E3_SL(limiterDown, k, 0)), \
                            E3_SL(limiterDown, k, 1)))
// slope * (tracer difference) / (zMid difference), left to right
#define E3_GRAD(sl, k1, k2, cell) D(M(sl, S(E3_T(k1, cell, t), E3_T(k2, cell, t))), S(E3_Z(k1, cell), E3_Z(k2, cell)))
        {
            const int k = lo != 1 ? lo : 1;
            const rk kv = E3_LIM(k);
            const rk pre = M(M(M(coef, kappa), layerThickEdgeMean[e * nl + k - 1]), 0.25);
            for (int t = 0; t < nt; ++t) {
                if (topTerm1) E3_TERM1(k, t)
                if (!diag || oneLevel) continue;
                rk ft2 = M(pre, A(E3_GRAD(E3_SL(slopeDown, k, 0), k, k + 1, c1),
                                  E3_GRAD(E3_SL(slopeDown, k, 1), k, k + 1, c2)));
                if (minLevelCell[c1] < lo) ft2 = A(ft2, D(M(M(pre, E3_SL(slopeUp, k, 0)),
                                                               S(E3_T(k - 1, c1, t), E3_T(k, c1, t))),
                                                             S(E3_Z(k - 1, c1), E3_Z(k, c1))));
                if (minLevelCell[c2] < lo) ft2 = A(ft2, D(M(M(pre, E3_SL(slopeUp, k, 1)),
                                                               S(E3_T(k - 1, c2, t), E3_T(k, c2, t))),
                                                             S(E3_Z(k - 1, c2), E3_Z(k, c2))));
                E3_C(term2, k, t) = S(E3_C(term2, k, t), M(M(sign, ft2), invArea));
                term2Edge[(e * nl + k - 1) * nt + t] = -ft2;
            }
        }
        for (int k = lo + 1; k <= top - 1; ++k) {
            const rk kv = E3_LIM(k);
            const rk pre = M(M(M(coef, kappa), layerThickEdgeMean[e * nl + k - 1]), 0.25);
            for (int t = 0; t < nt; ++t) {
                E3_TERM1(k, t)
                if (!diag) continue;
                const rk ft2 = M(pre, A(A(A(E3_GRAD(E3_SL(slopeUp, k, 0), k - 1, k, c1),
                                            E3_GRAD(E3_SL(slopeUp, k, 1), k - 1, k, c2)),
                                          E3_GRAD(E3_SL(slopeDown, k, 0), k, k + 1, c1)),
                                        E3_GRAD(E3_SL(slopeDown, k, 1), k, k + 1, c2)));
                E3_C(term2, k, t) = S(E3_C(term2, k, t), M(M(sign, ft2), invArea));
                term2Edge[(e * nl + k - 1) * nt + t] = -ft2;
                E3_CP(fluxZTop, k, t) = A(E3_CP(fluxZTop, k, t), M(M(0.125, dvEdge[e]), A(
                    M(E3_SL(slopeDown, k - 1, self), S(E3_T(k - 1, c2, t), E3_T(k - 1, c1, t))),
                    M(E3_SL(slopeUp, k, self), S(E3_T(k, c2, t), E3_T(k, c1, t))))));
            }
        }
        {
            const int k = top;
            const rk kv = E3_LIM(k);
            const rk pre = M(M(M(coef, kappa), layerThickEdgeMean[e * nl + k - 1]), 0.25);
            for (int t = 0; t < nt; ++t) {
                E3_TERM1(k, t)
                if (!diag) continue;
                if (oneSided) {
                    term2Edge[(e * nl + k - 1) * nt + t] = 0.0;
                    continue;
                }
                rk ft2 = oneLevel ? 0.0 : M(pre, A(E3_GRAD(E3_SL(slopeUp, k, 0), k - 1, k, c1),
                                                   E3_GRAD(E3_SL(slopeUp, k, 1), k - 1, k, c2)));
                if (maxLevelCell[c1] > top) ft2 = A(ft2, D(M(M(pre, E3_SL(slopeDown, k, 0)),
                                                                S(E3_T(k, c1, t), E3_T(k + 1, c1, t))),
                                                              S(E3_Z(k, c1), E3_Z(k + 1, c1))));
                if (maxLevelCell[c2] > top) ft2 = A(ft2, D(M(M(pre, E3_SL(slopeDown, k, 1)),
                                                                S(E3_T(k, c2, t), E3_T(k + 1, c2, t))),
                                                              S(E3_Z(k, c2), E3_Z(k + 1, c2))));
                E3_C(term2, k, t) = S(E3_C(term2, k, t), M(M(sign, ft2), invArea));
                term2Edge[(e * nl + k - 1) * nt + t] = -ft2;
                if (oneLevel) continue;  // no interface: no vertical flux
                E3_CP(fluxZTop, k, t) = A(E3_CP(fluxZTop, k, t), M(M(0.125, dvEdge[e]), A(
                    M(E3_SL(slopeDown, k - 1, self), S(E3_T(k - 1, c2, t), E3_T(k - 1, c1, t))),
                    M(E3_SL(slopeUp, k, self), S(E3_T(k, c2, t), E3_T(k, c1, t))))));
            }
        }
#undef E3_TERM1
#undef E3_LIM
#undef E3_GRAD
    }
    if (diag) {
        for (int k = 1; k <= kmin; ++k)
            for (int t = 0; t < nt; ++t) E3_CP(fluxZTop, k, t) = E3_CP(term3Top, k, t) = 0.0;
        for (int k = kmin + 1; k <= kmax; ++k)
            for (int t = 0; t < nt; ++t) E3_CP(term3Top, k, t) = M(E3_CP(fluxZTop, k, t), invArea);
        for (int t = 0; t < nt; ++t) E3_CP(fluxZTop, kmax + 1, t) = E3_CP(term3Top, kmax + 1, t) = 0.0;
        for (int k = kmin; k <= kmax; ++k)
            for (int t = 0; t < nt; ++t)
                E3_C(term3, k, t) = A(E3_C(term3, k, t),
                                      M(kappaCell, S(E3_CP(term3Top, k, t), E3_CP(term3Top, k + 1, t))));
    }
    // the limiter
    if (isActive)
        for (int k = 1; k <= nl; ++k) rediLimiterCount[c * nl + k - 1] = 0;
    const rk *h = layerThickness + c * nl;
    for (int k = kmin; k <= kmax; ++k) {
        for (int t = 0; t < nt; ++t) {
            const rk minimumVal = isActive && t == 0 ? -2.0 : 0.0;
            const rk tracer = E3_T(k, c, t);
            const rk temp = A(tracer, D(M(dt, A(A(E3_C(term1, k, t), E3_C(term2, k, t)), E3_C(term3, k, t))),
                                        h[k - 1]));
            const rk lo = E3_C(minB, k, t), hi = E3_C(maxB, k, t);
            if (temp < minimumVal || (quasiMonotone && temp < lo) || (quasiMonotone && temp > hi)) {
                const rk over = e3_max(S(temp, hi), S(lo, temp));
                const rk diff = fabs(S(temp, tracer));
                rk scal = e3_min(1.0, e3_max(0.0, M(safetyFactor, S(1.0, D(over, A(diff, 1.0e-16))))));
                if (!quasiMonotone) scal = 0.0;
                E3_C(fluxScale, k, t) = scal;
                if (isActive) rediLimiterCount[c * nl + k - 1] += 1;
            }
        }
    }
#undef E3_T
#undef E3_C
#undef E3_CP
#undef E3_Z
#undef E3_SL
}

// ocn_tracer_hmix_Redi_tend's last cell loop, cells 1..nCellsArray(2): term1,
// then (columns of minLayersDiag levels or more) term3's interface fluxes and
// term2's edge fluxes scaled by the harmonic mean of the flux scales
extern "C" __global__ void ocn_redi_tend_e3sm(
    rk *tend, const rk *rediKappaCell, const rk *term1, const rk *term3Top, const rk *term2Edge,
    const rk *fluxScale, const rk *areaCell, const int *nEdgesOnCell, const int *edgesOnCell,
    const int *cellsOnCell, const int *edgeSignOnCell, const int *minLevelCell, const int *maxLevelCell,
    const int *minLevelEdgeBot, const int *maxLevelEdgeTop, int nCells, int nCellsP1, int nl, int nt,
    int maxEdges, int minLayersDiag)
{
    const int c = e3_thread();
    if (c >= nCells) return;
#define E3_C(a, cell, k, i) a[((cell) * nl + (k) - 1) * nt + (i)]
    const rk invArea = D(1.0, areaCell[c]);
    const int kmin = minLevelCell[c], kmax = maxLevelCell[c];
    for (int k = kmin; k <= kmax; ++k)
        for (int t = 0; t < nt; ++t) E3_C(tend, c, k, t) = A(E3_C(tend, c, k, t), E3_C(term1, c, k, t));
    if (kmax < minLayersDiag) return;
    const rk kappaCell = rediKappaCell[c];
    for (int k = kmin; k <= kmax; ++k) {
        const int kUp = kmin > k - 1 ? kmin : k - 1;
        const int kDn = kmax < k + 1 ? kmax : k + 1;
        for (int t = 0; t < nt; ++t) {
            const rk fs = E3_C(fluxScale, c, k, t), fsUp = E3_C(fluxScale, c, kUp, t);
            const rk fsDn = E3_C(fluxScale, c, kDn, t);
            const rk scalUp = D(M(M(2.0, fsUp), fs), A(A(fsUp, fs), 1.0e-16));
            const rk scalDn = D(M(M(2.0, fsDn), fs), A(A(fsDn, fs), 1.0e-16));
            const rk *top = term3Top + (c * (nl + 1) + k - 1) * nt + t;
            E3_C(tend, c, k, t) = A(E3_C(tend, c, k, t), M(kappaCell, S(M(scalUp, top[0]), M(scalDn, top[nt]))));
        }
    }
    for (int i = 0; i < nEdgesOnCell[c]; ++i) {
        if (cellsOnCell[c * maxEdges + i] == nCellsP1) continue;
        const int e = edgesOnCell[c * maxEdges + i] - 1;
        const int j = cellsOnCell[c * maxEdges + i] - 1;
        const rk sign = (rk)edgeSignOnCell[c * maxEdges + i];
        for (int k = minLevelEdgeBot[e]; k <= maxLevelEdgeTop[e]; ++k) {
            for (int t = 0; t < nt; ++t) {
                const rk fc = E3_C(fluxScale, c, k, t), fj = E3_C(fluxScale, j, k, t);
                const rk scal = D(M(M(2.0, fc), fj), A(A(fc, fj), 1.0e-16));
                E3_C(tend, c, k, t) = A(E3_C(tend, c, k, t),
                                        M(M(M(scal, sign), invArea), term2Edge[(e * nl + k - 1) * nt + t]));
            }
        }
    }
#undef E3_C
}

// ocn_tracer_vmix_coefs_redi, cells 1..nCellsArray(1): every interface of
// vertDiffTopOfCell gains rediKappaCell * k33 / areaCell
extern "C" __global__ void ocn_redi_vmix_coefs_e3sm(
    rk *vertDiffTopOfCell, const rk *k33, const rk *RediKappa, const rk *dvEdge, const rk *dcEdge,
    const rk *areaCell, const int *nEdgesOnCell, const int *edgesOnCell, int nCells, int nl, int maxEdges)
{
    const int c = e3_thread();
    if (c >= nCells) return;
    rk kappaCell = 0.0;
    for (int i = 0; i < nEdgesOnCell[c]; ++i) {
        const int e = edgesOnCell[c * maxEdges + i] - 1;
        kappaCell = A(kappaCell, M(M(M(0.25, RediKappa[e]), dvEdge[e]), dcEdge[e]));
    }
    for (int k = 0; k <= nl; ++k)
        vertDiffTopOfCell[c * (nl + 1) + k] = A(vertDiffTopOfCell[c * (nl + 1) + k],
                                                D(M(kappaCell, k33[c * (nl + 1) + k]), areaCell[c]));
}
