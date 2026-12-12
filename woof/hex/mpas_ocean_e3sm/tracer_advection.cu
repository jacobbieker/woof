// E3SM v3.2.0 MPAS-Ocean: the monotone tracer advection's loops whose
// arithmetic differs from v8.4.2's (appended to the v8.4.2 kernels,
// woof/hex/mpas_ocean/tracer_advection_v842.cu, whose macros they use).
//
// A modified derivative of E3SM v3.2.0 (E3SM-Project/E3SM,
// 648b167b7f95267a159a9fdee25faf604c2bfc4f), transcribed from
//   components/mpas-ocean/src/shared/mpas_ocn_tracer_advection_mono.F
//     (ocn_tracer_advection_mono_tend)
// E3SM: Copyright 2024, UChicago Argonne, LLC, BSD-3-Clause, the terms in
// licenses/LICENSE-E3SM-BSD-3-Clause.txt; MPAS-Ocean:
// Copyright (c) 2013-2019, Los Alamos National Security, LLC (LANS) and the
// University Corporation for Atmospheric Research (UCAR); BSD-3-Clause, the
// terms in licenses/LICENSE-MPAS-BSD-3-Clause.txt. This is not the version
// available from LANS and UCAR.
//
// E3SM forms the provisional thickness with dt/areaCell folded into the
// edge factor, the high-order horizontal flux as tracer*flux*mask*(coef1 +
// coef3*sign(flux)), and the horizontal limiter's bounds as the upwind value
// plus dt*flux/hProv; the other loops are v8.4.2's word for word.

// the provisional thickness after horizontal transport, its inverse, and the
// inverse of the new thickness; cells 1..nCellsAll, levels to maxLevelCell
extern "C" __global__ void ocn_adv_mono_thickness_e3sm(
    rk *hProv, rk *hProvInv, rk *hNewInv, const rk *layerThickness, const rk *normalThicknessFlux, const rk *w,
    const rk *dvEdge, const rk *areaCell, const int *nEdgesOnCell, const int *edgesOnCell, const int *edgeSignOnCell,
    const int *maxLevelCell, int nCells, int nl, int maxEdges, rk dt)
{
    const int t = adv_thread();
    if (t >= nCells * nl) return;
    const int iCell = t / nl, k = t % nl;
    if (k >= maxLevelCell[iCell]) return;
    const rk invAreaCell1 = D(dt, areaCell[iCell]);
    rk h = layerThickness[t];
    for (int i = 0; i < nEdgesOnCell[iCell]; ++i) {
        const int iEdge = edgesOnCell[iCell * maxEdges + i] - 1;
        const rk signedFactor = M(M(invAreaCell1, dvEdge[iEdge]), (rk)edgeSignOnCell[iCell * maxEdges + i]);
        h = A(h, M(signedFactor, normalThicknessFlux[iEdge * nl + k]));
    }
    hProv[t] = h;
    hProvInv[t] = D(C(1.0), h);
    hNewInv[t] = D(C(1.0), A(S(h, M(dt, w[iCell * (nl + 1) + k])), M(dt, w[iCell * (nl + 1) + k + 1])));
}

// the high-order horizontal flux less the upwind flux; edges 1..nEdgesHalo(2)
extern "C" __global__ void ocn_adv_mono_horizontal_flux_e3sm(
    rk *highOrderFlux, const rk *tracerCur, const rk *normalThicknessFlux, const rk *advCoefs, const rk *advCoefs3rd,
    const int *nAdvCellsForEdge, const int *advCellsForEdge, const int *highOrderAdvectionMask, const rk *dvEdge,
    const int *cellsOnEdge, const int *maxLevelCell, const int *maxLevelEdgeTop, int nEdges, int nl,
    int nAdvectionCells, rk coef3rd)
{
    const int t = adv_thread();
    if (t >= nEdges * nl) return;
    const int iEdge = t / nl, k = t % nl;
    const rk F = normalThicknessFlux[t];
    const rk mask = (rk)highOrderAdvectionMask[t];
    rk flux = C(0.0);
    for (int i = 0; i < nAdvCellsForEdge[iEdge]; ++i) {
        const int iCell = advCellsForEdge[iEdge * nAdvectionCells + i] - 1;
        const rk coef1 = advCoefs[iEdge * nAdvectionCells + i];
        const rk coef3 = M(advCoefs3rd[iEdge * nAdvectionCells + i], coef3rd);
        if (k < maxLevelCell[iCell])
            flux = A(flux, M(M(M(tracerCur[iCell * nl + k], F), mask), A(coef1, M(coef3, sign1(F)))));
    }
    if (k < maxLevelEdgeTop[iEdge]) {
        const int cell1 = cellsOnEdge[2 * iEdge] - 1, cell2 = cellsOnEdge[2 * iEdge + 1] - 1;
        const rk weight = M(M(S(C(1.0), mask), M(dvEdge[iEdge], C(0.5))), F);
        const rk upwind = M(dvEdge[iEdge], A(M(fmaxw(C(0.0), F), tracerCur[cell1 * nl + k]),
                                             M(fminw(C(0.0), F), tracerCur[cell2 * nl + k])));
        flux = A(flux, M(weight, A(tracerCur[cell1 * nl + k], tracerCur[cell2 * nl + k])));
        flux = S(flux, upwind);
    }
    highOrderFlux[iEdge * (nl + 1) + k] = flux;
}

// the upwind tendency, the incoming and outgoing antidiffusive fluxes, then
// the horizontal limiter's factors; cells 1..nCellsHalo(1)
extern "C" __global__ void ocn_adv_mono_horizontal_limiter_e3sm(
    rk *workTend, rk *fluxIncoming, rk *fluxOutgoing, const rk *highOrderFlux, const rk *tracerCur,
    const rk *tracerMin, const rk *tracerMax, const rk *layerThickness, const rk *hProvInv,
    const rk *normalThicknessFlux, const rk *dvEdge, const rk *areaCell, const int *nEdgesOnCell,
    const int *edgesOnCell, const int *edgeSignOnCell, const int *cellsOnEdge, const int *maxLevelEdgeTop,
    const int *maxLevelCell, int nCells, int nl, int maxEdges, rk dt)
{
    const int t = adv_thread();
    if (t >= nCells * nl) return;
    const int iCell = t / nl, k = t % nl;
    const rk invAreaCell1 = D(C(1.0), areaCell[iCell]);
    rk work = workTend[t], fin = fluxIncoming[t], fout = fluxOutgoing[t];
    for (int i = 0; i < nEdgesOnCell[iCell]; ++i) {
        const int iEdge = edgesOnCell[iCell * maxEdges + i] - 1;
        if (k >= maxLevelEdgeTop[iEdge]) continue;
        const int cell1 = cellsOnEdge[2 * iEdge] - 1, cell2 = cellsOnEdge[2 * iEdge + 1] - 1;
        const rk signedFactor = M((rk)edgeSignOnCell[iCell * maxEdges + i], invAreaCell1);
        const rk F = normalThicknessFlux[iEdge * nl + k];
        const rk upwind = M(dvEdge[iEdge], A(M(fmaxw(C(0.0), F), tracerCur[cell1 * nl + k]),
                                             M(fminw(C(0.0), F), tracerCur[cell2 * nl + k])));
        const rk hof = highOrderFlux[iEdge * (nl + 1) + k];
        work = A(work, M(signedFactor, upwind));
        fout = A(fout, fminw(C(0.0), M(signedFactor, hof)));
        fin = A(fin, fmaxw(C(0.0), M(signedFactor, hof)));
    }
    if (k < maxLevelCell[iCell]) {
        const rk upwindNew = M(A(M(tracerCur[t], layerThickness[t]), M(dt, work)), hProvInv[t]);
        const rk minNew = A(upwindNew, M(M(dt, fout), hProvInv[t]));
        const rk maxNew = A(upwindNew, M(M(dt, fin), hProvInv[t]));
        rk scale = D(S(tracerMax[t], upwindNew), A(S(maxNew, upwindNew), EPS));
        fin = fminw(C(1.0), fmaxw(C(0.0), scale));
        scale = D(S(upwindNew, tracerMin[t]), A(S(upwindNew, minNew), EPS));
        fout = fminw(C(1.0), fmaxw(C(0.0), scale));
    }
    workTend[t] = work;
    fluxIncoming[t] = fin;
    fluxOutgoing[t] = fout;
}
