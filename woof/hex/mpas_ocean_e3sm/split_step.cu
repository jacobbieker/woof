// E3SM v3.2.0 MPAS-Ocean: the split-explicit step's own loops (the pieces it
// calls are their own units).
//
// A modified derivative of E3SM v3.2.0 (E3SM-Project/E3SM,
// 648b167b7f95267a159a9fdee25faf604c2bfc4f), transcribed from
//   components/mpas-ocean/src/mode_forward/mpas_ocn_time_integration_split.F
//     (ocn_time_integrator_split: the preparation, stage 1's baroclinic
//     iterations, stage 3's updates, the surface fields)
//   components/mpas-ocean/src/shared/mpas_ocn_diagnostics.F (ocn_fuperp)
//   components/mpas-ocean/src/shared/mpas_ocn_tendency.F (ocn_tend_vel's wetting factor)
//   components/mpas-ocean/src/shared/mpas_ocn_vmix.F (ocn_vel_vmix_tend_implicit)
//   components/mpas-ocean/src/shared/mpas_ocn_time_average_coupled.F
//     (ocn_time_average_coupled_accumulate)
// E3SM: Copyright 2024, UChicago Argonne, LLC, BSD-3-Clause, the terms in
// licenses/LICENSE-E3SM-BSD-3-Clause.txt; MPAS-Ocean:
// Copyright (c) 2013-2019, Los Alamos National Security, LLC (LANS) and the
// University Corporation for Atmospheric Research (UCAR); BSD-3-Clause, the
// terms in licenses/LICENSE-MPAS-BSD-3-Clause.txt. This is not the version
// available from LANS and UCAR.
//
// RKIND 8 only (E3SM's ocean is double precision). Every operation is an
// explicit round-to-nearest intrinsic in the Fortran's evaluation order
// (gfortran -O0 -ffp-contract=off); Fortran MAX(a, b) is b when b > a, else a.
// Every level loop runs from the element's minimum level to its maximum, as
// E3SM bounds it (k below is 0-based: level k+1).
//
// Layout: a(nVertLevels, nCells+1) is a[iCell*nl + k]; tracers (nTracers,
// nVertLevels, nCells+1) are t[(iCell*nl + k)*nt + i]; (2, nCells+1) is
// a[iCell*2 + j]. Connectivity is 1-based.

typedef double rk;
#define A(a,b) __dadd_rn((a),(b))
#define S(a,b) __dsub_rn((a),(b))
#define M(a,b) __dmul_rn((a),(b))
#define D(a,b) __ddiv_rn((a),(b))
__device__ __forceinline__ rk e3_max(rk a, rk b) { return b > a ? b : a; }
__device__ __forceinline__ int e3_thread() { return blockIdx.x * blockDim.x + threadIdx.x; }
#define E3_LANE(n, nl, elem, k) const int e3_t_ = e3_thread(); const int elem = e3_t_ / (nl); \
    if (elem >= (n)) return; const int k = e3_t_ - elem * (nl)

// the preparation, edges 1..nEdgesAll, every level
extern "C" __global__ void ocn_ss_prep_edges_e3sm(
    rk *bclCur, rk *uNew, rk *bclNew, const rk *uCur, const rk *btrCur, int nEdges, int nl)
{
    E3_LANE(nEdges, nl, e, k);
    const int i = e * nl + k;
    bclCur[i] = S(uCur[i], btrCur[e]);
    uNew[i] = uCur[i];
    bclNew[i] = bclCur[i];
}

// the preparation, cells 1..nCellsAll: SSH and every level's thickness
// copied to the new level, the tracers minLevelCell..maxLevelCell
extern "C" __global__ void ocn_ss_prep_cells_e3sm(
    rk *sshNew, rk *hNew, rk *trNew, const rk *sshCur, const rk *hCur, const rk *trCur,
    const int *minLevelCell, const int *maxLevelCell, int nCells, int nl, int nt)
{
    const int c = e3_thread();
    if (c >= nCells) return;
    sshNew[c] = sshCur[c];
    for (int k = 0; k < nl; ++k) hNew[c * nl + k] = hCur[c * nl + k];
    for (int k = minLevelCell[c] - 1; k < maxLevelCell[c]; ++k)
        for (int i = 0; i < nt; ++i) trNew[(c * nl + k) * nt + i] = trCur[(c * nl + k) * nt + i];
}

// ocn_fuperp: f times the baroclinic velocity's perpendicular, edges
// 1..nEdgesOwned, minLevelEdgeBot..maxLevelEdgeTop
extern "C" __global__ void ocn_ss_fuperp_e3sm(
    rk *u, const rk *bcl, const rk *weightsOnEdge, const rk *fEdge, const int *edgesOnEdge,
    const int *nEdgesOnEdge, const int *minLevelEdgeBot, const int *maxLevelEdgeTop, int nEdges, int nl, int me2)
{
    E3_LANE(nEdges, nl, e, k);
    if (k < minLevelEdgeBot[e] - 1 || k >= maxLevelEdgeTop[e]) return;
    rk sum = 0.0;
    for (int j = 0; j < nEdgesOnEdge[e]; ++j) {
        const int eoe = edgesOnEdge[e * me2 + j] - 1;
        sum = A(sum, M(M(weightsOnEdge[e * me2 + j], bcl[eoe * nl + k]), fEdge[eoe]));
    }
    u[e * nl + k] = sum;
}

// one baroclinic iteration, edges 1..nEdgesOwned, a thread per edge: the
// predicted baroclinic velocity, its thickness-weighted mean (from
// minLevelEdgeBot) as the barotropic forcing, the new baroclinic velocity the
// average of old and predicted. uTemp is the edge's own nl words.
extern "C" __global__ void ocn_ss_bcl_e3sm(
    rk *bclNew, rk *forcing, rk *uTemp, const rk *bclCur, const rk *tend, const rk *uNew, const rk *sshNew,
    const rk *layerThickEdgeFlux, const rk *dcEdge, const int *cellsOnEdge, const int *minLevelEdgeBot,
    const int *maxLevelEdgeTop, int nEdges, int nl, rk splitFact, rk dt, rk gravity)
{
    const int e = e3_thread();
    if (e >= nEdges) return;
    const int cell1 = cellsOnEdge[e * 2] - 1, cell2 = cellsOnEdge[e * 2 + 1] - 1;
    rk *ut = uTemp + (size_t)e * nl;
    const int b = e * nl, lo = minLevelEdgeBot[e] - 1, top = maxLevelEdgeTop[e];
    for (int k = 0; k < nl; ++k) ut[k] = 0.0;
    const rk sshGrad = D(M(M(splitFact, gravity), S(sshNew[cell2], sshNew[cell1])), dcEdge[e]);
    for (int k = lo; k < top; ++k)
        ut[k] = A(bclCur[b + k], M(dt, A(A(tend[b + k], uNew[b + k]), sshGrad)));
    rk sum = M(layerThickEdgeFlux[b + lo], ut[lo]);
    rk thick = layerThickEdgeFlux[b + lo];
    for (int k = lo + 1; k < top; ++k) {
        sum = A(sum, M(layerThickEdgeFlux[b + k], ut[k]));
        thick = A(thick, layerThickEdgeFlux[b + k]);
    }
    const rk f = D(D(M(splitFact, sum), thick), dt);
    forcing[e] = f;
    for (int k = lo; k < top; ++k)
        bclNew[b + k] = M(0.5, S(A(bclCur[b + k], ut[k]), M(dt, f)));
}

// the baroclinic thickness, edges 1..nEdgesHalo(config_num_halos+1): the sum
// of layerThickEdgeFlux from minLevelEdgeBot to maxLevelEdgeTop
extern "C" __global__ void ocn_ss_bcl_thickness_e3sm(
    rk *thickness, const rk *layerThickEdgeFlux, const int *minLevelEdgeBot, const int *maxLevelEdgeTop,
    int nEdges, int nl)
{
    const int e = e3_thread();
    if (e >= nEdges) return;
    const int b = e * nl, lo = minLevelEdgeBot[e] - 1;
    rk s = layerThickEdgeFlux[b + lo];
    for (int k = lo + 1; k < maxLevelEdgeTop[e]; ++k) s = A(s, layerThickEdgeFlux[b + k]);
    thickness[e] = s;
}

// stage 3 before the last iteration, cells 1..nCellsAll: thickness and the
// active tracers half-way to their predictions
extern "C" __global__ void ocn_ss_mid_cells_e3sm(
    rk *hNew, rk *trNew, const rk *hCur, const rk *hTend, const rk *trCur, const rk *trTend,
    const int *minLevelCell, const int *maxLevelCell, int nCells, int nl, int nt, int iStart, int iEnd, rk dt)
{
    const int c = e3_thread();
    if (c >= nCells) return;
    for (int k = minLevelCell[c] - 1; k < maxLevelCell[c]; ++k) {
        const int j = c * nl + k;
        const rk tempH = A(hCur[j], M(dt, hTend[j]));
        hNew[j] = M(0.5, A(hCur[j], tempH));
        for (int i = iStart - 1; i < iEnd; ++i) {
            const int t = j * nt + i;
            const rk temp = D(A(M(trCur[t], hCur[j]), M(dt, trTend[t])), tempH);
            trNew[t] = M(0.5, A(trCur[t], temp));
        }
    }
}

// stage 3 before the last iteration, edges 1..nEdgesAll, every level: the new
// velocity the masked sum of barotropic and baroclinic
extern "C" __global__ void ocn_ss_mid_edges_e3sm(
    rk *uNew, const rk *btrNew, const rk *bclNew, const int *edgeMask, int nEdges, int nl)
{
    E3_LANE(nEdges, nl, e, k);
    uNew[e * nl + k] = M((rk)edgeMask[e * nl + k], A(btrNew[e], bclNew[e * nl + k]));
}

// the last iteration, cells 1..nCellsAll: the new thickness
extern "C" __global__ void ocn_ss_final_thickness_e3sm(
    rk *hNew, const rk *hCur, const rk *hTend, const int *minLevelCell, const int *maxLevelCell, int nCells,
    int nl, rk dt)
{
    const int c = e3_thread();
    if (c >= nCells) return;
    for (int k = minLevelCell[c] - 1; k < maxLevelCell[c]; ++k)
        hNew[c * nl + k] = A(hCur[c * nl + k], M(dt, hTend[c * nl + k]));
}

// the last iteration's tracers, cells 1..nCellsAll, then the salinity floor
extern "C" __global__ void ocn_ss_final_tracers_e3sm(
    rk *trNew, const rk *trCur, const rk *trTend, const rk *hCur, const rk *hNew, const int *minLevelCell,
    const int *maxLevelCell, int nCells, int nl, int nt, int iSalinity, rk dt)
{
    const int c = e3_thread();
    if (c >= nCells) return;
    for (int k = minLevelCell[c] - 1; k < maxLevelCell[c]; ++k) {
        const int j = c * nl + k;
        for (int i = 0; i < nt; ++i)
            trNew[j * nt + i] = D(A(M(trCur[j * nt + i], hCur[j]), M(dt, trTend[j * nt + i])), hNew[j]);
    }
    if (iSalinity > 0)
        for (int k = minLevelCell[c] - 1; k < maxLevelCell[c]; ++k) {
            const int t = (c * nl + k) * nt + iSalinity - 1;
            trNew[t] = e3_max(0.001, trNew[t]);
        }
}

// the last iteration's velocity, edges 1..nEdgesAll,
// minLevelEdgeBot..maxLevelEdgeTop: barotropic + 2*baroclinic(new) - baroclinic(cur)
extern "C" __global__ void ocn_ss_final_velocity_e3sm(
    rk *uNew, const rk *btrNew, const rk *bclNew, const rk *bclCur, const int *minLevelEdgeBot,
    const int *maxLevelEdgeTop, int nEdges, int nl)
{
    E3_LANE(nEdges, nl, e, k);
    if (k < minLevelEdgeBot[e] - 1 || k >= maxLevelEdgeTop[e]) return;
    const int i = e * nl + k;
    uNew[i] = S(A(btrNew[e], M(2.0, bclNew[i])), bclCur[i]);
}

// the coupler's surface fields, cells 1..nCellsAll, at minLevelCell
extern "C" __global__ void ocn_ss_surface_e3sm(
    rk *surfaceVelocity, rk *sshGradient, const rk *velocityZonal, const rk *velocityMeridional,
    const rk *gradZonal, const rk *gradMeridional, const int *minLevelCell, int nCells, int nl, int iSVZ,
    int iSVM, int iSGZ, int iSGM)
{
    const int c = e3_thread();
    if (c >= nCells) return;
    const int k = minLevelCell[c] - 1;
    surfaceVelocity[c * 2 + iSVZ - 1] = velocityZonal[c * nl + k];
    surfaceVelocity[c * 2 + iSVM - 1] = velocityMeridional[c * nl + k];
    sshGradient[c * 2 + iSGZ - 1] = gradZonal[c];
    sshGradient[c * 2 + iSGM - 1] = gradMeridional[c];
}

// ocn_tend_vel's last loop, edges 1..nEdgesAll, every level: the tendency
// times 1 - wettingVelocityFactor
extern "C" __global__ void ocn_ss_wetting_factor_e3sm(rk *tend, const rk *wettingVelocityFactor, int nEdges, int nl)
{
    E3_LANE(nEdges, nl, e, k);
    const int i = e * nl + k;
    tend[i] = M(tend[i], S(1.0, wettingVelocityFactor[i]));
}

// ---- stage 2, the barotropic subcycle (split_explicit) ----

// the barotropic velocity's prediction (sshWeighted = 0: the old SSH) or
// correction (sshWeighted = 1: (1-gam2)*old + gam2*new), edges 1..nEdges:
// the Coriolis term on uPerp, the SSH gradient, the barotropic forcing
extern "C" __global__ void ocn_btr_velocity_e3sm(
    rk *btrSubNew, const rk *btrSubCur, const rk *uPerp, const rk *sshCur, const rk *sshNew, const rk *forcing,
    const int *edgeMask, const int *cellsOnEdge, const int *nEdgesOnEdge, const int *edgesOnEdge,
    const rk *weightsOnEdge, const rk *fEdge, const rk *dcEdge, int nEdges, int nl, int me2, rk dt, int nBtr,
    rk gravity, int sshWeighted, rk gam2)
{
    const int e = e3_thread();
    if (e >= nEdges) return;
    const rk mask = (rk)edgeMask[e * nl];
    const int c1 = cellsOnEdge[e * 2] - 1, c2 = cellsOnEdge[e * 2 + 1] - 1;
    rk cor = 0.0;
    for (int i = 0; i < nEdgesOnEdge[e]; ++i) {
        const int eoe = edgesOnEdge[e * me2 + i] - 1;
        cor = A(cor, M(M(weightsOnEdge[e * me2 + i], uPerp[eoe]), fEdge[eoe]));
    }
    rk s1 = sshCur[c1], s2 = sshCur[c2];
    if (sshWeighted) {
        s1 = A(M(S(1.0, gam2), sshCur[c1]), M(gam2, sshNew[c1]));
        s2 = A(M(S(1.0, gam2), sshCur[c2]), M(gam2, sshNew[c2]));
    }
    btrSubNew[e] = M(mask, A(btrSubCur[e], M(D(dt, (rk)nBtr),
                                             A(S(cor, D(M(gravity, S(s2, s1)), dcEdge[e])), forcing[e]))));
}

// btrvel_temp = (1-gam1)*old + gam1*new, edges 1..nEdgesAll; deltaSSH = the
// subcycle's SSH less the baroclinic SSH, cells 1..nCellsAll
extern "C" __global__ void ocn_btr_vel_temp_e3sm(rk *velTemp, const rk *btrSubCur, const rk *btrSubNew, rk gam1,
                                                 int nEdges)
{
    const int e = e3_thread();
    if (e >= nEdges) return;
    velTemp[e] = A(M(S(1.0, gam1), btrSubCur[e]), M(gam1, btrSubNew[e]));
}

extern "C" __global__ void ocn_btr_delta_ssh_e3sm(rk *deltaSSH, const rk *sshSub, const rk *sshNew, int nCells)
{
    const int c = e3_thread();
    if (c >= nCells) return;
    deltaSSH[c] = S(sshSub[c], sshNew[c]);
}

// ocn_diagnostic_solve_wctEdge, edges 1..nEdgesAll with maxLevelEdgeTop > 0:
// the water column on the edge, the baroclinic thickness plus the SSH change
// (flux type 1 centered, 2 constant, 3 upwind on the barotropic velocity)
extern "C" __global__ void ocn_btr_wct_edge_e3sm(
    rk *wctEdge, const rk *btrVelocity, const rk *deltaSSH, const rk *bclThickness, const int *cellsOnEdge,
    const int *maxLevelEdgeTop, int nEdges, int fluxType)
{
    const int e = e3_thread();
    if (e >= nEdges || maxLevelEdgeTop[e] == 0) return;
    const rk d1 = deltaSSH[cellsOnEdge[e * 2] - 1], d2 = deltaSSH[cellsOnEdge[e * 2 + 1] - 1];
    if (fluxType == 1) {
        wctEdge[e] = A(M(0.5, A(d1, d2)), bclThickness[e]);
    } else if (fluxType == 3) {
        const rk v = btrVelocity[e];
        wctEdge[e] = A(v > 0.0 ? d1 : (v < 0.0 ? d2 : e3_max(d1, d2)), bclThickness[e]);
    } else {
        wctEdge[e] = bclThickness[e];
    }
}

// the subcycle's SSH, cells 1..nCells: the flux divergence of btrvel_temp*wctEdge
// (ocn_mesh's edgeSignOnCell is the integer sign as a real)
extern "C" __global__ void ocn_btr_ssh_e3sm(
    rk *sshSubNew, rk *sshTend, const rk *sshSubCur, const rk *velTemp, const rk *wctEdge, const int *nEdgesOnCell,
    const int *edgesOnCell, const int *edgeSignOnCell, const int *maxLevelEdgeTop, const rk *dvEdge,
    const rk *areaCell, int nCells, int me, rk dt, int nBtr)
{
    const int c = e3_thread();
    if (c >= nCells) return;
    rk t = 0.0;
    for (int i = 0; i < nEdgesOnCell[c]; ++i) {
        const int e = edgesOnCell[c * me + i] - 1;
        if (maxLevelEdgeTop[e] == 0) continue;
        const rk flux = M(velTemp[e], wctEdge[e]);
        t = A(t, M(M((rk)edgeSignOnCell[c * me + i], flux), dvEdge[e]));
    }
    sshTend[c] = t;
    sshSubNew[c] = A(sshSubCur[c], D(M(D(dt, (rk)nBtr), t), areaCell[c]));
}

// the barotropic thickness flux's running sum, edges 1..nEdges with
// maxLevelEdgeTop > 0 (wet = 1) or every edge (wet = 0)
extern "C" __global__ void ocn_btr_flux_sum_e3sm(
    rk *flux, const rk *velTemp, const rk *wctEdge, const int *maxLevelEdgeTop, int nEdges, int wet)
{
    const int e = e3_thread();
    if (e >= nEdges || (wet && maxLevelEdgeTop[e] == 0)) return;
    flux[e] = A(flux[e], M(velTemp[e], wctEdge[e]));
}

extern "C" __global__ void ocn_btr_accumulate_e3sm(rk *btrNew, const rk *btrSubNew, int nEdges)
{
    const int e = e3_thread();
    if (e >= nEdges) return;
    btrNew[e] = A(btrNew[e], btrSubNew[e]);
}

// after the subcycles, edges 1..nEdgesOwned: the means
extern "C" __global__ void ocn_btr_means_e3sm(rk *flux, rk *btrNew, int nEdges, int nSub)
{
    const int e = e3_thread();
    if (e >= nEdges) return;
    flux[e] = D(flux[e], (rk)nSub);
    btrNew[e] = D(btrNew[e], (rk)(nSub + 1));
}

// the transport velocity, edges 1..nEdges: barotropic plus baroclinic on
// every level, corrected by the gap between the barotropic thickness flux
// and the column's (the edge thickness upwind on uTemp first, for flux type
// 3), masked
extern "C" __global__ void ocn_btr_transport_e3sm(
    rk *transport, rk *layerThickEdgeFlux, const rk *btrNew, const rk *bclNew, const rk *btrFlux,
    const rk *hCur, const int *edgeMask, const int *cellsOnEdge, const int *minLevelEdgeBot,
    const int *maxLevelEdgeTop, int nEdges, int nl, int upwind, rk useCorrection)
{
    const int e = e3_thread();
    if (e >= nEdges) return;
    const int b = e * nl, lo = minLevelEdgeBot[e] - 1, top = maxLevelEdgeTop[e];
    for (int k = 0; k < nl; ++k) transport[b + k] = A(btrNew[e], bclNew[b + k]);
    if (upwind) {
        const int c1 = cellsOnEdge[e * 2] - 1, c2 = cellsOnEdge[e * 2 + 1] - 1;
        for (int k = 0; k < nl; ++k) layerThickEdgeFlux[b + k] = -1.0e34;
        for (int k = lo; k < top; ++k) {
            const rk ut = A(btrNew[e], bclNew[b + k]);
            const rk h1 = hCur[c1 * nl + k], h2 = hCur[c2 * nl + k];
            layerThickEdgeFlux[b + k] = ut > 0.0 ? h1 : (ut < 0.0 ? h2 : e3_max(h1, h2));
        }
    }
    rk sum = M(layerThickEdgeFlux[b + lo], A(btrNew[e], bclNew[b + lo]));
    rk thick = layerThickEdgeFlux[b + lo];
    for (int k = lo + 1; k < top; ++k) {
        sum = A(sum, M(layerThickEdgeFlux[b + k], A(btrNew[e], bclNew[b + k])));
        thick = A(thick, layerThickEdgeFlux[b + k]);
    }
    const rk corr = M(useCorrection, D(S(btrFlux[e], sum), thick));
    for (int k = 0; k < nl; ++k) transport[b + k] = M((rk)edgeMask[b + k], A(transport[b + k], corr));
}

// ocn_vel_vmix_tend_implicit (mpas_ocn_vmix.F; 'constant' implicit bottom
// drag): the tridiagonal solve on layerThickEdgeMean with the bottom drag on
// layerThickEdgeDrag, edges 1..nEdgesOwned, one thread per edge. The top drag
// term (landIceEdgeFraction) is held at its 0 (the lane refuses land-ice
// pressure and the implicit top drag); work holds bTemp, C and rTemp.
extern "C" __global__ void ocn_vmix_vel_implicit_e3sm(
    rk *normalVelocity, rk *work, const rk *layerThickEdgeMean, const rk *layerThickEdgeDrag,
    const rk *vertViscTopOfEdge, const rk *kineticEnergyCell, const int *cellsOnEdge, const int *minLevelEdgeBot,
    const int *maxLevelEdgeTop, int nEdges, int nl, rk dt, rk bottomDragCoef)
{
    const int iEdge = blockIdx.x * blockDim.x + threadIdx.x;
    if (iEdge >= nEdges) return;
    const int N = maxLevelEdgeTop[iEdge] - 1, Ns = minLevelEdgeBot[iEdge] - 1;   // 0-based
    if (N < 0) return;
    rk *bT = work + (size_t)iEdge * 3 * nl, *Cc = bT + nl, *rT = Cc + nl;
    rk *u = normalVelocity + iEdge * nl;
    const rk *hM = layerThickEdgeMean + iEdge * nl, *hD = layerThickEdgeDrag + iEdge * nl;
    const rk *visc = vertViscTopOfEdge + iEdge * (nl + 1);
    const int cell1 = cellsOnEdge[2 * iEdge] - 1, cell2 = cellsOnEdge[2 * iEdge + 1] - 1;
    const rk ke = __dsqrt_rn(A(kineticEnergyCell[cell1 * nl + N], kineticEnergyCell[cell2 * nl + N]));
    if (N == Ns) {
        // 1 + dt*(topCoef*0 + bottomCoef)*sqrt(..)/hDrag
        u[N] = D(u[N], A(1.0, D(M(M(dt, A(M(0.0, 0.0), bottomDragCoef)), ke), hD[N])));
        return;
    }
    Cc[Ns] = D(D(M(M(-2.0, dt), visc[Ns + 1]), A(hM[Ns], hM[Ns + 1])), hM[Ns]);
    // + dt*topCoef*landIceEdgeFraction*sqrt(KE at Nsurf)/hMean, both factors 0
    const rk keS = __dsqrt_rn(A(kineticEnergyCell[cell1 * nl + Ns], kineticEnergyCell[cell2 * nl + Ns]));
    bT[Ns] = A(S(1.0, Cc[Ns]), D(M(M(M(dt, 0.0), 0.0), keS), hM[Ns]));
    rT[Ns] = u[Ns];
    for (int k = Ns + 1; k <= N - 1; ++k) {
        const rk Ak = D(D(M(M(-2.0, dt), visc[k]), A(hM[k - 1], hM[k])), hM[k]);
        const rk m = D(Ak, bT[k - 1]);
        Cc[k] = D(D(M(M(-2.0, dt), visc[k + 1]), A(hM[k], hM[k + 1])), hM[k]);
        bT[k] = S(S(S(1.0, Ak), Cc[k]), M(m, Cc[k - 1]));
        rT[k] = S(u[k], M(m, rT[k - 1]));
    }
    const rk An = D(D(M(M(-2.0, dt), visc[N]), A(hM[N - 1], hM[N])), hM[N]);
    const rk m = D(An, bT[N - 1]);
    u[N] = D(S(u[N], M(m, rT[N - 1])),
             S(A(S(1.0, An), D(M(M(dt, bottomDragCoef), ke), hD[N])), M(m, Cc[N - 1])));
    for (int k = N - 1; k >= Ns; --k) u[k] = D(S(rT[k], M(Cc[k], u[k + 1])), bT[k]);
    for (int k = 0; k < Ns; ++k) u[k] = 0.0;
    for (int k = N + 1; k < nl; ++k) u[k] = 0.0;
}

// ocn_time_average_coupled_accumulate's running mean of
// totalFreshWaterTemperatureFlux (v8.4.2 has no such mean), cells 1..nCells
extern "C" __global__ void ocn_ss_avg_fw_temperature_flux_e3sm(
    rk *avgTotalFreshWaterTemperatureFlux, const rk *totalFreshWaterTemperatureFlux, int nCells, int nAccumulated)
{
    const int c = e3_thread();
    if (c >= nCells) return;
    avgTotalFreshWaterTemperatureFlux[c] = D(A(M(avgTotalFreshWaterTemperatureFlux[c], (rk)nAccumulated),
                                               totalFreshWaterTemperatureFlux[c]), (rk)(nAccumulated + 1));
}
