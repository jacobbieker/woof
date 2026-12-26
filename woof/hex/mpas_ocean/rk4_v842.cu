// MPAS-Ocean v8.4.2: the RK4 integrator's own loops (the pieces it calls are
// their own units).
//
// A modified derivative of MPAS-Model v8.4.2 (MPAS-Dev/MPAS-Model,
// f34984b2c89353cf31c235b08d3b4acd96b37bb3), transcribed from
//   src/core_ocean/mode_forward/mpas_ocn_time_integration_rk4.F
//     (ocn_time_integrator_rk4: the start, ocn_time_integrator_rk4_diagnostic_update,
//     _accumulate_update and _cleanup)
//   src/core_ocean/shared/mpas_ocn_diagnostics.F (ocn_filter_btr_mode_tend_vel)
// Copyright (c) 2013-2019, Los Alamos National Security, LLC (LANS) and the
// University Corporation for Atmospheric Research (UCAR); BSD-3-Clause, the
// terms in licenses/LICENSE-MPAS-BSD-3-Clause.txt. This is not the version
// available from LANS and UCAR.
//
// One source for both precisions (RKIND 4 unless MPAS_RKIND8 is defined).
// Every operation is an explicit round-to-nearest intrinsic in the Fortran's
// evaluation order (gfortran -O0 -ffp-contract=off). One thread per output
// word, or per edge for the column sum of the barotropic-mode filter, which
// adds its levels serially in the Fortran's order. Layout as
// split_step_v842.cu: a(nVertLevels, nCells+1) is a[iCell*nl + k]; tracers
// (nTracers, nVertLevels, nCells+1) are t[(iCell*nl + k)*nt + i]. The
// Fortran's loops stop at maxLevelCell / maxLevelEdgeTop where they say so and
// run over a whole column where they do not (the velocity's accumulation).

#ifdef MPAS_RKIND8
typedef double rk;
#define A(a,b) __dadd_rn((a),(b))
#define S(a,b) __dsub_rn((a),(b))
#define M(a,b) __dmul_rn((a),(b))
#define D(a,b) __ddiv_rn((a),(b))
#define C(x) x
#else
typedef float rk;
#define A(a,b) __fadd_rn((a),(b))
#define S(a,b) __fsub_rn((a),(b))
#define M(a,b) __fmul_rn((a),(b))
#define D(a,b) __fdiv_rn((a),(b))
#define C(x) x##f
#endif
__device__ __forceinline__ int rk_thread() { return blockIdx.x * blockDim.x + threadIdx.x; }
// one thread per (element, level), the level fastest
#define RK_LANE(n, nl, elem, k) const int rk_t_ = rk_thread(); const int elem = rk_t_ / (nl); \
    if (elem >= (n)) return; const int k = rk_t_ - elem * (nl)

// the start, edges 1..nEdges: the new velocity the old one down to maxLevelEdgeTop
extern "C" __global__ void ocn_rk4_start_edges_v842(
    rk *uNew, const rk *uCur, const int *maxLevelEdgeTop, int nEdges, int nl)
{
    RK_LANE(nEdges, nl, e, k);
    if (k < maxLevelEdgeTop[e]) uNew[e * nl + k] = uCur[e * nl + k];
}

// the start, cells 1..nCells: the new thickness the old down to maxLevelCell,
// the new tracers coupled to the old thickness
extern "C" __global__ void ocn_rk4_start_cells_v842(
    rk *hNew, rk *trNew, const rk *hCur, const rk *trCur, const int *maxLevelCell, int nCells, int nl, int nt)
{
    RK_LANE(nCells, nl, c, k);
    if (k >= maxLevelCell[c]) return;
    const int j = c * nl + k;
    hNew[j] = hCur[j];
    for (int i = 0; i < nt; ++i) trNew[j * nt + i] = M(trCur[j * nt + i], hCur[j]);
}

// the substep state, edges 1..nEdges: the old velocity plus the weighted tendency
extern "C" __global__ void ocn_rk4_substep_edges_v842(
    rk *uProvis, const rk *uCur, const rk *uTend, const int *maxLevelEdgeTop, int nEdges, int nl, rk w)
{
    RK_LANE(nEdges, nl, e, k);
    if (k < maxLevelEdgeTop[e]) uProvis[e * nl + k] = A(uCur[e * nl + k], M(w, uTend[e * nl + k]));
}

// the substep state, cells 1..nCells: the thickness, and (with the active
// tracers on) the tracers the thickness-weighted sum over the new thickness
extern "C" __global__ void ocn_rk4_substep_cells_v842(
    rk *hProvis, rk *trProvis, const rk *hCur, const rk *hTend, const rk *trCur, const rk *trTend,
    const int *maxLevelCell, int nCells, int nl, int nt, rk w, int tracersOn)
{
    RK_LANE(nCells, nl, c, k);
    if (k >= maxLevelCell[c]) return;
    const int j = c * nl + k;
    const rk h = A(hCur[j], M(w, hTend[j]));
    hProvis[j] = h;
    if (tracersOn)
        for (int i = 0; i < nt; ++i)
            trProvis[j * nt + i] = D(A(M(hCur[j], trCur[j * nt + i]), M(w, trTend[j * nt + i])), h);
}

// the accumulated update, edges 1..nEdges: every level
extern "C" __global__ void ocn_rk4_accumulate_edges_v842(
    rk *uNew, const rk *uTend, int nEdges, int nl, rk w)
{
    RK_LANE(nEdges, nl, e, k);
    uNew[e * nl + k] = A(uNew[e * nl + k], M(w, uTend[e * nl + k]));
}

// the accumulated update, cells 1..nCells: thickness and (tracers on) tracers down to maxLevelCell
extern "C" __global__ void ocn_rk4_accumulate_cells_v842(
    rk *hNew, rk *trNew, const rk *hTend, const rk *trTend, const int *maxLevelCell, int nCells, int nl, int nt,
    rk w, int tracersOn)
{
    RK_LANE(nCells, nl, c, k);
    if (k >= maxLevelCell[c]) return;
    const int j = c * nl + k;
    hNew[j] = A(hNew[j], M(w, hTend[j]));
    if (tracersOn)
        for (int i = 0; i < nt; ++i) trNew[j * nt + i] = A(trNew[j * nt + i], M(w, trTend[j * nt + i]));
}

// the cleanup, cells 1..nCells: the tracers back to concentrations
extern "C" __global__ void ocn_rk4_cleanup_cells_v842(
    rk *trNew, const rk *hNew, const int *maxLevelCell, int nCells, int nl, int nt)
{
    RK_LANE(nCells, nl, c, k);
    if (k >= maxLevelCell[c]) return;
    const int j = c * nl + k;
    for (int i = 0; i < nt; ++i) trNew[j * nt + i] = D(trNew[j * nt + i], hNew[j]);
}

// ocn_filter_btr_mode_tend_vel, edges 1..nEdges: the thickness-weighted
// vertical mean of the velocity tendency removed, the sums serial from level 1
extern "C" __global__ void ocn_rk4_filter_btr_tend_v842(
    rk *uTend, const rk *hEdge, const int *maxLevelEdgeTop, int nEdges, int nl)
{
    const int e = rk_thread();
    if (e >= nEdges) return;
    rk fluxSum = M(hEdge[e * nl], uTend[e * nl]);
    rk thickSum = hEdge[e * nl];
    for (int k = 1; k < maxLevelEdgeTop[e]; ++k) {
        fluxSum = A(fluxSum, M(hEdge[e * nl + k], uTend[e * nl + k]));
        thickSum = A(thickSum, hEdge[e * nl + k]);
    }
    const rk vertSum = D(fluxSum, thickSum);
    for (int k = 0; k < maxLevelEdgeTop[e]; ++k) uTend[e * nl + k] = S(uTend[e * nl + k], vertSum);
}
