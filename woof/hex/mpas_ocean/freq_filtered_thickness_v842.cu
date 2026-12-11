// MPAS-Ocean v8.4.2: the frequency-filtered thickness (z-tilde) on the GPU.
//
// A modified derivative of MPAS-Model v8.4.2 (MPAS-Dev/MPAS-Model,
// f34984b2c89353cf31c235b08d3b4acd96b37bb3), transcribed from
//   src/core_ocean/shared/mpas_ocn_tendency.F (ocn_tend_freq_filtered_thickness)
//   src/core_ocean/shared/mpas_ocn_high_freq_thickness_hmix_del2.F
//     (ocn_high_freq_thickness_hmix_del2_tend)
//   src/core_ocean/mode_forward/mpas_ocn_time_integration_split.F and
//   src/core_ocean/mode_forward/mpas_ocn_time_integration_rk4.F (the updates
//     of highFreqThickness and lowFreqDivergence)
// Copyright (c) 2013-2019, Los Alamos National Security, LLC (LANS) and the
// University Corporation for Atmospheric Research (UCAR); BSD-3-Clause, the
// terms in licenses/LICENSE-MPAS-BSD-3-Clause.txt. This is not the version
// available from LANS and UCAR.
//
// One source for both precisions (RKIND 4 unless MPAS_RKIND8 is defined).
// Every operation is an explicit round-to-nearest intrinsic in the Fortran's
// evaluation order (gfortran -O0 -ffp-contract=off); an integer times a real
// is the integer converted, then multiplied; a negation is exact. One thread
// per column, the Fortran's sums serial in its order (edges outer, levels
// inner; the column's thickness from level 1).
//
// Layout: a(nVertLevels, nCells+1) is a[iCell*nl + k]. Connectivity is 1-based.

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
// mpas_constants' pii (the parameter 3.141592653589793_RKIND)
#define FFT_PII C(3.141592653589793)
__device__ __forceinline__ int fft_thread() { return blockIdx.x * blockDim.x + threadIdx.x; }

// ocn_tend_freq_filtered_thickness, cells 1..nCells: both tendencies zeroed
// over the whole column, the layers' thickness-flux divergence and the
// column's, then down to maxLevelCell
//   tend_lowFreqDivergence = -2.0*pii/T_filter*(lowFreqDivergence - div_hu
//                            + div_hu_btr*h/totalThickness)
//   tend_highFreqThickness = -div_hu + div_hu_btr*h/totalThickness + lowFreqDivergence
//                            + use_restore*(-2.0*pii/T_restore*highFreqThickness)
// with the timescales in days times 86400.0_RKIND. divHu is a column of nl
// words per cell (the Fortran's div_hu).
extern "C" __global__ void ocn_fft_tend_v842(
    rk *tendLowFreqDivergence, rk *tendHighFreqThickness, rk *divHu, const rk *normalVelocity,
    const rk *layerThicknessEdge, const rk *layerThickness, const rk *lowFreqDivergence,
    const rk *highFreqThickness, const rk *dvEdge, const rk *areaCell, const int *nEdgesOnCell,
    const int *edgesOnCell, const int *edgeSignOnCell, const int *maxLevelCell, const int *maxLevelEdgeBot,
    int nCells, int nl, int maxEdges, rk filterTimescaleDays, rk restoreTimeDays, int useRestore)
{
    const int iCell = fft_thread();
    if (iCell >= nCells) return;
    const rk filterSec = M(filterTimescaleDays, C(86400.0));
    const rk restoreSec = M(restoreTimeDays, C(86400.0));
    const rk twoPi = M(C(2.0), FFT_PII);
    rk *tl = tendLowFreqDivergence + iCell * nl, *th = tendHighFreqThickness + iCell * nl;
    rk *div = divHu + iCell * nl;
    for (int k = 0; k < nl; ++k) {
        tl[k] = C(0.0);
        th[k] = C(0.0);
    }
    for (int k = 0; k < nl; ++k) div[k] = C(0.0);
    rk btr = C(0.0);
    const rk invAreaCell = D(C(1.0), areaCell[iCell]);
    for (int i = 0; i < nEdgesOnCell[iCell]; ++i) {
        const int iEdge = edgesOnCell[iCell * maxEdges + i] - 1;
        const rk sign = (rk)edgeSignOnCell[iCell * maxEdges + i];
        for (int k = 0; k < maxLevelEdgeBot[iEdge]; ++k) {
            const rk flux = M(M(M(M(layerThicknessEdge[iEdge * nl + k], normalVelocity[iEdge * nl + k]),
                                  dvEdge[iEdge]), sign), invAreaCell);
            div[k] = S(div[k], flux);
            btr = S(btr, flux);
        }
    }
    const int kMax = maxLevelCell[iCell];
    const rk *h = layerThickness + iCell * nl;
    rk total = C(0.0);
    for (int k = 0; k < kMax; ++k) total = A(total, h[k]);
    const rk *lfd = lowFreqDivergence + iCell * nl, *hhf = highFreqThickness + iCell * nl;
    const rk restore = (rk)useRestore;
    for (int k = 0; k < kMax; ++k) {
        const rk btrShare = D(M(btr, h[k]), total);
        tl[k] = -M(D(twoPi, filterSec), A(S(lfd[k], div[k]), btrShare));
        th[k] = A(A(A(-div[k], btrShare), lfd[k]), M(restore, -M(D(twoPi, restoreSec), hhf[k])));
    }
}

// ocn_high_freq_thickness_hmix_del2_tend, cells 1..nCells (config_use_highFreqThick_del2):
// the Laplacian of highFreqThickness added edge by edge, level by level
extern "C" __global__ void ocn_fft_hmix_del2_v842(
    rk *tendHighFreqThickness, const rk *highFreqThickness, const rk *meshScalingDel2, const rk *dvEdge,
    const rk *dcEdge, const rk *areaCell, const int *nEdgesOnCell, const int *edgesOnCell,
    const int *edgeSignOnCell, const int *cellsOnEdge, const int *edgeMask, const int *maxLevelEdgeTop,
    int nCells, int nl, int maxEdges, rk del2)
{
    const int iCell = fft_thread();
    if (iCell >= nCells) return;
    rk *th = tendHighFreqThickness + iCell * nl;
    const rk invAreaCell = D(C(1.0), areaCell[iCell]);
    for (int i = 0; i < nEdgesOnCell[iCell]; ++i) {
        const int iEdge = edgesOnCell[iCell * maxEdges + i] - 1;
        const int cell1 = cellsOnEdge[iEdge * 2] - 1, cell2 = cellsOnEdge[iEdge * 2 + 1] - 1;
        const rk sign = (rk)edgeSignOnCell[iCell * maxEdges + i];
        const rk rTmp = D(M(M(meshScalingDel2[iEdge], del2), dvEdge[iEdge]), dcEdge[iEdge]);
        for (int k = 0; k < maxLevelEdgeTop[iEdge]; ++k) {
            const rk turb = S(highFreqThickness[cell2 * nl + k], highFreqThickness[cell1 * nl + k]);
            const rk flux = M(M(turb, (rk)edgeMask[iEdge * nl + k]), rTmp);
            th[k] = S(th[k], M(M(sign, flux), invAreaCell));
        }
    }
}

// out = a + w*b, cells 1..nCells: down to maxLevelCell (toMaxLevel) or over
// the whole column; out may be a (the RK4 accumulation)
extern "C" __global__ void ocn_fft_axpy_v842(
    rk *out, const rk *a, const rk *b, const int *maxLevelCell, int nCells, int nl, rk w, int toMaxLevel)
{
    const int t = fft_thread();
    const int iCell = t / nl;
    if (iCell >= nCells) return;
    const int k = t - iCell * nl;
    if (toMaxLevel && k >= maxLevelCell[iCell]) return;
    out[t] = A(a[t], M(w, b[t]));
}

// the split step's iterations before the last, cells 1..nCells down to maxLevelCell:
// h^{hf}_{n+1/2} = 0.5*(h^{hf}_n + h^{hf}_{n+1}); D^{lf}_{n+1/2} = 0.5*(D^{lf}_n + (D^{lf}_n + dt*tend))
extern "C" __global__ void ocn_fft_split_mid_v842(
    rk *hhfNew, rk *lfdNew, const rk *hhfCur, const rk *lfdCur, const rk *lfdTend, const int *maxLevelCell,
    int nCells, int nl, rk dt)
{
    const int t = fft_thread();
    const int iCell = t / nl;
    if (iCell >= nCells) return;
    const int k = t - iCell * nl;
    if (k >= maxLevelCell[iCell]) return;
    hhfNew[t] = M(C(0.5), A(hhfCur[t], hhfNew[t]));
    const rk temp = A(lfdCur[t], M(dt, lfdTend[t]));
    lfdNew[t] = M(C(0.5), A(lfdCur[t], temp));
}
