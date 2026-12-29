// MALI in E3SM: flux-corrected transport of ice thickness and tracers.
//
// A modified derivative of E3SM's MALI (E3SM-Project/E3SM,
// f5749c3cb458d5501309bf31148ff08ce2136696), transcribed from
//   components/mpas-albany-landice/src/mode_forward/
//     mpas_li_advection_fct.F:64-540         li_tracer_advection_fct_tend
//     mpas_li_advection_fct_shared.F:139-172 the masks of li_tracer_advection_fct_shared_init
//     mpas_li_time_integration_fe_rk.F:1722-1738 calculate_layerThicknessEdge
// Copyright (c) 2013-2018, Los Alamos National Security, LLC (LANS) and the
// University Corporation for Atmospheric Research (UCAR); BSD-3-Clause, the
// terms in licenses/LICENSE-MPAS-BSD-3-Clause.txt. This is not the version
// available from LANS and UCAR.
//
// Every operation is an explicit round-to-nearest intrinsic in the Fortran's
// evaluation order (gfortran -O0 -ffp-contract=off). RKIND = 4 unless
// MPAS_RKIND8 is defined. One tracer a call. The block owns every cell, so
// the model's halo ranges are all of the mesh. An index past nCells is the
// model's extra cell: no ice, no tracer.
//
// Layout: a(nVertLevels, n) is a[i*nVertLevels + k]; advCoefs(na, nEdges) is
// a[iEdge*na + i]; indices are 1-based.

#ifdef MPAS_RKIND8
typedef double rk;
#define A(a,b) __dadd_rn((a),(b))
#define S(a,b) __dsub_rn((a),(b))
#define M(a,b) __dmul_rn((a),(b))
#define D(a,b) __ddiv_rn((a),(b))
#define LF_SIGN1(x) copysign(1.0, (x))
#define LF_C(x) x
#else
typedef float rk;
#define A(a,b) __fadd_rn((a),(b))
#define S(a,b) __fsub_rn((a),(b))
#define M(a,b) __fmul_rn((a),(b))
#define D(a,b) __fdiv_rn((a),(b))
#define LF_SIGN1(x) copysignf(1.0f, (x))
#define LF_C(x) x##f
#endif

#define LF_EPS LF_C(1.e-10)
#define LF_MASK_DYNAMIC 2                  // li_mask_ValueDynamicIce

__device__ __forceinline__ rk lf_max(rk a, rk b) { return a > b ? a : b; }
__device__ __forceinline__ rk lf_min(rk a, rk b) { return a < b ? a : b; }

// a 0-based cell of the block: not the model's extra cell, nor a 0 of the mesh file
__device__ __forceinline__ bool lf_cell(int c, int nCells) { return c >= 0 && c < nCells; }

__device__ __forceinline__ bool lf_dynamic(const int *cellMask, int cell, int nCells)
{
    return cell >= 1 && cell <= nCells && (cellMask[cell - 1] & LF_MASK_DYNAMIC) == LF_MASK_DYNAMIC;
}

// calculate_layerThicknessEdge: the upwind thickness by the sign of the layer's own velocity (v8.4.2 takes the sign at
// the layer's upper interface). As gfortran's max, the first argument stays where the two are equal (+0 and -0).
extern "C" __global__ void li_fct_layer_thickness_edge_e3sm(
    rk *layerThicknessEdge, const rk *layerThickness, const rk *layerNormalVelocity, const int *cellsOnEdge,
    int nCells, int nEdges, int nLevels)
{
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= nEdges) return;
    const int c1 = cellsOnEdge[2 * e] - 1, c2 = cellsOnEdge[2 * e + 1] - 1;
    for (int k = 0; k < nLevels; ++k) {
        const rk sign = LF_SIGN1(layerNormalVelocity[e * nLevels + k]);
        const rk a = M(sign, lf_cell(c1, nCells) ? layerThickness[c1 * nLevels + k] : LF_C(0.0));
        const rk b = M(M(sign, LF_C(-1.0)), lf_cell(c2, nCells) ? layerThickness[c2 * nLevels + k] : LF_C(0.0));
        rk upwind = a;
        if (b > a) upwind = b;
        layerThicknessEdge[e * nLevels + k] = upwind;
    }
}

// boundaryCell: 1 where a neighbour has no dynamic ice.
extern "C" __global__ void li_fct_boundary_cells_e3sm(
    int *boundaryCell, const int *cellMask, const int *nEdgesOnCell, const int *cellsOnCell, int nCells, int maxEdges)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= nCells) return;
    int boundary = 0;
    for (int i = 0; i < nEdgesOnCell[c]; ++i)
        if (!lf_dynamic(cellMask, cellsOnCell[c * maxEdges + i], nCells)) boundary = 1;
    boundaryCell[c] = boundary;
}

// advMaskHighOrder and advMask2ndOrder, the same at every level: one word an edge.
extern "C" __global__ void li_fct_edge_masks_e3sm(
    rk *maskHighOrder, rk *mask2ndOrder, const int *boundaryCell, const int *cellMask, const int *cellsOnEdge,
    int order, int nCells, int nEdges)
{
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= nEdges) return;
    const int c1 = cellsOnEdge[2 * e], c2 = cellsOnEdge[2 * e + 1];
    const bool boundary = (lf_cell(c1 - 1, nCells) && boundaryCell[c1 - 1] == 1)
                       || (lf_cell(c2 - 1, nCells) && boundaryCell[c2 - 1] == 1);
    maskHighOrder[e] = (boundary || order == 2) ? LF_C(0.0) : LF_C(1.0);
    mask2ndOrder[e] = lf_dynamic(cellMask, c1, nCells) && lf_dynamic(cellMask, c2, nCells) ? LF_C(1.0) : LF_C(0.0);
}

// The inverse of the layer thickness after the horizontal flux.
extern "C" __global__ void li_fct_thickness_inverse_e3sm(
    rk *hProvInv, const rk *layerThickness, const rk *normalThicknessFlux, const rk *dvEdge, const rk *areaCell,
    const int *nEdgesOnCell, const int *edgesOnCell, const int *edgeSignOnCell, rk dt, int nCells, int nLevels,
    int maxEdges)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= nCells) return;
    const rk invArea = D(dt, areaCell[c]);
    for (int k = 0; k < nLevels; ++k) {
        rk h = layerThickness[c * nLevels + k];
        for (int i = 0; i < nEdgesOnCell[c]; ++i) {
            const int e = edgesOnCell[c * maxEdges + i] - 1;
            const rk signedFactor = M(M(invArea, dvEdge[e]), (rk)edgeSignOnCell[c * maxEdges + i]);
            h = A(h, M(signedFactor, normalThicknessFlux[e * nLevels + k]));
        }
        hProvInv[c * nLevels + k] = h > LF_EPS ? D(LF_C(1.0), h) : LF_C(0.0);
    }
}

// The upwind flux and what the high-order flux adds to it, over every edge.
extern "C" __global__ void li_fct_edge_flux_e3sm(
    rk *lowOrderFlx, rk *highOrderFlx, const rk *tracer, const rk *normalThicknessFlux, const rk *maskHighOrder,
    const rk *mask2ndOrder, const rk *advCoefs, const rk *advCoefs3rd, const int *nAdvCellsForEdge,
    const int *advCellsForEdge, const int *cellsOnEdge, const rk *dvEdge, rk coef3rdOrder, int nCells, int nEdges,
    int nLevels, int nAdv)
{
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= nEdges) return;
    const int c1 = cellsOnEdge[2 * e] - 1, c2 = cellsOnEdge[2 * e + 1] - 1;
    const rk high = maskHighOrder[e], second = mask2ndOrder[e];
    const rk notHigh = S(LF_C(1.0), high);
    for (int k = 0; k < nLevels; ++k) {
        const rk flux = normalThicknessFlux[e * nLevels + k];
        const rk wgt = M(flux, high), sgn = LF_SIGN1(flux);
        rk flx = LF_C(0.0);
        for (int i = 0; i < nAdvCellsForEdge[e]; ++i) {
            const int c = advCellsForEdge[e * nAdv + i] - 1;
            const rk t = lf_cell(c, nCells) ? tracer[c * nLevels + k] : LF_C(0.0);
            const rk coef3 = M(advCoefs3rd[e * nAdv + i], coef3rdOrder);
            flx = A(flx, M(M(t, wgt), A(advCoefs[e * nAdv + i], M(coef3, sgn))));
        }
        const rk t1 = lf_cell(c1, nCells) ? tracer[c1 * nLevels + k] : LF_C(0.0);
        const rk t2 = lf_cell(c2, nCells) ? tracer[c2 * nLevels + k] : LF_C(0.0);
        const rk weight = M(M(M(second, notHigh), M(dvEdge[e], LF_C(0.5))), flux);
        const rk low = M(dvEdge[e], A(M(lf_max(LF_C(0.0), flux), t1), M(lf_min(LF_C(0.0), flux), t2)));
        flx = A(flx, M(weight, A(t1, t2)));
        flx = S(flx, M(low, A(high, M(second, notHigh))));
        lowOrderFlx[e * nLevels + k] = low;
        highOrderFlx[e * nLevels + k] = flx;
    }
}

// The upwind tendency (workTend) and the factors that keep the tracer within
// its neighbours' range (flxIn, flxOut).
extern "C" __global__ void li_fct_scale_factors_e3sm(
    rk *workTend, rk *flxIn, rk *flxOut, const rk *tracer, const rk *layerThickness, const rk *hProvInv,
    const rk *lowOrderFlx, const rk *highOrderFlx, const rk *areaCell, const int *nEdgesOnCell,
    const int *edgesOnCell, const int *cellsOnCell, const int *edgeSignOnCell, rk dt, int nCells, int nLevels,
    int maxEdges)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= nCells) return;
    const rk invArea = D(LF_C(1.0), areaCell[c]);
    for (int k = 0; k < nLevels; ++k) {
        const int p = c * nLevels + k;
        rk tMax = tracer[p], tMin = tracer[p];
        rk work = LF_C(0.0), in = LF_C(0.0), out = LF_C(0.0);
        for (int i = 0; i < nEdgesOnCell[c]; ++i) {
            const int nb = cellsOnCell[c * maxEdges + i] - 1;
            const rk t = lf_cell(nb, nCells) ? tracer[nb * nLevels + k] : LF_C(0.0);
            tMax = lf_max(tMax, t);
            tMin = lf_min(tMin, t);
            const int e = edgesOnCell[c * maxEdges + i] - 1;
            const rk signedFactor = M((rk)edgeSignOnCell[c * maxEdges + i], invArea);
            work = A(work, M(signedFactor, lowOrderFlx[e * nLevels + k]));
            const rk rest = M(signedFactor, highOrderFlx[e * nLevels + k]);
            out = A(out, lf_min(LF_C(0.0), rest));
            in = A(in, lf_max(LF_C(0.0), rest));
        }
        const rk upwind = M(A(M(tracer[p], layerThickness[p]), M(dt, work)), hProvInv[p]);
        const rk minNew = A(upwind, M(M(dt, out), hProvInv[p]));
        const rk maxNew = A(upwind, M(M(dt, in), hProvInv[p]));
        workTend[p] = work;
        flxIn[p] = lf_min(LF_C(1.0), lf_max(LF_C(0.0), D(S(tMax, upwind), A(S(maxNew, upwind), LF_EPS))));
        flxOut[p] = lf_min(LF_C(1.0), lf_max(LF_C(0.0), D(S(upwind, tMin), A(S(upwind, minNew), LF_EPS))));
    }
}

// The high-order flux cut by the factors of its two cells.
extern "C" __global__ void li_fct_rescale_e3sm(
    rk *highOrderFlx, const rk *flxIn, const rk *flxOut, const int *cellsOnEdge, int nCells, int nEdges, int nLevels)
{
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= nEdges) return;
    const int c1 = cellsOnEdge[2 * e] - 1, c2 = cellsOnEdge[2 * e + 1] - 1;
    for (int k = 0; k < nLevels; ++k) {
        const rk in1 = lf_cell(c1, nCells) ? flxIn[c1 * nLevels + k] : LF_C(0.0);
        const rk out1 = lf_cell(c1, nCells) ? flxOut[c1 * nLevels + k] : LF_C(0.0);
        const rk in2 = lf_cell(c2, nCells) ? flxIn[c2 * nLevels + k] : LF_C(0.0);
        const rk out2 = lf_cell(c2, nCells) ? flxOut[c2 * nLevels + k] : LF_C(0.0);
        const rk flx = highOrderFlx[e * nLevels + k];
        highOrderFlx[e * nLevels + k] = A(M(lf_max(LF_C(0.0), flx), lf_min(out1, in2)),
                                          M(lf_min(LF_C(0.0), flx), lf_min(in1, out2)));
    }
}

// The new tracer; tend is the whole tendency (from the zeros the caller of the model passes).
extern "C" __global__ void li_fct_update_e3sm(
    rk *tracer, rk *tend, const rk *workTend, const rk *highOrderFlx, const rk *layerThickness, const rk *hProvInv,
    const rk *areaCell, const int *nEdgesOnCell, const int *edgesOnCell, const int *edgeSignOnCell, rk dt,
    int nCellsSolve, int nLevels, int maxEdges)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= nCellsSolve) return;
    const rk invArea = D(LF_C(1.0), areaCell[c]);
    for (int k = 0; k < nLevels; ++k) {
        const int p = c * nLevels + k;
        rk work = workTend[p];
        for (int i = 0; i < nEdgesOnCell[c]; ++i) {
            const int e = edgesOnCell[c * maxEdges + i] - 1;
            const rk signedFactor = M(invArea, (rk)edgeSignOnCell[c * maxEdges + i]);
            work = A(work, M(signedFactor, highOrderFlx[e * nLevels + k]));
        }
        tracer[p] = M(A(M(tracer[p], layerThickness[p]), M(dt, work)), hProvInv[p]);
        tend[p] = A(LF_C(0.0), work);
    }
}

// layerThicknessEdgeFlux: the whole flux over the edge length.
extern "C" __global__ void li_fct_thickness_flux_e3sm(
    rk *layerThicknessEdgeFlux, const rk *lowOrderFlx, const rk *highOrderFlx, const rk *dvEdge, int nEdges,
    int nLevels)
{
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= nEdges) return;
    for (int k = 0; k < nLevels; ++k) {
        const int p = e * nLevels + k;
        layerThicknessEdgeFlux[p] = dvEdge[e] > LF_C(0.0) ? D(A(lowOrderFlx[p], highOrderFlx[p]), dvEdge[e])
                                                         : LF_C(0.0);
    }
}

// layerThickness + tend * dt, over the owned cells.
extern "C" __global__ void li_fct_new_thickness_e3sm(rk *layerThickness, const rk *tend, rk dt, int n)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) layerThickness[i] = A(layerThickness[i], M(tend[i], dt));
}

// a * b, word by word (the upwind thickness flux of 'fo' thickness with 'fct' tracers).
extern "C" __global__ void li_fct_product_e3sm(rk *out, const rk *a, const rk *b, int n)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = M(a[i], b[i]);
}
