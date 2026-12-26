// MPAS-Ocean v8.4.2: the split-explicit step's own loops (the pieces it calls
// are their own units).
//
// A modified derivative of MPAS-Model v8.4.2 (MPAS-Dev/MPAS-Model,
// f34984b2c89353cf31c235b08d3b4acd96b37bb3), transcribed from
//   src/core_ocean/mode_forward/mpas_ocn_time_integration_split.F
//     (ocn_time_integrator_split: the preparation, stage 1's baroclinic
//     iterations, stage 3's updates, the surface fields)
//   src/core_ocean/shared/mpas_ocn_diagnostics.F (ocn_fuperp)
//   src/operators/mpas_vector_reconstruction.F (mpas_reconstruct_1d/_2d)
//   src/core_ocean/shared/mpas_ocn_time_average_coupled.F
//     (ocn_time_average_coupled_accumulate)
// Copyright (c) 2013-2019, Los Alamos National Security, LLC (LANS) and the
// University Corporation for Atmospheric Research (UCAR); BSD-3-Clause, the
// terms in licenses/LICENSE-MPAS-BSD-3-Clause.txt. This is not the version
// available from LANS and UCAR.
//
// One source for both precisions (RKIND 4 unless MPAS_RKIND8 is defined).
// Every operation is an explicit round-to-nearest intrinsic in the Fortran's
// evaluation order (gfortran -O0 -ffp-contract=off); an integer times a real
// is the integer converted, then multiplied; Fortran MAX is chosen on the
// words as an integer select. The sphere's reconstruction calls glibc's
// cosf/sinf at RKIND 4 (glibc_trig_flt32.cuh) and, behind the opt-in
// WOOF_GLIBC239_TRIG64, glibc 2.39's cos/sin at RKIND 8; without it the correctly rounded cos/sin.
//
// Layout: a(nVertLevels, nCells+1) is a[iCell*nl + k]; tracers (nTracers,
// nVertLevels, nCells+1) are t[(iCell*nl + k)*nt + i]; vertAleTransportTop
// (nVertLevels+1, nCells+1) is w[iCell*(nl+1) + k]; coeffs_reconstruct
// (3, maxEdges, nCells+1) is c[(iCell*me + i)*3 + j]; (2, nCells+1) is
// a[iCell*2 + j]. Connectivity is 1-based.

#ifdef MPAS_RKIND8
typedef double rk;
#define A(a,b) __dadd_rn((a),(b))
#define S(a,b) __dsub_rn((a),(b))
#define M(a,b) __dmul_rn((a),(b))
#define D(a,b) __ddiv_rn((a),(b))
#define C(x) x
__device__ __forceinline__ rk ss_max(rk a, rk b) {
    return __longlong_as_double(b > a ? __double_as_longlong(b) : __double_as_longlong(a));
}
#ifdef WOOF_GLIBC239_TRIG64
#define SS_COS(x) g239::g239_cos(x)
#define SS_SIN(x) g239::g239_sin(x)
#else
// corrected mode without the opt-in: the correctly rounded cos/sin (f64cr.cuh, glibc_flt64.cuh)
#define SS_COS(x) uw_cos(x)
#define SS_SIN(x) wcr_sin(x)
#endif
#else
typedef float rk;
#define A(a,b) __fadd_rn((a),(b))
#define S(a,b) __fsub_rn((a),(b))
#define M(a,b) __fmul_rn((a),(b))
#define D(a,b) __fdiv_rn((a),(b))
#define C(x) x##f
__device__ __forceinline__ rk ss_max(rk a, rk b) {
    return __int_as_float(b > a ? __float_as_int(b) : __float_as_int(a));
}
#define SS_COS(x) glibc_cosf(x)
#define SS_SIN(x) glibc_sinf(x)
#endif
__device__ __forceinline__ int ss_thread() { return blockIdx.x * blockDim.x + threadIdx.x; }
// one thread per (element, level), the level fastest: a warp reads a column's
// consecutive levels. Each (element, level) is the same operations as the
// element's level loop gave it, so every word is unchanged; launch n * nl.
#define SS_LANE(n, nl, elem, k) const int ss_t_ = ss_thread(); const int elem = ss_t_ / (nl); \
    if (elem >= (n)) return; const int k = ss_t_ - elem * (nl)

// the preparation, edges 1..nEdges: the baroclinic velocity, the new level
extern "C" __global__ void ocn_ss_prep_edges_v842(
    rk *bclCur, rk *uNew, rk *bclNew, const rk *uCur, const rk *btrCur, int nEdges, int nl)
{
    SS_LANE(nEdges, nl, e, k);
    const int i = e * nl + k;
    bclCur[i] = S(uCur[i], btrCur[e]);
    uNew[i] = uCur[i];
    bclNew[i] = bclCur[i];
}

// the preparation, cells 1..nCells: SSH, thickness and tracers copied to the
// new level, the vertical transport zeroed down to maxLevelCell
extern "C" __global__ void ocn_ss_prep_cells_v842(
    rk *sshNew, rk *hNew, rk *w, rk *trNew, const rk *sshCur, const rk *hCur, const rk *trCur,
    const int *maxLevelCell, int nCells, int nl, int nt)
{
    const int c = ss_thread();
    if (c >= nCells) return;
    sshNew[c] = sshCur[c];
    for (int k = 0; k < maxLevelCell[c]; ++k) {
        hNew[c * nl + k] = hCur[c * nl + k];
        w[c * (nl + 1) + k] = C(0.0);
    }
    for (int k = 0; k < maxLevelCell[c]; ++k)
        for (int i = 0; i < nt; ++i) trNew[(c * nl + k) * nt + i] = trCur[(c * nl + k) * nt + i];
}

// ocn_fuperp: f times the baroclinic velocity's perpendicular, edges 1..nEdgesSolve
extern "C" __global__ void ocn_ss_fuperp_v842(
    rk *u, const rk *bcl, const rk *weightsOnEdge, const rk *fEdge, const int *edgesOnEdge,
    const int *nEdgesOnEdge, const int *maxLevelEdgeTop, int nEdges, int nl, int me2)
{
    SS_LANE(nEdges, nl, e, k);
    if (k >= maxLevelEdgeTop[e]) return;
    rk sum = C(0.0);
    for (int j = 0; j < nEdgesOnEdge[e]; ++j) {
        const int eoe = edgesOnEdge[e * me2 + j] - 1;
        sum = A(sum, M(M(weightsOnEdge[e * me2 + j], bcl[eoe * nl + k]), fEdge[eoe]));
    }
    u[e * nl + k] = sum;
}

// lane j's word, for the warp-per-edge sums (lanes == 32, CUDA and Metal).
// The host backend runs one lane per edge, so its scan never sees the
// shuffle and its kernels need no fibers.
#ifdef WOOF_HOST_SCAN
#define SS_LANE_WORD(v, j) (v)
#else
#define SS_LANE_WORD(v, j) __shfl_sync(0xffffffffu, (v), (j))
#endif

// one baroclinic iteration on the linear Coriolis term, edges 1..nEdgesArray(1):
// the predicted baroclinic velocity, its thickness-weighted mean as the
// barotropic forcing, the new baroclinic velocity the average of old and predicted.
// With lanes == 32, a warp per edge: lane l owns levels l, l+32, ... (a
// column's consecutive words, so the loads coalesce), writes and reads back
// only its own uTemp words, and forms their terms; every lane then adds the
// terms in level order, each broadcast from its lane, so the sums are the
// serial loop's words. Every lane stores the same forcing word before
// reading it back. With lanes == 1, a thread per edge runs the same loops.
extern "C" __global__ void ocn_ss_bcl_v842(
    rk *bclNew, rk *forcing, rk *uTemp, const rk *bclCur, const rk *tend, const rk *uNew, const rk *sshNew,
    const rk *layerThicknessEdge, const rk *dcEdge, const int *cellsOnEdge, const int *maxLevelEdgeTop,
    int nEdges, int nl, int split, rk dt, rk gravity, int lanes)
{
    const int e = ss_thread() / lanes, lane = lanes == 1 ? 0 : (int)(threadIdx.x & 31);
    if (e >= nEdges) return;
    const int cell1 = cellsOnEdge[e * 2] - 1, cell2 = cellsOnEdge[e * 2 + 1] - 1;
    rk *ut = uTemp + (size_t)e * nl;
    const int b = e * nl, top = maxLevelEdgeTop[e];
    for (int k = lane; k < nl; k += lanes) ut[k] = C(0.0);
    for (int k = lane; k < top; k += lanes)
        ut[k] = A(bclCur[b + k],
                  M(dt, A(A(tend[b + k], uNew[b + k]),
                          D(M(M((rk)split, gravity), S(sshNew[cell2], sshNew[cell1])), dcEdge[e]))));
    rk sum = C(0.0), thick = C(0.0);
    for (int k0 = 0; k0 == 0 || k0 < top; k0 += lanes) {
        const int k = k0 + lane;
        rk h = C(0.0), term = C(0.0);
        if (k < nl && (k == 0 || k < top)) {
            h = layerThicknessEdge[b + k];
            term = M(layerThicknessEdge[b + k], ut[k]);
        }
        for (int j = 0; j < lanes && k0 + j < nl && (k0 + j == 0 || k0 + j < top); ++j) {
            const rk hj = lanes == 1 ? h : SS_LANE_WORD(h, j);
            const rk tj = lanes == 1 ? term : SS_LANE_WORD(term, j);
            if (k0 + j == 0) {
                sum = tj;
                thick = hj;
            } else if (k0 + j < top) {
                sum = A(sum, tj);
                thick = A(thick, hj);
            }
        }
    }
    forcing[e] = D(D(M((rk)split, sum), thick), dt);
    for (int k = lane; k < top; k += lanes)
        bclNew[b + k] = M(C(0.5), S(A(bclCur[b + k], ut[k]), M(dt, forcing[e])));
}

// stage 3 before the last iteration, cells 1..nCells: thickness and the
// active tracers half-way to their predictions
extern "C" __global__ void ocn_ss_mid_cells_v842(
    rk *hNew, rk *trNew, const rk *hCur, const rk *hTend, const rk *trCur, const rk *trTend,
    const int *maxLevelCell, int nCells, int nl, int nt, int iStart, int iEnd, rk dt)
{
    const int c = ss_thread();
    if (c >= nCells) return;
    for (int k = 0; k < maxLevelCell[c]; ++k) {
        const int j = c * nl + k;
        const rk tempH = A(hCur[j], M(dt, hTend[j]));
        hNew[j] = M(C(0.5), A(hCur[j], tempH));
        for (int i = iStart - 1; i < iEnd; ++i) {
            const int t = j * nt + i;
            const rk temp = D(A(M(trCur[t], hCur[j]), M(dt, trTend[t])), tempH);
            trNew[t] = M(C(0.5), A(trCur[t], temp));
        }
    }
}

// stage 3 before the last iteration, edges 1..nEdges: the new velocity the
// masked sum of barotropic and baroclinic
extern "C" __global__ void ocn_ss_mid_edges_v842(
    rk *uNew, const rk *btrNew, const rk *bclNew, const int *edgeMask, int nEdges, int nl)
{
    SS_LANE(nEdges, nl, e, k);
    uNew[e * nl + k] = M((rk)edgeMask[e * nl + k], A(btrNew[e], bclNew[e * nl + k]));
}

// the last iteration, cells 1..nCells: the new thickness
extern "C" __global__ void ocn_ss_final_thickness_v842(
    rk *hNew, const rk *hCur, const rk *hTend, const int *maxLevelCell, int nCells, int nl, rk dt)
{
    const int c = ss_thread();
    if (c >= nCells) return;
    for (int k = 0; k < maxLevelCell[c]; ++k)
        hNew[c * nl + k] = A(hCur[c * nl + k], M(dt, hTend[c * nl + k]));
}

// the active-tracer budgets per unit thickness: a (n, nVertLevels, nCells+1)
// array divided by the new thickness down to maxLevelCell (n = 1 for the
// short-wave tendency)
extern "C" __global__ void ocn_ss_budget_v842(
    rk *a, const rk *hNew, const int *maxLevelCell, int nCells, int nl, int n)
{
    const int c = ss_thread();
    if (c >= nCells) return;
    for (int k = 0; k < maxLevelCell[c]; ++k)
        for (int i = 0; i < n; ++i) a[(c * nl + k) * n + i] = D(a[(c * nl + k) * n + i], hNew[c * nl + k]);
}

// the last iteration's tracers, cells 1..nCells, with the salinity floor
extern "C" __global__ void ocn_ss_final_tracers_v842(
    rk *trNew, const rk *trCur, const rk *trTend, const rk *hCur, const rk *hNew, const int *maxLevelCell,
    int nCells, int nl, int nt, int iSalinity, rk dt)
{
    const int c = ss_thread();
    if (c >= nCells) return;
    for (int k = 0; k < maxLevelCell[c]; ++k) {
        const int j = c * nl + k;
        for (int i = 0; i < nt; ++i)
            trNew[j * nt + i] = D(A(M(trCur[j * nt + i], hCur[j]), M(dt, trTend[j * nt + i])), hNew[j]);
    }
    if (iSalinity > 0)
        for (int k = 0; k < maxLevelCell[c]; ++k) {
            const int t = (c * nl + k) * nt + iSalinity - 1;
            trNew[t] = ss_max(C(0.001), trNew[t]);
        }
}

// the last iteration's velocity, edges 1..nEdges, down to maxLevelEdgeTop
extern "C" __global__ void ocn_ss_final_velocity_v842(
    rk *uNew, const rk *btrNew, const rk *bclNew, const rk *bclCur, const int *maxLevelEdgeTop, int nEdges, int nl)
{
    SS_LANE(nEdges, nl, e, k);
    if (k >= maxLevelEdgeTop[e]) return;
    const int i = e * nl + k;
    uNew[i] = S(A(btrNew[e], M(C(2.0), bclNew[i])), bclCur[i]);
}

// mpas_reconstruct (2-D, or 1-D with nl = 1): the cell vector from the edge
// normals, then its zonal and meridional components, cells 1..nCells (the
// caller's nCells or nCellsSolve), levels 1..nVertLevels; ldU and ldOut are
// the input's and outputs' level strides (nVertLevels+1 for the TopOf fields
// ocn_reconstruct_gm_vectors passes, whose last level is left as it was)
extern "C" __global__ void ocn_ss_reconstruct_v842(
    rk *x, rk *y, rk *z, rk *zonal, rk *meridional, const rk *u, const rk *coeffs, const int *nEdgesOnCell,
    const int *edgesOnCell, const rk *latCell, const rk *lonCell, int nCells, int nl, int me, int onSphere,
    int ldU, int ldOut)
{
    SS_LANE(nCells, nl, c, k);
    const int p = c * ldOut + k;
    rk xs = C(0.0), ys = C(0.0), zs = C(0.0);
    for (int i = 0; i < nEdgesOnCell[c]; ++i) {
        const int e = edgesOnCell[c * me + i] - 1;
        const rk *cf = coeffs + (c * me + i) * 3;
        xs = A(xs, M(cf[0], u[e * ldU + k]));
        ys = A(ys, M(cf[1], u[e * ldU + k]));
        zs = A(zs, M(cf[2], u[e * ldU + k]));
    }
    x[p] = xs;
    y[p] = ys;
    z[p] = zs;
    if (onSphere) {
        const rk clat = SS_COS(latCell[c]), slat = SS_SIN(latCell[c]);
        const rk clon = SS_COS(lonCell[c]), slon = SS_SIN(lonCell[c]);
        zonal[p] = A(-M(xs, slon), M(ys, clon));
        meridional[p] = A(-M(A(M(xs, clon), M(ys, slon)), slat), M(zs, clat));
    } else {
        zonal[p] = xs;
        meridional[p] = ys;
    }
}

// the coupler's surface fields, cells 1..nCells
extern "C" __global__ void ocn_ss_surface_v842(
    rk *surfaceVelocity, rk *sshGradient, const rk *velocityZonal, const rk *velocityMeridional,
    const rk *gradZonal, const rk *gradMeridional, int nCells, int nl, int iSVZ, int iSVM, int iSGZ, int iSGM)
{
    const int c = ss_thread();
    if (c >= nCells) return;
    surfaceVelocity[c * 2 + iSVZ - 1] = velocityZonal[c * nl];
    surfaceVelocity[c * 2 + iSVM - 1] = velocityMeridional[c * nl];
    sshGradient[c * 2 + iSGZ - 1] = gradZonal[c];
    sshGradient[c * 2 + iSGM - 1] = gradMeridional[c];
}

// ocn_time_average_coupled_accumulate's running means, cells 1..nCells
extern "C" __global__ void ocn_ss_time_average_v842(
    rk *avgTracers, rk *avgSSHGradient, rk *avgSurfaceVelocity, const rk *tracersSurfaceValue,
    const rk *gradZonal, const rk *gradMeridional, const rk *surfaceVelocity, int nCells, int nt, int iAvgT,
    int iAvgSGZ, int iAvgSGM, int nAccumulated, rk t0Kelvin)
{
    const int c = ss_thread();
    if (c >= nCells) return;
    const rk n = (rk)nAccumulated, n1 = (rk)(nAccumulated + 1);
    for (int i = 0; i < nt; ++i)
        avgTracers[c * nt + i] = A(M(avgTracers[c * nt + i], n), tracersSurfaceValue[c * nt + i]);
    avgTracers[c * nt + iAvgT - 1] = A(avgTracers[c * nt + iAvgT - 1], t0Kelvin);
    for (int i = 0; i < nt; ++i) avgTracers[c * nt + i] = D(avgTracers[c * nt + i], n1);
    avgSSHGradient[c * 2 + iAvgSGZ - 1] = D(A(M(avgSSHGradient[c * 2 + iAvgSGZ - 1], n), gradZonal[c]), n1);
    avgSSHGradient[c * 2 + iAvgSGM - 1] = D(A(M(avgSSHGradient[c * 2 + iAvgSGM - 1], n), gradMeridional[c]), n1);
    for (int j = 0; j < 2; ++j)
        avgSurfaceVelocity[c * 2 + j] = D(A(M(avgSurfaceVelocity[c * 2 + j], n), surfaceVelocity[c * 2 + j]), n1);
}
