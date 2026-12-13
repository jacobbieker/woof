// MPAS-Ocean v8.4.2: the analysis members' reductions.
//
// A modified derivative of MPAS-Model v8.4.2 (MPAS-Dev/MPAS-Model,
// f34984b2c89353cf31c235b08d3b4acd96b37bb3), transcribed from
//   src/core_ocean/analysis_members/mpas_ocn_global_stats.F
//     (ocn_compute_global_stats and its three local-stats routines)
// Copyright (c) 2013-2019, Los Alamos National Security, LLC (LANS) and the
// University Corporation for Atmospheric Research (UCAR); BSD-3-Clause, the
// terms in licenses/LICENSE-MPAS-BSD-3-Clause.txt. This is not the version
// available from LANS and UCAR.
//
// One source for both precisions (RKIND 4 unless MPAS_RKIND8 is defined).
// Every operation is an explicit round-to-nearest intrinsic in the Fortran's
// evaluation order (gfortran -O0 -ffp-contract=off); x**2 is x*x and sqrt
// the correctly rounded instruction. MIN(a, b) and MAX(a, b) keep a unless b
// is strictly smaller (greater), as gfortran's minsd/maxsd do. A column's
// sums and extrema are one thread per element (gfortran's inline SUM from
// zero in level order; MINVAL/MAXVAL as gfortran expands them: the first
// element not above (below) +Inf (-Inf) starts the scan, later ones replace
// it only when strictly smaller (greater); an empty column gives
// -HUGE/+HUGE, a column of NaNs NaN). The sums over elements are one thread
// looping over the elements in MPAS's block-local order, so CUDA, Metal and
// host add the same words in the same order (one task: mpas_dmpar_*_real_array
// returns its input).
//
// Layout: a(nVertLevels, nElements) is a[e*nVertLevels + k] (field strides are
// arguments: vertVelocityTop is nVertLevels+1 wide, a tracer of
// activeTracers(nTracers, nVertLevels, nCells) is
// t[(e*nVertLevels + k)*nTracers + i]).

#ifdef MPAS_RKIND8
typedef double rk;
#define A(a,b) __dadd_rn((a),(b))
#define S(a,b) __dsub_rn((a),(b))
#define M(a,b) __dmul_rn((a),(b))
#define D(a,b) __ddiv_rn((a),(b))
#define SQRT(a) __dsqrt_rn(a)
#define C(x) x
__device__ __forceinline__ rk am_min(rk a, rk b) {
    return __longlong_as_double(b < a ? __double_as_longlong(b) : __double_as_longlong(a));
}
__device__ __forceinline__ rk am_max(rk a, rk b) {
    return __longlong_as_double(b > a ? __double_as_longlong(b) : __double_as_longlong(a));
}
__device__ __forceinline__ rk am_inf() { return __longlong_as_double(0x7ff0000000000000LL); }
__device__ __forceinline__ rk am_huge() { return __longlong_as_double(0x7fefffffffffffffLL); }
__device__ __forceinline__ rk am_nan() { return __longlong_as_double(0x7ff8000000000000LL); }
#else
typedef float rk;
#define A(a,b) __fadd_rn((a),(b))
#define S(a,b) __fsub_rn((a),(b))
#define M(a,b) __fmul_rn((a),(b))
#define D(a,b) __fdiv_rn((a),(b))
#define SQRT(a) __fsqrt_rn(a)
#define C(x) x##f
__device__ __forceinline__ rk am_min(rk a, rk b) {
    return __int_as_float(b < a ? __float_as_int(b) : __float_as_int(a));
}
__device__ __forceinline__ rk am_max(rk a, rk b) {
    return __int_as_float(b > a ? __float_as_int(b) : __float_as_int(a));
}
__device__ __forceinline__ rk am_inf() { return __int_as_float(0x7f800000); }
__device__ __forceinline__ rk am_huge() { return __int_as_float(0x7f7fffff); }
__device__ __forceinline__ rk am_nan() { return __int_as_float(0x7fc00000); }
#endif
__device__ __forceinline__ int am_thread() { return blockIdx.x * blockDim.x + threadIdx.x; }

// the element value the statistics read: 0 the field, 1 its square
// (enstrophy), 2 the field plus field2 (normalizedAbsoluteVorticity),
// 3 the field times field2 (the salinity restoring flux)
__device__ __forceinline__ rk am_value(const rk *f, const rk *g, int op, long i)
{
    const rk x = f[i];
    if (op == 1) return M(x, x);
    if (op == 2) return A(x, g[i]);
    if (op == 3) return M(x, g[i]);
    return x;
}

// One element's column statistics, elements 0..n-1: colSum = sum(x) (or
// sum(h*x) with thickness h), colRms = sum(x**2) (sum(h*x**2)), colMin =
// minval(x), colMax = maxval(x) over levels 1..maxLevel(e)
// (ocn_compute_field_{area,volume}_weighted_local_stats_max_level). Without
// maxLevel (surface, the _surface form) the element's one value x: colSum =
// x, colRms = x**2, colMin = colMax = x. x(e, k) is f[e*elemStride +
// k*levelStride + offset]; h(e, k) is h[e*nl + k] (read when weighted; g
// when op is 2 or 3). Every pointer is a live array (no null pointers).
extern "C" __global__ void ocn_am_columns_v842(
    rk *colSum, rk *colRms, rk *colMin, rk *colMax, const rk *f, const rk *g, int op, const rk *h,
    int weighted, const int *maxLevel, int surface, int n, int elemStride, int levelStride, int offset, int nl)
{
    const int e = am_thread();
    if (e >= n) return;
    const long base = (long)e * elemStride + offset;
    if (surface) {
        const rk x = am_value(f, g, op, base);
        colSum[e] = x;
        colRms[e] = M(x, x);
        colMin[e] = x;
        colMax[e] = x;
        return;
    }
    const int top = maxLevel[e];
    rk s = C(0.0), r = C(0.0);
    rk lo = am_inf(), hi = -am_inf();
    int fastLo = 0, fastHi = 0;
    for (int k = 0; k < top; ++k) {
        const rk x = am_value(f, g, op, base + (long)k * levelStride);
        if (weighted) {
            const rk hk = h[(long)e * nl + k];
            s = A(s, M(hk, x));
            r = A(r, M(hk, M(x, x)));
        } else {
            s = A(s, x);
            r = A(r, M(x, x));
        }
        if (fastLo) { if (x < lo) lo = x; }
        else if (x <= lo) { lo = x; fastLo = 1; }
        if (fastHi) { if (x > hi) hi = x; }
        else if (x >= hi) { hi = x; fastHi = 1; }
    }
    if (!fastLo) lo = top > 0 ? am_nan() : am_huge();
    if (!fastHi) hi = top > 0 ? am_nan() : -am_huge();
    colSum[e] = s;
    colRms[e] = r;
    colMin[e] = lo;
    colMax[e] = hi;
}

// One variable's global statistics from its column statistics, one thread,
// elements in order: localSum = sum(area*colSum), localRMS = sum(area*colRms),
// the running MIN/MAX of colMin/colMax and of colSum (seeded +-1e34), then
// ocn_compute_global_stats's accumulation into its 1e34-seeded arrays:
// stats[slot*6 + 0..5] = sums, sumSquares, mins, maxes, and the column-sum extrema
// as the min/max reductions return them (verticalSumMins(i) then
// mins(nMins+i); a surface field's verticalSumMins(i) is its mins(i)).
extern "C" __global__ void ocn_am_variable_v842(
    rk *stats, int slot, const rk *colSum, const rk *colRms, const rk *colMin, const rk *colMax, const rk *area, int n,
    int surface)
{
    if (am_thread() != 0) return;
    rk *out = stats + (long)slot * 6;
    rk sum = C(0.0), rms = C(0.0);
    rk lo = C(1.0e34), hi = C(-1.0e34), vlo = C(1.0e34), vhi = C(-1.0e34);
    for (int e = 0; e < n; ++e) {
        sum = A(sum, M(area[e], colSum[e]));
        rms = A(rms, M(area[e], colRms[e]));
        lo = am_min(lo, colMin[e]);
        hi = am_max(hi, colMax[e]);
        vlo = am_min(vlo, colSum[e]);
        vhi = am_max(vhi, colSum[e]);
    }
    const rk mins = am_min(C(1.0e34), lo), maxes = am_max(C(-1.0e34), hi);
    const rk vsMin = surface ? mins : am_min(C(1.0e34), vlo);
    const rk vsMax = surface ? maxes : am_max(C(-1.0e34), vhi);
    out[0] = A(C(0.0), sum);
    out[1] = A(C(0.0), rms);
    out[2] = mins;
    out[3] = maxes;
    out[4] = am_min(C(1.0e34), vsMin);
    out[5] = am_max(C(-1.0e34), vsMax);
}

// a(0..n-1) = x * y elementwise (areaEdge = dcEdge*dvEdge); with an integer
// mask, a = real(mask) * y (landIceFloatingArea), a = 0 without either
// (mode 0, 1, 2)
extern "C" __global__ void ocn_am_product_v842(rk *a, const rk *x, const int *mask, const rk *y, int mode, int n)
{
    const int e = am_thread();
    if (e >= n) return;
    if (mode == 0) a[e] = M(x[e], y[e]);
    else if (mode == 1) a[e] = M((rk)mask[e], y[e]);
    else a[e] = C(0.0);
}

// The edge's CFL number, edges 0..n-1: maxval(dt*abs(u(1:maxLevelEdgeTop))/dcEdge)
// (gfortran's MAXVAL: -HUGE for no level)
extern "C" __global__ void ocn_am_cfl_edges_v842(
    rk *edgeCfl, const rk *u, const rk *dcEdge, const int *maxLevelEdgeTop, rk dt, int n, int nl)
{
    const int e = am_thread();
    if (e >= n) return;
    const int top = maxLevelEdgeTop[e];
    rk hi = -am_inf();
    int fast = 0;
    for (int k = 0; k < top; ++k) {
        const rk x = D(M(dt, fabs(u[(long)e * nl + k])), dcEdge[e]);
        if (fast) { if (x > hi) hi = x; }
        else if (x >= hi) { hi = x; fast = 1; }
    }
    if (!fast) hi = top > 0 ? am_nan() : -am_huge();
    edgeCfl[e] = hi;
}

__device__ __forceinline__ rk am_sum(const rk *a, int n)
{
    rk s = C(0.0);
    for (int e = 0; e < n; ++e) s = A(s, a[e]);
    return s;
}

// The averages for kind: 0 areaCellGlobal*nVertLevels, 1 volumeEdgeGlobal,
// 2 areaEdgeGlobal*nVertLevels, 3 areaTriangleGlobal*nVertLevels,
// 4 volumeCellGlobal, 5 areaCellGlobal, 6 landIceFloatingAreaSum, 7 none (0).
// `zeroArea` (woof_global_stats_land_ice_area = 'zero') takes 0 rather than
// 0/0 for kind 6 over no floating area.
//
// ocn_compute_global_stats after its reductions, one thread: stats[v*6 + j]
// from ocn_am_variable_v842 (zeros for a field not associated); the global
// areas and the CFL number; every variable's min/max/sum/rms/avg and
// column-sum extrema into the globalStatsAM arrays; the volume change and
// the fresh-water conservation check (iPrev the previous thickness's
// variable, iFrazil frazilLayerThicknessTendency's: the six surface fresh
// water fluxes follow it, landIceFreshwaterFlux is iFrazil+10).
extern "C" __global__ void ocn_am_global_stats_finish_v842(
    rk *minOut, rk *maxOut, rk *sumOut, rk *rmsOut, rk *avgOut, rk *vsMinOut, rk *vsMaxOut,
    rk *areaCellGlobal, rk *areaEdgeGlobal, rk *areaTriangleGlobal, rk *volumeCellGlobal, rk *volumeEdgeGlobal,
    rk *cflGlobal, rk *landIceAreaSum, rk *totalVolumeChange, rk *netFreshwaterInput,
    rk *absoluteConservation, rk *relativeConservation,
    const rk *stats, const int *kind, int nVariables, const rk *areaCell, const rk *areaEdge,
    const rk *areaTriangle, const rk *landIceArea, const rk *edgeCfl, int nCells, int nEdges, int nVertices,
    int nl, rk dt, rk rhoSw, int iPrev, int iFrazil, int zeroArea)
{
    if (am_thread() != 0) return;
    const rk aCell = A(C(0.0), am_sum(areaCell, nCells));
    const rk aEdge = A(C(0.0), am_sum(areaEdge, nEdges));
    const rk aTri = A(C(0.0), am_sum(areaTriangle, nVertices));
    const rk aIce = A(C(0.0), am_sum(landIceArea, nCells));
    rk cfl = C(0.0);
    for (int e = 0; e < nEdges; ++e) cfl = am_max(cfl, edgeCfl[e]);
    const rk levels = (rk)nl;
    const rk volCell = stats[0 * 6 + 0], volEdge = stats[3 * 6 + 0];
    for (int v = 0; v < nVariables; ++v) {
        const rk sum = stats[v * 6 + 0], sq = stats[v * 6 + 1];
        rk avg = C(0.0), rms = C(0.0);
        rk denom;
        switch (kind[v]) {
            case 0: denom = M(aCell, levels); break;
            case 1: denom = volEdge; break;
            case 2: denom = M(aEdge, levels); break;
            case 3: denom = M(aTri, levels); break;
            case 4: denom = volCell; break;
            case 5: denom = aCell; break;
            case 6: denom = aIce; break;
            default: denom = C(0.0); break;
        }
        if (kind[v] >= 0 && kind[v] <= 6 && !(kind[v] == 6 && zeroArea && aIce == C(0.0))) {
            avg = D(sum, denom);
            rms = SQRT(D(sq, denom));
        }
        minOut[v] = stats[v * 6 + 2];
        maxOut[v] = stats[v * 6 + 3];
        sumOut[v] = sum;
        rmsOut[v] = rms;
        avgOut[v] = avg;
        vsMinOut[v] = stats[v * 6 + 4];
        vsMaxOut[v] = stats[v * 6 + 5];
    }
    *areaCellGlobal = aCell;
    *areaEdgeGlobal = aEdge;
    *areaTriangleGlobal = aTri;
    *landIceAreaSum = aIce;
    *volumeCellGlobal = volCell;
    *volumeEdgeGlobal = volEdge;
    *cflGlobal = cfl;
    const rk change = S(stats[0], stats[iPrev * 6]);
    rk net = M(dt, stats[iFrazil * 6]);
    for (int v = iFrazil + 1; v <= iFrazil + 6; ++v) net = A(net, D(M(stats[v * 6], dt), rhoSw));
    net = A(net, D(M(stats[(iFrazil + 10) * 6], dt), rhoSw));
    *totalVolumeChange = change;
    *netFreshwaterInput = net;
    *absoluteConservation = S(change, net);
    *relativeConservation = fabs(change) < C(1e-12) ? C(0.0) : D(S(change, net), change);
}
