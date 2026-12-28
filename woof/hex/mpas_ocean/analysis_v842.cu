// MPAS-Ocean v8.4.2: the analysis members' reductions.
//
// A modified derivative of MPAS-Model v8.4.2 (MPAS-Dev/MPAS-Model,
// f34984b2c89353cf31c235b08d3b4acd96b37bb3), transcribed from
//   src/core_ocean/analysis_members/mpas_ocn_global_stats.F
//     (ocn_compute_global_stats and its three local-stats routines)
//   src/core_ocean/analysis_members/mpas_ocn_surface_area_weighted_averages.F
//   src/core_ocean/analysis_members/mpas_ocn_layer_volume_weighted_averages.F
//     (their compute routines with compute_mask and compute_statistics)
//   src/core_ocean/analysis_members/mpas_ocn_mixed_layer_depths.F
//     (ocn_compute_mixed_layer_depths and interp_bw_levels)
//   src/core_ocean/analysis_members/mpas_ocn_time_series_stats.F
//     (operateNr_{avg,min,max,sum,sos}, time_series_inc/operate_*.inc)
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
__device__ __forceinline__ rk am_abs(rk a) { return __longlong_as_double(__double_as_longlong(a) & 0x7fffffffffffffffLL); }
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
__device__ __forceinline__ rk am_abs(rk a) { return __int_as_float(__float_as_int(a) & 0x7fffffff); }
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

// ---------------------------------------------------------------- the weighted averages

// workArray rows, level k, row, cell c at work[(k*nRows + row)*n + c]
// (cells 0..n-1, levels 0..levels-1): row = the field's value at level k,
// x(c, k) = f[c*elemStride + k*levelStride + offset] (am_value's op 0..3), or
// op 4 the row plus x (a sum of fluxes, left to right).
extern "C" __global__ void ocn_am_rows_v842(
    rk *work, int row, int nRows, const rk *f, const rk *g, int op, int elemStride, int levelStride, int offset,
    int n, int levels)
{
    const int t = am_thread();
    if (t >= n * levels) return;
    const int k = t / n, c = t - k * n;
    const long i = (long)c * elemStride + (long)k * levelStride + offset;
    rk *w = work + ((long)k * nRows + row) * n + c;
    *w = op == 4 ? A(*w, f[i]) : am_value(f, g, op, i);
}

// compute_mask: 1 on cells 1..nCellsSolve (layer: where k+1 <= maxLevelCell),
// then 0 where the region's tests hold, in the Fortran's order; bound[r*4 +
// 0..3] are the region's latitude maximum and minimum and longitude minimum and
// maximum (already multiplied by dtr), tests[r*4 + j] whether each is tested.
__device__ __forceinline__ rk am_region_mask(const rk *lat, const rk *lon, const int *maxLevelCell, int layer, int k,
                                             int c, const rk *bound, const int *tests, int r)
{
    rk m = (!layer || k + 1 <= maxLevelCell[c]) ? C(1.0) : C(0.0);
    const rk *b = bound + r * 4;
    const int *on = tests + r * 4;
    if (on[0] && lat[c] > b[0]) m = C(0.0);
    if (on[1] && lat[c] < b[1]) m = C(0.0);
    if (on[2] && lon[c] < b[2]) m = C(0.0);
    if (on[3] && lon[c] > b[3]) m = C(0.0);
    return m;
}

// compute_statistics for region r, level k and field f, one thread each,
// cells in order: the masked sums (surface: area*x*mask; layer: the cell's
// volume mask*area*h times x) and the masked MINVAL/MAXVAL (gfortran's: an
// all-masked field gives +HUGE/-HUGE). Field 0 is the mask, 1 the area,
// layer 2 the thickness. Out at ((r*levels + k)*nFields + f).
extern "C" __global__ void ocn_am_region_stats_v842(
    rk *sumOut, rk *minOut, rk *maxOut, const rk *work, const rk *lat, const rk *lon, const int *maxLevelCell,
    const rk *bound, const int *tests, int nRows, int nFields, int n, int levels, int nRegions, int layer)
{
    const int t = am_thread();
    if (t >= nRegions * levels * nFields) return;
    const int f = t % nFields, k = (t / nFields) % levels, r = t / (nFields * levels);
    const rk *row = work + ((long)k * nRows + f) * n;
    const rk *areaRow = work + ((long)k * nRows + 1) * n;
    const rk *hRow = work + ((long)k * nRows + 2) * n;
    rk s = C(0.0), lo = am_inf(), hi = -am_inf();
    int fastLo = 0, fastHi = 0, any = 0;
    for (int c = 0; c < n; ++c) {
        const rk m = am_region_mask(lat, lon, maxLevelCell, layer, k, c, bound, tests, r);
        const rk x = f == 0 ? m : row[c];
        if (layer) {
            const rk cellArea = M(m, areaRow[c]);
            const rk cellVolume = M(cellArea, hRow[c]);
            s = A(s, f == 0 ? m : f == 1 ? cellArea : f == 2 ? cellVolume : M(cellVolume, x));
        } else {
            s = A(s, f == 0 ? m : f == 1 ? M(areaRow[c], m) : M(M(areaRow[c], x), m));
        }
        if (m > C(0.5)) {
            any = 1;
            if (fastLo) { if (x < lo) lo = x; }
            else if (x <= lo) { lo = x; fastLo = 1; }
            if (fastHi) { if (x > hi) hi = x; }
            else if (x >= hi) { hi = x; fastHi = 1; }
        }
    }
    if (!fastLo) lo = any ? am_nan() : am_huge();
    if (!fastHi) hi = any ? am_nan() : -am_huge();
    sumOut[t] = s;
    minOut[t] = lo;
    maxOut[t] = hi;
}

// ocn_compute_surface_area_weighted_averages after compute_statistics, one
// thread: the region's sums, minima and maxima; the averages over the area
// sum (field 2 on: sum / max(area sum, 1e-8)), the area over the mask sum.
extern "C" __global__ void ocn_am_surface_finish_v842(
    rk *avg, rk *minOut, rk *maxOut, const rk *sum, const rk *lo, const rk *hi, int nRegions, int nFields)
{
    if (am_thread() != 0) return;
    for (int i = 0; i < nRegions * nFields; ++i) {
        avg[i] = sum[i];
        minOut[i] = lo[i];
        maxOut[i] = hi[i];
    }
    for (int r = 0; r < nRegions; ++r) {
        rk *a = avg + (long)r * nFields;
        for (int f = 2; f < nFields; ++f) a[f] = D(a[f], am_max(a[1], C(1.0e-8)));
        a[1] = D(a[1], am_max(a[0], C(1.0e-8)));
    }
}

// ocn_compute_layer_volume_weighted_averages after compute_statistics, one
// thread: each layer's sums (from 0), minima MIN(1e20, .) and maxima
// MAX(-1e20, .); the volume sums over the levels from 0, divided as the
// Fortran does (fields 3 on by the volume, the volume by the area, the area
// by the mask count, each at least 1e-8); the volume minima MINVAL of the
// layer minima, the volume maxima MAXVAL of the layer minima as v8.4.2
// writes it (maxOfMaxes: of the layer maxima); then each layer's averages
// divided the same way.
extern "C" __global__ void ocn_am_layer_finish_v842(
    rk *avgL, rk *minL, rk *maxL, rk *avgV, rk *minV, rk *maxV, const rk *sum, const rk *lo, const rk *hi,
    int nRegions, int nl, int nFields, int maxOfMaxes)
{
    if (am_thread() != 0) return;
    for (int i = 0; i < nRegions * nl * nFields; ++i) {
        avgL[i] = A(C(0.0), sum[i]);
        minL[i] = am_min(C(1.0e20), lo[i]);
        maxL[i] = am_max(C(-1.0e20), hi[i]);
    }
    for (int r = 0; r < nRegions; ++r) {
        rk *v = avgV + (long)r * nFields;
        for (int f = 0; f < nFields; ++f) {
            rk s = C(0.0);
            for (int k = 0; k < nl; ++k) s = A(s, avgL[((long)r * nl + k) * nFields + f]);
            v[f] = s;
        }
        for (int f = 3; f < nFields; ++f) v[f] = D(v[f], am_max(v[2], C(1.0e-8)));
        v[2] = D(v[2], am_max(v[1], C(1.0e-8)));
        v[1] = D(v[1], am_max(v[0], C(1.0e-8)));
    }
    for (int r = 0; r < nRegions; ++r) {
        for (int f = 0; f < nFields; ++f) {
            rk vlo = am_inf(), vhi = -am_inf();
            int fastLo = 0, fastHi = 0;
            for (int k = 0; k < nl; ++k) {
                const long i = ((long)r * nl + k) * nFields + f;
                const rk x = minL[i], y = maxOfMaxes ? maxL[i] : minL[i];
                if (fastLo) { if (x < vlo) vlo = x; }
                else if (x <= vlo) { vlo = x; fastLo = 1; }
                if (fastHi) { if (y > vhi) vhi = y; }
                else if (y >= vhi) { vhi = y; fastHi = 1; }
            }
            if (!fastLo) vlo = nl > 0 ? am_nan() : am_huge();
            if (!fastHi) vhi = nl > 0 ? am_nan() : -am_huge();
            minV[(long)r * nFields + f] = vlo;
            maxV[(long)r * nFields + f] = vhi;
        }
        for (int k = 0; k < nl; ++k) {
            rk *a = avgL + ((long)r * nl + k) * nFields;
            for (int f = 3; f < nFields; ++f) a[f] = D(a[f], am_max(a[2], C(1.0e-8)));
            a[2] = D(a[2], am_max(a[1], C(1.0e-8)));
            a[1] = D(a[1], am_max(a[0], C(1.0e-8)));
        }
    }
}

// ---------------------------------------------------------------- mixedLayerDepths

// interp_bw_levels: y = c(4)*x**3 + c(3)*x**2 + c(2)*x + c(1) through
// (x0, y0), (x1, y1) (and the slope at (xm1, ym1) when given), in the
// Fortran's order; x**2 is x*x and x**3 (x*x)*x (gfortran's expansion),
// every coefficient a sum from 0. f = 2 is v8.4.2's quadratic, whose
// right-hand side (y0, y1) is the reverse of the order its inverse is built
// for, so the curve takes y1 at x0 and y0 at x1; f = 4 is the same quadratic
// with the endpoints in the inverse's order (y1, y0), so it passes through
// both points (woof_mld_quadratic_endpoints = 'endpoints').
__device__ rk am_interp(rk y0, rk y1, rk x0, rk x1, rk xT, int f, int slope, rk xm1, rk ym1)
{
    rk c[4] = {C(0.0), C(0.0), C(0.0), C(0.0)};
    if (f == 1) {
        c[1] = D(S(y1, y0), S(x1, x0));
        c[0] = S(y0, M(c[1], x0));
    } else if (f == 2 || f == 4) {
        const rk d = S(x1, x0);
        const rk det = -M(d, d);
        const rk rhs[3] = {f == 2 ? y0 : y1, f == 2 ? y1 : y0, slope ? D(S(y0, ym1), S(x0, xm1)) : C(0.0)};
        rk mi[3][3];
        mi[0][0] = -D(C(1.0), det);
        mi[0][1] = D(C(1.0), det);
        mi[0][2] = -D(C(1.0), d);
        mi[1][0] = D(M(C(2.0), x0), det);
        mi[1][1] = -D(M(C(2.0), x0), det);
        mi[1][2] = D(A(x1, x0), d);
        mi[2][0] = -D(M(x0, x0), det);
        mi[2][1] = D(M(x1, S(M(C(2.0), x0), x1)), det);
        mi[2][2] = -D(M(x1, x0), d);
        for (int k = 0; k < 3; ++k)
            for (int k2 = 0; k2 < 3; ++k2) c[k2] = A(c[k2], M(mi[2 - k2][k], rhs[k]));
    } else {
        const rk d = S(x1, x0);
        const rk det = -M(M(d, d), d);
        const rk rhs[4] = {y1, y0, slope ? D(S(y0, ym1), S(x0, xm1)) : C(0.0), D(S(y1, y0), d)};
        rk mi[4][4];
        mi[0][0] = D(C(2.0), det);
        mi[0][1] = -D(C(2.0), det);
        mi[0][2] = D(S(x0, x1), det);
        mi[0][3] = D(S(x0, x1), det);
        mi[1][0] = -D(M(C(3.0), A(x1, x0)), det);
        mi[1][1] = D(M(C(3.0), A(x1, x0)), det);
        mi[1][2] = D(M(d, A(M(C(2.0), x1), x0)), det);
        mi[1][3] = D(M(d, A(M(C(2.0), x0), x1)), det);
        mi[2][0] = D(M(M(C(6.0), x1), x0), det);
        mi[2][1] = -D(M(M(C(6.0), x1), x0), det);
        mi[2][2] = -D(M(M(x1, d), A(M(C(2.0), x0), x1)), det);
        mi[2][3] = -D(M(M(x0, d), A(M(C(2.0), x1), x0)), det);
        mi[3][0] = -D(M(M(x0, x0), S(M(C(3.0), x1), x0)), det);
        mi[3][1] = -D(M(M(x1, x1), A(-M(C(3.0), x0), x1)), det);
        mi[3][2] = D(M(M(x0, M(x1, x1)), d), det);
        mi[3][3] = D(M(M(x1, M(x0, x0)), d), det);
        for (int k = 0; k < 4; ++k)
            for (int k2 = 0; k2 < 4; ++k2) c[k2] = A(c[k2], M(mi[3 - k2][k], rhs[k]));
    }
    return A(A(A(M(c[3], M(M(xT, xT), xT)), M(c[2], M(xT, xT))), M(c[1], xT)), c[0]);
}

// One cell's threshold MLD (tracer or potential density v, 1-based level k at
// v[(k-1)*stride]): the reference value interpolated in pressure at refPress,
// then the first level whose departure reaches the threshold.
__device__ rk am_mld_threshold(const rk *v, int stride, const rk *p, const rk *zMid, int mlc, rk refPress,
                               rk thresh, int f)
{
    int refIndex = mlc;
    rk ref = C(0.0);
    for (int k = 1; k <= mlc - 1; ++k) {
        if (p[k] > refPress) {
            ref = am_interp(v[(k - 1) * stride], v[k * stride], p[k - 1], p[k], refPress, f, 0, C(0.0), C(0.0));
            refIndex = k;
            break;
        }
    }
    for (int k = refIndex; k <= mlc - 1; ++k) {
        if (am_abs(S(v[k * stride], ref)) >= thresh) {
            const rk dVp1 = am_abs(S(v[k * stride], ref));
            const rk dV = am_abs(S(v[(k - 1) * stride], ref));
            rk mld = am_interp(zMid[k - 1], zMid[k], dV, dVp1, thresh, f, 0, C(0.0), C(0.0));
            mld = am_max(mld, zMid[k]);
            return am_abs(am_min(mld, zMid[k - 1]));
        }
    }
    return am_abs(zMid[mlc - 1]);
}

// One cell's gradient MLD: g (the cell's nl-long scratch) the smoothed
// |dv/dp| (in place, each level from the already smoothed one above), then
// the first level where it reaches the threshold; not found, zTop at
// maxloc(g) (gfortran's first maximum) or, for v8.4.2's density path, at
// maxloc of the level-index column (the deepest level it filled).
__device__ rk am_mld_gradient(const rk *v, int stride, const rk *p, const rk *zTop, int mlc, int nl, rk thresh,
                              int f, rk *g, int indexColumn)
{
    for (int k = 1; k <= nl; ++k) g[k - 1] = C(0.0);
    for (int k = 2; k <= mlc - 1; ++k) {
        const rk dz = am_abs(S(p[k - 2], p[k - 1]));
        g[k - 1] = D(am_abs(S(v[(k - 2) * stride], v[(k - 1) * stride])), dz);
    }
    for (int k = 2; k <= mlc - 1; ++k) g[k - 1] = D(A(A(g[k - 2], g[k - 1]), g[k]), C(3.0));
    for (int k = 2; k <= mlc - 1; ++k) {
        if (g[k] >= thresh) {
            rk mld = am_interp(zTop[k - 1], zTop[k], g[k - 1], g[k], thresh, f, 1, g[k - 2], zTop[k - 2]);
            mld = am_max(mld, zTop[k]);
            return am_abs(am_min(mld, zTop[k - 1]));
        }
    }
    int ref = 1;
    if (indexColumn) {
        if (mlc - 1 >= 2) ref = mlc - 1;
    } else {
        rk lim = g[0];
        for (int k = 2; k <= nl; ++k) if (g[k - 1] > lim) { lim = g[k - 1]; ref = k; }
    }
    return am_abs(zTop[ref - 1]);
}

// ocn_compute_mixed_layer_depths, one thread per cell: on[0..3] the
// Tthreshold, Dthreshold, Tgradient and Dgradient flags (an off output is
// left alone); thresholds th[0..3] the matching criteria.
extern "C" __global__ void ocn_am_mixed_layer_depths_v842(
    rk *tThresh, rk *dThresh, rk *tGrad, rk *dGrad, rk *scratch, const rk *tracers, const rk *rho, const rk *p,
    const rk *zMid, const rk *zTop, const int *maxLevelCell, const int *on, const rk *th, rk refPress,
    int interp, int densityIndexColumn, int n, int nl, int nTracers, int iT)
{
    const int c = am_thread();
    if (c >= n) return;
    const int mlc = maxLevelCell[c];
    const rk *t = tracers + (long)c * nl * nTracers + iT;
    const rk *r = rho + (long)c * nl;
    const rk *pc = p + (long)c * nl;
    const rk *zm = zMid + (long)c * nl;
    const rk *zt = zTop + (long)c * nl;
    rk *g = scratch + (long)c * nl;
    if (on[0]) tThresh[c] = am_mld_threshold(t, nTracers, pc, zm, mlc, refPress, th[0], interp);
    if (on[1]) dThresh[c] = am_mld_threshold(r, 1, pc, zm, mlc, refPress, th[1], interp);
    if (on[2]) tGrad[c] = am_mld_gradient(t, nTracers, pc, zt, mlc, nl, th[2], interp, g, 0);
    if (on[3]) dGrad[c] = am_mld_gradient(r, 1, pc, zt, mlc, nl, th[3], interp, g, densityIndexColumn);
}


// timeSeriesStats' operateNr_<op> on one buffer, elements 0..n-1 (every
// element of the field, its garbage one too, as the Fortran's whole-array
// assignment): op 1 avg, 2 min, 3 max, 4 sum, 5 sos. A reset sample (reset
// = 1) starts the buffer at the sample (sos: its square); otherwise avg is
// (out*(counter - 1) + in)/counter (the integers converted to RKIND), min
// and max MIN(out, in) and MAX(out, in), sum out + in, sos out + in*in.
extern "C" __global__ void ocn_am_time_series_v842(rk *out, const rk *in, int op, int reset, int counter, long n)
{
    const long e = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n) return;
    const rk x = in[e];
    if (reset) {
        out[e] = op == 5 ? M(x, x) : x;
        return;
    }
    const rk o = out[e];
    if (op == 1) out[e] = D(A(M(o, (rk)(counter - 1)), x), (rk)counter);
    else if (op == 2) out[e] = am_min(o, x);
    else if (op == 3) out[e] = am_max(o, x);
    else if (op == 4) out[e] = A(o, x);
    else out[e] = A(o, M(x, x));
}


// ---------------------------------------------------------------- highFrequencyOutput

// x, a NaN with the sign x86 gives the one it makes (inf - inf of the fill
// values v8.4.2 sums; the card's has it clear)
__device__ __forceinline__ rk am_x86_nan(rk x) {
#ifdef MPAS_RKIND8
    return (__double_as_longlong(x) & 0x7fffffffffffffffLL) > 0x7ff0000000000000LL
        ? __longlong_as_double((long long)0xfff8000000000000ULL) : x;
#else
    return (__float_as_int(x) & 0x7fffffff) > 0x7f800000 ? __int_as_float((int)0xffc00000u) : x;
#endif
}

// 0 for the fill value of an edge below the sea floor (WOOF-only:
// woof_hf_dry_edge_velocity = 'zero')
extern "C" __global__ void ocn_hf_dry_edges_v842(rk *u, int n)
{
    const int e = am_thread();
    if (e < n && u[e] < C(-1.0e33)) u[e] = C(0.0);
}

// out(1..constituents, e) = f(1..constituents, k, e) at level k (1-based, or
// each element's own level[e] with fixed = 0); width words per element of f
extern "C" __global__ void ocn_hf_pick_v842(
    rk *out, const rk *f, const int *level, int fixed, int width, int constituents, int n)
{
    const int t = am_thread();
    if (t >= n) return;
    const int e = t / constituents, i = t % constituents;
    const int k = (fixed ? fixed : level[e]) - 1;
    out[t] = f[(long)e * width + (long)k * constituents + i];
}

// the tangential velocity from the normal one on the edges around each edge
extern "C" __global__ void ocn_hf_tangential_v842(
    rk *out, const rk *u, const rk *weightsOnEdge, const int *nEdgesOnEdge, const int *edgesOnEdge, int nEdges,
    int maxEdges2)
{
    const int e = am_thread();
    if (e >= nEdges) return;
    rk v = C(0.0);
    for (int i = 0; i < nEdgesOnEdge[e]; ++i) {
        const long j = (long)e * maxEdges2 + i;
        v = A(v, M(weightsOnEdge[j], u[edgesOnEdge[j] - 1]));
    }
    out[e] = v;
}

// zonal = u cos(angleEdge) - v sin(angleEdge), meridional = u sin + v cos
extern "C" __global__ void ocn_hf_rotate_v842(
    rk *zonal, rk *meridional, const rk *u, const rk *v, const rk *cosAngle, const rk *sinAngle, int nEdges)
{
    const int e = am_thread();
    if (e >= nEdges) return;
    zonal[e] = S(M(u[e], cosAngle[e]), M(v[e], sinAngle[e]));
    meridional[e] = A(M(u[e], sinAngle[e]), M(v[e], cosAngle[e]));
}

// the cell velocity: the edges' normal velocity weighted by 0.5*dcEdge*dvEdge
extern "C" __global__ void ocn_hf_cell_velocity_v842(
    rk *zonal, rk *meridional, const rk *u, const rk *cosAngle, const rk *sinAngle, const rk *dcEdge,
    const rk *dvEdge, const int *nEdgesOnCell, const int *edgesOnCell, int nCells, int maxEdges)
{
    const int c = am_thread();
    if (c >= nCells) return;
    rk area = C(0.0), z = C(0.0), m = C(0.0);
    for (int i = 0; i < nEdgesOnCell[c]; ++i) {
        const int e = edgesOnCell[(long)c * maxEdges + i] - 1;
        area = A(area, M(M(C(0.5), dcEdge[e]), dvEdge[e]));
        const rk w = M(M(M(u[e], C(0.5)), dcEdge[e]), dvEdge[e]);
        z = A(z, M(cosAngle[e], w));
        m = A(m, M(sinAngle[e], w));
    }
    zonal[c] = am_x86_nan(D(z, area));
    meridional[c] = am_x86_nan(D(m, area));
}

// the tracers' thickness-weighted average over levels first..last (1-based)
// of the column, level first weighted by the thickness of level firstH
// (v8.4.2's 100 to 250 m average takes the level above); -1e34 where the
// column ends above first, and in the garbage element (cell nCells)
extern "C" __global__ void ocn_hf_layer_average_v842(
    rk *avg, const rk *tracers, const rk *h, const int *maxLevelCell, int first, int last, int firstH, int nCells,
    int nl, int nTracers)
{
    const int c = am_thread();
    if (c > nCells) return;
    const long column = (long)c * nl;
    if (c == nCells || (first > 1 && first > maxLevelCell[c])) {
        for (int i = 0; i < nTracers; ++i) avg[(long)c * nTracers + i] = C(-1.0e34);
        return;
    }
    const int end = maxLevelCell[c] < last ? maxLevelCell[c] : last;
    for (int i = 0; i < nTracers; ++i) {
        const rk *t = tracers + column * nTracers + i;
        rk depth = h[column + first - 1];
        rk sum = M(t[(long)(first - 1) * nTracers], h[column + firstH - 1]);
        for (int k = first; k < end; ++k) {
            depth = A(depth, h[column + k]);
            sum = A(sum, M(t[(long)k * nTracers], h[column + k]));
        }
        avg[(long)c * nTracers + i] = D(sum, am_max(depth, C(1.0)));
    }
}

// each edge's sum(h*u) and sum(h) over its levels (at least the first)
extern "C" __global__ void ocn_hf_barotropic_edges_v842(
    rk *flux, rk *depth, const rk *u, const rk *h, const int *cellsOnEdge, const int *maxLevelEdgeTop, int nEdges,
    int nl)
{
    const int e = am_thread();
    if (e >= nEdges) return;
    const long c1 = (long)(cellsOnEdge[e * 2] - 1) * nl, c2 = (long)(cellsOnEdge[e * 2 + 1] - 1) * nl;
    const rk *ue = u + (long)e * nl;
    rk he = M(C(0.5), A(h[c1], h[c2]));
    rk f = M(he, ue[0]), s = he;
    for (int k = 1; k < maxLevelEdgeTop[e]; ++k) {
        he = M(C(0.5), A(h[c1 + k], h[c2 + k]));
        f = A(f, M(he, ue[k]));
        s = A(s, he);
    }
    flux[e] = f;
    depth[e] = s;
}

// barotropicSpeed = sqrt(2 ke) of the edges' sum(h*u)/sum(h), and
// columnIntegratedSpeed = sum(h*sqrt(2*kineticEnergyCell))
extern "C" __global__ void ocn_hf_speeds_v842(
    rk *barotropicSpeed, rk *columnIntegratedSpeed, const rk *flux, const rk *depth, const rk *h,
    const rk *kineticEnergyCell, const rk *dcEdge, const rk *dvEdge, const rk *areaCell, const int *nEdgesOnCell,
    const int *edgesOnCell, const int *maxLevelCell, int nCells, int nl, int maxEdges)
{
    const int c = am_thread();
    if (c >= nCells) return;
    const rk invArea = D(C(1.0), areaCell[c]);
    rk ke = C(0.0);
    for (int i = 0; i < nEdgesOnCell[c]; ++i) {
        const int e = edgesOnCell[(long)c * maxEdges + i] - 1;
        const rk coeff = M(M(M(C(0.25), dcEdge[e]), dvEdge[e]), invArea);
        const rk u = D(flux[e], depth[e]);
        ke = A(ke, M(coeff, M(u, u)));
    }
    barotropicSpeed[c] = SQRT(M(C(2.0), ke));
    const rk *hc = h + (long)c * nl, *kc = kineticEnergyCell + (long)c * nl;
    rk s = M(hc[0], SQRT(M(C(2.0), kc[0])));
    for (int k = 1; k < maxLevelCell[c]; ++k) s = A(s, M(hc[k], SQRT(M(C(2.0), kc[k]))));
    columnIntegratedSpeed[c] = s;
}

// the divergence of the transport velocity at level (1-based), as
// ocn_diagnostic_solve's divergence; 0 below the column (WOOF-only:
// woof_hf_transport_divergence = 'computed')
extern "C" __global__ void ocn_hf_divergence_v842(
    rk *out, const rk *u, const rk *dvEdge, const rk *areaCell, const int *nEdgesOnCell, const int *edgesOnCell,
    const int *edgeSignOnCell, const int *maxLevelCell, int level, int nCells, int nl, int maxEdges)
{
    const int c = am_thread();
    if (c >= nCells) return;
    rk div = C(0.0);
    if (level <= maxLevelCell[c]) {
        const rk invArea = D(C(1.0), areaCell[c]);
        for (int i = 0; i < nEdgesOnCell[c]; ++i) {
            const long j = (long)c * maxEdges + i;
            const int e = edgesOnCell[j] - 1;
            div = S(div, M((rk)edgeSignOnCell[j], M(M(dvEdge[e], u[(long)e * nl + level - 1]), invArea)));
        }
    }
    out[c] = div;
}
