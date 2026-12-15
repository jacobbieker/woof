// MPAS-Ocean v8.4.2: the init mode (shared vertical grids, partial bottom
// cells, layer thicknesses from the bottom depth, cell markers, mesh scaling)
// and its idealised cases (baroclinic_channel, lock_exchange, overflow,
// internal_waves, sea_mount, soma, ziso, isomip_plus).
//
// A modified derivative of MPAS-Model v8.4.2 (MPAS-Dev/MPAS-Model,
// f34984b2c89353cf31c235b08d3b4acd96b37bb3), transcribed from
//   src/core_ocean/mode_init/mpas_ocn_init_vertical_grids.F (ocn_generate_*_vertical_grid,
//     ocn_compute_layerThickness_zMid_from_bottomDepth, ocn_alter_bottomDepth_for_pbcs)
//   src/core_ocean/mode_init/mpas_ocn_init_cell_markers.F
//   src/core_ocean/mode_init/mpas_ocn_init_baroclinic_channel.F
//   src/core_ocean/mode_init/mpas_ocn_init_lock_exchange.F
//   src/core_ocean/mode_init/mpas_ocn_init_overflow.F
//   src/core_ocean/mode_init/mpas_ocn_init_internal_waves.F
//   src/core_ocean/mode_init/mpas_ocn_init_sea_mount.F
//   src/core_ocean/mode_init/mpas_ocn_init_soma.F
//   src/core_ocean/mode_init/mpas_ocn_init_ziso.F
//   src/core_ocean/mode_init/mpas_ocn_init_isomip_plus.F
//   src/core_ocean/mode_init/mpas_ocn_init_ssh_and_landIcePressure.F
//   src/core_ocean/mode_init/mpas_ocn_init_interpolation.F (linear_vert, bilinear_horiz_2D, getLinearCoeffs)
//   src/core_ocean/shared/mpas_ocn_init_routines.F (ocn_init_routines_compute_mesh_scaling)
// Copyright (c) 2013-2019, Los Alamos National Security, LLC (LANS) and the
// University Corporation for Atmospheric Research (UCAR); BSD-3-Clause, the
// terms in licenses/LICENSE-MPAS-BSD-3-Clause.txt. This is not the version
// available from LANS and UCAR.
//
// One source for both precisions (RKIND 4 unless MPAS_RKIND8 is defined).
// Every operation is an explicit round-to-nearest intrinsic in the Fortran's
// evaluation order (gfortran -O0 -ffp-contract=off). One thread per column or
// edge; a vertical grid is one thread, its sums and its maximum in the
// source's order. The global extents (minval/maxval, exact in any order) are
// the caller's.
//
// libm: RKIND 4 calls glibc's sinf and cosf (glibc_trig_flt32.cuh), tanhf
// (CORE-MATH, sfire_libm.cuh), powf and expf (glibc_flt32.cuh); RKIND 8 calls
// glibc's pow and exp (glibc_flt64.cuh) and tanh (CORE-MATH,
// cr_tanh_flt64.cuh), and sin/cos
// either as glibc's (INIT_TRIG_GLIBC: the opt-in LGPL transcription,
// exact mode) or correctly rounded (wcr_sin, uw_cos: correct mode, decision
// D4 of the MPAS-Ocean plan).
//
// Layout: a(nVertLevels, nCells+1) is a[iCell*nl + k]; activeTracers
// (nTracers, nVertLevels, nCells+1) is t[(iCell*nl + k)*nTracers + i];
// tracer indices are 1-based, as is the connectivity.

#ifdef MPAS_RKIND8
typedef double rk;
#define A(a,b) __dadd_rn((a),(b))
#define S(a,b) __dsub_rn((a),(b))
#define M(a,b) __dmul_rn((a),(b))
#define D(a,b) __ddiv_rn((a),(b))
#define C(x) x
#define POW(a,b) glibc_pow((a),(b))
#define TANH(a) g64_tanh::cr_tanh(a)
#define EXP(a) glibc_exp(a)
#define SQRT(a) __dsqrt_rn(a)
#ifdef INIT_TRIG_GLIBC
#define SIN(a) g239::g239_sin(a)
#define COS(a) g239::g239_cos(a)
#else
#define SIN(a) wcr_sin(a)
#define COS(a) uw_cos(a)
#endif
#else
typedef float rk;
#define A(a,b) __fadd_rn((a),(b))
#define S(a,b) __fsub_rn((a),(b))
#define M(a,b) __fmul_rn((a),(b))
#define D(a,b) __fdiv_rn((a),(b))
#define C(x) x##f
#define POW(a,b) gfk_pow((a),(b))
#define TANH(a) sfire_tanhf(a)
#define EXP(a) gfk_exp(a)
#define SQRT(a) __fsqrt_rn(a)
#define SIN(a) glibc_sinf(a)
#define COS(a) glibc_cosf(a)
#endif
#define PII C(3.141592653589793)
#define OMEGA C(7.29212e-5)
__device__ __forceinline__ int oi_thread() { return blockIdx.x * blockDim.x + threadIdx.x; }

// ocn_generate_60layerPHC_vertical_grid's interface depths, as the source spells them
__device__ const rk PHC60[61] = {
    C(0.0), C(500.0), C(1500.0), C(2500.0), C(3500.0), C(4500.0),
    C(5500.0), C(6500.0), C(7500.0), C(8500.0), C(9500.0), C(10500.0),
    C(11500.0), C(12500.0), C(13500.0), C(14500.0), C(15500.0), C(16509.83984375),
    C(17547.904296875), C(18629.125), C(19766.025390625), C(20971.134765625), C(22257.826171875), C(23640.880859375),
    C(25137.013671875), C(26765.416015625), C(28548.361328125), C(30511.91796875), C(32686.794921875), C(35109.34375),
    C(37822.75390625), C(40878.4609375), C(44337.765625), C(48273.66796875), C(52772.796875), C(57937.28515625),
    C(63886.2578125), C(70756.328125), C(78700.25), C(87882.5234375), C(98470.5859375), C(110620.421875),
    C(124456.6953125), C(140049.71875), C(157394.640625), C(176400.328125), C(196894.421875), C(218645.65625),
    C(241397.15625), C(264900.125), C(288938.46875), C(313340.46875), C(337979.375), C(362767.0625),
    C(387645.21875), C(412576.84375), C(437539.28125), C(462519.0625), C(487508.375), C(512502.84375),
    C(537500.0)
};
// ocn_generate_42layerWOCE_vertical_grid's interface depths, as the source spells them
__device__ const rk WOCE42[43] = {
    C(0.0), C(5.00622), C(15.06873), C(25.28343), C(35.75849), C(46.61269),
    C(57.98099), C(70.02139), C(82.92409), C(96.92413), C(112.3189), C(129.4936),
    C(148.9582), C(171.4044), C(197.7919), C(229.4842), C(268.4617), C(317.6501),
    C(381.3864), C(465.9132), C(579.3073), C(729.3513), C(918.3723), C(1139.153),
    C(1378.574), C(1625.7), C(1875.106), C(2125.011), C(2375.0), C(2624.999),
    C(2874.999), C(3124.999), C(3374.999), C(3624.999), C(3874.999), C(4124.999),
    C(4374.999), C(4624.999), C(4874.999), C(5124.999), C(5374.999), C(5624.999),
    C(5874.999)
};
// ocn_generate_100layerACMEv1_vertical_grid's interface depths, as the source spells them
__device__ const rk ACME100[101] = {
    C(0.0000E+00), C(0.1510E+01), C(0.3135E+01), C(0.4882E+01), C(0.6761E+01), C(0.8779E+01),
    C(0.1095E+02), C(0.1327E+02), C(0.1577E+02), C(0.1845E+02), C(0.2132E+02), C(0.2440E+02),
    C(0.2769E+02), C(0.3122E+02), C(0.3500E+02), C(0.3904E+02), C(0.4335E+02), C(0.4797E+02),
    C(0.5289E+02), C(0.5815E+02), C(0.6377E+02), C(0.6975E+02), C(0.7614E+02), C(0.8294E+02),
    C(0.9018E+02), C(0.9790E+02), C(0.1061E+03), C(0.1148E+03), C(0.1241E+03), C(0.1340E+03),
    C(0.1445E+03), C(0.1556E+03), C(0.1674E+03), C(0.1799E+03), C(0.1932E+03), C(0.2072E+03),
    C(0.2221E+03), C(0.2379E+03), C(0.2546E+03), C(0.2722E+03), C(0.2909E+03), C(0.3106E+03),
    C(0.3314E+03), C(0.3534E+03), C(0.3766E+03), C(0.4011E+03), C(0.4269E+03), C(0.4541E+03),
    C(0.4827E+03), C(0.5128E+03), C(0.5445E+03), C(0.5779E+03), C(0.6130E+03), C(0.6498E+03),
    C(0.6885E+03), C(0.7291E+03), C(0.7717E+03), C(0.8164E+03), C(0.8633E+03), C(0.9124E+03),
    C(0.9638E+03), C(0.1018E+04), C(0.1074E+04), C(0.1133E+04), C(0.1194E+04), C(0.1259E+04),
    C(0.1326E+04), C(0.1396E+04), C(0.1469E+04), C(0.1546E+04), C(0.1625E+04), C(0.1708E+04),
    C(0.1794E+04), C(0.1884E+04), C(0.1978E+04), C(0.2075E+04), C(0.2176E+04), C(0.2281E+04),
    C(0.2390E+04), C(0.2503E+04), C(0.2620E+04), C(0.2742E+04), C(0.2868E+04), C(0.2998E+04),
    C(0.3134E+04), C(0.3274E+04), C(0.3418E+04), C(0.3568E+04), C(0.3723E+04), C(0.3882E+04),
    C(0.4047E+04), C(0.4218E+04), C(0.4393E+04), C(0.4574E+04), C(0.4761E+04), C(0.4953E+04),
    C(0.5151E+04), C(0.5354E+04), C(0.5564E+04), C(0.5779E+04), C(0.6000E+04)
};

// ocn_generate_vertical_grid, one thread: grid 0 uniform, 1 60layerPHC,
// 2 42layerWOCE, 3 100layerACMEv1, 4 1dCVTgenerator (stretch1, stretch2,
// dzSeed). The fixed grids are normalised by their maximum, as the source's
// maxval then divide.
extern "C" __global__ void ocn_init_vertical_grid_v842(
    rk *interfaceLocations, int grid, int nInterfaces, rk stretch1, rk stretch2, rk dzSeed)
{
    if (oi_thread() != 0) return;
    rk *il = interfaceLocations;
    if (grid == 0) {
        const rk layerSpacing = D(C(1.0), (rk)(nInterfaces - 1));
        il[0] = C(0.0);
        for (int i = 1; i < nInterfaces; ++i) il[i] = A(il[i - 1], layerSpacing);
        return;
    }
    if (grid == 4) {
        const int nVertLevels = nInterfaces - 1;
        rk dz = dzSeed;
        il[0] = C(0.0);
        il[1] = dz;
        for (int k = 2; k <= nVertLevels; ++k) {
            const rk stretch = A(stretch1, D(M(S(stretch2, stretch1), (rk)k), (rk)nVertLevels));
            dz = M(stretch, dz);
            il[k] = A(il[k - 1], dz);
        }
    } else {
        const rk *table = grid == 1 ? PHC60 : (grid == 2 ? WOCE42 : ACME100);
        for (int i = 0; i < nInterfaces; ++i) il[i] = table[i];
    }
    rk maxInterfaceLocation = il[0];
    for (int i = 1; i < nInterfaces; ++i)
        if (il[i] > maxInterfaceLocation) maxInterfaceLocation = il[i];
    for (int i = 0; i < nInterfaces; ++i) il[i] = D(il[i], maxInterfaceLocation);
}

// ocn_alter_bottomDepth_for_pbcs on one column, in place: type 0
// partial_cell, 1 full_cell (an unknown type is refused by name before the
// launch).
__device__ void oi_alter_pbcs(rk *bottomDepth, int *maxLevelCell, const rk *refBottomDepth, int alter, int type,
                              rk minPbcFraction)
{
    int mlc = *maxLevelCell;
    if (mlc <= 1 || !alter) return;
    rk bd = *bottomDepth;
    if (type == 0) {
        const int k = mlc;
        const rk minBottomDepth = S(refBottomDepth[k - 1],
                                   M(S(C(1.0), minPbcFraction), S(refBottomDepth[k - 1], refBottomDepth[k - 2])));
        const rk minBottomDepthMid = M(C(0.5), A(minBottomDepth, refBottomDepth[k - 2]));
        if (bd < minBottomDepthMid) {
            mlc = mlc - 1;
            bd = refBottomDepth[mlc - 1];
        } else if (bd < minBottomDepth) {
            bd = minBottomDepth;
        }
    } else {
        bd = refBottomDepth[mlc - 1];
    }
    *bottomDepth = bd;
    *maxLevelCell = mlc;
}

// ocn_alter_bottomDepth_for_pbcs on cells 0..n-1 (the caller's loop), in
// place; iErr is 0.
extern "C" __global__ void ocn_init_alter_pbcs_v842(
    rk *bottomDepth, int *maxLevelCell, int *iErr, const rk *refBottomDepth, int n, int alter, int type,
    rk minPbcFraction)
{
    const int iCell = oi_thread();
    if (iCell >= n) return;
    iErr[iCell] = 0;
    oi_alter_pbcs(bottomDepth + iCell, maxLevelCell + iCell, refBottomDepth, alter, type, minPbcFraction);
}

// ocn_compute_layerThickness_zMid_from_bottomDepth for cells 0..n-1: the
// column's layerThickness and zMid; restingThickness when given (else NULL),
// and the layers stretched to ssh when ssh is given too.
extern "C" __global__ void ocn_init_thickness_from_bottom_depth_v842(
    rk *layerThickness, rk *zMid, rk *restingThickness, const rk *ssh, const rk *refBottomDepth,
    const rk *bottomDepth, const int *maxLevelCell, int n, int nl)
{
    const int iCell = oi_thread();
    if (iCell >= n) return;
    rk *lt = layerThickness + (long)iCell * nl;
    rk *zm = zMid + (long)iCell * nl;
    for (int k = 0; k < nl; ++k) { lt[k] = C(0.0); zm[k] = C(0.0); }
    const int mlc = maxLevelCell[iCell];
    if (mlc <= 0) return;
    const rk bd = bottomDepth[iCell];
    if (mlc == 1) {
        lt[0] = bd;
    } else {
        lt[0] = refBottomDepth[0];
        for (int k = 2; k <= mlc - 1; ++k) lt[k - 1] = S(refBottomDepth[k - 1], refBottomDepth[k - 2]);
        lt[mlc - 1] = S(bd, refBottomDepth[mlc - 2]);
    }
    rk zTop = C(0.0);
    if (restingThickness) {
        rk *rest = restingThickness + (long)iCell * nl;
        for (int k = 0; k < nl; ++k) rest[k] = lt[k];
        if (ssh) {
            const rk layerStretch = D(A(ssh[iCell], bd), bd);
            zTop = ssh[iCell];
            for (int k = 0; k < mlc; ++k) lt[k] = M(layerStretch, rest[k]);
        }
    }
    for (int k = 0; k < mlc; ++k) {
        zm[k] = S(zTop, M(C(0.5), lt[k]));
        zTop = S(zTop, lt[k]);
    }
}

// ocn_mark_{north,south,east,west}_boundary (side 0..3) on coordinate
// coord over cells 0..n-1 (nCells), and ocn_mark_maxlevelcell (side 4).
extern "C" __global__ void ocn_init_mark_cells_v842(
    int *cullCell, const rk *coord, const int *maxLevelCell, int n, int side, rk bound, rk edgeMin)
{
    const int iCell = oi_thread();
    if (iCell >= n) return;
    bool cull;
    if (side == 0) cull = coord[iCell] > S(bound, M(C(0.8), edgeMin));
    else if (side == 1) cull = coord[iCell] < A(bound, M(C(0.8), edgeMin));
    else if (side == 2) cull = coord[iCell] > S(bound, M(C(0.8), edgeMin));
    else if (side == 3) cull = coord[iCell] < A(bound, M(C(0.8), edgeMin));
    else cull = maxLevelCell[iCell] <= 0;
    if (cull) cullCell[iCell] = 1;
}

// ocn_init_routines_compute_mesh_scaling's edge loop (scaleHmixWithMesh on);
// off, the caller sets the three arrays to one.
extern "C" __global__ void ocn_init_mesh_scaling_v842(
    rk *meshScalingDel2, rk *meshScalingDel4, rk *meshScaling, const rk *meshDensity, const int *cellsOnEdge,
    int nEdges, rk maxMeshDensity)
{
    const int iEdge = oi_thread();
    if (iEdge >= nEdges) return;
    const int cell1 = cellsOnEdge[iEdge * 2] - 1, cell2 = cellsOnEdge[iEdge * 2 + 1] - 1;
    const rk ratio = D(D(A(meshDensity[cell1], meshDensity[cell2]), C(2.0)), maxMeshDensity);
    meshScalingDel2[iEdge] = D(C(1.0), POW(ratio, D(C(1.0), C(4.0))));
    meshScalingDel4[iEdge] = D(C(1.0), POW(ratio, D(C(3.0), C(4.0))));
    meshScaling[iEdge] = D(C(1.0), POW(ratio, D(C(1.0), C(4.0))));
}

// a(0..n-1) = value
extern "C" __global__ void ocn_init_fill_v842(rk *a, rk value, int n)
{
    const int i = oi_thread();
    if (i < n) a[i] = value;
}

// The reference columns the idealised cases set from the vertical grid:
// refBottomDepth(k) = depth * il(k+1); refZMid (baroclinic_channel) and
// refBottomDepthTopOfCell (lock_exchange, with its last interface as the
// source spells it) when given. One thread.
extern "C" __global__ void ocn_init_reference_columns_v842(
    rk *refBottomDepth, rk *refZMid, rk *refBottomDepthTopOfCell, const rk *il, rk depth, int nl)
{
    if (oi_thread() != 0) return;
    for (int k = 0; k < nl; ++k) {
        refBottomDepth[k] = M(depth, il[k + 1]);
        if (refZMid) refZMid[k] = M(M(C(-0.5), A(il[k + 1], il[k])), depth);
    }
    if (refBottomDepthTopOfCell) {
        for (int k = 0; k < nl; ++k) refBottomDepthTopOfCell[k] = M(depth, il[k]);
        refBottomDepthTopOfCell[nl] = M(il[nl], depth);
    }
}

// ocn_init_setup_baroclinic_channel's cell loop, cells 0..nCellsSolve-1.
// e = xMin, xMax, yMin, yMax (global, over the owned cells); p = bottom
// depth, surface and bottom temperature, temperature difference, salinity,
// perturbation width.
extern "C" __global__ void ocn_init_baroclinic_channel_v842(
    rk *activeTracers, rk *debugTracers, rk *layerThickness, rk *restingThickness, rk *bottomDepth,
    int *maxLevelCell, const rk *xCell, const rk *yCell, const rk *refZMid, const rk *refBottomDepth,
    const rk *il, const rk *e, const rk *p, int n, int nl, int nTracers, int nDebug, int iT, int iS, int iDebug)
{
    const int iCell = oi_thread();
    if (iCell >= n) return;
    const rk xMin = e[0], xMax = e[1], yMin = e[2], yMax = e[3];
    const rk depth = p[0], surfaceT = p[1], bottomT = p[2], deltaT = p[3], salinity = p[4], width = p[5];
    const rk yMid = M(A(yMin, yMax), C(0.5));
    const rk xPerturbationMin = A(xMin, D(M(C(4.0), S(xMax, xMin)), C(6.0)));
    const rk xPerturbationMax = A(xMin, D(M(C(5.0), S(xMax, xMin)), C(6.0)));
    const rk x = xCell[iCell], y = yCell[iCell];
    rk yOffset = M(width, SIN(D(M(M(C(6.0), PII), S(x, xMin)), S(xMax, xMin))));
    if (debugTracers)
        for (int k = 0; k < nl; ++k) debugTracers[((long)iCell * nl + k) * nDebug + iDebug - 1] = C(1.0);
    if (activeTracers) {
        rk *t = activeTracers + (long)iCell * nl * nTracers;
        for (int k = nl - 1; k >= 0; --k)
            t[k * nTracers + iT - 1] = A(bottomT, M(S(surfaceT, bottomT),
                                         D(A(refZMid[k], refBottomDepth[nl - 1]), refBottomDepth[nl - 1])));
        if (y < S(yMid, yOffset)) {
            for (int k = 0; k < nl; ++k) t[k * nTracers + iT - 1] = S(t[k * nTracers + iT - 1], deltaT);
        } else if (y >= S(yMid, yOffset) && y < A(S(yMid, yOffset), width)) {
            const rk w = M(deltaT, S(C(1.0), D(S(y, S(M(A(yMax, yMin), C(0.5)), yOffset)), width)));
            for (int k = 0; k < nl; ++k) t[k * nTracers + iT - 1] = S(t[k * nTracers + iT - 1], w);
        }
        yOffset = M(M(C(0.5), width), SIN(D(M(PII, S(x, xPerturbationMin)), S(xPerturbationMax, xPerturbationMin))));
        if (y >= S(S(yMid, yOffset), M(C(0.5), width)) && y <= A(S(yMid, yOffset), M(C(0.5), width)) &&
            x >= xPerturbationMin && x <= xPerturbationMax) {
            for (int k = 0; k < nl; ++k)
                t[k * nTracers + iT - 1] = A(t[k * nTracers + iT - 1],
                                             M(C(0.3), S(C(1.0), D(S(y, S(yMid, yOffset)), M(C(0.5), width)))));
        }
        for (int k = 0; k < nl; ++k) t[k * nTracers + iS - 1] = salinity;
    }
    for (int k = 0; k < nl; ++k) {
        layerThickness[(long)iCell * nl + k] = M(depth, S(il[k + 1], il[k]));
        restingThickness[(long)iCell * nl + k] = M(depth, S(il[k + 1], il[k]));
    }
    bottomDepth[iCell] = depth;
    maxLevelCell[iCell] = nl;
}

// ocn_init_setup_lock_exchange's cell loop, cells 0..nCellsSolve-1: layer
// type 0 z-level (direction 0 x, 1 y, 2 z), 1 isopycnal. e = xMin, xMax,
// yMin, yMax; p = bottom depth, cold and warm temperature, salinity,
// isopycnal minimum thickness.
extern "C" __global__ void ocn_init_lock_exchange_v842(
    rk *activeTracers, rk *debugTracers, rk *layerThickness, rk *restingThickness, rk *bottomDepth,
    int *maxLevelCell, const rk *xCell, const rk *yCell, const rk *il, const rk *e, const rk *p, int n, int nl,
    int nTracers, int nDebug, int iT, int iS, int iDebug, int layerType, int direction)
{
    const int iCell = oi_thread();
    if (iCell >= n) return;
    const rk xMin = e[0], xMax = e[1], yMin = e[2], yMax = e[3];
    const rk depth = p[0], cold = p[1], warm = p[2], salinity = p[3], minThickness = p[4];
    rk *t = activeTracers ? activeTracers + (long)iCell * nl * nTracers : 0;
    rk *lt = layerThickness + (long)iCell * nl;
    if (layerType == 0) {
        for (int k = 0; k < nl; ++k) {
            lt[k] = M(depth, S(il[k + 1], il[k]));
            restingThickness[(long)iCell * nl + k] = lt[k];
        }
        if (t) {
            if (direction == 0 || direction == 1) {
                const rk c = direction == 0 ? xCell[iCell] : yCell[iCell];
                const rk lo = direction == 0 ? xMin : yMin, hi = direction == 0 ? xMax : yMax;
                const rk value = c < A(lo, M(S(hi, lo), C(0.5))) ? cold : warm;
                for (int k = 0; k < nl; ++k) t[k * nTracers + iT - 1] = value;
            } else {
                for (int k = 0; k < nl; ++k) t[k * nTracers + iT - 1] = k < nl / 2 ? warm : cold;
            }
        }
    } else {
        if (t) {
            t[iT - 1] = warm;
            for (int k = 1; k < nl; ++k) t[k * nTracers + iT - 1] = cold;
        }
        if (yCell[iCell] < M(S(yMax, yMin), C(0.5))) {
            lt[0] = minThickness;
            for (int k = 1; k < nl; ++k) lt[k] = S(depth, minThickness);
        } else {
            lt[0] = S(depth, minThickness);
            for (int k = 1; k < nl; ++k) lt[k] = minThickness;
        }
    }
    if (t)
        for (int k = 0; k < nl; ++k) t[k * nTracers + iS - 1] = salinity;
    if (debugTracers)
        for (int k = 0; k < nl; ++k) debugTracers[((long)iCell * nl + k) * nDebug + iDebug - 1] = C(1.0);
    bottomDepth[iCell] = depth;
    maxLevelCell[iCell] = nl;
}

// ocn_init_setup_overflow's two cell loops, cells 0..nCellsSolve-1, one
// thread a column (each loop reads only its own column): layer type 0
// z-level, 1 sigma, 2 isopycnal. yMin = the owned cells' minimum; p = bottom
// depth, ridge depth, plug and domain temperature, salinity, isopycnal
// minimum thickness, plug width, slope centre, slope width.
extern "C" __global__ void ocn_init_overflow_v842(
    rk *activeTracers, rk *debugTracers, rk *layerThickness, rk *restingThickness, rk *bottomDepth,
    int *maxLevelCell, const rk *yCell, const rk *refBottomDepth, const rk *il, rk yMin, const rk *p, int n,
    int nl, int nTracers, int nDebug, int iT, int iS, int iDebug, int layerType)
{
    const int iCell = oi_thread();
    if (iCell >= n) return;
    const rk depth = p[0], ridge = p[1], plugT = p[2], domainT = p[3], salinity = p[4], minThickness = p[5];
    const rk plugWidth = p[6], slopeCenter = p[7], slopeWidth = p[8];
    const rk y = yCell[iCell];
    const rk bd = A(ridge, M(M(C(0.5), S(depth, ridge)), A(C(1.0), TANH(D(S(y, slopeCenter), slopeWidth)))));
    bottomDepth[iCell] = bd;
    int mlc;
    if (layerType != 0) {
        mlc = nl;
    } else {
        mlc = -1;
        for (int k = 0; k < nl; ++k)
            if (bd <= refBottomDepth[k] && mlc == -1) mlc = k + 1;
    }
    maxLevelCell[iCell] = mlc;
    rk *t = activeTracers ? activeTracers + (long)iCell * nl * nTracers : 0;
    rk *lt = layerThickness + (long)iCell * nl;
    rk *rest = restingThickness + (long)iCell * nl;
    if (t && layerType != 2)
        for (int k = 0; k < mlc; ++k) t[k * nTracers + iT - 1] = y < A(yMin, plugWidth) ? plugT : domainT;
    if (layerType == 0) {
        for (int k = 0; k < mlc; ++k) {
            lt[k] = M(depth, S(il[k + 1], il[k]));
            rest[k] = lt[k];
        }
    } else if (layerType == 1) {
        for (int k = 0; k < nl; ++k) {
            lt[k] = D(bd, (rk)nl);
            rest[k] = lt[k];
        }
    } else {
        if (y < A(yMin, plugWidth)) {
            lt[0] = minThickness;
            for (int k = 1; k < nl; ++k) lt[k] = S(bd, minThickness);
        } else {
            lt[0] = S(bd, minThickness);
            for (int k = 1; k < nl; ++k) lt[k] = minThickness;
        }
        for (int k = 0; k < nl; ++k) rest[k] = lt[k];
    }
    if (t)
        for (int k = 0; k < nl; ++k) t[k * nTracers + iS - 1] = salinity;
    if (debugTracers)
        for (int k = 0; k < nl; ++k) debugTracers[((long)iCell * nl + k) * nDebug + iDebug - 1] = C(1.0);
}

// overflow's isopycnal temperature, which the source sets on every cell of
// the block (activeTracers(index_temperature, 1, :) and (2:, :)): cells
// 0..n-1 (nCells+1).
extern "C" __global__ void ocn_init_overflow_isopycnal_temperature_v842(
    rk *activeTracers, rk plugT, rk domainT, int n, int nl, int nTracers, int iT)
{
    const int iCell = oi_thread();
    if (iCell >= n) return;
    rk *t = activeTracers + (long)iCell * nl * nTracers;
    t[iT - 1] = domainT;
    for (int k = 1; k < nl; ++k) t[k * nTracers + iT - 1] = plugT;
}

// ocn_init_setup_internal_waves's cell loop, cells 0..nCellsSolve-1: layer
// type 0 z-level, 1 isopycnal. p = bottom depth, surface and bottom
// temperature, temperature difference, salinity, isopycnal displacement,
// perturbation width, yMid (global). nl >= 2 (the perturbation reads
// refBottomDepth(nVertLevels-1)).
extern "C" __global__ void ocn_init_internal_waves_v842(
    rk *activeTracers, rk *debugTracers, rk *layerThickness, rk *restingThickness, rk *bottomDepth,
    int *maxLevelCell, const rk *yCell, const rk *refZMid, const rk *refBottomDepth, const rk *il, const rk *p,
    int n, int nl, int nTracers, int nDebug, int iT, int iS, int iDebug, int layerType)
{
    const int iCell = oi_thread();
    if (iCell >= n) return;
    const rk depth = p[0], surfaceT = p[1], bottomT = p[2], deltaT = p[3], salinity = p[4], displacement = p[5];
    const rk width = p[6], yMid = p[7];
    const rk y = yCell[iCell];
    rk *t = activeTracers ? activeTracers + (long)iCell * nl * nTracers : 0;
    rk *lt = layerThickness + (long)iCell * nl;
    rk *rest = restingThickness + (long)iCell * nl;
    if (debugTracers)
        for (int k = 0; k < nl; ++k) debugTracers[((long)iCell * nl + k) * nDebug + iDebug - 1] = C(1.0);
    const bool inside = fabs(S(y, yMid)) < width;
    if (layerType == 0) {
        if (t) {
            for (int k = nl - 1; k >= 0; --k)
                t[k * nTracers + iT - 1] = A(bottomT, M(S(surfaceT, bottomT),
                                             D(S(refZMid[k], refZMid[nl - 1]), -refZMid[nl - 1])));
            if (inside) {
                for (int k = 1; k < nl; ++k) {
                    const rk temperature = -M(M(deltaT, COS(D(M(M(C(0.5), PII), S(y, yMid)), width))),
                                              SIN(D(M(PII, refBottomDepth[k - 1]), refBottomDepth[nl - 2])));
                    t[k * nTracers + iT - 1] = A(t[k * nTracers + iT - 1], temperature);
                }
            }
        }
        for (int k = 0; k < nl; ++k) {
            lt[k] = M(depth, S(il[k + 1], il[k]));
            rest[k] = M(depth, S(il[k + 1], il[k]));
        }
    } else {
        const rk deltaTemperature = D(S(surfaceT, bottomT), (rk)nl);
        const rk refT1 = S(surfaceT, D(deltaTemperature, C(2.0)));
        if (t) {
            t[iT - 1] = refT1;
            for (int k = 1; k < nl; ++k) t[k * nTracers + iT - 1] = S(refT1, M((rk)k, deltaTemperature));
        }
        if (inside) {
            const rk shape = COS(D(M(M(C(0.5), PII), S(y, yMid)), width));
            rk refZTop = C(0.0), zTop = C(0.0);
            for (int k = 0; k < nl; ++k) {
                rk zBelow;
                if (k + 1 < nl) {
                    refZTop = S(refZTop, D(depth, (rk)nl));
                    zBelow = A(refZTop, M(M(displacement, SIN(D(M(PII, (rk)(k + 1)), (rk)(nl + 4)))), shape));
                } else {
                    zBelow = -depth;
                }
                lt[k] = S(zTop, zBelow);
                rest[k] = lt[k];
                zTop = zBelow;
            }
        } else {
            for (int k = 0; k < nl; ++k) {
                lt[k] = D(depth, (rk)nl);
                rest[k] = lt[k];
            }
        }
    }
    if (t)
        for (int k = 0; k < nl; ++k) t[k * nTracers + iS - 1] = salinity;
    bottomDepth[iCell] = depth;
    maxLevelCell[iCell] = nl;
}

// sea_mount's refLayerThickness from refBottomDepth. One thread.
extern "C" __global__ void ocn_init_ref_layer_thickness_v842(rk *refLayerThickness, const rk *refBottomDepth, int nl)
{
    if (oi_thread() != 0) return;
    refLayerThickness[0] = refBottomDepth[0];
    for (int k = 1; k < nl; ++k) refLayerThickness[k] = S(refBottomDepth[k], refBottomDepth[k - 1]);
}

// ocn_init_setup_sea_mount's cell loop, cells 0..nCellsSolve-1: layer type 0
// z-level, 1 sigma; stratification 0 linear, 1 exponential. p = bottom depth,
// height, radius, width, xMid, yMid (global), linear coefficient, gradient
// and depth, exponential coefficient, gradient and depth, reference density,
// alpha, reference temperature, salinity.
extern "C" __global__ void ocn_init_sea_mount_v842(
    rk *activeTracers, rk *layerThickness, rk *restingThickness, rk *bottomDepth, int *maxLevelCell,
    const rk *xCell, const rk *yCell, const rk *refBottomDepth, const rk *refLayerThickness, const rk *p, int n,
    int nl, int nTracers, int iT, int iS, int layerType, int stratification)
{
    const int iCell = oi_thread();
    if (iCell >= n) return;
    const rk depth = p[0], height = p[1], mountRadius = p[2], width = p[3], xMid = p[4], yMid = p[5];
    const rk coefLinear = p[6], gradientLinear = p[7], depthLinear = p[8];
    const rk coefExp = p[9], gradientExp = p[10], depthExp = p[11];
    const rk densityRef = p[12], alpha = p[13], tRef = p[14], salinity = p[15];
    const rk dx = S(xCell[iCell], xMid), dy = S(yCell[iCell], yMid);
    const rk radius = SQRT(A(M(dx, dx), M(dy, dy)));
    rk over = S(radius, mountRadius);
    over = over > C(0.0) ? over : C(0.0);
    rk bd = S(depth, M(height, EXP(-D(M(over, over), M(width, width)))));
    rk *t = activeTracers + (long)iCell * nl * nTracers;
    rk *lt = layerThickness + (long)iCell * nl;
    rk *rest = restingThickness + (long)iCell * nl;
    int mlc;
    if (layerType == 0) {
        mlc = -1;
        for (int k = 0; k < nl; ++k)
            if (bd <= refBottomDepth[k]) {
                mlc = k + 1;
                bd = refBottomDepth[k];
                break;
            }
        for (int k = 0; k < mlc; ++k) lt[k] = refLayerThickness[k];
    } else {
        mlc = nl;
        for (int k = 0; k < nl; ++k) lt[k] = D(bd, (rk)nl);
    }
    bottomDepth[iCell] = bd;
    maxLevelCell[iCell] = mlc;
    for (int k = 0; k < mlc; ++k) rest[k] = lt[k];
    rk z = C(0.0);
    for (int k = 0; k < mlc; ++k) {
        z = S(z, M(C(0.5), lt[k]));
        const rk density = stratification == 0 ? S(coefLinear, D(M(gradientLinear, z), depthLinear))
                                                : S(coefExp, M(gradientExp, EXP(D(z, depthExp))));
        t[k * nTracers + iT - 1] = S(tRef, D(S(density, densityRef), alpha));
        z = S(z, M(C(0.5), lt[k]));
    }
    for (int k = 0; k < nl; ++k) t[k * nTracers + iS - 1] = salinity;
}

// soma's layer thicknesses, which the source sets on every column of the
// block (layerThickness(k, :)): columns 0..n-1 (nCells+1).
extern "C" __global__ void ocn_init_soma_thickness_v842(
    rk *layerThickness, rk *restingThickness, const rk *il, rk depth, int n, int nl)
{
    const int iCell = oi_thread();
    if (iCell >= n) return;
    for (int k = 0; k < nl; ++k) {
        layerThickness[(long)iCell * nl + k] = M(depth, S(il[k + 1], il[k]));
        restingThickness[(long)iCell * nl + k] = layerThickness[(long)iCell * nl + k];
    }
}

// soma's bathymetry, cells 0..nCells-1. p = centre latitude and longitude
// (degrees), sphere radius, domain width, shelf width, shelf depth, bottom
// depth, phi. A column shallower than the first level: the source then reads
// refBottomDepth(0) (out of bounds); here the depth is left as computed.
extern "C" __global__ void ocn_init_soma_bathymetry_v842(
    rk *bottomDepth, int *maxLevelCell, const rk *latCell, const rk *lonCell, const rk *refBottomDepth,
    const rk *p, int n, int nl)
{
    const int iCell = oi_thread();
    if (iCell >= n) return;
    const rk latCenter = D(M(p[0], PII), C(180.0)), lonCenter = D(M(p[1], PII), C(180.0));
    const rk radius = p[2], width = p[3], shelfWidth = p[4], shelfDepth = p[5], depth = p[6], phi = p[7];
    const rk lat = latCell[iCell];
    rk deltaLon = fabs(S(lonCell[iCell], lonCenter));
    if (deltaLon > PII) deltaLon = S(deltaLon, M(C(2.0), PII));
    const rk deltaLat = S(lat, latCenter);
    const rk xDistance = M(M(deltaLon, radius), COS(lat));
    const rk yDistance = M(deltaLat, radius);
    const rk distance = SQRT(A(M(xDistance, xDistance), M(yDistance, yDistance)));
    const rk factor = S(C(1.0), D(M(distance, distance), M(width, width)));
    rk bd = factor > shelfWidth
        ? A(shelfDepth, M(D(S(depth, shelfDepth), C(2.0)), A(C(1.0), TANH(D(factor, phi)))))
        : C(-1.0);
    int mlc = bd > C(0.0) ? 1 : -1;
    if (mlc > 0) {
        mlc = nl;
        if (nl > 1)
            for (int k = 0; k < nl; ++k)
                if (bd < refBottomDepth[k]) {
                    mlc = k;
                    if (k > 0) bd = refBottomDepth[k - 1];
                    break;
                }
    }
    bottomDepth[iCell] = bd;
    maxLevelCell[iCell] = mlc;
}

// soma's tracers and surface restoring, cells 0..nCells-1. p = reference
// density, density difference, its linear share, thermocline depth, bottom
// depth, alpha (config_eos_linear_alpha), surface temperature and salinity,
// restoring temperature at the centre latitude, its latitude gradient, the
// centre latitude (degrees), the piston velocity.
extern "C" __global__ void ocn_init_soma_tracers_v842(
    rk *activeTracers, rk *debugTracers, rk *restoringValue, rk *pistonVelocity, const rk *latCell,
    const rk *refZMid, const rk *p, int n, int nl, int nTracers, int nDebug, int iT, int iS, int iDebug,
    int restoring)
{
    const int iCell = oi_thread();
    if (iCell >= n) return;
    const rk densityRef = p[0], difference = p[1], linear = p[2], thermocline = p[3], depth = p[4];
    const rk alpha = p[5], surfaceT = p[6], surfaceS = p[7];
    for (int k = 0; k < nl; ++k) {
        const rk zMid = refZMid[k];
        const rk distance = S(S(densityRef, M(M(S(C(1.0), linear), difference), TANH(D(zMid, thermocline)))),
                              D(M(M(linear, difference), zMid), depth));
        rk factor = D(S(densityRef, distance), alpha);
        const rk temperature = A(surfaceT, factor);
        factor = D(-zMid, depth);
        const rk salinity = A(surfaceS, M(C(2.0), factor));
        if (activeTracers) {
            activeTracers[((long)iCell * nl + k) * nTracers + iT - 1] = temperature;
            activeTracers[((long)iCell * nl + k) * nTracers + iS - 1] = salinity;
        }
    }
    if (restoring) {
        restoringValue[(long)iCell * nTracers + iT - 1] =
            A(p[8], M(p[9], S(D(M(latCell[iCell], C(180.0)), PII), p[10])));
        pistonVelocity[(long)iCell * nTracers + iT - 1] = p[11];
        restoringValue[(long)iCell * nTracers + iS - 1] = C(34.0);
        pistonVelocity[(long)iCell * nTracers + iS - 1] = C(0.0);
    }
    if (debugTracers)
        for (int k = 0; k < nl; ++k) debugTracers[((long)iCell * nl + k) * nDebug + iDebug - 1] = C(1.0);
}

// soma's wind stress, cells 0..nCells-1. p = centre latitude (degrees),
// sphere radius, domain width.
extern "C" __global__ void ocn_init_soma_wind_v842(
    rk *windStressZonal, rk *windStressMeridional, const rk *latCell, const rk *p, int n)
{
    const int iCell = oi_thread();
    if (iCell >= n) return;
    const rk latCenter = D(M(p[0], PII), C(180.0));
    const rk radius = p[1], width = p[2];
    const rk deltay = M(radius, S(latCell[iCell], latCenter));
    const rk factor = S(C(1.0), D(M(C(0.5), deltay), width));
    const rk q = D(deltay, width);
    windStressZonal[iCell] = M(M(M(factor, C(0.1)), EXP(-M(q, q))), COS(D(M(PII, deltay), width)));
    windStressMeridional[iCell] = C(0.0);
}

// f(i) = 2 omega sin(lat(i)), i < n (soma's Coriolis parameter).
extern "C" __global__ void ocn_init_coriolis_sphere_v842(rk *f, const rk *lat, int n)
{
    const int i = oi_thread();
    if (i < n) f[i] = M(M(C(2.0), OMEGA), SIN(lat[i]));
}

// f(i) = f0 + coord(i) * beta, i < n (ziso's beta plane).
extern "C" __global__ void ocn_init_coriolis_beta_v842(rk *f, const rk *coord, rk f0, rk beta, int n)
{
    const int i = oi_thread();
    if (i < n) f[i] = A(f0, M(coord[i], beta));
}

// ocn_init_setup_ziso's cell loops, cells 0..nCellsSolve-1. p = bottom
// depth, shelf depth, slope centre, slope half width, initial temperature t1,
// t2, h1, mt, meridional extent, wind transition position, Antarctic shelf
// front width, wind stress maximum, shelf front maximum, mean restoring
// temperature, its deviations ta and tb, piston velocity, ze, sponge length,
// tau, frazil temperature anomaly. flags: 1 sloping bathymetry, 2 easterly
// wind stress (ASF), 4 debug tracers, 8 frazil. A column shallower than the
// first level: the source reads refBottomDepth(0); here the depth stays.
extern "C" __global__ void ocn_init_ziso_v842(
    rk *activeTracers, rk *debugTracers, rk *layerThickness, rk *restingThickness, rk *bottomDepth,
    int *maxLevelCell, rk *windStressZonal, rk *windStressMeridional, rk *surfaceValue, rk *pistonVelocity,
    rk *interiorValue, rk *interiorRate, const rk *xCell, const rk *yCell, const rk *refBottomDepth,
    const rk *refZMid, const rk *il, const rk *p, int n, int nl, int nTracers, int nDebug, int iT, int iS,
    int iDebug, int flags)
{
    const int iCell = oi_thread();
    if (iCell >= n) return;
    const rk depth = p[0], shelf = p[1], slopeCenter = p[2], slopeHalfWidth = p[3];
    rk t1 = p[4], t2 = p[5], h1 = p[6], mt = p[7];
    const rk extent = p[8], transition = p[9], frontWidth = p[10], stressMax = p[11], frontMax = p[12];
    const rk meanT = p[13], ta = p[14], tb = p[15], piston = p[16], ze = p[17], sponge = p[18], tau = p[19];
    const rk anomaly = p[20];
    const rk x = xCell[iCell], y = yCell[iCell];
    rk bd = (flags & 1) ? A(shelf, M(M(C(0.5), S(depth, shelf)), A(C(1.0), TANH(D(S(y, slopeCenter), slopeHalfWidth)))))
                        : depth;
    int mlc = nl;
    if (nl > 1)
        for (int k = 0; k < nl; ++k)
            if (bd < refBottomDepth[k]) {
                mlc = k;
                if (k > 0) bd = refBottomDepth[k - 1];
                break;
            }
    bottomDepth[iCell] = bd;
    maxLevelCell[iCell] = mlc;
    if (flags & 8) {  // the frazil block resets the initial temperature's configs (for every cell)
        t1 = C(0.0);
        t2 = C(-1.0);
        h1 = C(300.0);
        mt = C(0.0);
    }
    rk *t = activeTracers + (long)iCell * nl * nTracers;
    rk *lt = layerThickness + (long)iCell * nl;
    rk *rest = restingThickness + (long)iCell * nl;
    for (int k = 0; k < nl; ++k)
        t[k * nTracers + iT - 1] = A(A(t1, M(t2, TANH(D(refZMid[k], h1)))), M(mt, refZMid[k]));
    for (int k = 0; k < nl; ++k) t[k * nTracers + iS - 1] = C(34.0);
    for (int k = 0; k < nl; ++k) {
        lt[k] = M(depth, S(il[k + 1], il[k]));
        rest[k] = lt[k];
    }
    if (flags & 4)
        for (int k = 0; k < nl; ++k) {
            const rk a = A(refZMid[k], C(1250.0)), b = S(y, C(1250000.0));
            debugTracers[((long)iCell * nl + k) * nDebug + iDebug - 1] =
                A(C(1.0), M(M(C(100000.0), EXP(-D(M(a, a), C(10000.0)))), EXP(-D(M(b, b), C(2500000000.0)))));
        }
    const rk half = D(extent, C(2.0));
    if (flags & 2) {
        if (y >= transition) {
            const rk s = SIN(D(M(PII, S(y, transition)), S(extent, transition)));
            windStressZonal[iCell] = M(stressMax, M(s, s));
        } else if (y >= S(transition, frontWidth)) {
            windStressZonal[iCell] = C(0.0);
            if (y < transition) {
                const rk s = SIN(D(M(PII, S(transition, y)), frontWidth));
                windStressZonal[iCell] = M(frontMax, M(s, s));
            }
        }
    } else {
        const rk q = D(S(y, half), half);
        windStressZonal[iCell] = M(M(stressMax, EXP(-M(q, q))), COS(D(M(D(PII, C(2.0)), S(y, half)), half)));
    }
    windStressMeridional[iCell] = C(0.0);
    const long c = (long)iCell * nTracers;
    surfaceValue[c + iT - 1] = A(A(meanT, M(ta, TANH(D(M(C(2.0), S(y, half)), half)))), D(M(tb, S(y, half)), half));
    pistonVelocity[c + iT - 1] = piston;
    surfaceValue[c + iS - 1] = C(34.0);
    pistonVelocity[c + iS - 1] = C(0.0);
    for (int k = 0; k < nl; ++k) {
        const long ck = ((long)iCell * nl + k) * nTracers;
        if (S(extent, y) <= M(C(1.5), sponge)) {
            interiorValue[ck + iT - 1] = M(surfaceValue[c + iT - 1], EXP(D(refZMid[k], ze)));
            interiorRate[ck + iT - 1] = M(EXP(-D(S(extent, y), sponge)), D(C(1.0), M(tau, C(86400.0))));
            interiorValue[ck + iS - 1] = C(34.0);
            interiorRate[ck + iS - 1] = C(0.0);
        }
    }
    for (int k = 0; k < nl; ++k) {
        const long ck = ((long)iCell * nl + k) * nTracers;
        if (y <= M(C(2.0), sponge)) {
            interiorValue[ck + iT - 1] = surfaceValue[c + iT - 1];
            interiorRate[ck + iT - 1] = M(EXP(-D(y, sponge)), D(C(1.0), M(tau, C(86400.0))));
            interiorValue[ck + iS - 1] = C(34.0);
            interiorRate[ck + iS - 1] = C(0.0);
        }
    }
    if (flags & 8) {
        const rk distanceX = S(D(extent, C(4.0)), x);
        const rk distanceY = S(D(extent, C(2.0)), y);
        const rk distance = SQRT(A(M(distanceY, distanceY), M(distanceX, distanceX)));
        const rk scaleFactor = EXP(M(D(-distance, extent), C(20.0)));
        for (int k = 0; k < nl; ++k) {
            const rk z = refZMid[k];
            rk frazil = A(A(anomaly, M(t2, TANH(D(z, h1)))), M(mt, z));
            if (z > C(-50.0)) frazil = A(frazil, M(C(1.0), COS(D(M(D(z, C(50.0)), PII), C(2.0)))));
            t[k * nTracers + iT - 1] = A(M(S(C(1.0), scaleFactor), t[k * nTracers + iT - 1]), M(scaleFactor, frazil));
        }
    }
}

// ---------------------------------------------------------------------------
// The Haney number (ocn_compute_Haney_number) and the vertical grid
// constrained by it (ocn_init_vertical_grid_with_max_rx1 and its
// constrain_rx1_layer), mpas_ocn_init_vertical_grids.F:636-1076.
//
// gfortran's MAX(a, b) and MIN(a, b) keep their first argument unless the
// second is strictly greater (smaller): OI_MAX and OI_MIN, the same on a
// signed-zero tie. A cell's updates from the source's edge loops are taken
// in the source's edge order from cellEdgePtr/cellEdges, the (edge, side)
// pairs of the edges naming the cell (entry 2 * iEdge + side, side 0 for
// cellsOnEdge(1,:)), so each cell is one thread and its words are the
// sequential loop's. The extrema MPAS takes with maxval, a running max and
// mpas_dmpar_max_real are taken over contiguous chunks in memory order and
// the chunks combined in order, which is the sequential scan's word on any
// tie. zInterface is (nVertLevels+1, nCells+1): zi[iCell*(nl+1) + k].
// ---------------------------------------------------------------------------
#define OI_MAX(a, b) ((b) > (a) ? (b) : (a))
#define OI_MIN(a, b) ((b) < (a) ? (b) : (a))

// ocn_compute_Haney_number's edge loop, edges 0..nEdges (the last the
// garbage edge, zeroed as the source's whole-array assignments do).
extern "C" __global__ void ocn_init_haney_edges_v842(
    rk *rx1Edge, rk *rx1MaxEdge, const rk *zMid, const rk *ssh, const int *maxLevelCell, const int *cellsOnEdge,
    int nCells, int nEdges, int nl)
{
    const int iEdge = oi_thread();
    if (iEdge > nEdges) return;
    rk *r = rx1Edge + (long)iEdge * nl;
    for (int k = 0; k < nl; ++k) r[k] = C(0.0);
    rk edgeMax = C(0.0);
    if (iEdge < nEdges) {
        const int c1 = cellsOnEdge[iEdge * 2], c2 = cellsOnEdge[iEdge * 2 + 1];
        if (c1 <= nCells && c2 <= nCells) {
            const int i1 = c1 - 1, i2 = c2 - 1;
            const rk *z1 = zMid + (long)i1 * nl, *z2 = zMid + (long)i2 * nl;
            const int maxLevelEdge = min(maxLevelCell[i1], maxLevelCell[i2]);
            for (int k = 1; k <= maxLevelEdge; ++k) {
                rk dzVert1, dzVert2, dzEdgeK;
                if (k == 1) {
                    dzVert1 = M(C(2.0), S(ssh[i1], z1[0]));
                    dzVert2 = M(C(2.0), S(ssh[i2], z2[0]));
                    dzEdgeK = S(ssh[i2], ssh[i1]);
                } else {
                    dzVert1 = S(z1[k - 2], z1[k - 1]);
                    dzVert2 = S(z2[k - 2], z2[k - 1]);
                    dzEdgeK = S(z2[k - 2], z1[k - 2]);
                }
                const rk dzEdgeKp1 = S(z2[k - 1], z1[k - 1]);
                const rk rx1 = D(fabs(A(dzEdgeK, dzEdgeKp1)), A(dzVert1, dzVert2));
                r[k - 1] = rx1;
                edgeMax = OI_MAX(edgeMax, rx1);
            }
        }
    }
    rx1MaxEdge[iEdge] = edgeMax;
}

// ocn_compute_Haney_number's cell maxima, cells 0..nCells (the last the
// garbage cell, zeroed): each edge naming the cell, in edge order.
extern "C" __global__ void ocn_init_haney_cells_v842(
    rk *rx1Cell, rk *rx1MaxCell, const rk *rx1Edge, const int *maxLevelCell, const int *cellsOnEdge,
    const int *cellEdgePtr, const int *cellEdges, int nCells, int nl)
{
    const int iCell = oi_thread();
    if (iCell > nCells) return;
    rk *r = rx1Cell + (long)iCell * nl;
    for (int k = 0; k < nl; ++k) r[k] = C(0.0);
    rk cellMax = C(0.0);
    if (iCell < nCells) {
        for (int j = cellEdgePtr[iCell]; j < cellEdgePtr[iCell + 1]; ++j) {
            const int iEdge = cellEdges[j] >> 1;
            const int c1 = cellsOnEdge[iEdge * 2], c2 = cellsOnEdge[iEdge * 2 + 1];
            if (c1 > nCells || c2 > nCells) continue;
            const int maxLevelEdge = min(maxLevelCell[c1 - 1], maxLevelCell[c2 - 1]);
            const rk *e = rx1Edge + (long)iEdge * nl;
            for (int k = 0; k < maxLevelEdge; ++k) {
                r[k] = OI_MAX(r[k], e[k]);
                cellMax = OI_MAX(cellMax, e[k]);
            }
        }
    }
    rx1MaxCell[iCell] = cellMax;
}

// Chunk t's running extremum of a(0..n-1) from `start` (want 1 max, 0 min),
// chunks of `chunk` words in memory order; has[t] 0 for an empty chunk.
// Seeded from `start`, as the sequential scan is, a NaN word is passed over.
extern "C" __global__ void ocn_init_chunk_extreme_v842(
    rk *part, int *has, const rk *a, int n, int chunk, int nChunks, int want, rk start)
{
    const int t = oi_thread();
    if (t >= nChunks) return;
    const long lo = (long)t * chunk;
    const long hi = lo + chunk < n ? lo + chunk : n;
    has[t] = lo < hi;
    if (lo >= hi) return;
    rk v = start;
    for (long i = lo; i < hi; ++i) v = want ? OI_MAX(v, a[i]) : OI_MIN(v, a[i]);
    part[t] = v;
}

// The verticalStretch extrema over levels 1..maxLevelCell of cells with
// maxLevelCell > 0, chunks of `chunk` cells in order.
extern "C" __global__ void ocn_init_chunk_stretch_v842(
    rk *partMin, rk *partMax, int *has, const rk *verticalStretch, const int *maxLevelCell, int nCells, int nl,
    int chunk, int nChunks)
{
    const int t = oi_thread();
    if (t >= nChunks) return;
    const int lo = t * chunk;
    const int hi = lo + chunk < nCells ? lo + chunk : nCells;
    int any = 0;
    rk vmin = C(1e30), vmax = C(-1e30);  // the sequential scan's seeds: a NaN word is passed over
    for (int iCell = lo; iCell < hi; ++iCell) {
        const int mlc = maxLevelCell[iCell];
        for (int k = 0; k < mlc; ++k) {
            const rk v = verticalStretch[(long)iCell * nl + k];
            vmin = OI_MIN(vmin, v);
            vmax = OI_MAX(vmax, v);
            any = 1;
        }
    }
    has[t] = any;
    partMin[t] = vmin;
    partMax[t] = vmax;
}

// out = MAX(start, the chunks' extremum) (MIN for want 0), one thread: the
// source's running extremum from `start` over the words in order.
extern "C" __global__ void ocn_init_finish_extreme_v842(
    rk *out, const rk *part, const int *has, int nChunks, rk start, int want)
{
    if (oi_thread() != 0) return;
    rk v = start;
    for (int t = 0; t < nChunks; ++t)
        if (has[t]) v = want ? OI_MAX(v, part[t]) : OI_MIN(v, part[t]);
    *out = v;
}

// ocn_init_vertical_grid_with_max_rx1's set-up, cells 0..nCells: the
// garbage cell's and culled cells' maxLevelCell -1, then the smoothing mask
// (valid cells under land ice). cullCell may be NULL (not associated).
extern "C" __global__ void ocn_init_rx1_mask_v842(
    int *maxLevelCell, int *smoothingMask, const int *cullCell, const rk *landIceFraction, int nCells)
{
    const int iCell = oi_thread();
    if (iCell > nCells) return;
    if (iCell == nCells) maxLevelCell[iCell] = -1;
    else if (cullCell && cullCell[iCell] == 1) maxLevelCell[iCell] = -1;
    smoothingMask[iCell] = (maxLevelCell[iCell] > 0 && landIceFraction[iCell] > C(1e-6)) ? 1 : 0;
}

// dst(0..n-1) = src
extern "C" __global__ void ocn_init_copy_int_v842(int *dst, const int *src, int n)
{
    const int i = oi_thread();
    if (i < n) dst[i] = src[i];
}

// One expansion of the smoothing mask to the neighbours of masked cells
// (cells 0..nCells-1): maskNew holds the mask on entry. Every write is a 1,
// so the order of the writes does not matter.
extern "C" __global__ void ocn_init_rx1_expand_v842(
    int *maskNew, const int *smoothingMask, const int *maxLevelCell, const int *nEdgesOnCell,
    const int *cellsOnCell, int nCells, int maxEdges)
{
    const int iCell = oi_thread();
    if (iCell >= nCells || smoothingMask[iCell] == 0) return;
    for (int j = 0; j < nEdgesOnCell[iCell]; ++j) {
        const int coc = cellsOnCell[iCell * maxEdges + j];
        if (coc > 0 && maxLevelCell[coc - 1] > 0 && maskNew[coc - 1] == 0) maskNew[coc - 1] = 1;
    }
}

// zInterface at z* without partial cells, extended to nVertLevels+1, and
// verticalStretch, cells 0..nCells-1; bottomDepth kept above the grid.
extern "C" __global__ void ocn_init_rx1_columns_v842(
    rk *zInterface, rk *verticalStretch, rk *bottomDepth, const int *maxLevelCell, const rk *ssh,
    const rk *refBottomDepth, const rk *refLayerThickness, int nCells, int nl)
{
    const int iCell = oi_thread();
    if (iCell >= nCells) return;
    rk *zi = zInterface + (long)iCell * (nl + 1);
    rk *vs = verticalStretch + (long)iCell * nl;
    if (maxLevelCell[iCell] <= 0) {
        for (int k = 0; k <= nl; ++k) zi[k] = C(0.0);
        for (int k = 0; k < nl; ++k) vs[k] = C(1.0);
        return;
    }
    const rk bd = OI_MIN(bottomDepth[iCell], refBottomDepth[nl - 1]);
    bottomDepth[iCell] = bd;
    const rk stretch = D(A(ssh[iCell], bottomDepth[iCell]), bottomDepth[iCell]);
    for (int k = 0; k < nl; ++k) vs[k] = stretch;
    zi[0] = ssh[iCell];
    for (int k = 0; k < nl; ++k) zi[k + 1] = S(zi[k], M(vs[k], refLayerThickness[k]));
}

// The smoothing goal of each masked cell (cells 0..nCells-1): its
// neighbours' stretch, the nudge toward flatter interfaces, itself, its
// vertical neighbours and z*. w = horizontal, slope, vertical, z* weights.
extern "C" __global__ void ocn_init_rx1_goal_v842(
    rk *goalStretch, rk *goalWeight, const rk *verticalStretch, const rk *zInterface, const rk *ssh,
    const rk *bottomDepth, const int *maxLevelCell, const int *smoothingMask, const int *nEdgesOnCell,
    const int *cellsOnCell, int nCells, int nl, int maxEdges, rk wHoriz, rk wSlope, rk wVert, rk wZstar)
{
    const int iCell = oi_thread();
    if (iCell >= nCells || smoothingMask[iCell] == 0) return;
    rk *gs = goalStretch + (long)iCell * nl;
    rk *gw = goalWeight + (long)iCell * nl;
    const rk *vs = verticalStretch + (long)iCell * nl;
    const rk *zi = zInterface + (long)iCell * (nl + 1);
    const rk sshCell = ssh[iCell];
    for (int k = 0; k < nl; ++k) { gs[k] = C(0.0); gw[k] = C(0.0); }
    for (int j = 0; j < nEdgesOnCell[iCell]; ++j) {
        const int coc = cellsOnCell[iCell * maxEdges + j] - 1;
        if (maxLevelCell[coc] <= 0) continue;
        const rk *vsc = verticalStretch + (long)coc * nl;
        const rk *zic = zInterface + (long)coc * (nl + 1);
        for (int k = 0; k < nl; ++k) {
            gs[k] = A(gs[k], M(wHoriz, vsc[k]));
            gw[k] = A(gw[k], wHoriz);
        }
        for (int k = 1; k <= nl; ++k) {
            const rk zMean = M(C(0.5), A(zi[k], zic[k]));
            const rk frac = D(S(sshCell, zMean), S(sshCell, zi[k]));
            for (int kk = 0; kk < k; ++kk) {
                gs[kk] = A(gs[kk], M(M(wSlope, frac), vs[kk]));
                gw[kk] = A(gw[kk], wSlope);
            }
        }
    }
    for (int k = 0; k < nl; ++k) {
        gs[k] = A(gs[k], vs[k]);
        gw[k] = A(gw[k], C(1.0));
    }
    for (int k = 0; k < nl - 1; ++k) {
        gs[k] = A(gs[k], M(wVert, vs[k + 1]));
        gw[k] = A(gw[k], wVert);
    }
    for (int k = 1; k < nl; ++k) {
        gs[k] = A(gs[k], M(wVert, vs[k - 1]));
        gw[k] = A(gw[k], wVert);
    }
    const rk stretch = D(A(sshCell, bottomDepth[iCell]), bottomDepth[iCell]);
    for (int k = 0; k < nl; ++k) {
        gs[k] = A(gs[k], M(wZstar, stretch));
        gw[k] = A(gw[k], wZstar);
    }
}

// The smoothed stretch of each masked cell, no thinner than the minimum layer.
extern "C" __global__ void ocn_init_rx1_apply_goal_v842(
    rk *verticalStretch, const rk *goalStretch, const rk *goalWeight, const int *smoothingMask,
    const rk *refLayerThickness, int nCells, int nl, rk minLayerThickness)
{
    const int iCell = oi_thread();
    if (iCell >= nCells || smoothingMask[iCell] != 1) return;
    for (int k = 0; k < nl; ++k) {
        const long i = (long)iCell * nl + k;
        const rk stretch = D(minLayerThickness, refLayerThickness[k]);
        verticalStretch[i] = OI_MAX(stretch, D(goalStretch[i], goalWeight[i]));
    }
}

// An outer iteration's start, cells 0..nCells: zTop = ssh; a masked cell's
// maxLevelCell not yet found.
extern "C" __global__ void ocn_init_rx1_outer_start_v842(
    rk *zTop, int *maxLevelCell, const rk *ssh, const int *smoothingMask, int nCells, int nl)
{
    const int iCell = oi_thread();
    if (iCell > nCells) return;
    zTop[iCell] = ssh[iCell];
    if (smoothingMask[iCell] == 1) maxLevelCell[iCell] = nl + 1;
}

// Layer k (1-based) of an outer iteration, cells 0..nCells: the interface
// below it from the stretch; at k >= config_rx1_min_levels (match) a masked
// column still looking for its bottom moves the interface toward bottomDepth
// with this iteration's weight; then zBot, the layer's middle.
extern "C" __global__ void ocn_init_rx1_layer_v842(
    rk *zInterface, rk *zBot, int *maxLevelCell, const rk *verticalStretch, const rk *bottomDepth,
    const int *smoothingMask, const rk *refLayerThickness, int nCells, int nl, int k, int match, rk weight,
    rk minLayerThickness)
{
    const int iCell = oi_thread();
    if (iCell > nCells) return;
    rk *zi = zInterface + (long)iCell * (nl + 1);
    const rk *vs = verticalStretch + (long)iCell * nl;
    zi[k] = S(zi[k - 1], M(vs[k - 1], refLayerThickness[k - 1]));
    if (match && iCell < nCells && smoothingMask[iCell] != 0 && maxLevelCell[iCell] == nl + 1) {
        const rk bd = bottomDepth[iCell];
        if (-bd > zBot[iCell]) {
            maxLevelCell[iCell] = k;
        } else {
            bool moveInterface;
            if (k == nl) {
                moveInterface = true;
            } else {
                zi[k] = S(zi[k - 1], M(vs[k - 1], refLayerThickness[k - 1]));
                const rk zMidNext = S(zi[k], M(M(C(0.5), vs[k]), refLayerThickness[k]));
                moveInterface = -bd >= zMidNext;
            }
            if (moveInterface) {
                zi[k] = OI_MIN(A(M(S(C(1.0), weight), zi[k]), M(weight, -bd)), S(zi[k - 1], minLayerThickness));
                maxLevelCell[iCell] = k;
            }
        }
    }
    zBot[iCell] = M(C(0.5), A(zi[k - 1], zi[k]));
}

// One iteration of constrain_rx1_layer's edge loop, cells 0..nCells:
// zBotNew from zBot, lowered where an edge's rx1 would pass rx1Goal; the
// cell's updates in the source's edge order.
extern "C" __global__ void ocn_init_rx1_constrain_v842(
    rk *zBotNew, const rk *zBot, const rk *zTop, const rk *bottomDepth, const int *maxLevelCell,
    const int *smoothingMask, const int *cellsOnEdge, const int *cellEdgePtr, const int *cellEdges, int nCells,
    rk rx1Goal, int checkBelowBottom)
{
    const int iCell = oi_thread();
    if (iCell > nCells) return;
    rk zNew = zBot[iCell];
    if (iCell < nCells) {
        for (int j = cellEdgePtr[iCell]; j < cellEdgePtr[iCell + 1]; ++j) {
            const int iEdge = cellEdges[j] >> 1, side = cellEdges[j] & 1;
            const int c1 = cellsOnEdge[iEdge * 2], c2 = cellsOnEdge[iEdge * 2 + 1];
            if (c1 <= 0 || c1 > nCells || c2 <= 0 || c2 > nCells) continue;
            const int i1 = c1 - 1, i2 = c2 - 1;
            if (maxLevelCell[i1] <= 0 || maxLevelCell[i2] <= 0) continue;
            if (smoothingMask[i1] == 0 && smoothingMask[i2] == 0) continue;
            if (checkBelowBottom && zTop[i1] < -bottomDepth[i1] && zTop[i2] < -bottomDepth[i2]) continue;
            const rk dzEdgeK = S(zTop[i2], zTop[i1]);
            const rk dzEdgeKp1 = S(zBot[i2], zBot[i1]);
            const rk dzEdgeMean = M(C(0.5), fabs(A(dzEdgeK, dzEdgeKp1)));
            const rk dzVertGoal = D(dzEdgeMean, rx1Goal);
            const rk zBotEdge = S(M(C(0.5), A(zTop[i1], zTop[i2])), dzVertGoal);
            const rk deltaZBot = S(S(M(C(2.0), zBotEdge), zBot[side == 0 ? i2 : i1]), zNew);
            if (deltaZBot < C(0.0)) zNew = A(zNew, deltaZBot);
        }
    }
    zBotNew[iCell] = zNew;
}

// constrain_rx1_layer's relaxation of the masked cells' zBot, cells 0..nCells.
extern "C" __global__ void ocn_init_rx1_relax_v842(
    rk *zBot, const rk *zBotNew, const int *smoothingMask, int nCells, rk weight)
{
    const int iCell = oi_thread();
    if (iCell > nCells || smoothingMask[iCell] != 1) return;
    zBot[iCell] = A(M(S(C(1.0), weight), zBot[iCell]), M(weight, zBotNew[iCell]));
}

// Layer k's end, cells 0..nCells: a masked cell's stretch and lower
// interface from the constrained zBot; zTop and zMid(k) are zBot.
extern "C" __global__ void ocn_init_rx1_layer_end_v842(
    rk *verticalStretch, rk *zInterface, rk *zTop, rk *zMid, const rk *zBot, const int *smoothingMask,
    const rk *refLayerThickness, int nCells, int nl, int k)
{
    const int iCell = oi_thread();
    if (iCell > nCells) return;
    rk *zi = zInterface + (long)iCell * (nl + 1);
    if (smoothingMask[iCell] == 1) {
        verticalStretch[(long)iCell * nl + k - 1] = D(M(C(2.0), S(zi[k - 1], zBot[iCell])), refLayerThickness[k - 1]);
        zi[k] = S(M(C(2.0), zBot[iCell]), zi[k - 1]);
    }
    zTop[iCell] = zBot[iCell];
    zMid[(long)iCell * nl + k - 1] = zBot[iCell];
}

// An outer iteration's end, cells 0..nCells: a masked column that never
// found its bottom ends at the last level.
extern "C" __global__ void ocn_init_rx1_outer_end_v842(
    int *maxLevelCell, const int *smoothingMask, int nCells, int nl)
{
    const int iCell = oi_thread();
    if (iCell > nCells) return;
    if (smoothingMask[iCell] == 1 && maxLevelCell[iCell] == nl + 1) maxLevelCell[iCell] = nl;
}

// The outer iteration's rx1Edge (the top level from ssh), edges 0..nEdges.
extern "C" __global__ void ocn_init_rx1_edges_v842(
    rk *rx1Edge, const rk *zMid, const rk *ssh, const int *maxLevelCell, const int *cellsOnEdge, int nCells,
    int nEdges, int nl)
{
    const int iEdge = oi_thread();
    if (iEdge > nEdges) return;
    rk *r = rx1Edge + (long)iEdge * nl;
    for (int k = 0; k < nl; ++k) r[k] = C(0.0);
    if (iEdge == nEdges) return;
    const int c1 = cellsOnEdge[iEdge * 2], c2 = cellsOnEdge[iEdge * 2 + 1];
    if (c1 <= 0 || c2 <= 0 || c1 > nCells || c2 > nCells) return;
    const int i1 = c1 - 1, i2 = c2 - 1;
    if (maxLevelCell[i1] <= 0 || maxLevelCell[i2] <= 0) return;
    const rk *z1 = zMid + (long)i1 * nl, *z2 = zMid + (long)i2 * nl;
    rk dzVertMean = M(C(0.5), S(A(S(ssh[i1], z1[0]), ssh[i2]), z2[0]));
    rk dzEdgeMean = M(C(0.5), fabs(S(A(S(ssh[i2], ssh[i1]), z2[0]), z1[0])));
    r[0] = D(M(C(0.5), dzEdgeMean), dzVertMean);
    const int maxLevelEdge = min(maxLevelCell[i1], maxLevelCell[i2]);
    for (int k = 1; k <= maxLevelEdge - 1; ++k) {
        dzVertMean = M(C(0.5), S(A(S(z1[k - 1], z1[k]), z2[k - 1]), z2[k]));
        dzEdgeMean = M(C(0.5), fabs(S(A(S(z2[k - 1], z1[k - 1]), z2[k]), z1[k])));
        r[k] = D(dzEdgeMean, dzVertMean);
    }
}

// The final columns, cells 0..nCells-1: culled cells emptied; partial
// bottom cells outside the mask, the reached interface's depth inside it;
// zMid, layerThickness, verticalStretch and restingThickness (the z*
// stretch undone).
extern "C" __global__ void ocn_init_rx1_finish_v842(
    rk *bottomDepth, int *maxLevelCell, rk *zMid, rk *layerThickness, rk *restingThickness, rk *verticalStretch,
    rk *zInterface, const rk *ssh, const int *smoothingMask, const rk *refBottomDepth,
    const rk *refLayerThickness, int nCells, int nl, int alter, int type, rk minPbcFraction)
{
    const int iCell = oi_thread();
    if (iCell >= nCells) return;
    const long c = (long)iCell * nl;
    rk *zi = zInterface + (long)iCell * (nl + 1);
    if (maxLevelCell[iCell] == -1) {
        bottomDepth[iCell] = C(0.0);
        for (int k = 0; k < nl; ++k) { zMid[c + k] = C(0.0); layerThickness[c + k] = C(0.0); restingThickness[c + k] = C(0.0); }
        return;
    }
    if (smoothingMask[iCell] == 0)
        oi_alter_pbcs(bottomDepth + iCell, maxLevelCell + iCell, refBottomDepth, alter, type, minPbcFraction);
    else
        bottomDepth[iCell] = -zi[maxLevelCell[iCell]];
    const rk bd = bottomDepth[iCell];
    for (int k = 0; k <= nl; ++k) zi[k] = OI_MAX(zi[k], -bd);
    for (int k = 0; k < nl; ++k) zMid[c + k] = M(C(0.5), A(zi[k], zi[k + 1]));
    for (int k = 0; k < nl; ++k) layerThickness[c + k] = S(zi[k], zi[k + 1]);
    for (int k = 0; k < nl; ++k) verticalStretch[c + k] = D(layerThickness[c + k], refLayerThickness[k]);
    const rk stretch = D(A(ssh[iCell], bottomDepth[iCell]), bottomDepth[iCell]);
    for (int k = 0; k <= nl; ++k) zi[k] = S(D(A(zi[k], bd), stretch), bd);
    for (int k = 0; k < nl; ++k) restingThickness[c + k] = S(zi[k], zi[k + 1]);
}

// ---------------------------------------------------------------------------
// isomip_plus (mpas_ocn_init_isomip_plus.F, mpas_ocn_init_ssh_and_landIcePressure.F,
// mpas_ocn_init_interpolation.F). The topography (Fortran (nx, ny)) is
// f[iy*nx + ix].
#define OI_GRAVITY C(9.80616)

// ocn_init_setup_isomip_plus's reference column, one thread: refBottomDepth
// from the constant layer fraction 1/nVertLevels, then refLayerThickness and
// refZMid (ocn_compute_layerThickness_zMid_from_bottomDepth with the deepest
// reference depth and every level).
extern "C" __global__ void ocn_init_isomip_reference_v842(
    rk *refBottomDepth, rk *refLayerThickness, rk *refZMid, rk maxBottomDepth, int nl)
{
    if (oi_thread() != 0) return;
    const rk frac = D(C(1.0), (rk)nl);
    const rk depth = fabs(maxBottomDepth);
    refBottomDepth[0] = M(frac, depth);
    for (int k = 1; k < nl; ++k) refBottomDepth[k] = A(refBottomDepth[k - 1], M(frac, depth));
    const rk bd = refBottomDepth[nl - 1];
    if (nl == 1) {
        refLayerThickness[0] = bd;
    } else {
        refLayerThickness[0] = refBottomDepth[0];
        for (int k = 2; k <= nl - 1; ++k) refLayerThickness[k - 1] = S(refBottomDepth[k - 1], refBottomDepth[k - 2]);
        refLayerThickness[nl - 1] = S(bd, refBottomDepth[nl - 2]);
    }
    rk zTop = C(0.0);
    for (int k = 0; k < nl; ++k) {
        refZMid[k] = S(zTop, M(C(0.5), refLayerThickness[k]));
        zTop = S(zTop, refLayerThickness[k]);
    }
}

// ocn_init_setup_isomip_plus_read_topo's oceanFrac = 1 - landFraction and
// interpolate_topo's bed and draft weighted by it, into the caller's copies.
extern "C" __global__ void ocn_init_isomip_topography_v842(
    rk *oceanFrac, rk *bed, rk *draft, const rk *landFraction, const rk *bedIn, const rk *draftIn, int n)
{
    const int i = oi_thread();
    if (i >= n) return;
    const rk frac = S(C(1.0), landFraction[i]);
    oceanFrac[i] = frac;
    bed[i] = M(bedIn[i], frac);
    draft[i] = M(draftIn[i], frac);
}

// getLinearCoeffs without a period: the 0-based index1 (index2 = index1 + 1)
__device__ int oi_linear_index(rk x, const rk *xa, int nx)
{
    for (int xIndex = 1; xIndex <= nx - 2; ++xIndex)
        if (x <= xa[xIndex]) return xIndex - 1;
    return nx - 2;
}

// ocn_init_interpolation_bilinear_horiz_2D's sum at one point
__device__ rk oi_bilinear(const rk *f, int nx, int x1, int y1, rk xf, rk yf)
{
    const int x2 = x1 + 1, y2 = y1 + 1;
    rk v = M(M(S(C(1.0), xf), S(C(1.0), yf)), f[y1 * nx + x1]);
    v = A(v, M(M(xf, S(C(1.0), yf)), f[y1 * nx + x2]));
    v = A(v, M(M(S(C(1.0), xf), yf), f[y2 * nx + x1]));
    v = A(v, M(M(xf, yf), f[y2 * nx + x2]));
    return v;
}

// ocn_init_setup_isomip_plus_interpolate_topo for cells 0..nCells-1: the five
// bilinear interpolations (the clamped fractions; the first, of the smoothed
// draft mask, sets modifySSHMask), then the two cell loops. Thread nCells
// negates the garbage cell's bottomDepthObserved (the whole-array negation).
extern "C" __global__ void ocn_init_isomip_interpolate_v842(
    rk *ssh, rk *bottomDepth, rk *bottomDepthObserved, rk *oceanFracObserved, rk *landIceFraction,
    int *maxLevelCell, int *modifySSHMask, const rk *xCell, const rk *yCell, const rk *refBottomDepth,
    const rk *topoX, const rk *topoY, const rk *draftMask, const rk *oceanFrac, const rk *floatingFrac,
    const rk *bed, const rk *draft, int nx, int ny, int nCells, int nl, int minLevels, rk minColumnThickness,
    rk minOceanFraction)
{
    const int iCell = oi_thread();
    if (iCell > nCells) return;
    if (iCell == nCells) { bottomDepthObserved[iCell] = -bottomDepthObserved[iCell]; return; }
    const rk x = xCell[iCell], y = yCell[iCell];
    const int x1 = oi_linear_index(x, topoX, nx), y1 = oi_linear_index(y, topoY, ny);
    rk xf = D(S(x, topoX[x1]), S(topoX[x1 + 1], topoX[x1]));
    xf = OI_MIN(C(1.0), OI_MAX(C(0.0), xf));
    rk yf = D(S(y, topoY[y1]), S(topoY[y1 + 1], topoY[y1]));
    yf = OI_MIN(C(1.0), OI_MAX(C(0.0), yf));
    int mask = oi_bilinear(draftMask, nx, x1, y1, xf, yf) > C(0.01) ? 1 : 0;
    const rk ofo = oi_bilinear(oceanFrac, nx, x1, y1, xf, yf);
    rk lif = oi_bilinear(floatingFrac, nx, x1, y1, xf, yf);
    rk bdo = -oi_bilinear(bed, nx, x1, y1, xf, yf);
    rk s = oi_bilinear(draft, nx, x1, y1, xf, yf);
    rk bd = bottomDepth[iCell];
    int mlc;
    if (ofo > minOceanFraction) bdo = D(bdo, ofo);
    else bdo = C(0.0);
    if (bdo > C(0.0)) {
        s = D(s, ofo);
        bd = OI_MAX(bdo, A(-s, minColumnThickness));
        lif = D(lif, ofo);
        if (lif < C(0.5)) lif = C(0.0);
        mlc = -1;
        for (int k = 1; k <= nl; ++k) {
            if (refBottomDepth[k - 1] >= bd) { mlc = k; break; }
        }
        if (mlc == -1) {
            mlc = nl;
            bd = refBottomDepth[nl - 1];
            s = OI_MAX(s, A(-bd, minColumnThickness));
        } else if (mlc <= minLevels) {
            mlc = minLevels;
            bd = refBottomDepth[minLevels - 1];
        }
    } else {
        bd = C(0.0);
        mlc = -1;
        s = C(0.0);
        lif = C(0.0);
        mask = 0;
    }
    if (mlc > 0 && mlc < minLevels) {
        mlc = minLevels;
        bd = refBottomDepth[minLevels - 1];
    }
    ssh[iCell] = s;
    bottomDepth[iCell] = bd;
    bottomDepthObserved[iCell] = bdo;
    oceanFracObserved[iCell] = ofo;
    landIceFraction[iCell] = lif;
    maxLevelCell[iCell] = mlc;
    modifySSHMask[iCell] = mask;
}

// ocn_init_setup_isomip_plus's linear profiles in -zMid over levels
// 1..maxLevelCell of cells 0..n-1: frac = (0 - zMid)/(0 - maxBottomDepth),
// temperature and salinity (1 - frac)*top + frac*bottom (the initial
// activeTracers, and the interior restoring values).
extern "C" __global__ void ocn_init_isomip_profile_v842(
    rk *tracers, const rk *zMid, const int *maxLevelCell, int n, int nl, int nTracers, int iT, int iS,
    rk maxBottomDepth, rk topT, rk botT, rk topS, rk botS)
{
    const int iCell = oi_thread();
    if (iCell >= n) return;
    for (int k = 0; k < maxLevelCell[iCell]; ++k) {
        const rk frac = D(S(C(0.0), zMid[(long)iCell * nl + k]), S(C(0.0), maxBottomDepth));
        rk *t = tracers + ((long)iCell * nl + k) * nTracers;
        t[iT - 1] = A(M(S(C(1.0), frac), topT), M(frac, botT));
        t[iS - 1] = A(M(S(C(1.0), frac), topS), M(frac, botS));
    }
}

// ocn_init_ssh_and_landIcePressure_balance, 'landIcePressure_from_top_density':
// cells 0..nCells-1, then landIceDraft(:) = ssh(:) (thread nCells the
// garbage cell). effectiveDensityInLandIce may be NULL (not associated).
extern "C" __global__ void ocn_init_isomip_top_density_v842(
    rk *ssh, rk *landIcePressure, rk *effectiveDensity, rk *landIceDraft, const rk *density,
    const int *modifySSHMask, int nCells, int nl)
{
    const int iCell = oi_thread();
    if (iCell > nCells) return;
    if (iCell < nCells) {
        if (modifySSHMask[iCell] == 0) {
            ssh[iCell] = C(0.0);
            landIcePressure[iCell] = C(0.0);
            if (effectiveDensity) effectiveDensity[iCell] = C(0.0);
        } else {
            const rk d1 = density[(long)iCell * nl];
            landIcePressure[iCell] = OI_MAX(C(0.0), -M(M(d1, OI_GRAVITY), ssh[iCell]));
            if (effectiveDensity) effectiveDensity[iCell] = d1;
        }
    }
    landIceDraft[iCell] = ssh[iCell];
}

// find_pressure_given_z
__device__ rk oi_pressure_given_z(rk z, const rk *density, const rk *h, int mlc)
{
    rk pressure = C(0.0), zTop = C(0.0);
    if (mlc <= 0) return pressure;
    for (int k = 0; k < mlc; ++k) {
        const rk zBot = S(zTop, h[k]);
        if (z > zBot) return A(pressure, M(M(density[k], OI_GRAVITY), S(zTop, z)));
        pressure = A(pressure, M(M(density[k], OI_GRAVITY), h[k]));
        zTop = zBot;
    }
    return pressure;
}

// find_z_given_pressure
__device__ rk oi_z_given_pressure(rk pressure, const rk *density, const rk *h, int mlc)
{
    rk pressureTop = C(0.0), z = C(0.0);
    if (mlc <= 0) return z;
    for (int k = 0; k < mlc; ++k) {
        const rk pressureBot = A(pressureTop, M(M(density[k], OI_GRAVITY), h[k]));
        if (pressure < pressureBot)
            return S(z, M(D(S(pressure, pressureTop), S(pressureBot, pressureTop)), h[k]));
        z = S(z, h[k]);
        pressureTop = pressureBot;
    }
    return z;
}

// ocn_init_ssh_and_landIcePressure_balance, 'ssh' (solveSsh 1) or
// 'landIcePressure' (0): cells 0..nCells-1; then, every cell 0..nCells,
// origZMid(:,:) = zMid(:,:), origMaxLevelCell(:) = maxLevelCell(:) and
// landIceDraft(:) = ssh(:). effectiveDensityInLandIce may be NULL.
extern "C" __global__ void ocn_init_isomip_iterate_v842(
    rk *ssh, rk *landIcePressure, rk *effectiveDensity, rk *landIceDraft, rk *origZMid, int *origMaxLevelCell,
    const rk *density, const rk *layerThickness, const rk *zMid, const int *maxLevelCell,
    const int *modifySSHMask, int nCells, int nl, int solveSsh)
{
    const int iCell = oi_thread();
    if (iCell > nCells) return;
    const long c = (long)iCell * nl;
    if (iCell < nCells) {
        if (modifySSHMask[iCell] == 0) {
            ssh[iCell] = C(0.0);
            landIcePressure[iCell] = C(0.0);
            if (effectiveDensity) effectiveDensity[iCell] = C(0.0);
        } else {
            if (solveSsh)
                ssh[iCell] = oi_z_given_pressure(landIcePressure[iCell], density + c, layerThickness + c,
                                                 maxLevelCell[iCell]);
            else
                landIcePressure[iCell] = OI_MAX(C(0.0), oi_pressure_given_z(ssh[iCell], density + c,
                                                                            layerThickness + c, maxLevelCell[iCell]));
            if (effectiveDensity) effectiveDensity[iCell] = -D(landIcePressure[iCell], M(OI_GRAVITY, ssh[iCell]));
        }
    }
    for (int k = 0; k < nl; ++k) origZMid[c + k] = zMid[c + k];
    origMaxLevelCell[iCell] = maxLevelCell[iCell];
    landIceDraft[iCell] = ssh[iCell];
}

// interpolate_activeTracers for cells 0..nCells-1: each tracer's column
// (copied to work) onto the new zMid by ocn_init_interpolation_linear_vert
// with extrapolation; the levels below the new maxLevelCell take the fill
// value. A column with either maxLevelCell <= 0 keeps its words.
extern "C" __global__ void ocn_init_isomip_interp_tracers_v842(
    rk *activeTracers, rk *work, const rk *inZMid, const rk *outZMid, const int *inMaxLevelCell,
    const int *outMaxLevelCell, int nCells, int nl, int nTracers)
{
    const int iCell = oi_thread();
    if (iCell >= nCells) return;
    const int inN = inMaxLevelCell[iCell], outN = outMaxLevelCell[iCell];
    if (inN <= 0 || outN <= 0) return;
    const long c = (long)iCell * nl;
    const rk *inZ = inZMid + c, *outZ = outZMid + c;
    rk *col = work + c;
    for (int i = 0; i < nTracers; ++i) {
        for (int k = 0; k < nl; ++k) col[k] = activeTracers[(c + k) * nTracers + i];
        for (int o = 0; o < nl; ++o) {
            rk v = C(-9.969209968386869e+36);
            if (o < outN) {
                if (inN == 1) {
                    v = col[0];
                } else {
                    const rk z = outZ[o];
                    int k;  // 1-based inK
                    if (z >= inZ[0]) k = 1;
                    else if (z <= inZ[inN - 1]) k = inN - 1;
                    else {
                        for (k = 1; k <= inN - 1; ++k)
                            if (z >= inZ[k]) break;
                    }
                    const rk frac = D(S(z, inZ[k - 1]), S(inZ[k], inZ[k - 1]));
                    v = A(M(S(C(1.0), frac), col[k - 1]), M(frac, col[k]));
                }
            }
            activeTracers[(c + o) * nTracers + i] = v;
        }
    }
}

// ocn_init_setup_isomip_plus's restoring rate on cells 0..n-1 (the arrays
// zeroed by the caller): every tracer and level of a cell
// frac*rate/86400, frac = max((x - xMin)/(xMax - xMin), 0).
extern "C" __global__ void ocn_init_isomip_restoring_rate_v842(
    rk *rate, const rk *xCell, int n, int nl, int nTracers, rk xMin, rk xMax, rk restoreRate)
{
    const int iCell = oi_thread();
    if (iCell >= n) return;
    const rk frac = OI_MAX(D(S(xCell[iCell], xMin), S(xMax, xMin)), C(0.0));
    const rk r = D(M(frac, restoreRate), C(86400.0));
    for (long j = (long)iCell * nl * nTracers; j < (long)(iCell + 1) * nl * nTracers; ++j) rate[j] = r;
}

// ocn_init_setup_isomip_plus's evaporation, cells 0..n-1: within
// [xMin, xMax] the evaporation rate's fluxes (rho_sw, hflux_factor =
// 1/(rho_sw*cp_sw), sflux_factor = 1), else zero.
extern "C" __global__ void ocn_init_isomip_evaporation_v842(
    rk *evaporationFlux, rk *seaIceSalinityFlux, rk *seaIceHeatFlux, const rk *xCell, int n, rk xMin, rk xMax,
    rk evapRateConfig, rk topSal, rk topTemp, rk rhoSw)
{
    const int iCell = oi_thread();
    if (iCell >= n) return;
    const rk x = xCell[iCell];
    if (x >= xMin && x <= xMax) {
        const rk evapRate = -D(evapRateConfig, C(31536000.0));
        const rk hfluxFactor = D(C(1.0), M(rhoSw, C(3.996e3)));
        evaporationFlux[iCell] = M(rhoSw, evapRate);
        seaIceSalinityFlux[iCell] = D(M(evapRate, topSal), C(1.0));
        seaIceHeatFlux[iCell] = D(M(evapRate, topTemp), hfluxFactor);
    } else {
        evaporationFlux[iCell] = C(0.0);
        seaIceSalinityFlux[iCell] = C(0.0);
        seaIceHeatFlux[iCell] = C(0.0);
    }
}

// t(index, :, :) = value over n = (nCells+1)*nVertLevels columns of nTracers
extern "C" __global__ void ocn_init_set_tracer_v842(rk *t, long n, int nTracers, int index, rk value)
{
    const long j = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (j < n) t[j * nTracers + index - 1] = value;
}
