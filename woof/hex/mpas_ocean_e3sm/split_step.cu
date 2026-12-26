// E3SM v3.2.0 MPAS-Ocean: the split-explicit step's own loops (the pieces it
// calls are their own units).
//
// A modified derivative of E3SM v3.2.0 (E3SM-Project/E3SM,
// 648b167b7f95267a159a9fdee25faf604c2bfc4f), transcribed from
//   components/mpas-ocean/src/mode_forward/mpas_ocn_time_integration_split.F
//     (ocn_time_integrator_split: the preparation, stage 1's baroclinic
//     iterations, stage 3's updates, the surface fields)
//   components/mpas-ocean/src/mode_forward/mpas_ocn_time_integration_split_ab2.F
//     (ocn_time_integrator_split_ab2 and its init: the AB2 baroclinic
//     iterations, bottomDepthEdge, the last iteration's recomputed thickness)
//   components/mpas-ocean/src/shared/mpas_ocn_diagnostics.F (ocn_fuperp)
//   components/mpas-ocean/src/shared/mpas_ocn_tendency.F (ocn_tend_vel's wetting factor)
//   components/mpas-ocean/src/shared/mpas_ocn_vmix.F (ocn_vel_vmix_tend_implicit and its
//     constant_and_rayleigh, loglaw, spatially-variable and mannings forms)
//   components/mpas-ocean/src/shared/mpas_ocn_vel_pressure_grad.F ('ssh_gradient', 'constant_forced')
//   components/mpas-ocean/src/shared/mpas_ocn_vel_forcing_explicit_bottom_drag.F
//   components/mpas-ocean/src/shared/mpas_ocn_time_average_coupled.F
//     (ocn_time_average_coupled_accumulate)
//   components/mpas-ocean/src/shared/mpas_ocn_gm.F, mpas_ocn_submesoscale_eddies.F
//     (ocn_GM_add_to_transport_vel, ocn_MLE_add_to_transport_vel)
// E3SM: Copyright 2024, UChicago Argonne, LLC, BSD-3-Clause, the terms in
// licenses/LICENSE-E3SM-BSD-3-Clause.txt; MPAS-Ocean:
// Copyright (c) 2013-2019, Los Alamos National Security, LLC (LANS) and the
// University Corporation for Atmospheric Research (UCAR); BSD-3-Clause, the
// terms in licenses/LICENSE-MPAS-BSD-3-Clause.txt. This is not the version
// available from LANS and UCAR.
//
// RKIND 8 only (E3SM's ocean is double precision). Every operation is an
// explicit round-to-nearest intrinsic in the Fortran's evaluation order
// (gfortran -O0 -ffp-contract=off); Fortran MAX(a, b) is b when b > a, else a,
// MIN(a, b) b when b < a, else a; x**2 is x*x and x**y (real y) glibc's pow.
// The unit is prepended with the binary64 libm (glibc_flt64.cuh: Arm
// optimized-routines' exp, log and pow, the algorithms glibc carries; MIT)
// and cos/sin: glibc 2.39's behind the opt-in WOOF_GLIBC239_TRIG64 (exact
// mode), else the correctly rounded ones. eddy.cu (the GM and submesoscale
// eddies) is appended.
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
__device__ __forceinline__ rk e3_min(rk a, rk b) { return b < a ? b : a; }
// stage 2's uTemp: (btr + bcl) + the GM bolus velocity (with GM) + the
// mixed-layer eddy velocity (with the submesoscale eddies)
__device__ __forceinline__ rk e3_utemp(rk btr, rk bcl, const rk *gm, const rk *mle, int i, int useGM, int useMLE)
{
    rk u = A(btr, bcl);
    if (useGM) u = A(u, gm[i]);
    if (useMLE) u = A(u, mle[i]);
    return u;
}
#ifdef WOOF_GLIBC239_TRIG64
#define E3_COS(x) g239::g239_cos(x)
#define E3_SIN(x) g239::g239_sin(x)
#else
#define E3_COS(x) uw_cos(x)
#define E3_SIN(x) wcr_sin(x)
#endif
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

// ocn_vel_pressure_grad_tend 'ssh_gradient' (not LTS), edges 1..nEdgesOwned,
// levels minLevelEdgeBot..maxLevelEdgeTop: tend - mask*(1/dcEdge)*(gravity*
// (ssh2 - ssh1) + (1/rho_sw)*(surfacePressure2 - surfacePressure1))
extern "C" __global__ void ocn_pgrad_ssh_gradient_e3sm(
    rk *tend, const rk *ssh, const rk *surfacePressure, const int *edgeMask, const int *cellsOnEdge,
    const rk *dcEdge, const int *minLevelEdgeBot, const int *maxLevelEdgeTop, int nEdges, int nl, rk gravity,
    rk density0Inv)
{
    const int e = e3_thread();
    if (e >= nEdges) return;
    const int c1 = cellsOnEdge[2 * e] - 1, c2 = cellsOnEdge[2 * e + 1] - 1;
    const rk inv = D(1.0, dcEdge[e]);
    const rk grad = A(M(gravity, S(ssh[c2], ssh[c1])), M(density0Inv, S(surfacePressure[c2], surfacePressure[c1])));
    for (int k = minLevelEdgeBot[e] - 1; k <= maxLevelEdgeTop[e] - 1; ++k)
        tend[e * nl + k] = S(tend[e * nl + k], M(M((rk)edgeMask[e * nl + k], inv), grad));
}

// 'constant_forced', edges 1..nEdgesOwned: pGrad = zonal*cos(angleEdge) +
// meridional*sin(angleEdge); tend - gravity*mask*pGrad
extern "C" __global__ void ocn_pgrad_constant_forced_e3sm(
    rk *tend, const rk *angleEdge, const int *edgeMask, const int *minLevelEdgeBot, const int *maxLevelEdgeTop,
    int nEdges, int nl, rk gravity, rk zonal, rk meridional)
{
    const int e = e3_thread();
    if (e >= nEdges) return;
    const rk pGrad = A(M(zonal, E3_COS(angleEdge[e])), M(meridional, E3_SIN(angleEdge[e])));
    for (int k = minLevelEdgeBot[e] - 1; k <= maxLevelEdgeTop[e] - 1; ++k)
        tend[e * nl + k] = S(tend[e * nl + k], M(M(gravity, (rk)edgeMask[e * nl + k]), pGrad));
}

// ocn_vel_forcing_explicit_bottom_drag_tend, edges 1..nEdgesOwned, the
// bottom level k = maxLevelEdgeTop when k > 0
extern "C" __global__ void ocn_vel_explicit_bottom_drag_e3sm(
    rk *tend, const rk *normalVelocity, const rk *kineticEnergyCell, const rk *layerThickEdgeDrag,
    const int *cellsOnEdge, const int *maxLevelEdgeTop, int nEdges, int nl, rk dragCoeff)
{
    const int e = e3_thread();
    if (e >= nEdges) return;
    const int k = maxLevelEdgeTop[e] - 1;
    if (k < 0) return;
    const int c1 = cellsOnEdge[2 * e] - 1, c2 = cellsOnEdge[2 * e + 1] - 1;
    const int i = e * nl + k;
    const rk ke = __dsqrt_rn(A(kineticEnergyCell[c1 * nl + k], kineticEnergyCell[c2 * nl + k]));
    tend[i] = S(tend[i], D(M(M(dragCoeff, ke), normalVelocity[i]), layerThickEdgeDrag[i]));
}

// ocn_vel_vmix_tend_implicit_spatially_variable_mannings' vegetation
// roughness, cells 1..nCellsOwned: a cell whose density*height*diameter is 0
// leaves the vegetation mask; a vegetated cell's Manning n is the larger of
// the bed's and the canopy's (von Karman 0.4)
extern "C" __global__ void ocn_vmix_vegetation_manning_e3sm(
    rk *vegetationManning, int *vegetationMask, const rk *bottomDrag, const rk *vegetationHeight,
    const rk *vegetationDiameter, const rk *vegetationDensity, const rk *bottomDepth, const rk *ssh, int nCells,
    rk gravity, rk dragCoefficient)
{
    const int c = e3_thread();
    if (c >= nCells) return;
    const rk vk = 0.4;
    if (M(M(vegetationDensity[c], vegetationHeight[c]), vegetationDiameter[c]) == 0.0) vegetationMask[c] = 0;
    if (vegetationMask[c] != 1) {
        vegetationManning[c] = bottomDrag[c];
        return;
    }
    const rk n = bottomDrag[c];
    const rk total = A(bottomDepth[c], ssh[c]);
    const rk oldCd = M(M(gravity, M(n, n)), glibc_pow(total, -1.0 / 3.0));
    rk inund = e3_min(vegetationHeight[c], total);
    inund = e3_max(inund, (rk)1e-6f);   // 1e-6 is a default-real literal
    const rk lambda = M(vegetationDiameter[c], vegetationDensity[c]);
    const rk alpha = glibc_pow(D(M(dragCoefficient, lambda), M(M(4.0, M(vk, vk)), M(inund, inund))), 1.0 / 3.0);
    const rk ai = M(alpha, inund);
    const rk e1 = S(1.0, glibc_exp(-ai));
    const rk beta = D(M(M(M(0.5, alpha), inund), S(1.0, glibc_exp(-M(M(2.0, alpha), inund)))), M(e1, e1));
    const rk cff1 = M(glibc_pow(total, 2.0 / 3.0),
                      __dsqrt_rn(D(A(M(M(M(M(0.5, beta), lambda), dragCoefficient), inund), oldCd), M(gravity, total))));
    const rk cff2 = D(M(ai, ai), e1);
    const rk cff3 = D(e1, M(M(M(alpha, alpha), inund), total));
    const rk cff4 = S(glibc_log(D(total, inund)), M(S(1.0, D(inund, total)), S(1.0, D(1.0, ai))));
    vegetationManning[c] = e3_max(n, D(cff1, M(cff2, A(cff3, cff4))));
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

// the transport velocity, edges 1..nEdges: barotropic plus baroclinic (plus
// the GM bolus and mixed-layer eddy velocities when on) on every level, corrected by the gap between the barotropic thickness flux
// and the column's (the edge thickness upwind on uTemp first, for flux type
// 3), masked
extern "C" __global__ void ocn_btr_transport_e3sm(
    rk *transport, rk *layerThickEdgeFlux, const rk *btrNew, const rk *bclNew, const rk *btrFlux,
    const rk *hCur, const int *edgeMask, const int *cellsOnEdge, const int *minLevelEdgeBot,
    const int *maxLevelEdgeTop, int nEdges, int nl, int upwind, rk useCorrection, const rk *gmBolus,
    int useGM, const rk *mleVelocity, int useMLE)
{
    const int e = e3_thread();
    if (e >= nEdges) return;
    const int b = e * nl, lo = minLevelEdgeBot[e] - 1, top = maxLevelEdgeTop[e];
    // uTemp and the transport: btr + bcl, then ocn_GM_add_to_transport_vel's
    // bolus and ocn_MLE_add_to_transport_vel's mixed-layer eddy velocity
#define E3_UTEMP(k) e3_utemp(btrNew[e], bclNew[b + (k)], gmBolus, mleVelocity, b + (k), useGM, useMLE)
    for (int k = 0; k < nl; ++k) transport[b + k] = E3_UTEMP(k);
    if (upwind) {
        const int c1 = cellsOnEdge[e * 2] - 1, c2 = cellsOnEdge[e * 2 + 1] - 1;
        for (int k = 0; k < nl; ++k) layerThickEdgeFlux[b + k] = -1.0e34;
        for (int k = lo; k < top; ++k) {
            const rk ut = E3_UTEMP(k);
            const rk h1 = hCur[c1 * nl + k], h2 = hCur[c2 * nl + k];
            layerThickEdgeFlux[b + k] = ut > 0.0 ? h1 : (ut < 0.0 ? h2 : e3_max(h1, h2));
        }
    }
    rk sum = M(layerThickEdgeFlux[b + lo], E3_UTEMP(lo));
    rk thick = layerThickEdgeFlux[b + lo];
    for (int k = lo + 1; k < top; ++k) {
        sum = A(sum, M(layerThickEdgeFlux[b + k], E3_UTEMP(k)));
        thick = A(thick, layerThickEdgeFlux[b + k]);
    }
#undef E3_UTEMP
    const rk corr = M(useCorrection, D(S(btrFlux[e], sum), thick));
    for (int k = 0; k < nl; ++k) transport[b + k] = M((rk)edgeMask[b + k], A(transport[b + k], corr));
}

// ocn_vmix_implicit's momentum solve, edges 1..nEdgesOwned, by dragType:
//  0 'constant' (and 'explicit' mode, coefficient 0): the bottom drag
//    Cd*sqrt(KE1 + KE2)/hDrag in the bottom row, the top drag
//    topCoef*landIceEdgeFraction*sqrt(KE)/hMean in the top row (the lane
//    carries no land ice: the fraction is 0, as E3SM's array holds without
//    land-ice pressure);
//  3 'spatially-variable': Cd = (bottomDrag1 + bottomDrag2)/2;
//  4 'mannings': Cd = gravity*((n1 + n2)/2)**2 * H**(-1/3), H the column
//    thickness at the edge (centred, or the harmonic mean when
//    thickDragHarmonic), n the vegetation's Manning n when useVegetation;
//  1 'constant_and_rayleigh': Rayleigh damping coef/((1 - depthVar) +
//    depthVar*sum(hDrag)) in every row and the bottom damping in the last;
//  2 'loglaw': Cd(k) = min(CdMax, max(CdMin, 0.16/log(1 + zEdge/z0)**2)) from
//    the bottom up to the first level above zDragMax, the viscosity raised to
//    sqrt(Cd*KE)*0.4*(zEdge + z0) (zEdge left at the last level the loop
//    reached, as the Fortran's loop variable is), the drag in every row.
// work holds 4*nl per edge (bTemp, C, rTemp, CdTemp).
extern "C" __global__ void ocn_vmix_vel_implicit_e3sm(
    rk *normalVelocity, rk *work, const rk *layerThickEdgeMean, const rk *layerThickEdgeDrag,
    rk *vertViscTopOfEdge, const rk *kineticEnergyCell, const int *cellsOnEdge, const int *minLevelEdgeBot,
    const int *maxLevelEdgeTop, int nEdges, int nl, rk dt, int dragType, rk bottomDragCoef, rk topDragCoef,
    const rk *bottomDrag, const rk *vegetationManning, const rk *ssh, const rk *bottomDepth, const rk *zMid,
    int thickDragHarmonic, int useVegetation, rk gravity, rk rayleighCoef, rk rayleighBottomCoef,
    rk rayleighDepthVariable, rk cdMin, rk cdMax, rk zDragMax, rk roughness, const rk *landIceFraction,
    int withLandIce)
{
    const int iEdge = blockIdx.x * blockDim.x + threadIdx.x;
    if (iEdge >= nEdges) return;
    const int N = maxLevelEdgeTop[iEdge] - 1, Ns = minLevelEdgeBot[iEdge] - 1;   // 0-based
    if (N < 0) return;
    rk *bT = work + (size_t)iEdge * 4 * nl, *Cc = bT + nl, *rT = Cc + nl, *Cd = rT + nl;
    rk *u = normalVelocity + iEdge * nl;
    const rk *hM = layerThickEdgeMean + iEdge * nl, *hD = layerThickEdgeDrag + iEdge * nl;
    rk *visc = vertViscTopOfEdge + iEdge * (nl + 1);
    const int cell1 = cellsOnEdge[2 * iEdge] - 1, cell2 = cellsOnEdge[2 * iEdge + 1] - 1;
    const rk ke = __dsqrt_rn(A(kineticEnergyCell[cell1 * nl + N], kineticEnergyCell[cell2 * nl + N]));
    if (dragType == 1) {
        // constant_and_rayleigh
        rk total = 0.0;
        for (int k = Ns; k <= N; ++k) total = A(total, hD[k]);
        const rk depth = A(S(1.0, rayleighDepthVariable), M(rayleighDepthVariable, total));
        if (N == Ns) {
            u[N] = D(u[N], A(A(1.0, D(M(M(dt, bottomDragCoef), ke), hD[N])),
                             M(dt, A(rayleighBottomCoef, D(rayleighCoef, depth)))));
            return;
        }
        Cc[Ns] = D(D(M(M(-2.0, dt), visc[Ns + 1]), A(hM[Ns], hM[Ns + 1])), hM[Ns]);
        bT[Ns] = A(S(1.0, Cc[Ns]), D(M(dt, rayleighCoef), depth));
        rT[Ns] = u[Ns];
        for (int k = Ns + 1; k <= N - 1; ++k) {
            const rk Ak = D(D(M(M(-2.0, dt), visc[k]), A(hM[k - 1], hM[k])), hM[k]);
            const rk m = D(Ak, bT[k - 1]);
            Cc[k] = D(D(M(M(-2.0, dt), visc[k + 1]), A(hM[k], hM[k + 1])), hM[k]);
            bT[k] = S(A(S(S(1.0, Ak), Cc[k]), M(dt, D(rayleighCoef, depth))), M(m, Cc[k - 1]));
            rT[k] = S(u[k], M(m, rT[k - 1]));
        }
        const rk An = D(D(M(M(-2.0, dt), visc[N]), A(hM[N - 1], hM[N])), hM[N]);
        const rk m = D(An, bT[N - 1]);
        u[N] = D(S(u[N], M(m, rT[N - 1])),
                 S(A(A(S(1.0, An), D(M(M(dt, bottomDragCoef), ke), hD[N])),
                     M(dt, A(rayleighBottomCoef, D(rayleighCoef, depth)))), M(m, Cc[N - 1])));
    } else if (dragType == 2) {
        // loglaw
        for (int k = 0; k < nl; ++k) Cd[k] = 0.0;
        rk zEdge = 0.0;
        for (int k = N; k >= Ns; --k) {
            zEdge = M(0.5, A(A(A(bottomDepth[cell1], bottomDepth[cell2]), zMid[cell1 * nl + k]), zMid[cell2 * nl + k]));
            if (k < N && zEdge > zDragMax) break;
            const rk lg = glibc_log(A(1.0, D(zEdge, roughness)));
            Cd[k] = e3_min(cdMax, e3_max(cdMin, D(0.16, M(lg, lg))));
        }
        if (N == Ns) {
            u[N] = D(u[N], A(1.0, D(M(M(dt, Cd[N]), ke), hD[N])));
            return;
        }
        for (int k = Ns + 1; k <= N; ++k) {
            const rk keTop = M(0.5, A(A(A(kineticEnergyCell[cell1 * nl + k], kineticEnergyCell[cell2 * nl + k]),
                                        kineticEnergyCell[cell1 * nl + k - 1]), kineticEnergyCell[cell2 * nl + k - 1]));
            visc[k] = e3_max(visc[k], M(M(__dsqrt_rn(M(Cd[k], keTop)), 0.4), A(zEdge, roughness)));
        }
        const rk keS = __dsqrt_rn(A(kineticEnergyCell[cell1 * nl + Ns], kineticEnergyCell[cell2 * nl + Ns]));
        Cc[Ns] = D(D(M(M(-2.0, dt), visc[Ns + 1]), A(hM[Ns], hM[Ns + 1])), hM[Ns]);
        bT[Ns] = A(S(1.0, Cc[Ns]), D(M(M(dt, Cd[Ns]), keS), hM[Ns]));
        rT[Ns] = u[Ns];
        for (int k = Ns + 1; k <= N - 1; ++k) {
            const rk Ak = D(D(M(M(-2.0, dt), visc[k]), A(hM[k - 1], hM[k])), hM[k]);
            const rk m = D(Ak, bT[k - 1]);
            Cc[k] = D(D(M(M(-2.0, dt), visc[k + 1]), A(hM[k], hM[k + 1])), hM[k]);
            const rk keK = __dsqrt_rn(A(kineticEnergyCell[cell1 * nl + k], kineticEnergyCell[cell2 * nl + k]));
            bT[k] = A(S(S(S(1.0, Ak), Cc[k]), M(m, Cc[k - 1])), D(M(M(dt, Cd[k]), keK), hM[k]));
            rT[k] = S(u[k], M(m, rT[k - 1]));
        }
        const rk An = D(D(M(M(-2.0, dt), visc[N]), A(hM[N - 1], hM[N])), hM[N]);
        const rk m = D(An, bT[N - 1]);
        u[N] = D(S(u[N], M(m, rT[N - 1])), S(A(S(1.0, An), D(M(M(dt, Cd[N]), ke), hD[N])), M(m, Cc[N - 1])));
    } else {
        // constant, spatially-variable, mannings: one bottom coefficient per edge
        rk cd = bottomDragCoef;
        if (dragType == 3) {
            cd = M(0.5, A(bottomDrag[cell1], bottomDrag[cell2]));
        } else if (dragType == 4) {
            const rk h1 = A(ssh[cell1], bottomDepth[cell1]), h2 = A(ssh[cell2], bottomDepth[cell2]);
            const rk sum = A(A(A(ssh[cell1], ssh[cell2]), bottomDepth[cell1]), bottomDepth[cell2]);
            const rk column = thickDragHarmonic ? D(M(M(2.0, h1), h2), sum) : M(0.5, sum);
            const rk *n = useVegetation ? vegetationManning : bottomDrag;
            const rk nEdge = M(0.5, A(n[cell1], n[cell2]));
            cd = M(M(gravity, M(nEdge, nEdge)), glibc_pow(column, -1.0 / 3.0));
        }
        const rk iceEdge = withLandIce ? M(0.5, A(landIceFraction[cell1], landIceFraction[cell2])) : 0.0;
        if (N == Ns) {
            // 1 + dt*(topCoef*iceEdge + Cd)*sqrt(..)/hDrag ('constant'); dt*Cd otherwise, the same words
            u[N] = D(u[N], A(1.0, D(M(M(dt, A(M(topDragCoef, iceEdge), cd)), ke), hD[N])));
            return;
        }
        Cc[Ns] = D(D(M(M(-2.0, dt), visc[Ns + 1]), A(hM[Ns], hM[Ns + 1])), hM[Ns]);
        // + dt*topCoef*landIceEdgeFraction*sqrt(KE at Nsurf)/hMean ('constant'; the coefficient is 0 for the others)
        const rk keS = __dsqrt_rn(A(kineticEnergyCell[cell1 * nl + Ns], kineticEnergyCell[cell2 * nl + Ns]));
        bT[Ns] = A(S(1.0, Cc[Ns]), D(M(M(M(dt, topDragCoef), iceEdge), keS), hM[Ns]));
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
        u[N] = D(S(u[N], M(m, rT[N - 1])), S(A(S(1.0, An), D(M(M(dt, cd), ke), hD[N])), M(m, Cc[N - 1])));
    }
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

// ---- split_explicit_ab2 (mpas_ocn_time_integration_split_ab2.F) ----

// one baroclinic iteration, edges 1..nEdgesOwned, a thread per edge (the
// Fortran's two edge loops fused: neither reads another edge's words). The
// predicted baroclinic velocity by branch: 0 the first step of a cold start
// (forward Euler, as split_explicit; iteration 1 records the old tendency and
// Coriolis term), 1 AB2's first iteration (1.5 of the new terms less 0.5 of
// the old; the Coriolis term recorded), 2 AB2's later iterations (the
// Coriolis term forward, the old tendency recorded). Then the
// thickness-weighted mean as the barotropic forcing and the new baroclinic
// velocity the average of old and predicted, as split_explicit.
extern "C" __global__ void ocn_ab2_bcl_e3sm(
    rk *bclNew, rk *forcing, rk *uTemp, rk *tendOld, rk *corOld, const rk *bclCur, const rk *tend, const rk *uNew,
    const rk *sshNew, const rk *layerThickEdgeFlux, const rk *dcEdge, const int *cellsOnEdge,
    const int *minLevelEdgeBot, const int *maxLevelEdgeTop, int nEdges, int nl, rk splitFact, rk dt, rk gravity,
    int branch, int first)
{
    const int e = e3_thread();
    if (e >= nEdges) return;
    const int cell1 = cellsOnEdge[e * 2] - 1, cell2 = cellsOnEdge[e * 2 + 1] - 1;
    rk *ut = uTemp + (size_t)e * nl;
    const int b = e * nl, lo = minLevelEdgeBot[e] - 1, top = maxLevelEdgeTop[e];
    for (int k = 0; k < nl; ++k) ut[k] = 0.0;
    const rk sshGrad = D(M(M(splitFact, gravity), S(sshNew[cell2], sshNew[cell1])), dcEdge[e]);
    const rk dt15 = M(1.5, dt), dt05 = M(0.5, dt);
    if (branch == 0) {
        for (int k = lo; k < top; ++k)
            ut[k] = A(bclCur[b + k], M(dt, A(A(tend[b + k], uNew[b + k]), sshGrad)));
        if (first)
            for (int k = lo; k < top; ++k) {
                tendOld[b + k] = A(tend[b + k], sshGrad);
                corOld[b + k] = uNew[b + k];
            }
    } else if (branch == 1) {
        for (int k = lo; k < top; ++k)
            ut[k] = S(A(bclCur[b + k], M(dt15, A(A(tend[b + k], uNew[b + k]), sshGrad))),
                      M(dt05, A(tendOld[b + k], corOld[b + k])));
        for (int k = lo; k < top; ++k) corOld[b + k] = uNew[b + k];
    } else {
        for (int k = lo; k < top; ++k)
            ut[k] = A(S(A(bclCur[b + k], M(dt15, A(tend[b + k], sshGrad))), M(dt05, tendOld[b + k])),
                      M(dt, uNew[b + k]));
        for (int k = lo; k < top; ++k) tendOld[b + k] = A(tend[b + k], sshGrad);
    }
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

// bottomDepthEdge, edges 1..nEdgesHalo(config_num_halos+1): the column's
// layerThickEdgeFlux (minLevelEdgeBot..maxLevelEdgeTop) less the mean SSH
extern "C" __global__ void ocn_ab2_bottom_depth_edge_e3sm(
    rk *bottomDepthEdge, const rk *layerThickEdgeFlux, const rk *sshNew, const int *cellsOnEdge,
    const int *minLevelEdgeBot, const int *maxLevelEdgeTop, int nEdges, int nl)
{
    const int e = e3_thread();
    if (e >= nEdges) return;
    const int b = e * nl, lo = minLevelEdgeBot[e] - 1;
    rk s = layerThickEdgeFlux[b + lo];
    for (int k = lo + 1; k < maxLevelEdgeTop[e]; ++k) s = A(s, layerThickEdgeFlux[b + k]);
    bottomDepthEdge[e] = S(s, M(0.5, A(sshNew[cellsOnEdge[e * 2] - 1], sshNew[cellsOnEdge[e * 2 + 1] - 1])));
}

// the last iteration after the first step, edges 1..nEdgesAll: the edge
// thickness the mean of the cells' new and current thicknesses (-1e34 off
// the edge's levels)
extern "C" __global__ void ocn_ab2_thick_edge_e3sm(
    rk *layerThickEdgeFlux, const rk *hNew, const rk *hCur, const int *cellsOnEdge, const int *minLevelEdgeBot,
    const int *maxLevelEdgeTop, int nEdges, int nl)
{
    const int e = e3_thread();
    if (e >= nEdges) return;
    const int b = e * nl, c1 = cellsOnEdge[e * 2] - 1, c2 = cellsOnEdge[e * 2 + 1] - 1;
    for (int k = 0; k < nl; ++k) layerThickEdgeFlux[b + k] = -1.0e34;
    for (int k = minLevelEdgeBot[e] - 1; k < maxLevelEdgeTop[e]; ++k)
        layerThickEdgeFlux[b + k] = A(M(0.25, A(hNew[c1 * nl + k], hNew[c2 * nl + k])),
                                      M(0.25, A(hCur[c1 * nl + k], hCur[c2 * nl + k])));
}

// the last iteration after the first step, cells 1..nCellsAll: zMid and zTop
// on the mean of the new and current thicknesses, from the bottom up
// (maxLevelCell..nVertLevels from the bottom depth, then up to minLevelCell)
extern "C" __global__ void ocn_ab2_z_e3sm(
    rk *zMid, rk *zTop, const rk *hNew, const rk *hCur, const rk *bottomDepth, const int *minLevelCell,
    const int *maxLevelCell, int nCells, int nl)
{
    const int c = e3_thread();
    if (c >= nCells) return;
    const int b = c * nl, kb = maxLevelCell[c] - 1;
    const rk nbd = -bottomDepth[c];
    const rk mid = A(nbd, M(0.5, M(0.5, A(hNew[b + kb], hCur[b + kb]))));
    const rk top = A(nbd, M(0.5, A(hNew[b + kb], hCur[b + kb])));
    for (int k = kb; k < nl; ++k) {
        zMid[b + k] = mid;
        zTop[b + k] = top;
    }
    for (int k = kb - 1; k >= minLevelCell[c] - 1; --k) {
        zMid[b + k] = A(A(zMid[b + k + 1], M(0.25, A(hNew[b + k + 1], hNew[b + k]))),
                        M(0.25, A(hCur[b + k + 1], hCur[b + k])));
        zTop[b + k] = A(zTop[b + k + 1], M(0.5, A(hNew[b + k], hCur[b + k])));
    }
}

// ocn_time_integration_split_ab2_init on a restart, edges 1..nEdges: the
// velocity zero above minLevelEdgeBot and below maxLevelEdgeTop
extern "C" __global__ void ocn_ab2_init_restart_e3sm(
    rk *u, const int *minLevelEdgeBot, const int *maxLevelEdgeTop, int nEdges, int nl)
{
    E3_LANE(nEdges, nl, e, k);
    if (k < minLevelEdgeBot[e] - 1 || k >= maxLevelEdgeTop[e]) u[e * nl + k] = 0.0;
}

// ocn_time_integration_split_ab2_init on a cold start with
// config_filter_btr_mode, cells 1..nCells: the top layer's thickness the
// reference bottom depth of its level
extern "C" __global__ void ocn_ab2_init_filter_thickness_e3sm(
    rk *h, const rk *refBottomDepth, const int *minLevelCell, int nCells, int nl)
{
    const int c = e3_thread();
    if (c >= nCells) return;
    h[c * nl + minLevelCell[c] - 1] = refBottomDepth[minLevelCell[c] - 1];
}

// ocn_time_integration_split_ab2_init on a cold start, edges 1..nEdges: the
// barotropic velocity the thickness-weighted mean (the first term on the
// cells' minLevelCell thicknesses, as the Fortran forms it), the baroclinic
// velocity the rest; both zero below maxLevelEdgeTop
extern "C" __global__ void ocn_ab2_init_cold_e3sm(
    rk *btr, rk *bcl, rk *u, const rk *h, const int *cellsOnEdge, const int *minLevelCell,
    const int *minLevelEdgeBot, const int *maxLevelEdgeTop, int nEdges, int nl)
{
    const int e = e3_thread();
    if (e >= nEdges) return;
    const int c1 = cellsOnEdge[e * 2] - 1, c2 = cellsOnEdge[e * 2 + 1] - 1;
    const int b = e * nl, lo = minLevelEdgeBot[e] - 1, kmax = maxLevelEdgeTop[e];
    const rk h1 = M(0.5, A(h[c1 * nl + minLevelCell[c1] - 1], h[c2 * nl + minLevelCell[c2] - 1]));
    rk sum = M(h1, u[b + lo]);
    rk thick = h1;
    for (int k = lo + 1; k < kmax; ++k) {
        const rk he = M(0.5, A(h[c1 * nl + k], h[c2 * nl + k]));
        sum = A(sum, M(he, u[b + k]));
        thick = A(thick, he);
    }
    const rk v = D(sum, thick);
    btr[e] = v;
    for (int k = lo; k < kmax; ++k) bcl[b + k] = S(u[b + k], v);
    for (int k = kmax; k < nl; ++k) {
        bcl[b + k] = 0.0;
        u[b + k] = 0.0;
    }
}

// ---- the split-implicit step (mpas_ocn_time_integration_si.F, plan E4b) ----
// Stage 2 solves the barotropic SSH with E3SM's s-step CG ('scg') or
// s-step BiCGStab ('sbicg') on vectors 1..nPrecVec (the owned cells); the
// SIcst scalars live in cst (SI_* below), updated by one thread, so the
// iteration's algebra and its x**2.0 (glibc's pow) run on the device. The
// reductions are, in exact mode, one thread's sum in the oracle's order: a
// serial sum over 1..nCellsOwned (the one-rank MPI_Allreduce), or with
// partition match mpas_global_sum_nfld's Knuth double-double accumulation
// (its high word). In fast/corrected mode (user decision 2026-12-17) they are
// parallel block sums (ocn_si_dot_par_e3sm) and the loop test runs on the
// device (si_running), so the host reads the residual only every few
// iterations; an iteration after convergence changes nothing.
#define SI_ALPHA0 0
#define SI_ALPHA1 1
#define SI_BETA0 2
#define SI_BETA1 3
#define SI_GAMMA0 4
#define SI_GAMMA1 5
#define SI_OMEGA0 6
#define SI_RHO0 7
#define SI_RHO1 8
#define SI_RESID 9
#define SI_G 10  // the reduction's results, SI_G + field
// the parallel route's convergence state (fast/corrected mode): the solve's
// tolerance, its iteration count, and whether this iteration ran (its tail
// reads it; the scalar kernel sets it)
#define SI_TOL 20
#define SI_ITER 21
#define SI_ACTIVE 22

// ocn_time_integration_si_init's scalars, one thread: out = [area_mean,
// mean_num_cells, tolerance_outer, tolerance_inner, dt_si, R1_alpha1s_g_dts,
// R1_alpha1s_g_dt, R1_alpha1_g, alpha1, alpha2]
extern "C" __global__ void ocn_si_init_scalars_e3sm(
    rk *out, const rk *areaCell, int nCells, rk dt, rk gravity, int nLargeDiv, rk tolInnerFactor)
{
    if (e3_thread() != 0) return;
    const rk total = (rk)nCells;
    rk areaSum = 0.0;
    for (int c = 0; c < nCells; ++c) areaSum = A(areaSum, glibc_pow(areaCell[c], 2.0));
    const rk areaMean = __dsqrt_rn(D(areaSum, total));
    const rk alpha1 = 0.5, alpha2 = S(1.0, alpha1);
    const rk dtSi = nLargeDiv > 0 ? D(dt, (rk)nLargeDiv) : dt;
    out[0] = areaMean;
    out[1] = D(total, (rk)1);  // total_num_cells/ncpus on one rank
    out[2] = M(0.01, areaMean);
    out[3] = M(tolInnerFactor, areaMean);
    out[4] = dtSi;
    out[5] = D(1.0, M(M(glibc_pow(alpha1, 2.0), gravity), glibc_pow(dtSi, 2.0)));
    out[6] = D(1.0, M(M(glibc_pow(alpha1, 2.0), gravity), dtSi));
    out[7] = D(1.0, M(gravity, alpha1));
    out[8] = alpha1;
    out[9] = alpha2;
}

// ocn_time_integration_si_init, cells 1..nCellsOwned: zTop from the bottom
// up on the thickness, and ssh (time level 2) its top
extern "C" __global__ void ocn_si_init_ztop_e3sm(
    rk *zTop, rk *ssh, const rk *h, const rk *bottomDepth, const int *minLevelCell, const int *maxLevelCell,
    int nCells, int nl)
{
    const int c = e3_thread();
    if (c >= nCells) return;
    const int b = c * nl, kb = maxLevelCell[c] - 1;
    const rk top = A(-bottomDepth[c], h[b + kb]);
    for (int k = kb; k < nl; ++k) zTop[b + k] = top;
    for (int k = kb - 1; k >= minLevelCell[c] - 1; --k) zTop[b + k] = A(zTop[b + k + 1], h[b + k]);
    ssh[c] = zTop[b + minLevelCell[c] - 1];
}

// the Jacobi preconditioner, cells 1..nPrecVec: the reciprocal of the
// diagonal, sum(+-edgeSign*dvEdge*min(bottomDepth)/dcEdge) - 4/(g*dt**2)*area
extern "C" __global__ void ocn_si_prec_jacobi_e3sm(
    rk *prec, const rk *bottomDepth, const rk *dvEdge, const rk *dcEdge, const rk *areaCell,
    const int *nEdgesOnCell, const int *edgesOnCell, const int *edgeSignOnCell, const int *cellsOnEdge,
    int nPrecVec, int me, rk gravity, rk dt)
{
    const int c = e3_thread();
    if (c >= nPrecVec) return;
    rk p = 0.0;
    for (int i = 0; i < nEdgesOnCell[c]; ++i) {
        const int e = edgesOnCell[c * me + i] - 1;
        const int c1 = cellsOnEdge[e * 2] - 1, c2 = cellsOnEdge[e * 2 + 1] - 1;
        const rk thick = e3_min(bottomDepth[c1], bottomDepth[c2]);
        const rk flux = D(M(M((rk)edgeSignOnCell[c * me + i], dvEdge[e]), thick), dcEdge[e]);
        if (c1 == c) p = A(p, flux);
        else if (c2 == c) p = S(p, flux);
    }
    const rk temp = S(p, M(D(4.0, M(gravity, glibc_pow(dt, 2.0))), areaCell[c]));
    prec[c] = D(1.0, temp);
}

// stage 2.1's Coriolis term, edges 1..nEdges: on a (half = 0), or on the
// mean of a and b (half = 1, stages 2.4 and 2.7)
extern "C" __global__ void ocn_si_coriolis_e3sm(
    rk *cor, const rk *a, const rk *b, const int *nEdgesOnEdge, const int *edgesOnEdge, const rk *weightsOnEdge,
    const rk *fEdge, int nEdges, int me2, int half)
{
    const int e = e3_thread();
    if (e >= nEdges) return;
    rk t = 0.0;
    for (int i = 0; i < nEdgesOnEdge[e]; ++i) {
        const int eoe = edgesOnEdge[e * me2 + i] - 1;
        const rk w = weightsOnEdge[e * me2 + i];
        t = half ? A(t, M(M(M(w, 0.5), A(a[eoe], b[eoe])), fEdge[eoe])) : A(t, M(M(w, a[eoe]), fEdge[eoe]));
    }
    cor[e] = t;
}

// stage 2.1 on the second iteration or a later large iteration, cells
// 1..nCellsAll: the subcycle's SSH half-way back to the current
extern "C" __global__ void ocn_si_halve_ssh_e3sm(rk *sshSubNew, rk *sshSubCur, const rk *sshCur, int nCells)
{
    const int c = e3_thread();
    if (c >= nCells) return;
    const rk s = M(0.5, A(sshSubNew[c], sshCur[c]));
    sshSubNew[c] = s;
    sshSubCur[c] = s;
}

// stages 2.2 (lagged = 0) and 2.5 (lagged = 1), cells 1..nPrecVec: the
// initial residual r0 (and r00 = r0, s0 = z0 = 0)
extern "C" __global__ void ocn_si_residual_e3sm(
    rk *r0, rk *r00, rk *s0, rk *z0, const rk *sshCur, const rk *sshLag, const rk *btrCur, const rk *cor,
    const rk *forcing, const rk *bottomDepthEdge, const int *nEdgesOnCell, const int *edgesOnCell,
    const int *edgeSignOnCell, const int *cellsOnEdge, const int *maxLevelEdgeTop, const rk *dcEdge,
    const rk *dvEdge, const rk *areaCell, int nPrecVec, int me, int lagged, rk ismf, rk alpha1, rk alpha2,
    rk gravity, rk r1dts, rk r1dt, rk r1g)
{
    const int c = e3_thread();
    if (c >= nPrecVec) return;
    rk b1 = 0.0, b2 = 0.0, ax = 0.0;
    for (int i = 0; i < nEdgesOnCell[c]; ++i) {
        const int e = edgesOnCell[c * me + i] - 1;
        if (maxLevelEdgeTop[e] == 0) continue;
        const int c1 = cellsOnEdge[e * 2] - 1, c2 = cellsOnEdge[e * 2 + 1] - 1;
        const rk sign = (rk)edgeSignOnCell[c * me + i];
        const rk edgeCur = M(0.5, A(sshCur[c1], sshCur[c2]));
        const rk thickCur = A(M(ismf, edgeCur), bottomDepthEdge[e]);
        const rk diffCur = D(S(sshCur[c2], sshCur[c1]), dcEdge[e]);
        const rk rhs = A(M(M(alpha2, gravity), diffCur), S(-cor[e], forcing[e]));
        rk f1, f2, fa;
        if (lagged) {
            const rk edgeLag = M(0.5, A(sshLag[c1], sshLag[c2]));
            const rk edgeMid = A(M(alpha1, edgeLag), M(alpha2, edgeCur));
            const rk thickLag = A(M(ismf, edgeLag), bottomDepthEdge[e]);
            const rk thickMid = A(M(ismf, edgeMid), bottomDepthEdge[e]);
            const rk diffLag = D(S(sshLag[c2], sshLag[c1]), dcEdge[e]);
            f1 = M(thickMid, btrCur[e]);
            f2 = M(thickLag, rhs);
            fa = M(thickLag, diffLag);
        } else {
            f1 = M(thickCur, btrCur[e]);
            f2 = M(thickCur, rhs);
            fa = M(thickCur, diffCur);
        }
        b1 = A(b1, M(M(sign, f1), dvEdge[e]));
        b2 = A(b2, M(M(sign, f2), dvEdge[e]));
        ax = A(ax, M(M(sign, fa), dvEdge[e]));
    }
    b1 = M(r1dt, b1);
    b2 = M(r1g, b2);
    const rk curArea = M(M(r1dts, sshCur[c]), areaCell[c]);
    const rk lagArea = lagged ? M(M(r1dts, sshLag[c]), areaCell[c]) : curArea;
    const rk r = S(A(S(-curArea, b1), b2), S(-lagArea, ax));
    r0[c] = r;
    r00[c] = r;
    s0[c] = 0.0;
    z0[c] = 0.0;
}

// si_precond, cells 1..nPrecVec: 'none' (jacobi = 0) a copy, 'jacobi' the
// diagonal's reciprocal times the vector
extern "C" __global__ void ocn_si_precond_e3sm(rk *out, const rk *in, const rk *prec, int nPrecVec, int jacobi)
{
    const int c = e3_thread();
    if (c >= nPrecVec) return;
    out[c] = jacobi ? M(in[c], prec[c]) : in[c];
}

// 'ras' and 'block_jacobi' (ocn_time_integrator_si_preconditioner, LAPACK
// build): the packed upper triangle of the barotropic operator on cells
// 1..nPrecVec, AP(i + (j-1)*j/2) = A(i,j) for i <= j, row iCell's entries
// summed in its edge order (+-edgeSign*dvEdge*min(bottomDepth)/dcEdge), the
// diagonal less 4/(g*dt**2)*area; one thread per row, ap zeroed before
extern "C" __global__ void ocn_si_prec_ras_build_e3sm(
    rk *ap, const rk *bottomDepth, const rk *dvEdge, const rk *dcEdge, const rk *areaCell,
    const int *nEdgesOnCell, const int *edgesOnCell, const int *edgeSignOnCell, const int *cellsOnEdge,
    int nPrecVec, int me, rk gravity, rk dt)
{
    const int c = e3_thread();
    if (c >= nPrecVec) return;
    for (int i = 0; i < nEdgesOnCell[c]; ++i) {
        const int e = edgesOnCell[c * me + i] - 1;
        const int c1 = cellsOnEdge[e * 2] - 1, c2 = cellsOnEdge[e * 2 + 1] - 1;
        const rk thick = e3_min(bottomDepth[c1], bottomDepth[c2]);
        const rk flux = D(M(M((rk)edgeSignOnCell[c * me + i], dvEdge[e]), thick), dcEdge[e]);
        // one rank: globalCellId is the cell's index, so its test is cell <= nPrecVec
        if (c1 >= c && c1 < nPrecVec) { const int a = c + c1 * (c1 + 1) / 2; ap[a] = A(ap[a], flux); }
        if (c2 >= c && c2 < nPrecVec) { const int a = c + c2 * (c2 + 1) / 2; ap[a] = S(ap[a], flux); }
    }
    const int d = c + c * (c + 1) / 2;
    ap[d] = S(ap[d], M(D(4.0, M(gravity, glibc_pow(dt, 2.0))), areaCell[c]));
}

// prec_ivmat(:,1) = -prec_ivmat(:,1), the packed matrix's n entries
extern "C" __global__ void ocn_si_negate_e3sm(rk *ap, int n)
{
    const int k = e3_thread();
    if (k >= n) return;
    ap[k] = -ap[k];
}

// Reference-LAPACK 3.12.0's DPPTRF('U'), one thread (each column's DTPSV
// forward substitution and DDOT in their serial order; DDOT's unrolled
// sum is left-to-right). info: 0, or the column whose pivot is not
// positive (its AP(JJ) left as AJJ, as DPPTRF does)
extern "C" __global__ void ocn_si_dpptrf_e3sm(rk *ap, int n, int *info)
{
    if (e3_thread() != 0) return;
    int jj = 0;
    for (int J = 1; J <= n; ++J) {
        const int jc = jj + 1;
        jj += J;
        const int x0 = jc - 2;  // X(i) is ap[x0 + i]
        int kk = 1;  // DTPSV('Upper', 'Transpose', 'Non-unit', J-1, AP, AP(JC), 1)
        for (int j = 1; j <= J - 1; ++j) {
            rk temp = ap[x0 + j];
            int k = kk;
            for (int i = 1; i <= j - 1; ++i) { temp = S(temp, M(ap[k - 1], ap[x0 + i])); ++k; }
            temp = D(temp, ap[kk + j - 2]);
            ap[x0 + j] = temp;
            kk += j;
        }
        rk dot = 0.0;  // DDOT(J-1, AP(JC), 1, AP(JC), 1)
        for (int i = 1; i <= J - 1; ++i) dot = A(dot, M(ap[x0 + i], ap[x0 + i]));
        const rk ajj = S(ap[jj - 1], dot);
        if (ajj <= 0.0) { ap[jj - 1] = ajj; *info = J; return; }
        ap[jj - 1] = __dsqrt_rn(ajj);
    }
    *info = 0;
}

// Reference-LAPACK 3.12.0's DPPTRI('U'), one thread: DTPTRI('U', 'Non-unit')
// (info: the first zero pivot, and nothing changed) then inv(U)*inv(U)**T
// by DSPR and DSCAL, each in its serial order
extern "C" __global__ void ocn_si_dpptri_e3sm(rk *ap, int n, int *info)
{
    if (e3_thread() != 0) return;
    int jj = 0;
    for (int J = 1; J <= n; ++J) {
        jj += J;
        if (ap[jj - 1] == 0.0) { *info = J; return; }
    }
    int jc = 1;
    for (int J = 1; J <= n; ++J) {
        ap[jc + J - 2] = D(1.0, ap[jc + J - 2]);
        const rk ajj = -ap[jc + J - 2];
        const int x0 = jc - 2;  // X(i) is ap[x0 + i]
        int kk = 1;  // DTPMV('Upper', 'No transpose', 'Non-unit', J-1, AP, AP(JC), 1)
        for (int j = 1; j <= J - 1; ++j) {
            if (ap[x0 + j] != 0.0) {
                const rk temp = ap[x0 + j];
                int k = kk;
                for (int i = 1; i <= j - 1; ++i) { ap[x0 + i] = A(ap[x0 + i], M(temp, ap[k - 1])); ++k; }
                ap[x0 + j] = M(ap[x0 + j], ap[kk + j - 2]);
            }
            kk += j;
        }
        if (ajj != 1.0)  // DSCAL(J-1, AJJ, AP(JC), 1)
            for (int i = 1; i <= J - 1; ++i) ap[x0 + i] = M(ajj, ap[x0 + i]);
        jc += J;
    }
    jj = 0;
    for (int J = 1; J <= n; ++J) {
        jc = jj + 1;
        jj += J;
        const int x0 = jc - 2;  // X(i) is ap[x0 + i]
        int kk = 1;  // DSPR('Upper', J-1, ONE, AP(JC), 1, AP)
        for (int j = 1; j <= J - 1; ++j) {
            if (ap[x0 + j] != 0.0) {
                const rk temp = M(1.0, ap[x0 + j]);
                int k = kk;
                for (int i = 1; i <= j; ++i) { ap[k - 1] = A(ap[k - 1], M(ap[x0 + i], temp)); ++k; }
            }
            kk += j;
        }
        const rk ajj = ap[jj - 1];
        if (ajj != 1.0)  // DSCAL(J, AJJ, AP(JC), 1)
            for (int i = 1; i <= J; ++i) ap[jc + i - 2] = M(ajj, ap[jc + i - 2]);
    }
    *info = 0;
}

// ---- the packed Cholesky inverse in parallel (fast/corrected mode; exact
// mode keeps the one-thread DPPTRF and DPPTRI above). AP(i,j), i <= j, is
// ap[i - 1 + (j - 1) * j / 2]. ocn_si_pchol_step_e3sm(k), k = 1..n+1, is
// the right-looking factor U**T*U = A: launch k sets row k-1 of U (its
// diagonal piv[k-1] and the row divided by it) and takes row k's outer
// product, A(k,i)*A(k,j)/A(k,k), from the trailing matrix. info: the first
// column whose pivot is not positive (the launches after it do nothing; the
// driver then redoes the init with LAPACK's routines)
#define SI_AP(i, j) ap[(i) - 1 + ((j) - 1) * (j) / 2]
extern "C" __global__ void ocn_si_pchol_step_e3sm(rk *ap, rk *piv, int n, int k, int *info)
{
    const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (*info != 0) return;
    const int m = n - k;  // the trailing matrix's order
    const long long nTrail = k <= n ? (long long)m * m : 0;
    if (t < nTrail) {
        const int i = k + 1 + (int)(t % m), j = k + 1 + (int)(t / m);
        const rk d = SI_AP(k, k);
        if (d <= 0.0 || i > j) return;
        SI_AP(i, j) = S(SI_AP(i, j), D(M(SI_AP(k, i), SI_AP(k, j)), d));
        return;
    }
    const long long r = t - nTrail;  // row k-1's entries, columns k-1..n
    if (r > n - k + 1) return;
    if (r == 0 && k <= n) {  // this launch's pivot
        const rk d = SI_AP(k, k);
        if (!(d > 0.0)) *info = k;  // not positive, or NaN (LAPACK's DISNAN)
        else piv[k] = __dsqrt_rn(d);
    }
    if (k == 1) return;
    if (r == 0) SI_AP(k - 1, k - 1) = piv[k - 1];
    else SI_AP(k - 1, k - 1 + (int)r) = D(SI_AP(k - 1, k - 1 + (int)r), piv[k - 1]);
}

// DTPTRI's inverse of U in parallel, one thread per column j of X = inv(U)
// (back substitution, U(i,i)*X(i,j) = -sum_{k=i+1..j} U(i,k)*X(k,j)), into x
extern "C" __global__ void ocn_si_ptri_cols_e3sm(rk *x, const rk *ap, int n)
{
    const int j = e3_thread() + 1;
    if (j > n) return;
    const int xj = (j - 1) * j / 2 - 1;  // X(i,j) is x[xj + i]
    x[xj + j] = D(1.0, SI_AP(j, j));
    for (int i = j - 1; i >= 1; --i) {
        rk sum = 0.0;
        for (int k = i + 1; k <= j; ++k) sum = A(sum, M(SI_AP(i, k), x[xj + k]));
        x[xj + i] = -D(sum, SI_AP(i, i));
    }
}

// inv(A) = X*X**T, upper packed into ap, one thread per (i, j), i <= j: the
// sum over k = j..n of X(i,k)*X(j,k)
extern "C" __global__ void ocn_si_pinv_prod_e3sm(rk *ap, const rk *x, int n)
{
    const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (long long)n * n) return;
    const int i = 1 + (int)(t % n), j = 1 + (int)(t / n);
    if (i > j) return;
    rk sum = 0.0;
    for (int k = j; k <= n; ++k) {
        const int col = (k - 1) * k / 2 - 1;
        sum = A(sum, M(x[col + i], x[col + j]));
    }
    SI_AP(i, j) = sum;
}
#undef SI_AP

// si_precond for 'ras' and 'block_jacobi': Reference BLAS's
// DSPMV('U', nPrecVec, 1, AP, in, 1, 0, out, 1), one thread per row. Row
// I's sum is DSPMV's own order: zero, plus column I's diagonal term and its
// TEMP2 (the column's entries above I times x, serially), then the row's
// entries in later columns in column order
extern "C" __global__ void ocn_si_precond_ras_e3sm(rk *out, const rk *in, const rk *ap, int nPrecVec)
{
    const int I = e3_thread() + 1;
    if (I > nPrecVec) return;
    const int kk = (I - 1) * I / 2;  // column I starts at AP(kk + 1)
    rk temp2 = 0.0;
    for (int k = 1; k <= I - 1; ++k) temp2 = A(temp2, M(ap[kk + k - 1], in[k - 1]));
    rk y = A(A(0.0, M(in[I - 1], ap[kk + I - 1])), temp2);
    for (int J = I + 1; J <= nPrecVec; ++J) y = A(y, M(in[J - 1], ap[(J - 1) * J / 2 + I - 1]));
    out[I - 1] = y;
}

// si_matvec_mul, cells 1..nPrecVec, the water column on ssh
extern "C" __global__ void ocn_si_matvec_e3sm(
    rk *out, const rk *in, const rk *ssh, const rk *bottomDepthEdge, const int *nEdgesOnCell,
    const int *edgesOnCell, const int *edgeSignOnCell, const int *cellsOnEdge, const int *maxLevelEdgeTop,
    const rk *dcEdge, const rk *dvEdge, const rk *areaCell, int nPrecVec, int me, rk ismf, rk r1dts)
{
    const int c = e3_thread();
    if (c >= nPrecVec) return;
    rk ax = 0.0;
    for (int i = 0; i < nEdgesOnCell[c]; ++i) {
        const int e = edgesOnCell[c * me + i] - 1;
        if (maxLevelEdgeTop[e] == 0) continue;
        const int c1 = cellsOnEdge[e * 2] - 1, c2 = cellsOnEdge[e * 2 + 1] - 1;
        const rk thick = A(M(ismf, M(0.5, A(ssh[c1], ssh[c2]))), bottomDepthEdge[e]);
        const rk flux = M(thick, D(S(in[c2], in[c1]), dcEdge[e]));
        ax = A(ax, M(M((rk)edgeSignOnCell[c * me + i], flux), dvEdge[e]));
    }
    out[c] = S(-M(M(r1dts, in[c]), areaCell[c]), ax);
}

// si_global_reduction's one field, one thread: sum(a*b) over 1..n serially
// (knuth = 0), or by Knuth's double-double accumulation, its high word
extern "C" __global__ void ocn_si_dot_e3sm(rk *out, const rk *a, const rk *b, int n, int knuth)
{
    if (e3_thread() != 0) return;
    rk hi = 0.0, lo = 0.0;
    for (int i = 0; i < n; ++i) {
        const rk prod = M(a[i], b[i]);
        if (!knuth) {
            hi = A(hi, prod);
            continue;
        }
        const rk t1 = A(prod, hi);
        const rk e = S(t1, prod);
        const rk t2 = A(A(S(hi, e), S(prod, S(t1, e))), lo);
        hi = A(t1, t2);
        lo = S(t2, S(A(t1, t2), t1));
    }
    out[0] = hi;
}

// the solvers' scalar algebra, one thread: step 0 the 'sbicg' start, 1 the
// 'scg' start, 2 an 'scg' iteration, 3 an 'sbicg' iteration, 4 resid's start
// (tolerance + 100)**2
__device__ void si_scalars(rk *cst, int step, rk tolerance)
{
    const rk *g = cst + SI_G;
    if (step == 0) {
        cst[SI_RHO0] = g[0];
        cst[SI_ALPHA0] = D(cst[SI_RHO0], g[1]);
        cst[SI_BETA0] = 0.0;
        cst[SI_OMEGA0] = 0.0;
        cst[SI_ALPHA1] = cst[SI_ALPHA0];
        cst[SI_BETA1] = cst[SI_BETA0];
    } else if (step == 1) {
        cst[SI_ALPHA0] = D(g[0], g[1]);
        cst[SI_BETA0] = 0.0;
        cst[SI_GAMMA0] = g[0];
    } else if (step == 2) {
        const rk gamma1 = g[0], omega0 = g[1];
        cst[SI_RESID] = g[2];
        cst[SI_GAMMA1] = gamma1;
        cst[SI_OMEGA0] = omega0;
        const rk beta1 = D(gamma1, cst[SI_GAMMA0]);
        const rk alpha1 = D(gamma1, S(omega0, D(M(beta1, gamma1), cst[SI_ALPHA0])));
        cst[SI_BETA1] = beta1;
        cst[SI_ALPHA1] = alpha1;
        cst[SI_BETA0] = beta1;
        cst[SI_ALPHA0] = alpha1;
        cst[SI_GAMMA0] = gamma1;
    } else if (step == 3) {
        // g: r00s0, r00z0, q0y0, y0y0, r00q0, r00y0, r00t0, r00v0, q0q0
        const rk alpha0 = cst[SI_ALPHA1];
        cst[SI_ALPHA0] = alpha0;
        cst[SI_BETA0] = cst[SI_BETA1];
        const rk omega0 = D(g[2], g[3]);
        cst[SI_OMEGA0] = omega0;
        cst[SI_RESID] = A(S(g[8], M(M(2.0, omega0), g[2])), M(glibc_pow(omega0, 2.0), g[3]));
        const rk rho1 = S(g[4], M(omega0, g[5]));
        const rk gamma1 = A(S(g[5], M(omega0, g[6])), M(M(omega0, alpha0), g[7]));
        const rk beta1 = M(D(alpha0, omega0), D(rho1, cst[SI_RHO0]));
        cst[SI_RHO1] = rho1;
        cst[SI_GAMMA1] = gamma1;
        cst[SI_BETA1] = beta1;
        cst[SI_ALPHA1] = D(rho1, S(A(gamma1, M(beta1, g[0])), M(M(beta1, omega0), g[1])));
        cst[SI_RHO0] = rho1;
    } else {
        cst[SI_RESID] = glibc_pow(A(tolerance, 100.0), 2.0);
        cst[SI_TOL] = tolerance;
        cst[SI_ITER] = 0.0;
        cst[SI_ACTIVE] = 1.0;
    }
}

extern "C" __global__ void ocn_si_scalars_e3sm(rk *cst, int step, rk tolerance)
{
    if (e3_thread() != 0) return;
    si_scalars(cst, step, tolerance);
}

// the parallel route's loop test, the serial driver's: sqrt(resid) > tolerance
// (a negative resid's NaN ends the loop, as Fortran's dsqrt does)
__device__ __forceinline__ bool si_running(const rk *cst)
{
    return __dsqrt_rn(cst[SI_RESID]) > cst[SI_TOL];
}

// ---- the parallel reductions (fast/corrected mode; exact mode keeps the
// serial sums above). Up to SI_NPAIR sums of a*b over 0..n-1 at once: pass 1,
// gridDim.x blocks of SI_TPB threads, each thread a running sum over a grid
// stride and each block a halving tree into part[pair * gridDim.x + block];
// pass 2 (ocn_si_fold_scalars_e3sm), one block folding the block sums the same
// way into cst[SI_G + pair] and then the scalar algebra. The order is fixed by
// the launch shape: the same words on every run, but not the serial sum's.
#define SI_TPB 256
#define SI_NPAIR 9

__device__ __forceinline__ const rk *si_pick(int p, const rk *x0, const rk *x1, const rk *x2, const rk *x3,
                                             const rk *x4, const rk *x5, const rk *x6, const rk *x7, const rk *x8)
{
    switch (p) {
    case 0: return x0;
    case 1: return x1;
    case 2: return x2;
    case 3: return x3;
    case 4: return x4;
    case 5: return x5;
    case 6: return x6;
    case 7: return x7;
    default: return x8;
    }
}

extern "C" __global__ void ocn_si_dot_par_e3sm(
    rk *part, const rk *a0, const rk *b0, const rk *a1, const rk *b1, const rk *a2, const rk *b2, const rk *a3,
    const rk *b3, const rk *a4, const rk *b4, const rk *a5, const rk *b5, const rk *a6, const rk *b6, const rk *a7,
    const rk *b7, const rk *a8, const rk *b8, int npairs, int n)
{
    __shared__ rk sh[SI_NPAIR * SI_TPB];
    const int t = threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    for (int p = 0; p < npairs; ++p) {
        const rk *a = si_pick(p, a0, a1, a2, a3, a4, a5, a6, a7, a8);
        const rk *b = si_pick(p, b0, b1, b2, b3, b4, b5, b6, b7, b8);
        rk acc = 0.0;
        for (int i = blockIdx.x * blockDim.x + t; i < n; i += stride) acc = A(acc, M(a[i], b[i]));
        sh[p * SI_TPB + t] = acc;
    }
    __syncthreads();
    for (int h = SI_TPB / 2; h > 0; h >>= 1) {
        if (t < h)
            for (int p = 0; p < npairs; ++p) sh[p * SI_TPB + t] = A(sh[p * SI_TPB + t], sh[p * SI_TPB + t + h]);
        __syncthreads();
    }
    if (t < npairs) part[t * gridDim.x + blockIdx.x] = sh[t * SI_TPB];
}

// pass 2 and the scalar algebra, one block of SI_TPB threads. gated (the
// parallel solve's iterations): nothing once the loop test fails (SI_ACTIVE 0
// tells the iteration's tail), else SI_ACTIVE 1 and the iteration counted
extern "C" __global__ void ocn_si_fold_scalars_e3sm(
    rk *cst, const rk *part, int npairs, int nblocks, int step, rk tolerance, int gated)
{
    __shared__ rk sh[SI_NPAIR * SI_TPB];
    const int t = threadIdx.x;
    const bool run = !gated || si_running(cst);
    __syncthreads();  // every thread has read the loop test before thread 0 writes
    if (!run) {
        if (t == 0) cst[SI_ACTIVE] = 0.0;
        return;
    }
    for (int p = 0; p < npairs; ++p) {
        rk acc = 0.0;
        for (int j = t; j < nblocks; j += SI_TPB) acc = A(acc, part[p * nblocks + j]);
        sh[p * SI_TPB + t] = acc;
    }
    __syncthreads();
    for (int h = SI_TPB / 2; h > 0; h >>= 1) {
        if (t < h)
            for (int p = 0; p < npairs; ++p) sh[p * SI_TPB + t] = A(sh[p * SI_TPB + t], sh[p * SI_TPB + t + h]);
        __syncthreads();
    }
    if (t != 0) return;
    for (int p = 0; p < npairs; ++p) cst[SI_G + p] = sh[p * SI_TPB];
    si_scalars(cst, step, tolerance);
    if (gated) {
        cst[SI_ACTIVE] = 1.0;
        cst[SI_ITER] = A(cst[SI_ITER], 1.0);
    }
}

// si_solver_scg's iteration head, cells 1..nPrecVec
extern "C" __global__ void ocn_si_scg_update_e3sm(
    rk *z1, rk *s1, rk *sshSolved, rk *r1, const rk *rh0, const rk *z0, const rk *w0, const rk *s0, const rk *r0,
    const rk *cst, int nPrecVec, int gated)
{
    const int c = e3_thread();
    if (c >= nPrecVec || (gated && !si_running(cst))) return;
    const rk beta0 = cst[SI_BETA0], alpha0 = cst[SI_ALPHA0];
    z1[c] = A(rh0[c], M(beta0, z0[c]));
    s1[c] = A(w0[c], M(beta0, s0[c]));
    sshSolved[c] = A(sshSolved[c], M(alpha0, z1[c]));
    r1[c] = S(r0[c], M(alpha0, s1[c]));
}

// si_solver_scg's iteration tail, cells 1..nPrecVec: the new vectors become the old
extern "C" __global__ void ocn_si_scg_shift_e3sm(
    rk *r0, rk *s0, rk *w0, rk *z0, rk *rh0, const rk *r1, const rk *s1, const rk *w1, const rk *z1,
    const rk *rh1, const rk *cst, int nPrecVec, int gated)
{
    const int c = e3_thread();
    if (c >= nPrecVec || (gated && cst[SI_ACTIVE] == 0.0)) return;
    r0[c] = r1[c];
    s0[c] = s1[c];
    w0[c] = w1[c];
    z0[c] = z1[c];
    rh0[c] = rh1[c];
}

// si_solver_sbicg's iteration head, cells 1..nPrecVec
extern "C" __global__ void ocn_si_sbicg_update1_e3sm(
    rk *ph1, rk *s1, rk *sh1, rk *z1, rk *q0, rk *qh0, rk *y0, const rk *rh0, const rk *ph0, const rk *sh0,
    const rk *w0, const rk *s0, const rk *z0, const rk *wh0, const rk *zh0, const rk *t0, const rk *v0,
    const rk *r0, const rk *cst, int nPrecVec, int gated)
{
    const int c = e3_thread();
    if (c >= nPrecVec || (gated && !si_running(cst))) return;
    const rk beta1 = cst[SI_BETA1], omega0 = cst[SI_OMEGA0], alpha1 = cst[SI_ALPHA1];
    ph1[c] = A(rh0[c], M(beta1, S(ph0[c], M(omega0, sh0[c]))));
    s1[c] = A(w0[c], M(beta1, S(s0[c], M(omega0, z0[c]))));
    sh1[c] = A(wh0[c], M(beta1, S(sh0[c], M(omega0, zh0[c]))));
    z1[c] = A(t0[c], M(beta1, S(z0[c], M(omega0, v0[c]))));
    q0[c] = S(r0[c], M(alpha1, s1[c]));
    qh0[c] = S(rh0[c], M(alpha1, sh1[c]));
    y0[c] = S(w0[c], M(alpha1, z1[c]));
}

// si_solver_sbicg's iteration tail, cells 1..nPrecVec
extern "C" __global__ void ocn_si_sbicg_update2_e3sm(
    rk *sshSolved, rk *r0, rk *rh0, rk *w0, rk *s0, rk *z0, rk *sh0, rk *ph0, rk *zh0, const rk *ph1,
    const rk *qh0, const rk *q0, const rk *y0, const rk *wh0, const rk *zh1, const rk *t0, const rk *v0,
    const rk *s1, const rk *z1, const rk *sh1, const rk *cst, int nPrecVec, int gated)
{
    const int c = e3_thread();
    if (c >= nPrecVec || (gated && cst[SI_ACTIVE] == 0.0)) return;
    const rk alpha0 = cst[SI_ALPHA0], omega0 = cst[SI_OMEGA0];
    sshSolved[c] = A(A(sshSolved[c], M(alpha0, ph1[c])), M(omega0, qh0[c]));
    r0[c] = S(q0[c], M(omega0, y0[c]));
    rh0[c] = S(qh0[c], M(omega0, S(wh0[c], M(alpha0, zh1[c]))));
    w0[c] = S(y0[c], M(omega0, S(t0[c], M(alpha0, v0[c]))));
    s0[c] = s1[c];
    z0[c] = z1[c];
    sh0[c] = sh1[c];
    ph0[c] = ph1[c];
    zh0[c] = zh1[c];
}

// stages 2.4 and 2.7's barotropic velocity, edges 1..nEdges: with
// temp = 1 the SSH difference across the edge on the mean of a and b first
// (into btrNew, the Fortran's temporary), then the subcycle's velocity
extern "C" __global__ void ocn_si_btr_update_e3sm(
    rk *btrSubNew, rk *btrNew, const rk *btrCur, const rk *cor, const rk *forcing, const rk *a, const rk *b,
    const int *edgeMask, const int *cellsOnEdge, const rk *dcEdge, int nEdges, int nl, rk dtSi, rk gravity,
    int temp)
{
    const int e = e3_thread();
    if (e >= nEdges) return;
    if (temp) {
        const int c1 = cellsOnEdge[e * 2] - 1, c2 = cellsOnEdge[e * 2 + 1] - 1;
        btrNew[e] = S(A(M(0.5, a[c2]), M(0.5, b[c2])), A(M(0.5, a[c1]), M(0.5, b[c1])));
    }
    btrSubNew[e] = M((rk)edgeMask[e * nl],
                     S(btrCur[e], M(dtSi, S(A(-cor[e], D(M(gravity, btrNew[e]), dcEdge[e])), forcing[e]))));
}

// stage 2.7's end, edges 1..nEdgesOwned with maxLevelEdgeTop > 0: the
// subcycle's mean velocity and the barotropic thickness flux
extern "C" __global__ void ocn_si_btr_final_e3sm(
    rk *btrSubCur, rk *flux, const rk *btrSubNew, const rk *btrCur, const rk *sshSubCur, const rk *sshSubNew,
    const rk *bottomDepthEdge, const int *cellsOnEdge, const int *maxLevelEdgeTop, int nEdges)
{
    const int e = e3_thread();
    if (e >= nEdges || maxLevelEdgeTop[e] == 0) return;
    const int c1 = cellsOnEdge[e * 2] - 1, c2 = cellsOnEdge[e * 2 + 1] - 1;
    btrSubCur[e] = A(M(0.5, btrSubNew[e]), M(0.5, btrCur[e]));
    const rk sshEdge = A(M(0.25, A(sshSubCur[c1], sshSubCur[c2])), M(0.25, A(sshSubNew[c1], sshSubNew[c2])));
    const rk thick = A(sshEdge, bottomDepthEdge[e]);
    flux[e] = M(M(0.5, A(btrSubNew[e], btrCur[e])), thick);
}
