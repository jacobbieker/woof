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
    rk rayleighDepthVariable, rk cdMin, rk cdMax, rk zDragMax, rk roughness)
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
        if (N == Ns) {
            // 1 + dt*(topCoef*0 + Cd)*sqrt(..)/hDrag ('constant'); dt*Cd otherwise, the same words
            u[N] = D(u[N], A(1.0, D(M(M(dt, A(M(topDragCoef, 0.0), cd)), ke), hD[N])));
            return;
        }
        Cc[Ns] = D(D(M(M(-2.0, dt), visc[Ns + 1]), A(hM[Ns], hM[Ns + 1])), hM[Ns]);
        // + dt*topCoef*landIceEdgeFraction*sqrt(KE at Nsurf)/hMean ('constant'; the fraction is 0)
        const rk keS = __dsqrt_rn(A(kineticEnergyCell[cell1 * nl + Ns], kineticEnergyCell[cell2 * nl + Ns]));
        bT[Ns] = A(S(1.0, Cc[Ns]), D(M(M(M(dt, topDragCoef), 0.0), keS), hM[Ns]));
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
