// MPAS-Ocean v8.4.2: the horizontal pressure gradient and the horizontal
// momentum mixing (del2, Leith, del4) tendencies.
//
// A modified derivative of MPAS-Model v8.4.2 (MPAS-Dev/MPAS-Model,
// f34984b2c89353cf31c235b08d3b4acd96b37bb3), transcribed from
//   src/core_ocean/shared/mpas_ocn_vel_pressure_grad.F:80-411,625-664
//     (ocn_vel_pressure_grad_tend, pGrad_Jacobian_common_level, _init)
//   src/core_ocean/shared/mpas_ocn_vel_hmix_del2.F:81-415 (ocn_vel_hmix_del2_tend, _tensor_tend, _init)
//   src/core_ocean/shared/mpas_ocn_vel_hmix_leith.F:84-204,219-243 (ocn_vel_hmix_leith_tend, _init)
//   src/core_ocean/shared/mpas_ocn_vel_hmix_del4.F:82-534 (ocn_vel_hmix_del4_tend, _tensor_tend, _init)
//   src/core_ocean/shared/mpas_ocn_vel_hmix.F:82-217 (ocn_vel_hmix_tend, _init)
//   src/operators/mpas_tensor_operations.F:78-271 (mpas_strain_rate_R3Cell,
//     mpas_divergence_of_tensor_R3Cell)
//   src/operators/mpas_matrix_operations.F:228-394 (mpas_matrix_sym6index_to_3x3,
//     mpas_matrix_3x3_to_sym6index, mpas_matrix_cell_to_edge)
//   src/operators/mpas_vector_operations.F:136-303 (mpas_vector_R3Cell_to_2DEdge,
//     mpas_vector_R3Cell_to_normalVectorEdge)
// Copyright (c) 2013-2019, Los Alamos National Security, LLC (LANS) and the
// University Corporation for Atmospheric Research (UCAR); BSD-3-Clause, the
// terms in licenses/LICENSE-MPAS-BSD-3-Clause.txt. This is not the version
// available from LANS and UCAR.
//
// One source for both of MPAS's precisions, as tend_v842.cu: RKIND = 4 by
// default, RKIND = 8 when MPAS_RKIND8 is defined. Every operation is an
// explicit round-to-nearest intrinsic in the Fortran's evaluation order
// (gfortran -O0 -ffp-contract=off: left to right, parentheses kept, no
// contraction). An integer factor (edgeMask, edgeSign*) is converted to real
// first. A leading unary minus (-a*b) negates the product; negation is exact,
// so where it is applied does not change a word.
//
// Layout as tend_v842.cu: a Fortran array a(nVertLevels, nX) is
// a[iX*nVertLevels + k]; x(2, nEdges) is x[iEdge*2 + i]; edgesOnVertex
// (vertexDegree, nVertices) is e[iVertex*vertexDegree + i]; tracers(nTracers,
// nVertLevels, nCells) is t[(iCell*nVertLevels + k)*nTracers + iTracer].
// Connectivity is MPAS's 1-based indices.

#ifdef MPAS_RKIND8
typedef double rk;
#define A(a,b) __dadd_rn((a),(b))
#define S(a,b) __dsub_rn((a),(b))
#define M(a,b) __dmul_rn((a),(b))
#define D(a,b) __ddiv_rn((a),(b))
#define ABS(a) fabs(a)
#define SQRT(a) __dsqrt_rn(a)
// mpas_constants pii and gfortran's folded sqrt(3.0_RKIND), as RKIND words
#define PII 3.141592653589793
#define SQRT3 1.7320508075688772
#else
typedef float rk;
#define A(a,b) __fadd_rn((a),(b))
#define S(a,b) __fsub_rn((a),(b))
#define M(a,b) __fmul_rn((a),(b))
#define D(a,b) __fdiv_rn((a),(b))
#define ABS(a) fabsf(a)
#define SQRT(a) __fsqrt_rn(a)
#define PII 3.14159274f
#define SQRT3 1.73205078f
#endif

// config_pressure_gradient_type codes (pgrad_hmix_v842.PGRAD_TYPES)
#define PGRAD_PRESSURE_AND_ZMID 1
#define PGRAD_MONTGOMERY 2
#define PGRAD_MONTGOMERY_AND_DENSITY 3
#define PGRAD_JACOBIAN_FROM_DENSITY 4
#define PGRAD_JACOBIAN_FROM_TS 5

// pGrad_Jacobian_common_level at one level k >= 2 (0-based kk = k-1 >= 1):
// JacobianDxDs(k) from columns rho1/rho2, z1/z2.
__device__ __forceinline__ rk jacobian_common_level(const rk *rho1, const rk *rho2, int rs,
                                                    const rk *z1, const rk *z2, int kk, rk gamma)
{
    const rk z1k = z1[kk], z1m = z1[kk - 1], z2k = z2[kk], z2m = z2[kk - 1];
    const rk area = M((rk)0.5, S(A(S(z1m, z1k), z2m), z2k));
    const rk zStar = D(S(M(z2m, z1m), M(z2k, z1k)), S(A(S(z2m, z2k), z1m), z1k));
    const rk zC = M((rk)0.25, A(A(A(z1k, z1m), z2k), z2m));
    const rk zGamma = A(M(S((rk)1.0, gamma), zStar), M(gamma, zC));
    const rk rhoL = D(A(M(rho1[kk * rs], S(z1m, zGamma)), M(rho1[(kk - 1) * rs], S(zGamma, z1k))), S(z1m, z1k));
    const rk rhoR = D(A(M(rho2[kk * rs], S(z2m, zGamma)), M(rho2[(kk - 1) * rs], S(zGamma, z2k))), S(z2m, z2k));
    return M(area, S(rhoL, rhoR));
}

// ocn_vel_pressure_grad_tend: one thread per (edge, level), the level fastest
// so a warp reads a column's consecutive levels, for the per-level types; the
// Jacobian types' sum runs down the column, so the edge's level-0 thread does
// the edge. Launch nEdges * nVertLevels. density0Inv = 1/rho_sw and
// gdensity0Inv = gravity/rho_sw are the RKIND words ocn_vel_pressure_grad_init
// forms.
extern "C" __global__ void ocn_vel_pressure_grad_tend_v842(
    rk *tend, const rk *pressure, const rk *montgomeryPotential, const rk *zMid, const rk *density,
    const rk *potentialDensity, const rk *tracers, const rk *thermalExpansion, const rk *salineContraction,
    const int *maxLevelEdgeTop, const int *cellsOnEdge, const rk *dcEdge, const int *edgeMask,
    int pgradType, rk density0Inv, rk gdensity0Inv, rk gamma, int indexT, int indexS, int nTracers,
    int nEdges, int nVertLevels)
{
    // a thread per (edge, level) for the level-independent types; a thread
    // per edge for the Jacobian types, whose sum walks down the column
    const bool jacobian = pgradType != PGRAD_PRESSURE_AND_ZMID && pgradType != PGRAD_MONTGOMERY
        && pgradType != PGRAD_MONTGOMERY_AND_DENSITY;
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    const int iEdge = jacobian ? t : t / nVertLevels;
    if (iEdge >= nEdges) return;
    const int k = jacobian ? 0 : t - iEdge * nVertLevels;
    const int nl = nVertLevels;
    const int c1 = (cellsOnEdge[iEdge * 2] - 1) * nl;
    const int c2 = (cellsOnEdge[iEdge * 2 + 1] - 1) * nl;
    const int kmax = maxLevelEdgeTop[iEdge];
    const int base = iEdge * nl;
    if (!jacobian && k >= kmax) return;
    const rk invdcEdge = D((rk)1.0, dcEdge[iEdge]);

    if (pgradType == PGRAD_PRESSURE_AND_ZMID) {
        const rk x = S(-M(density0Inv, S(pressure[c2 + k], pressure[c1 + k])),
                       M(M(M(gdensity0Inv, (rk)0.5), A(density[c1 + k], density[c2 + k])),
                         S(zMid[c2 + k], zMid[c1 + k])));
        tend[base + k] = A(tend[base + k], M(M((rk)edgeMask[base + k], invdcEdge), x));
    } else if (pgradType == PGRAD_MONTGOMERY) {
        const rk x = -S(montgomeryPotential[c2 + k], montgomeryPotential[c1 + k]);
        tend[base + k] = A(tend[base + k], M(M((rk)edgeMask[base + k], invdcEdge), x));
    } else if (pgradType == PGRAD_MONTGOMERY_AND_DENSITY) {
        const rk x = A(-S(montgomeryPotential[c2 + k], montgomeryPotential[c1 + k]),
                       M(M((rk)0.5, A(pressure[c1 + k], pressure[c2 + k])),
                         S(D((rk)1.0, potentialDensity[c2 + k]), D((rk)1.0, potentialDensity[c1 + k]))));
        tend[base + k] = A(tend[base + k], M(M((rk)edgeMask[base + k], invdcEdge), x));
    } else {
        // Jacobian_from_density / Jacobian_from_TS: layer 1 from pressure and
        // zMid, whatever maxLevelEdgeTop is (the Fortran sets k = 1 outside
        // the level loop), then the Jacobian sum down to maxLevelEdgeTop
        const rk x = S(-M(density0Inv, S(pressure[c2], pressure[c1])),
                       M(M(M(gdensity0Inv, (rk)0.5), A(density[c1], density[c2])), S(zMid[c2], zMid[c1])));
        rk pGrad = M(M((rk)edgeMask[base], invdcEdge), x);
        tend[base] = A(tend[base], pGrad);
        const rk *z1 = zMid + c1, *z2 = zMid + c2;
        for (int kk = 1; kk < kmax; ++kk) {
            rk jacobianDxDs;
            if (pgradType == PGRAD_JACOBIAN_FROM_DENSITY) {
                jacobianDxDs = jacobian_common_level(density + c1, density + c2, 1, z1, z2, kk, gamma);
            } else {
                const rk *t1 = tracers + c1 * nTracers, *t2 = tracers + c2 * nTracers;
                const rk jTz = jacobian_common_level(t1 + (indexT - 1), t2 + (indexT - 1), nTracers, z1, z2, kk, gamma);
                const rk jSz = jacobian_common_level(t1 + (indexS - 1), t2 + (indexS - 1), nTracers, z1, z2, kk, gamma);
                const rk alpha = M((rk)0.25,
                    A(A(A(M(density[c1 + kk], thermalExpansion[c1 + kk]),
                          M(density[c1 + kk - 1], thermalExpansion[c1 + kk - 1])),
                        M(density[c2 + kk], thermalExpansion[c2 + kk])),
                      M(density[c2 + kk - 1], thermalExpansion[c2 + kk - 1])));
                const rk beta = M((rk)0.25,
                    A(A(A(M(density[c1 + kk], salineContraction[c1 + kk]),
                          M(density[c1 + kk - 1], salineContraction[c1 + kk - 1])),
                        M(density[c2 + kk], salineContraction[c2 + kk])),
                      M(density[c2 + kk - 1], salineContraction[c2 + kk - 1])));
                jacobianDxDs = A(-M(alpha, jTz), M(beta, jSz));
            }
            pGrad = A(pGrad, M(M(gdensity0Inv, jacobianDxDs), invdcEdge));
            tend[base + kk] = A(tend[base + kk], pGrad);
        }
    }
}

// ocn_vel_hmix_del2_tend (leith = 0) and ocn_vel_hmix_leith_tend (leith = 1):
// one thread per (edge, level), the level fastest; launch nEdges * nVertLevels. coef is config_mom_del2 or config_Leith_parameter;
// leithDx and visc2Max are config_Leith_dx and config_Leith_visc2_max.
extern "C" __global__ void ocn_vel_hmix_del2_leith_tend_v842(
    rk *tend, rk *viscosity, const rk *divergence, const rk *relativeVorticity,
    const int *maxLevelEdgeTop, const int *cellsOnEdge, const int *verticesOnEdge,
    const rk *meshScaling, const rk *dcEdge, const rk *dvEdge, const int *edgeMask,
    int leith, rk coef, rk leithDx, rk visc2Max, int nEdges, int nVertLevels)
{
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    const int iEdge = t / nVertLevels;
    if (iEdge >= nEdges) return;
    const int k = t - iEdge * nVertLevels;
    if (k >= maxLevelEdgeTop[iEdge]) return;
    const int nl = nVertLevels;
    const int c1 = (cellsOnEdge[iEdge * 2] - 1) * nl, c2 = (cellsOnEdge[iEdge * 2 + 1] - 1) * nl;
    const int v1 = (verticesOnEdge[iEdge * 2] - 1) * nl, v2 = (verticesOnEdge[iEdge * 2 + 1] - 1) * nl;
    const rk invLength1 = D((rk)1.0, dcEdge[iEdge]);
    const rk invLength2 = D((rk)1.0, dvEdge[iEdge]);
    const int base = iEdge * nl;
    const rk dRv = S(relativeVorticity[v2 + k], relativeVorticity[v1 + k]);
    const rk uDiffusion = S(M(S(divergence[c2 + k], divergence[c1 + k]), invLength1), M(dRv, invLength2));
    rk visc2;
    if (leith) {
        // x**3 is libgcc's __powisf2/__powidf2(x, 3) at -O0: x*(x*x)
        const rk p = D(M(M(coef, leithDx), meshScaling[iEdge]), (rk)PII);
        visc2 = M(M(M(M(p, M(p, p)), ABS(dRv)), invLength1), (rk)SQRT3);
        // min(visc2, max): minss/minsd keeps visc2 unless max is smaller
        visc2 = visc2 < visc2Max ? visc2 : visc2Max;
    } else {
        visc2 = M(coef, meshScaling[iEdge]);
    }
    tend[base + k] = A(tend[base + k], M(M((rk)edgeMask[base + k], visc2), uDiffusion));
    viscosity[base + k] = A(viscosity[base + k], visc2);
}

// ocn_vel_hmix_del4_tend, step 1 (every edge, nEdgesArray(3)): delsq_u,
// zero below maxLevelEdgeTop.
extern "C" __global__ void ocn_vel_hmix_del4_delsq_u_v842(
    rk *delsqU, const rk *divergence, const rk *relativeVorticity, const int *maxLevelEdgeTop,
    const int *cellsOnEdge, const int *verticesOnEdge, const rk *dcEdge, const rk *dvEdge,
    int nEdges, int nVertLevels)
{
    int iEdge = blockIdx.x * blockDim.x + threadIdx.x;
    if (iEdge >= nEdges) return;
    const int nl = nVertLevels;
    const int c1 = (cellsOnEdge[iEdge * 2] - 1) * nl, c2 = (cellsOnEdge[iEdge * 2 + 1] - 1) * nl;
    const int v1 = (verticesOnEdge[iEdge * 2] - 1) * nl, v2 = (verticesOnEdge[iEdge * 2 + 1] - 1) * nl;
    const rk invDcEdge = D((rk)1.0, dcEdge[iEdge]);
    const rk dv = dvEdge[iEdge], dcq = M((rk)0.25, dcEdge[iEdge]);
    // max(dvEdge, 0.25*dcEdge): maxss/maxsd keeps 0.25*dcEdge unless dvEdge is larger
    const rk invDvEdge = D((rk)1.0, dv > dcq ? dv : dcq);
    const int kmax = maxLevelEdgeTop[iEdge];
    const int base = iEdge * nl;
    for (int k = 0; k < nl; ++k) {
        delsqU[base + k] = k < kmax
            ? S(M(S(divergence[c2 + k], divergence[c1 + k]), invDcEdge),
                M(S(relativeVorticity[v2 + k], relativeVorticity[v1 + k]), invDvEdge))
            : (rk)0.0;
    }
}

// step 2 (nVerticesArray(2)): delsq_relativeVorticity
extern "C" __global__ void ocn_vel_hmix_del4_delsq_vorticity_v842(
    rk *delsqRelativeVorticity, const rk *delsqU, const int *maxLevelVertexTop, const int *edgesOnVertex,
    const int *edgeSignOnVertex, const rk *dcEdge, const rk *areaTriangle,
    int nVertices, int nVertLevels, int vertexDegree)
{
    int iVertex = blockIdx.x * blockDim.x + threadIdx.x;
    if (iVertex >= nVertices) return;
    const int nl = nVertLevels;
    const int base = iVertex * nl;
    for (int k = 0; k < nl; ++k) delsqRelativeVorticity[base + k] = (rk)0.0;
    const rk invAreaTri1 = D((rk)1.0, areaTriangle[iVertex]);
    const int kmax = maxLevelVertexTop[iVertex];
    for (int i = 0; i < vertexDegree; ++i) {
        const int iEdge = edgesOnVertex[iVertex * vertexDegree + i] - 1;
        const rk sign = (rk)edgeSignOnVertex[iVertex * vertexDegree + i];
        for (int k = 0; k < kmax; ++k) {
            delsqRelativeVorticity[base + k] = A(delsqRelativeVorticity[base + k],
                M(M(M(sign, dcEdge[iEdge]), delsqU[iEdge * nl + k]), invAreaTri1));
        }
    }
}

// step 3 (nCellsArray(2)): delsq_divergence
extern "C" __global__ void ocn_vel_hmix_del4_delsq_divergence_v842(
    rk *delsqDivergence, const rk *delsqU, const int *maxLevelCell, const int *nEdgesOnCell,
    const int *edgesOnCell, const int *edgeSignOnCell, const rk *dvEdge, const rk *areaCell,
    int nCells, int nVertLevels, int maxEdges)
{
    int iCell = blockIdx.x * blockDim.x + threadIdx.x;
    if (iCell >= nCells) return;
    const int nl = nVertLevels;
    const int base = iCell * nl;
    for (int k = 0; k < nl; ++k) delsqDivergence[base + k] = (rk)0.0;
    const rk invAreaCell1 = D((rk)1.0, areaCell[iCell]);
    const int kmax = maxLevelCell[iCell];
    const int n = nEdgesOnCell[iCell];
    for (int i = 0; i < n; ++i) {
        const int iEdge = edgesOnCell[iCell * maxEdges + i] - 1;
        const rk sign = (rk)edgeSignOnCell[iCell * maxEdges + i];
        for (int k = 0; k < kmax; ++k) {
            delsqDivergence[base + k] = S(delsqDivergence[base + k],
                M(M(M(sign, dvEdge[iEdge]), delsqU[iEdge * nl + k]), invAreaCell1));
        }
    }
}

// step 4 (nEdgesArray(1)): the biharmonic tendency
extern "C" __global__ void ocn_vel_hmix_del4_tend_v842(
    rk *tend, const rk *delsqDivergence, const rk *delsqRelativeVorticity, const int *maxLevelEdgeTop,
    const int *cellsOnEdge, const int *verticesOnEdge, const rk *meshScalingDel4, const rk *dcEdge,
    const rk *dvEdge, const int *edgeMask, rk momDel4, rk divFactor, int nEdges, int nVertLevels)
{
    int iEdge = blockIdx.x * blockDim.x + threadIdx.x;
    if (iEdge >= nEdges) return;
    const int nl = nVertLevels;
    const int c1 = (cellsOnEdge[iEdge * 2] - 1) * nl, c2 = (cellsOnEdge[iEdge * 2 + 1] - 1) * nl;
    const int v1 = (verticesOnEdge[iEdge * 2] - 1) * nl, v2 = (verticesOnEdge[iEdge * 2 + 1] - 1) * nl;
    const rk invDcEdge = D((rk)1.0, dcEdge[iEdge]);
    const rk invDvEdge = D((rk)1.0, dvEdge[iEdge]);
    const rk rTmp = M(momDel4, meshScalingDel4[iEdge]);
    const int kmax = maxLevelEdgeTop[iEdge];
    const int base = iEdge * nl;
    for (int k = 0; k < kmax; ++k) {
        const rk uDiffusion = S(M(M(divFactor, S(delsqDivergence[c2 + k], delsqDivergence[c1 + k])), invDcEdge),
                                M(S(delsqRelativeVorticity[v2 + k], delsqRelativeVorticity[v1 + k]), invDvEdge));
        tend[base + k] = S(tend[base + k], M(M((rk)edgeMask[base + k], uDiffusion), rTmp));
    }
}

// ---------------------------------------------------------------------------
// The tensor forms, ocn_vel_hmix_del2_tensor_tend and
// ocn_vel_hmix_del4_tensor_tend, through mpas_tensor_operations.
//
// Layout: a symmetric 3x3 tensor in MPAS's 6-index form (11, 22, 33, 12, 23,
// 13), tensor(6, nVertLevels, nX), is t[(iX*nVertLevels + k)*6 + c]; an R3
// vector field v(3, nVertLevels, nCells) is v[(iCell*nVertLevels + k)*3 + i];
// edgeNormalVectors/edgeTangentVectors(3, nEdges) are n[iEdge*3 + i]. One
// thread per (element, level), the level fastest; each thread's sums run in
// the Fortran's order (cells' edges in edgesOnCell order, p = 1..3), so no
// word depends on the launch. gfortran's SUM of a three-vector starts from 0
// and adds the products in order; so does an accumulator the Fortran zeroes.

// mpas_strain_rate_R3Cell's first loop (every edge, 'nEdges'): the outer
// product u_e n_e n_e* + v_e n_e t_e* (A(i,j) = n(i)*(u*n(j) + v*t(j))),
// stored by mpas_matrix_3x3_to_sym6index (the off-diagonals 0.5*(A(i,j)+A(j,i))).
extern "C" __global__ void ocn_tensor_outer_product_v842(
    rk *outerProductEdge, const rk *normalVelocity, const rk *tangentialVelocity,
    const rk *edgeNormalVectors, const rk *edgeTangentVectors, int nEdges, int nVertLevels)
{
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    const int iEdge = t / nVertLevels;
    if (iEdge >= nEdges) return;
    const int k = t - iEdge * nVertLevels;
    const rk u = normalVelocity[iEdge * nVertLevels + k], v = tangentialVelocity[iEdge * nVertLevels + k];
    const rk *n = edgeNormalVectors + iEdge * 3, *tv = edgeTangentVectors + iEdge * 3;
    rk a[3][3];
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            a[i][j] = M(n[i], A(M(u, n[j]), M(v, tv[j])));
    rk *o = outerProductEdge + (iEdge * nVertLevels + k) * 6;
    o[0] = a[0][0];
    o[1] = a[1][1];
    o[2] = a[2][2];
    o[3] = M((rk)0.5, A(a[0][1], a[1][0]));
    o[4] = M((rk)0.5, A(a[1][2], a[2][1]));
    o[5] = M((rk)0.5, A(a[0][2], a[2][0]));
}

// mpas_strain_rate_R3Cell's second loop: strainRateR3Cell is zeroed whole
// (MPAS's boundary cell nCells+1 too), then each of the first nCompute cells
// ('nCells') sums -edgeSignOnCell*outer*invAreaCell*dvEdge over its edges.
// Launch nCellRows * nVertLevels (the array's rows).
extern "C" __global__ void ocn_tensor_strain_rate_cells_v842(
    rk *strainRateR3Cell, const rk *outerProductEdge, const int *nEdgesOnCell, const int *edgesOnCell,
    const int *edgeSignOnCell, const rk *dvEdge, const rk *areaCell, int nCompute, int nCellRows,
    int nVertLevels, int maxEdges)
{
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    const int iCell = t / nVertLevels;
    if (iCell >= nCellRows) return;
    const int k = t - iCell * nVertLevels;
    rk s[6];
    for (int c = 0; c < 6; ++c) s[c] = (rk)0.0;
    if (iCell < nCompute) {
        const rk invAreaCell = D((rk)1.0, areaCell[iCell]);
        const int n = nEdgesOnCell[iCell];
        for (int i = 0; i < n; ++i) {
            const int iEdge = edgesOnCell[iCell * maxEdges + i] - 1;
            const rk sign = (rk)edgeSignOnCell[iCell * maxEdges + i];
            const rk *o = outerProductEdge + (iEdge * nVertLevels + k) * 6;
            for (int c = 0; c < 6; ++c)
                s[c] = S(s[c], M(M(M(sign, o[c]), invAreaCell), dvEdge[iEdge]));
        }
    }
    rk *out = strainRateR3Cell + (iCell * nVertLevels + k) * 6;
    for (int c = 0; c < 6; ++c) out[c] = s[c];
}

// mpas_matrix_cell_to_edge (every edge, 'nEdges') and the tensor tendency's
// scaling loop after it (nEdgesArray(size), the same edges): the edge's
// tensor 0.5*(cell1 + cell2), times the edge's factor above maxLevelEdgeTop
// and zero below. mode 0, del2: visc2 = coef*meshScaling, also added to
// viscosity above maxLevelEdgeTop. mode 1, del4's first pass: sqrt(coef*
// meshScaling). mode 2, del4's second pass: the same, and viscosity gets
// coef*meshScaling at every level (viscAllLevels = 1, v8.4.2) or nothing
// (viscAllLevels = 0, woof_del4_tensor_viscosity = 'corrected').
extern "C" __global__ void ocn_tensor_cell_to_edge_scaled_v842(
    rk *strainRateR3Edge, rk *viscosity, const rk *strainRateR3Cell, const int *cellsOnEdge,
    const int *maxLevelEdgeTop, const rk *meshScaling, rk coef, int mode, int viscAllLevels,
    int nEdges, int nVertLevels)
{
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    const int iEdge = t / nVertLevels;
    if (iEdge >= nEdges) return;
    const int k = t - iEdge * nVertLevels;
    const rk *c1 = strainRateR3Cell + ((cellsOnEdge[iEdge * 2] - 1) * nVertLevels + k) * 6;
    const rk *c2 = strainRateR3Cell + ((cellsOnEdge[iEdge * 2 + 1] - 1) * nVertLevels + k) * 6;
    rk *e = strainRateR3Edge + (iEdge * nVertLevels + k) * 6;
    const rk coefScaled = M(coef, meshScaling[iEdge]);
    const rk factor = mode == 0 ? coefScaled : SQRT(coefScaled);
    const int base = iEdge * nVertLevels + k;
    if (k < maxLevelEdgeTop[iEdge]) {
        for (int c = 0; c < 6; ++c) e[c] = M(factor, M((rk)0.5, A(c1[c], c2[c])));
        if (mode == 0) viscosity[base] = A(viscosity[base], factor);
    } else {
        for (int c = 0; c < 6; ++c) e[c] = (rk)0.0;
    }
    if (mode == 2 && viscAllLevels) viscosity[base] = A(viscosity[base], coefScaled);
}

// mpas_divergence_of_tensor_R3Cell: divTensorR3Cell zeroed whole, then each
// of the first nCompute cells ('nCells') sums -edgeSignOnCell*dvEdge*
// (n_e . T_e)*invAreaCell over its edges, n_e . T_e(q) = sum over p of
// n(p)*T(p,q) from 0. Launch nCellRows * nVertLevels.
extern "C" __global__ void ocn_tensor_divergence_cells_v842(
    rk *divTensorR3Cell, const rk *strainRateR3Edge, const int *nEdgesOnCell, const int *edgesOnCell,
    const int *edgeSignOnCell, const rk *dvEdge, const rk *areaCell, const rk *edgeNormalVectors,
    int nCompute, int nCellRows, int nVertLevels, int maxEdges)
{
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    const int iCell = t / nVertLevels;
    if (iCell >= nCellRows) return;
    const int k = t - iCell * nVertLevels;
    rk d[3] = {(rk)0.0, (rk)0.0, (rk)0.0};
    if (iCell < nCompute) {
        const rk invAreaCell = D((rk)1.0, areaCell[iCell]);
        const int n = nEdgesOnCell[iCell];
        for (int i = 0; i < n; ++i) {
            const int iEdge = edgesOnCell[iCell * maxEdges + i] - 1;
            const rk sign = (rk)edgeSignOnCell[iCell * maxEdges + i];
            const rk *s6 = strainRateR3Edge + (iEdge * nVertLevels + k) * 6;
            // mpas_matrix_sym6index_to_3x3
            const rk tm[3][3] = {{s6[0], s6[3], s6[5]}, {s6[3], s6[1], s6[4]}, {s6[5], s6[4], s6[2]}};
            const rk *nv = edgeNormalVectors + iEdge * 3;
            const rk signDv = M(sign, dvEdge[iEdge]);
            for (int q = 0; q < 3; ++q) {
                rk dot = (rk)0.0;
                for (int p = 0; p < 3; ++p) dot = A(dot, M(nv[p], tm[p][q]));
                d[q] = S(d[q], M(M(signDv, dot), invAreaCell));
            }
        }
    }
    rk *out = divTensorR3Cell + (iCell * nVertLevels + k) * 3;
    for (int q = 0; q < 3; ++q) out[q] = d[q];
}

// mpas_vector_R3Cell_to_normalVectorEdge (withTangent = 0; tangentialVectorEdge
// is not touched) and mpas_vector_R3Cell_to_2DEdge (withTangent = 1) (every edge, 'nEdges'): the edge's vector
// 0.5*(cell1 + cell2) dotted with the edge's normal (and tangent), each SUM
// from 0 over i = 1..3.
extern "C" __global__ void ocn_tensor_vector_to_edge_v842(
    rk *normalVectorEdge, rk *tangentialVectorEdge, const rk *vectorR3Cell, const int *cellsOnEdge,
    const rk *edgeNormalVectors, const rk *edgeTangentVectors, int withTangent, int nEdges, int nVertLevels)
{
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    const int iEdge = t / nVertLevels;
    if (iEdge >= nEdges) return;
    const int k = t - iEdge * nVertLevels;
    const rk *c1 = vectorR3Cell + ((cellsOnEdge[iEdge * 2] - 1) * nVertLevels + k) * 3;
    const rk *c2 = vectorR3Cell + ((cellsOnEdge[iEdge * 2 + 1] - 1) * nVertLevels + k) * 3;
    rk v[3];
    for (int i = 0; i < 3; ++i) v[i] = M((rk)0.5, A(c1[i], c2[i]));
    rk normal = (rk)0.0;
    for (int i = 0; i < 3; ++i) normal = A(normal, M(v[i], edgeNormalVectors[iEdge * 3 + i]));
    normalVectorEdge[iEdge * nVertLevels + k] = normal;
    if (withTangent) {
        rk tangential = (rk)0.0;
        for (int i = 0; i < 3; ++i) tangential = A(tangential, M(v[i], edgeTangentVectors[iEdge * 3 + i]));
        tangentialVectorEdge[iEdge * nVertLevels + k] = tangential;
    }
}

// The tensor forms' tendency (owned edges, nEdgesArray(1)), above
// maxLevelEdgeTop: del2 (subtract = 0) adds edgeMask*normalVectorEdge, del4
// (subtract = 1) subtracts it.
extern "C" __global__ void ocn_tensor_tend_v842(
    rk *tend, const rk *normalVectorEdge, const int *maxLevelEdgeTop, const int *edgeMask, int subtract,
    int nEdges, int nVertLevels)
{
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    const int iEdge = t / nVertLevels;
    if (iEdge >= nEdges) return;
    const int k = t - iEdge * nVertLevels;
    if (k >= maxLevelEdgeTop[iEdge]) return;
    const int base = iEdge * nVertLevels + k;
    const rk term = M((rk)edgeMask[base], normalVectorEdge[base]);
    tend[base] = subtract ? S(tend[base], term) : A(tend[base], term);
}
