// MPAS-Ocean v8.4.2: the forward mode's mesh initialisation, what
// ocn_forward_mode_init and ocn_init_routines_block derive from a mesh file
// before the first step (the reference vertical grid, the level extents and
// masks, the sign fields, the tracer advection's second derivatives and
// coefficients, the RBF vectors and the vector reconstruction's
// coefficients).
//
// A modified derivative of MPAS-Model v8.4.2 (MPAS-Dev/MPAS-Model,
// f34984b2c89353cf31c235b08d3b4acd96b37bb3), transcribed from
//   src/core_ocean/shared/mpas_ocn_init_routines.F
//     (ocn_init_routines_vert_coord, ocn_init_routines_compute_max_level,
//     ocn_init_routines_setup_sign_and_index_fields)
//   src/operators/mpas_tracer_advection_helpers.F
//     (mpas_initialize_deriv_two, mpas_tracer_advection_coefficients)
//   src/operators/mpas_geometry_utils.F (mpas_sphere_angle, mpas_arc_length,
//     mpas_arc_bisect, mpas_poly_fit_2)
//   src/operators/mpas_matrix_operations.F (mpas_migs, mpas_elgs)
//   src/operators/mpas_vector_operations.F (mpas_initialize_vectors,
//     mpas_initialize_tangent_vectors, mpas_fix_periodicity,
//     mpas_unit_vec_in_r3, mpas_cross_product_in_r3)
//   src/operators/mpas_rbf_interpolation.F
//     (mpas_rbf_interp_func_3D_plane_vec_const_dir_comp_coeffs,
//     mpas_set_up_vector_dirichlet_rbf_matrix_and_rhs, evaluate_rbf,
//     mpas_legs, elgs)
//   src/operators/mpas_vector_reconstruction.F (mpas_init_reconstruct)
// Copyright (c) 2013-2019, Los Alamos National Security, LLC (LANS) and the
// University Corporation for Atmospheric Research (UCAR); BSD-3-Clause, the
// terms in licenses/LICENSE-MPAS-BSD-3-Clause.txt. This is not the version
// available from LANS and UCAR.
//
// One source for both precisions (RKIND 4 unless MPAS_RKIND8 is defined).
// Every operation is an explicit round-to-nearest intrinsic in the Fortran's
// evaluation order (gfortran -O0 -ffp-contract=off -ffrontend-optimize):
// SUM and an inlined MATMUL are a sum from zero in index order, x**2 is x*x,
// MAX and MIN are chosen on the words as an integer select. One thread per
// cell or edge; the small dense systems of mpas_poly_fit_2 and the RBF fit
// are thread-local arrays sized for MI_MAXE edges on a cell (the host refuses
// larger maxEdges).
//
// libm: RKIND 4 calls glibc's sinf, cosf and asinf (glibc_trig_flt32.cuh).
// RKIND 8 calls glibc 2.39's sin, cos and asin behind MI_TRIG_GLIBC (the
// opt-in LGPL transcription), else the correctly rounded sin and cos
// (wcr_sin, uw_cos); a sphere's asin there (MI_CR_SPHERE, corrected mode) is
// CORE-MATH's correctly rounded asin (uw_asin, cr_asin_flt64.cuh). pii = 2.*asin(1.0) is folded by gfortran at the default real
// kind: binary32 pi at RKIND 4, binary64 pi at RKIND 8 (MPAS's double build
// promotes the default real: -fdefault-real-8 -fdefault-double-8).
//
// Layout: Fortran a(n1, n2+1) is a[i2*n1 + i1] (C order, the last Fortran
// index slowest); derivTwo (maxEdges2, 2, nEdges+1) is
// d[(iEdge*2 + side)*me2 + j]; coeffs_reconstruct (3, maxEdges, nCells+1) is
// c[(iCell*me + i)*3 + j]; cellTangentPlane (3, 2, nCells+1) is
// t[(iCell*2 + p)*3 + j]. Connectivity is 1-based; nCells+1 (and so on) is
// the missing neighbour.

#ifdef MPAS_RKIND8
typedef double rk;
#define A(a,b) __dadd_rn((a),(b))
#define S(a,b) __dsub_rn((a),(b))
#define M(a,b) __dmul_rn((a),(b))
#define D(a,b) __ddiv_rn((a),(b))
#define SQRT(a) __dsqrt_rn(a)
#define C(x) x
__device__ __forceinline__ rk mi_max(rk a, rk b) {
    return __longlong_as_double(b > a ? __double_as_longlong(b) : __double_as_longlong(a));
}
__device__ __forceinline__ rk mi_min(rk a, rk b) {
    return __longlong_as_double(b < a ? __double_as_longlong(b) : __double_as_longlong(a));
}
#ifdef MI_TRIG_GLIBC
#define MI_SIN(x) g239::g239_sin(x)
#define MI_COS(x) g239::g239_cos(x)
#define MI_ASIN(x) g239::g239_asin(x)
#define MI_HAS_ASIN 1
#else
#define MI_SIN(x) wcr_sin(x)
#define MI_COS(x) uw_cos(x)
#ifdef MI_CR_SPHERE
// corrected mode on a sphere: CORE-MATH's correctly rounded asin (cr_asin_flt64.cuh), within 1 ulp of glibc's
#define MI_ASIN(x) uw_asin(x)
#define MI_HAS_ASIN 1
#endif
#endif
#else
typedef float rk;
#define A(a,b) __fadd_rn((a),(b))
#define S(a,b) __fsub_rn((a),(b))
#define M(a,b) __fmul_rn((a),(b))
#define D(a,b) __fdiv_rn((a),(b))
#define SQRT(a) __fsqrt_rn(a)
#define C(x) x##f
__device__ __forceinline__ rk mi_max(rk a, rk b) {
    return __int_as_float(b > a ? __float_as_int(b) : __float_as_int(a));
}
__device__ __forceinline__ rk mi_min(rk a, rk b) {
    return __int_as_float(b < a ? __float_as_int(b) : __float_as_int(a));
}
#define MI_SIN(x) glibc_sinf(x)
#define MI_COS(x) glibc_cosf(x)
#define MI_ASIN(x) glibc_asinf(x)
#define MI_HAS_ASIN 1
#endif
// pii = 2.*asin(1.0), folded (correctly rounded) at the default real kind
#ifdef MPAS_RKIND8
#define MI_PII 3.141592653589793
#else
#define MI_PII 3.14159274101257324f
#endif
// the largest nEdgesOnCell (and maxEdges) the thread-local systems hold
#define MI_MAXE 16
#define MI_NP (MI_MAXE + 1)
#define MI_NR (MI_MAXE + 2)
#define MI_NS (2 * MI_MAXE + 2)
__device__ __forceinline__ int mi_thread() { return blockIdx.x * blockDim.x + threadIdx.x; }

// cos and sin of angleEdge, edges 1..nEdges (the analysis members' zonal and meridional parts)
extern "C" __global__ void ocn_mi_edge_angle_v842(rk *cosAngle, rk *sinAngle, const rk *angleEdge, int nEdges)
{
    const int e = mi_thread();
    if (e >= nEdges) return;
    cosAngle[e] = MI_COS(angleEdge[e]);
    sinAngle[e] = MI_SIN(angleEdge[e]);
}

// ------------------------------------------------------------ ocn_init_routines_vert_coord

// the reference grid (one thread): refBottomDepthTopOfCell, refLayerThickness, refZMid
extern "C" __global__ void ocn_mi_vert_coord_v842(
    rk *refBottomDepthTopOfCell, rk *refLayerThickness, rk *refZMid, const rk *refBottomDepth, int nl)
{
    if (mi_thread() != 0) return;
    refBottomDepthTopOfCell[0] = C(0.0);
    for (int k = 0; k < nl; ++k) {
        refBottomDepthTopOfCell[k + 1] = refBottomDepth[k];
        refLayerThickness[k] = S(refBottomDepth[k], refBottomDepthTopOfCell[k]);
        refZMid[k] = S(-refBottomDepthTopOfCell[k], D(refLayerThickness[k], C(2.0)));
    }
}

// ------------------------------------------------------------ ocn_init_routines_compute_max_level

// edges 1..nEdges+1: maxLevelEdgeTop/Bot, boundaryEdge, edgeMask (the extra edge: 0, 0, 1, 0)
extern "C" __global__ void ocn_mi_max_level_edges_v842(
    int *maxLevelEdgeTop, int *maxLevelEdgeBot, int *boundaryEdge, int *edgeMask, const int *maxLevelCell,
    const int *cellsOnEdge, int nEdges, int nl)
{
    const int e = mi_thread();
    if (e > nEdges) return;
    int top = 0, bot = 0;
    if (e < nEdges) {
        const int a = maxLevelCell[cellsOnEdge[e * 2] - 1], b = maxLevelCell[cellsOnEdge[e * 2 + 1] - 1];
        top = a < b ? a : b;
        bot = a > b ? a : b;
    }
    maxLevelEdgeTop[e] = top;
    maxLevelEdgeBot[e] = bot;
    for (int k = 0; k < nl; ++k) {
        boundaryEdge[e * nl + k] = k < top ? 0 : 1;
        edgeMask[e * nl + k] = k < top ? 1 : 0;
    }
}

// vertices 1..nVertices+1: maxLevelVertexBot/Top and vertexMask (the extra vertex: 0, 0, 0)
extern "C" __global__ void ocn_mi_max_level_vertices_v842(
    int *maxLevelVertexBot, int *maxLevelVertexTop, int *vertexMask, const int *maxLevelCell,
    const int *cellsOnVertex, int nVertices, int vertexDegree, int nl)
{
    const int v = mi_thread();
    if (v > nVertices) return;
    int bot = 0, top = 0;
    if (v < nVertices) {
        bot = top = maxLevelCell[cellsOnVertex[v * vertexDegree] - 1];
        for (int i = 1; i < vertexDegree; ++i) {
            const int m = maxLevelCell[cellsOnVertex[v * vertexDegree + i] - 1];
            bot = m > bot ? m : bot;
            top = m < top ? m : top;
        }
    }
    maxLevelVertexBot[v] = bot;
    maxLevelVertexTop[v] = top;
    for (int k = 0; k < nl; ++k) vertexMask[v * nl + k] = k < bot ? 1 : 0;
}

// cells 1..nCells+1: cellMask; boundaryCell zeroed (the edges' pass marks it)
extern "C" __global__ void ocn_mi_max_level_cells_v842(
    int *cellMask, int *boundaryCell, const int *maxLevelCell, int nCells, int nl)
{
    const int c = mi_thread();
    if (c > nCells) return;
    for (int k = 0; k < nl; ++k) {
        cellMask[c * nl + k] = (c < nCells && maxLevelCell[c] >= k + 1) ? 1 : 0;
        boundaryCell[c * nl + k] = 0;
    }
}

// boundaryVertex zeroed, vertices 1..nVertices+1
extern "C" __global__ void ocn_mi_zero_int_v842(int *a, int n)
{
    const int i = mi_thread();
    if (i < n) a[i] = 0;
}

// edges 1..nEdges: a boundary level marks its two cells and two vertices
// (every write is 1, so the order of the edges' writes is immaterial)
extern "C" __global__ void ocn_mi_mark_boundaries_v842(
    int *boundaryCell, int *boundaryVertex, const int *boundaryEdge, const int *cellsOnEdge,
    const int *verticesOnEdge, int nEdges, int nl)
{
    const int e = mi_thread();
    if (e >= nEdges) return;
    for (int k = 0; k < nl; ++k) {
        if (boundaryEdge[e * nl + k] == 1) {
            boundaryCell[(cellsOnEdge[e * 2] - 1) * nl + k] = 1;
            boundaryCell[(cellsOnEdge[e * 2 + 1] - 1) * nl + k] = 1;
            boundaryVertex[(verticesOnEdge[e * 2] - 1) * nl + k] = 1;
            boundaryVertex[(verticesOnEdge[e * 2 + 1] - 1) * nl + k] = 1;
        }
    }
}

// ------------------------------------------------------------ ocn_init_routines_setup_sign_and_index_fields

// cells 1..nCells+1: edgeSignOnCell and kiteIndexOnCell (the extra cell's 0)
extern "C" __global__ void ocn_mi_cell_signs_v842(
    int *edgeSignOnCell, int *kiteIndexOnCell, const int *nEdgesOnCell, const int *edgesOnCell,
    const int *verticesOnCell, const int *cellsOnEdge, const int *cellsOnVertex, int nCells, int me,
    int vertexDegree)
{
    const int c = mi_thread();
    if (c > nCells) return;
    for (int i = 0; i < me; ++i) {
        edgeSignOnCell[c * me + i] = 0;
        kiteIndexOnCell[c * me + i] = 0;
    }
    if (c == nCells) return;
    for (int i = 0; i < nEdgesOnCell[c]; ++i) {
        const int e = edgesOnCell[c * me + i] - 1, v = verticesOnCell[c * me + i] - 1;
        edgeSignOnCell[c * me + i] = (c + 1 == cellsOnEdge[e * 2]) ? -1 : 1;
        for (int j = 0; j < vertexDegree; ++j)
            if (cellsOnVertex[v * vertexDegree + j] == c + 1) kiteIndexOnCell[c * me + i] = j + 1;
    }
}

// vertices 1..nVertices+1: edgeSignOnVertex, ld slots wide (the Registry's
// maxEdges, or vertexDegree as the step's pools hold it); the extra vertex
// and the slots past vertexDegree 0
extern "C" __global__ void ocn_mi_vertex_signs_v842(
    int *edgeSignOnVertex, const int *edgesOnVertex, const int *verticesOnEdge, int nVertices, int ld,
    int vertexDegree)
{
    const int v = mi_thread();
    if (v > nVertices) return;
    for (int i = 0; i < ld; ++i) edgeSignOnVertex[v * ld + i] = 0;
    if (v == nVertices) return;
    for (int i = 0; i < vertexDegree; ++i) {
        const int e = edgesOnVertex[v * vertexDegree + i] - 1;
        edgeSignOnVertex[v * ld + i] = (v + 1 == verticesOnEdge[e * 2]) ? -1 : 1;
    }
}

// ------------------------------------------------------------ mpas_initialize_deriv_two

#ifdef MI_HAS_ASIN
__device__ rk mi_arc_length(rk ax, rk ay, rk az, rk bx, rk by, rk bz)
{
    const rk cx = S(bx, ax), cy = S(by, ay), cz = S(bz, az);
    const rk r = SQRT(A(A(M(ax, ax), M(ay, ay)), M(az, az)));
    const rk c = SQRT(A(A(M(cx, cx), M(cy, cy)), M(cz, cz)));
    return M(M(r, C(2.0)), MI_ASIN(D(c, M(C(2.0), r))));
}

__device__ rk mi_sphere_angle(rk ax, rk ay, rk az, rk bx, rk by, rk bz, rk cx, rk cy, rk cz)
{
    const rk a = mi_arc_length(bx, by, bz, cx, cy, cz);
    const rk b = mi_arc_length(ax, ay, az, cx, cy, cz);
    const rk c = mi_arc_length(ax, ay, az, bx, by, bz);
    const rk abx = S(bx, ax), aby = S(by, ay), abz = S(bz, az);
    const rk acx = S(cx, ax), acy = S(cy, ay), acz = S(cz, az);
    const rk dx = S(M(aby, acz), M(abz, acy));
    const rk dy = -S(M(abx, acz), M(abz, acx));
    const rk dz = S(M(abx, acy), M(aby, acx));
    const rk s = M(C(0.5), A(A(a, b), c));
    const rk ratio = D(M(MI_SIN(S(s, b)), MI_SIN(S(s, c))), M(MI_SIN(b), MI_SIN(c)));
    const rk sin_angle = SQRT(mi_min(C(1.0), mi_max(C(0.0), ratio)));
    const rk angle = M(C(2.0), MI_ASIN(mi_max(mi_min(sin_angle, C(1.0)), C(-1.0))));
    return A(A(M(dx, ax), M(dy, ay)), M(dz, az)) >= C(0.0) ? angle : -angle;
}

__device__ void mi_arc_bisect(rk ax, rk ay, rk az, rk bx, rk by, rk bz, rk &cx, rk &cy, rk &cz)
{
    const rk r = SQRT(A(A(M(ax, ax), M(ay, ay)), M(az, az)));
    cx = M(C(0.5), A(ax, bx));
    cy = M(C(0.5), A(ay, by));
    cz = M(C(0.5), A(az, bz));
    // diametrically opposite ends stop MPAS (MPAS_LOG_CRIT); they leave the midpoint here
    if (!(cx == C(0.0) && cy == C(0.0) && cz == C(0.0))) {
        const rk d = SQRT(A(A(M(cx, cx), M(cy, cy)), M(cz, cz)));
        cx = D(M(r, cx), d);
        cy = D(M(r, cy), d);
        cz = D(M(r, cz), d);
    }
}
#endif

// mpas_elgs on a(n, n) (Fortran a(i, j) is a[i*ld + j], rows 0-based); indx 0-based
__device__ void mi_elgs(rk *a, int n, int ld, int *indx)
{
    rk c[MI_NR];
    for (int i = 0; i < n; ++i) indx[i] = i;
    for (int i = 0; i < n; ++i) {
        rk c1 = C(0.0);
        for (int j = 0; j < n; ++j) c1 = mi_max(c1, fabs(a[i * ld + j]));
        c[i] = c1;
    }
    int k = 0;
    for (int j = 0; j < n - 1; ++j) {
        rk pi1 = C(0.0);
        for (int i = j; i < n; ++i) {
            const rk pi = D(fabs(a[indx[i] * ld + j]), c[indx[i]]);
            if (pi > pi1) {
                pi1 = pi;
                k = i;
            }
        }
        const int itmp = indx[j];
        indx[j] = indx[k];
        indx[k] = itmp;
        for (int i = j + 1; i < n; ++i) {
            const rk pj = D(a[indx[i] * ld + j], a[indx[j] * ld + j]);
            a[indx[i] * ld + j] = pj;
            for (int kk = j + 1; kk < n; ++kk) a[indx[i] * ld + kk] = S(a[indx[i] * ld + kk], M(pj, a[indx[j] * ld + kk]));
        }
    }
}

// one cell's sides of derivTwo (cells 1..nCells; a cell with a missing
// neighbour leaves its sides as they are, zero)
extern "C" __global__ void ocn_mi_deriv_two_v842(
    rk *derivTwo, const int *nEdgesOnCell, const int *cellsOnCell, const int *edgesOnCell, const int *cellsOnEdge,
    const int *verticesOnEdge, const rk *xCell, const rk *yCell, const rk *zCell, const rk *xVertex,
    const rk *yVertex, const rk *zVertex, const rk *angleEdge, const rk *dcEdge, int nCells, int me, int me2,
    int onSphere, rk sphereRadius)
{
    const int c = mi_thread();
    if (c >= nCells) return;
    const int ne = nEdgesOnCell[c];
    const int n = ne + 1;
    int cells[MI_NP];
    cells[0] = c + 1;
    for (int i = 1; i <= ne; ++i) cells[i] = cellsOnCell[c * me + i - 1];
    for (int i = 0; i < n; ++i)
        if (cells[i] > nCells) return;
    rk xp[MI_MAXE], yp[MI_MAXE], angle[MI_MAXE];
#ifdef MI_HAS_ASIN
    rk xc[MI_NP], yc[MI_NP], zc[MI_NP], thetat[MI_MAXE];
#endif
    if (onSphere) {
#ifdef MI_HAS_ASIN
        for (int i = 0; i < n; ++i) {
            xc[i] = D(xCell[cells[i] - 1], sphereRadius);
            yc[i] = D(yCell[cells[i] - 1], sphereRadius);
            zc[i] = D(zCell[cells[i] - 1], sphereRadius);
        }
        rk theta_abs;
        if (zc[0] == C(1.0))
            theta_abs = D(MI_PII, C(2.0));
        else
            theta_abs = S(D(MI_PII, C(2.0)), mi_sphere_angle(xc[0], yc[0], zc[0], xc[1], yc[1], zc[1], C(0.0),
                                                                C(0.0), C(1.0)));
        rk thetav[MI_MAXE], dl[MI_MAXE];
        for (int i = 0; i < n - 1; ++i) {
            const int ip2 = i + 2 > n - 1 ? 1 : i + 2;
            thetav[i] = mi_sphere_angle(xc[0], yc[0], zc[0], xc[i + 1], yc[i + 1], zc[i + 1], xc[ip2], yc[ip2],
                                        zc[ip2]);
            dl[i] = M(sphereRadius, mi_arc_length(xc[0], yc[0], zc[0], xc[i + 1], yc[i + 1], zc[i + 1]));
        }
        for (int i = 0; i < n - 1; ++i) dl[i] = D(dl[i], C(1.0));  // length_scale = 1.
        thetat[0] = theta_abs;
        for (int i = 1; i < n - 1; ++i) thetat[i] = A(thetat[i - 1], thetav[i - 1]);
        for (int i = 0; i < n - 1; ++i) {
            xp[i] = M(MI_COS(thetat[i]), dl[i]);
            yp[i] = M(MI_SIN(thetat[i]), dl[i]);
        }
#endif
    } else {
        for (int i = 0; i < n - 1; ++i) {
            const int e = edgesOnCell[c * me + i] - 1;
            angle[i] = angleEdge[e];
            if (c + 1 != cellsOnEdge[e * 2]) angle[i] = S(angle[i], MI_PII);
            xp[i] = M(dcEdge[e], MI_COS(angle[i]));
            yp[i] = M(dcEdge[e], MI_SIN(angle[i]));
        }
    }
    // mpas_poly_fit_2(amatrix, bmatrix, wmatrix, ma = n, na = 6, 25): the
    // weights are the identity on 1..n; each MATMUL is a sum from zero
    const int m = n;
    rk a[MI_NP][6], h[MI_NP][MI_NP], ath[6][MI_NP], atha[6 * 6], inv[6][6], b[6][MI_NP];
    for (int j = 0; j < 6; ++j) a[0][j] = j == 0 ? C(1.0) : C(0.0);
    for (int i = 1; i < m; ++i) {
        a[i][0] = C(1.0);
        a[i][1] = xp[i - 1];
        a[i][2] = yp[i - 1];
        a[i][3] = M(xp[i - 1], xp[i - 1]);
        a[i][4] = M(xp[i - 1], yp[i - 1]);
        a[i][5] = M(yp[i - 1], yp[i - 1]);
    }
    // h = matmul(transpose(w), w)
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < m; ++j) {
            rk s = C(0.0);
            for (int k = 0; k < m; ++k) s = A(s, M(k == i ? C(1.0) : C(0.0), k == j ? C(1.0) : C(0.0)));
            h[i][j] = s;
        }
    // ath = matmul(transpose(a), h)
    for (int i = 0; i < 6; ++i)
        for (int j = 0; j < m; ++j) {
            rk s = C(0.0);
            for (int k = 0; k < m; ++k) s = A(s, M(a[k][i], h[k][j]));
            ath[i][j] = s;
        }
    // atha = matmul(ath, a)
    for (int i = 0; i < 6; ++i)
        for (int j = 0; j < 6; ++j) {
            rk s = C(0.0);
            for (int k = 0; k < m; ++k) s = A(s, M(ath[i][k], a[k][j]));
            atha[i * 6 + j] = s;
        }
    // mpas_migs(atha, 6, atha_inv, indx)
    {
        rk bb[6][6];
        int indx[6];
        for (int i = 0; i < 6; ++i)
            for (int j = 0; j < 6; ++j) bb[i][j] = i == j ? C(1.0) : C(0.0);
        mi_elgs(atha, 6, 6, indx);
        for (int i = 0; i < 5; ++i)
            for (int j = i + 1; j < 6; ++j)
                for (int k = 0; k < 6; ++k)
                    bb[indx[j]][k] = S(bb[indx[j]][k], M(atha[indx[j] * 6 + i], bb[indx[i]][k]));
        for (int i = 0; i < 6; ++i) {
            inv[5][i] = D(bb[indx[5]][i], atha[indx[5] * 6 + 5]);
            for (int j = 4; j >= 0; --j) {
                rk x = bb[indx[j]][i];
                for (int k = j + 1; k < 6; ++k) x = S(x, M(atha[indx[j] * 6 + k], inv[k][i]));
                inv[j][i] = D(x, atha[indx[j] * 6 + j]);
            }
        }
    }
    // b = matmul(atha_inv, ath)
    for (int i = 0; i < 6; ++i)
        for (int j = 0; j < m; ++j) {
            rk s = C(0.0);
            for (int k = 0; k < 6; ++k) s = A(s, M(inv[i][k], ath[k][j]));
            b[i][j] = s;
        }
    for (int i = 0; i < ne; ++i) {
        const int e = edgesOnCell[c * me + i] - 1;
        const int side = (c + 1 == cellsOnEdge[e * 2]) ? 0 : 1;
        rk cos2t, sin2t;
        if (onSphere) {
#ifdef MI_HAS_ASIN
            const int v1 = verticesOnEdge[e * 2] - 1, v2 = verticesOnEdge[e * 2 + 1] - 1;
            const rk xv1 = D(xVertex[v1], sphereRadius), yv1 = D(yVertex[v1], sphereRadius),
                     zv1 = D(zVertex[v1], sphereRadius), xv2 = D(xVertex[v2], sphereRadius),
                     yv2 = D(yVertex[v2], sphereRadius), zv2 = D(zVertex[v2], sphereRadius);
            rk xec, yec, zec;
            mi_arc_bisect(xv1, yv1, zv1, xv2, yv2, zv2, xec, yec, zec);
            const rk thetae = A(mi_sphere_angle(xc[0], yc[0], zc[0], xc[i + 1], yc[i + 1], zc[i + 1], xec, yec, zec),
                                thetat[i]);
            cos2t = MI_COS(thetae);
            sin2t = MI_SIN(thetae);
#else
            cos2t = sin2t = C(0.0);
#endif
        } else {
            cos2t = MI_COS(angle[i]);
            sin2t = MI_SIN(angle[i]);
        }
        const rk costsint = M(cos2t, sin2t);
        cos2t = M(cos2t, cos2t);
        sin2t = M(sin2t, sin2t);
        rk *d = derivTwo + (e * 2 + side) * me2;
        for (int j = 0; j < n; ++j)
            d[j] = A(A(M(M(C(2.0), cos2t), b[3][j]), M(M(C(2.0), costsint), b[4][j])), M(M(C(2.0), sin2t), b[5][j]));
    }
}

// ------------------------------------------------------------ mpas_tracer_advection_coefficients

// edges 1..nEdges: highOrderAdvectionMask from boundaryCell, and for an edge
// between two of the block's cells the stencil sorted by indexToCellID and
// its coefficients (other edges keep theirs)
extern "C" __global__ void ocn_mi_adv_coefs_v842(
    rk *advCoefs, rk *advCoefs3rd, int *nAdvCellsForEdge, int *advCellsForEdge, int *highOrderAdvectionMask,
    const rk *derivTwo, const int *boundaryCell, const int *cellsOnEdge, const int *nEdgesOnCell,
    const int *cellsOnCell, const int *indexToCellID, const rk *dcEdge, const rk *dvEdge, int nCells, int nEdges,
    int me, int me2, int na, int nl)
{
    const int e = mi_thread();
    if (e >= nEdges) return;
    nAdvCellsForEdge[e] = 0;
    const int c1 = cellsOnEdge[e * 2], c2 = cellsOnEdge[e * 2 + 1];
    for (int k = 0; k < nl; ++k)
        highOrderAdvectionMask[e * nl + k] =
            (boundaryCell[(c1 - 1) * nl + k] == 1 || boundaryCell[(c2 - 1) * nl + k] == 1) ? 0 : 1;
    if (!(c1 <= nCells && c2 <= nCells)) return;
    int cell[MI_NS], key[MI_NS];
    int n = 0;
    cell[n] = c1; key[n++] = indexToCellID[c1 - 1];
    cell[n] = c2; key[n++] = indexToCellID[c2 - 1];
    for (int side = 0; side < 2; ++side) {
        const int owner = side == 0 ? c1 : c2;
        for (int i = 0; i < nEdgesOnCell[owner - 1]; ++i) {
            const int nb = cellsOnCell[(owner - 1) * me + i];
            bool seen = false;
            for (int p = 0; p < n; ++p) seen = seen || cell[p] == nb;
            if (!seen) {
                cell[n] = nb;
                key[n++] = indexToCellID[nb - 1];
            }
        }
    }
    // mpas_quicksort on the (distinct) global ids: the sorted order is the order
    for (int i = 1; i < n; ++i) {
        const int kk = key[i], cc = cell[i];
        int j = i - 1;
        while (j >= 0 && key[j] > kk) {
            key[j + 1] = key[j];
            cell[j + 1] = cell[j];
            --j;
        }
        key[j + 1] = kk;
        cell[j + 1] = cc;
    }
    nAdvCellsForEdge[e] = n;
    for (int i = 0; i < n; ++i) advCellsForEdge[e * na + i] = cell[i];
    rk *adv = advCoefs + e * na, *adv3 = advCoefs3rd + e * na;
    for (int i = 0; i < na; ++i) {
        adv[i] = C(0.0);
        adv3[i] = C(0.0);
    }
    for (int side = 0; side < 2; ++side) {
        const int owner = side == 0 ? c1 : c2;
        const rk *d = derivTwo + (e * 2 + side) * me2;
        for (int slot = 0; slot <= nEdgesOnCell[owner - 1]; ++slot) {
            const int id = indexToCellID[(slot == 0 ? owner : cellsOnCell[(owner - 1) * me + slot - 1]) - 1];
            int k = 0;
            while (k < n && key[k] != id) ++k;
            if (k < n) {
                adv[k] = A(adv[k], d[slot]);
                adv3[k] = side == 0 ? A(adv3[k], d[slot]) : S(adv3[k], d[slot]);
            }
        }
    }
    const rk dc2 = M(dcEdge[e], dcEdge[e]);
    for (int i = 0; i < n; ++i) {
        adv[i] = -D(M(dc2, adv[i]), C(12.0));
        adv3[i] = -D(M(dc2, adv3[i]), C(12.0));
    }
    for (int side = 0; side < 2; ++side) {
        const int id = indexToCellID[(side == 0 ? c1 : c2) - 1];
        int k = 0;
        while (k < n && key[k] != id) ++k;
        if (k < n) adv[k] = A(adv[k], C(0.5));
    }
    for (int i = 0; i < n; ++i) {
        adv[i] = M(dvEdge[e], adv[i]);
        adv3[i] = M(dvEdge[e], adv3[i]);
    }
}

// ------------------------------------------------------------ mpas_initialize_vectors

__device__ __forceinline__ rk mi_fix_periodicity(rk pxi, rk xci, rk xiRef)
{
    const rk dist = S(pxi, xci);
    if (fabs(dist) > M(xiRef, C(0.5))) return S(pxi, M(D(dist, fabs(dist)), xiRef));
    return pxi;
}

__device__ __forceinline__ void mi_unit(rk *x)
{
    const rk mag = SQRT(A(A(M(x[0], x[0]), M(x[1], x[1])), M(x[2], x[2])));
    x[0] = D(x[0], mag);
    x[1] = D(x[1], mag);
    x[2] = D(x[2], mag);
}

// cells 1..nCells+1: localVerticalUnitVectors (the extra cell's 0)
extern "C" __global__ void ocn_mi_vertical_vectors_v842(
    rk *localVerticalUnitVectors, const rk *xCell, const rk *yCell, const rk *zCell, int nCells, int onSphere)
{
    const int c = mi_thread();
    if (c > nCells) return;
    rk *v = localVerticalUnitVectors + c * 3;
    if (c == nCells) {
        v[0] = v[1] = v[2] = C(0.0);
    } else if (onSphere) {
        v[0] = xCell[c];
        v[1] = yCell[c];
        v[2] = zCell[c];
        mi_unit(v);
    } else {
        v[0] = C(0.0);
        v[1] = C(0.0);
        v[2] = C(1.0);
    }
}

// edges 1..nEdges+1: edgeNormalVectors (the extra edge's 0); with
// tangent != 0, edgeTangentVectors (mpas_initialize_tangent_vectors) too
extern "C" __global__ void ocn_mi_edge_vectors_v842(
    rk *edgeNormalVectors, rk *edgeTangentVectors, const int *cellsOnEdge, const int *verticesOnEdge,
    const rk *xCell, const rk *yCell, const rk *zCell, const rk *xEdge, const rk *yEdge, const rk *zEdge,
    const rk *xVertex, const rk *yVertex, const rk *zVertex, int nCells, int nEdges, int isPeriodic, rk xPeriod,
    rk yPeriod)
{
    const int e = mi_thread();
    if (e > nEdges) return;
    rk *nv = edgeNormalVectors + e * 3;
    if (e == nEdges) {
        nv[0] = nv[1] = nv[2] = C(0.0);
        return;
    }
    const int c1 = cellsOnEdge[e * 2] - 1, c2 = cellsOnEdge[e * 2 + 1] - 1;
    if (c1 == nCells) {
        if (isPeriodic) {
            nv[0] = S(xCell[c2], mi_fix_periodicity(xEdge[e], xCell[c2], xPeriod));
            nv[1] = S(yCell[c2], mi_fix_periodicity(yEdge[e], yCell[c2], yPeriod));
        } else {
            nv[0] = S(xCell[c2], xEdge[e]);
            nv[1] = S(yCell[c2], yEdge[e]);
        }
        nv[2] = S(zCell[c2], zEdge[e]);
    } else if (c2 == nCells) {
        if (isPeriodic) {
            nv[0] = S(mi_fix_periodicity(xEdge[e], xCell[c1], xPeriod), xCell[c1]);
            nv[1] = S(mi_fix_periodicity(yEdge[e], yCell[c1], yPeriod), yCell[c1]);
        } else {
            nv[0] = S(xEdge[e], xCell[c1]);
            nv[1] = S(yEdge[e], yCell[c1]);
        }
        nv[2] = S(zEdge[e], zCell[c1]);
    } else {
        if (isPeriodic) {
            nv[0] = S(mi_fix_periodicity(xCell[c2], xCell[c1], xPeriod), xCell[c1]);
            nv[1] = S(mi_fix_periodicity(yCell[c2], yCell[c1], yPeriod), yCell[c1]);
        } else {
            nv[0] = S(xCell[c2], xCell[c1]);
            nv[1] = S(yCell[c2], yCell[c1]);
        }
        nv[2] = S(zCell[c2], zCell[c1]);
    }
    mi_unit(nv);
    rk *tv = edgeTangentVectors + e * 3;
    const int v1 = verticesOnEdge[e * 2] - 1, v2 = verticesOnEdge[e * 2 + 1] - 1;
    if (isPeriodic) {
        tv[0] = S(mi_fix_periodicity(xVertex[v2], xVertex[v1], xPeriod), xVertex[v1]);
        tv[1] = S(mi_fix_periodicity(yVertex[v2], yVertex[v1], yPeriod), yVertex[v1]);
    } else {
        tv[0] = S(xVertex[v2], xVertex[v1]);
        tv[1] = S(yVertex[v2], yVertex[v1]);
    }
    tv[2] = S(zVertex[v2], zVertex[v1]);
    mi_unit(tv);
}

// cells 1..nCells: cellTangentPlane from the cell's first edge's normal
extern "C" __global__ void ocn_mi_tangent_plane_v842(
    rk *cellTangentPlane, const rk *localVerticalUnitVectors, const rk *edgeNormalVectors, const int *edgesOnCell,
    int nCells, int me)
{
    const int c = mi_thread();
    if (c >= nCells) return;
    const int e = edgesOnCell[c * me] - 1;
    const rk *r = localVerticalUnitVectors + c * 3, *nv = edgeNormalVectors + e * 3;
    rk dot = C(0.0);
    for (int j = 0; j < 3; ++j) dot = A(dot, M(nv[j], r[j]));
    rk x[3], y[3];
    for (int j = 0; j < 3; ++j) x[j] = S(nv[j], M(dot, r[j]));
    mi_unit(x);
    y[0] = S(M(r[1], x[2]), M(r[2], x[1]));
    y[1] = S(M(r[2], x[0]), M(r[0], x[2]));
    y[2] = S(M(r[0], x[1]), M(r[1], x[0]));
    mi_unit(y);
    for (int j = 0; j < 3; ++j) {
        cellTangentPlane[(c * 2) * 3 + j] = x[j];
        cellTangentPlane[(c * 2 + 1) * 3 + j] = y[j];
    }
}

// ------------------------------------------------------------ mpas_init_reconstruct

// evaluate_rbf: 1/sqrt(1 + rSquared)
__device__ __forceinline__ rk mi_rbf(rk r2) { return D(C(1.0), SQRT(A(C(1.0), r2))); }

// cells 1..nCount (nCells with the halos): coeffs_reconstruct, zeroed first
// over every slot of cells 1..nCells+1
extern "C" __global__ void ocn_mi_init_reconstruct_v842(
    rk *coeffs, const int *nEdgesOnCell, const int *edgesOnCell, const rk *xCell, const rk *yCell, const rk *zCell,
    const rk *xEdge, const rk *yEdge, const rk *zEdge, const rk *edgeNormalVectors, const rk *cellTangentPlane,
    int nCells, int nCount, int me, int isPeriodic, rk xPeriod, rk yPeriod)
{
    const int c = mi_thread();
    if (c > nCells) return;
    for (int i = 0; i < me * 3; ++i) coeffs[c * me * 3 + i] = C(0.0);
    if (c >= nCount) return;
    const int pc = nEdgesOnCell[c];
    const rk center[3] = {xCell[c], yCell[c], zCell[c]};
    rk loc[MI_MAXE][3], nrm[MI_MAXE][3];
    for (int i = 0; i < pc; ++i) {
        const int e = edgesOnCell[c * me + i] - 1;
        if (isPeriodic) {
            loc[i][0] = mi_fix_periodicity(xEdge[e], center[0], xPeriod);
            loc[i][1] = mi_fix_periodicity(yEdge[e], center[1], yPeriod);
        } else {
            loc[i][0] = xEdge[e];
            loc[i][1] = yEdge[e];
        }
        loc[i][2] = zEdge[e];
        for (int j = 0; j < 3; ++j) nrm[i][j] = edgeNormalVectors[e * 3 + j];
    }
    rk alpha = C(0.0);
    for (int i = 0; i < pc; ++i) {
        rk s = C(0.0);
        for (int j = 0; j < 3; ++j) {
            const rk d = S(center[j], loc[i][j]);
            s = A(s, M(d, d));
        }
        alpha = A(alpha, SQRT(s));
    }
    alpha = D(alpha, (rk)pc);
    const rk *plane = cellTangentPlane + c * 6;
    // mpas_rbf_interp_func_3D_plane_vec_const_dir_comp_coeffs
    rk src[MI_MAXE][2], unit[MI_MAXE][2], dest[2];
    for (int i = 0; i < pc; ++i)
        for (int p = 0; p < 2; ++p) {
            rk s = C(0.0), u = C(0.0);
            for (int j = 0; j < 3; ++j) {
                s = A(s, M(loc[i][j], plane[p * 3 + j]));
                u = A(u, M(nrm[i][j], plane[p * 3 + j]));
            }
            src[i][p] = s;
            unit[i][p] = u;
        }
    for (int p = 0; p < 2; ++p) {
        rk s = C(0.0);
        for (int j = 0; j < 3; ++j) s = A(s, M(center[j], plane[p * 3 + j]));
        dest[p] = s;
    }
    const int n = pc + 2;
    rk mat[MI_NR * MI_NR], rhs[2][MI_NR];
    for (int i = 0; i < n * n; ++i) mat[i] = C(0.0);
    for (int i = 0; i < n; ++i) rhs[0][i] = rhs[1][i] = C(0.0);
    const rk alpha2 = M(alpha, alpha);
    // mpas_set_up_vector_dirichlet_rbf_matrix_and_rhs (2 dimensions)
    for (int j = 0; j < pc; ++j)
        for (int i = j; i < pc; ++i) {
            rk r2 = C(0.0), dot = C(0.0);
            for (int p = 0; p < 2; ++p) {
                const rk d = S(src[i][p], src[j][p]);
                r2 = A(r2, M(d, d));
            }
            r2 = D(r2, alpha2);
            const rk rbf = mi_rbf(r2);
            for (int p = 0; p < 2; ++p) dot = A(dot, M(unit[i][p], unit[j][p]));
            mat[i * n + j] = M(rbf, dot);
            mat[j * n + i] = mat[i * n + j];
        }
    for (int j = 0; j < pc; ++j) {
        rk r2 = C(0.0);
        for (int p = 0; p < 2; ++p) {
            const rk d = S(dest[p], src[j][p]);
            r2 = A(r2, M(d, d));
        }
        r2 = D(r2, alpha2);
        const rk rbf = mi_rbf(r2);
        for (int p = 0; p < 2; ++p) rhs[p][j] = M(rbf, unit[j][p]);
    }
    for (int i = 0; i < pc; ++i)
        for (int p = 0; p < 2; ++p) {
            mat[i * n + pc + p] = unit[i][p];
            mat[(pc + p) * n + i] = mat[i * n + pc + p];
        }
    rhs[0][pc] = C(1.0);
    rhs[1][pc + 1] = C(1.0);
    // mpas_legs on the matrix and on its copy: the same elimination, two right-hand sides
    int indx[MI_NR];
    mi_elgs(mat, n, n, indx);
    rk sol[2][MI_NR];
    for (int col = 0; col < 2; ++col) {
        rk *bv = rhs[col];
        for (int i = 0; i < n - 1; ++i)
            for (int j = i + 1; j < n; ++j) bv[indx[j]] = S(bv[indx[j]], M(mat[indx[j] * n + i], bv[indx[i]]));
        rk *x = sol[col];
        x[n - 1] = D(bv[indx[n - 1]], mat[indx[n - 1] * n + n - 1]);
        for (int i = n - 2; i >= 0; --i) {
            rk s = bv[indx[i]];
            for (int j = i + 1; j < n; ++j) s = S(s, M(mat[indx[i] * n + j], x[j]));
            x[i] = D(s, mat[indx[i] * n + i]);
        }
    }
    for (int i = 0; i < pc; ++i)
        for (int j = 0; j < 3; ++j)
            coeffs[(c * me + i) * 3 + j] = A(M(plane[j], sol[0][i]), M(plane[3 + j], sol[1][i]));
}
