// E3SM v3.2.0's coupler budget diagnostics (driver-mct/main/seq_diag_mct.F90:
// seq_diag_atm_mct, seq_diag_ocn_mct, seq_diag_ice_mct, seq_diag_accum_mct and
// seq_diag_sum0_mct) and the X1 conservation sums. real(r8); every operation an
// explicit round-to-nearest intrinsic, in the Fortran's order (gfortran -O0
// -ffp-contract=off).
//
// A modified derivative of E3SM v3.2.0 (E3SM-Project/E3SM, tag v3.2.0,
// 648b167b7f95267a159a9fdee25faf604c2bfc4f). driver-mct (cpl7): University
// Corporation for Atmospheric Research and UChicago Argonne, LLC; E3SM:
// Copyright 2024, UChicago Argonne, LLC. BSD-3-Clause, the terms in
// licenses/LICENSE-E3SM-BSD-3-Clause.txt. This is not the version available
// from the E3SM project.
//
// Attribute vectors are MCT's rAttr(nflds, lsize): field k of point n at
// av[n * nflds + k]. The budget tables are budg_*(f_size, c_size, p_size) in
// Fortran order: (nf, ic, ip) at (ip * c_size + ic) * f_size + nf.

typedef double r8;
#define A(a,b) __dadd_rn((a),(b))
#define S(a,b) __dsub_rn((a),(b))
#define M(a,b) __dmul_rn((a),(b))

// One of a seq_diag_*_mct loop's budget accumulations. Each budget word is
// its own sum over the loop's points in the loop's order (do n=1,lSize), so a
// thread takes one word (a group of terms, in the statements' order) and
// runs the loop. A term is 10 ints:
//   [0] the word's index in the table (p_inst)
//   [1] the cell area: 0 aream*f1, 1 -aream*f1, 2 aream*f1 + aream*f2, 3 aream
//   [2] f1 and [3] f2: fraction columns
//   [4] x1: the bundle's column, or -1 when the term is the area itself
//   [5] 1 when the term is subtracted
//   [6] 1 for max(0.0_r8, x1)
//   [7] x2: a second product area*x2 in the same statement, or -1
//   [8] 1 when that one is subtracted
//   [9] the hemisphere: 0 every point, 1 lat > 0, 2 the others (NaN too)
extern "C" __global__ void seq_diag_terms(
    r8* __restrict__ budg, const r8* __restrict__ dom, int ndom, int karea, int klat,
    const r8* __restrict__ frac, int nfrac, const r8* __restrict__ av, int nav,
    const int* __restrict__ terms, const int* __restrict__ groups, int ngroups, int n)
{
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= ngroups) return;
    const int t0 = groups[g], t1 = groups[g + 1];
    const int word = terms[t0 * 10];
    r8 b = budg[word];
    for (int i = 0; i < n; ++i) {
        const r8 area = dom[(size_t)i * ndom + karea];
        const r8* f = frac + (size_t)i * nfrac;
        const r8* x = av + (size_t)i * nav;
        for (int t = t0; t < t1; ++t) {
            const int* p = terms + t * 10;
            if (p[9] != 0) {
                const int north = dom[(size_t)i * ndom + klat] > 0.0;
                if ((p[9] == 1) != (north != 0)) continue;
            }
            r8 ca;
            if (p[1] == 0) ca = M(area, f[p[2]]);
            else if (p[1] == 1) ca = -M(area, f[p[2]]);
            else if (p[1] == 2) ca = A(M(area, f[p[2]]), M(area, f[p[3]]));
            else ca = area;
            r8 v;
            if (p[4] < 0) {
                v = ca;
            } else {
                r8 x1 = x[p[4]];
                // gfortran's MAX(0.0_r8, x): x where x > 0, else 0 (NaN too)
                if (p[6] != 0) x1 = (x1 > 0.0) ? x1 : 0.0;
                v = M(ca, x1);
            }
            b = (p[5] != 0) ? S(b, v) : A(b, v);
            if (p[7] >= 0) {
                const r8 v2 = M(ca, x[p[7]]);
                b = (p[8] != 0) ? S(b, v2) : A(b, v2);
            }
        }
    }
    budg[word] = b;
}

// budg(f_hlatf, ic, ip) = -budg(f_wsnow, ic, ip) * shr_const_latice (and
// f_hioff from f_wioff): pairs[2j] the word set, pairs[2j+1] the word read,
// in the routine's order
extern "C" __global__ void seq_diag_latent(r8* __restrict__ budg, const int* __restrict__ pairs, int npairs, r8 latice)
{
    if (blockIdx.x * blockDim.x + threadIdx.x != 0) return;
    for (int j = 0; j < npairs; ++j)
        budg[pairs[2 * j]] = -M(budg[pairs[2 * j + 1]], latice);
}

// seq_diag_accum_mct: budg_dataL(:,:,ip) += budg_dataL(:,:,p_inst) for the
// periods after p_inst; budg_ns(:,:,:) += 1
extern "C" __global__ void seq_diag_accum(r8* __restrict__ L, r8* __restrict__ ns, int fc, int np)
{
    int w = blockIdx.x * blockDim.x + threadIdx.x;
    if (w >= fc) return;
    for (int ip = 1; ip < np; ++ip)
        L[(size_t)ip * fc + w] = A(L[(size_t)ip * fc + w], L[w]);
    for (int ip = 0; ip < np; ++ip)
        ns[(size_t)ip * fc + w] = A(ns[(size_t)ip * fc + w], 1.0);
}

// seq_diag_sum0_mct on one task: budg_dataGtmp is budg_dataL (the reduction
// copies it); budg_dataG = budg_dataG + budg_dataGtmp; budg_dataL = 0
extern "C" __global__ void seq_diag_sum0(r8* __restrict__ G, r8* __restrict__ L, int n)
{
    int w = blockIdx.x * blockDim.x + threadIdx.x;
    if (w >= n) return;
    G[w] = A(G[w], L[w]);
    L[w] = 0.0;
}

// ---------------------------------------------------------------- X1 checks
// Error-free transformations (Knuth's two-sum, Dekker's two-product with
// Veltkamp's split, no fused multiply-add), so the sums below carry a
// double-double and lose nothing the operands hold.

__device__ __forceinline__ void two_sum(r8 a, r8 b, r8* s, r8* e)
{
    const r8 x = A(a, b);
    const r8 bv = S(x, a);
    const r8 av = S(x, bv);
    *s = x;
    *e = A(S(a, av), S(b, bv));
}

__device__ __forceinline__ void split(r8 a, r8* hi, r8* lo)
{
    const r8 c = M(134217729.0, a);
    const r8 h = S(c, S(c, a));
    *hi = h;
    *lo = S(a, h);
}

__device__ __forceinline__ void two_prod(r8 a, r8 b, r8* p, r8* e)
{
    r8 ah, al, bh, bl;
    const r8 x = M(a, b);
    split(a, &ah, &al);
    split(b, &bh, &bl);
    *p = x;
    *e = A(A(A(S(M(ah, bh), x), M(ah, bl)), M(al, bh)), M(al, bl));
}

// (hi, lo) += (b, c)
__device__ __forceinline__ void dd_add(r8* hi, r8* lo, r8 b, r8 c)
{
    r8 s, e;
    two_sum(*hi, b, &s, &e);
    e = A(e, A(*lo, c));
    two_sum(s, e, hi, lo);
}

// Per cell i, area[i] * sum over its levels k < nlev[i] of x1*h1 - x0*h0
// (tracer) or h1 - h0 (volume: x0 and x1 not read), as a double-double
// (out_hi[i], out_lo[i]). Arrays are (nCells, nVertLevels), row-major.
extern "C" __global__ void x1_column_change(
    const r8* __restrict__ x0, const r8* __restrict__ h0, const r8* __restrict__ x1, const r8* __restrict__ h1,
    const int* __restrict__ nlev, const r8* __restrict__ area, int nvert, int tracer,
    r8* __restrict__ out_hi, r8* __restrict__ out_lo, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    r8 hi = 0.0, lo = 0.0;
    const int kmax = nlev[i];
    for (int k = 0; k < kmax; ++k) {
        const size_t w = (size_t)i * nvert + k;
        if (tracer != 0) {
            r8 p, e;
            two_prod(x1[w], h1[w], &p, &e);
            dd_add(&hi, &lo, p, e);
            two_prod(x0[w], h0[w], &p, &e);
            dd_add(&hi, &lo, -p, -e);
        } else {
            dd_add(&hi, &lo, h1[w], 0.0);
            dd_add(&hi, &lo, -h0[w], 0.0);
        }
    }
    // (hi + lo) * area
    r8 p, e;
    two_prod(hi, area[i], &p, &e);
    e = A(e, M(lo, area[i]));
    two_sum(p, e, &out_hi[i], &out_lo[i]);
}

// Per cell i, area[ia] * weight[ia] * q[ia] (weight 1 without has_weight),
// with ia = index[i] (the copy mapper's gather) or i without has_index; as a
// double-double
extern "C" __global__ void x1_cell_integrand(
    const r8* __restrict__ q, int nq, int kq, const r8* __restrict__ area, const r8* __restrict__ weight,
    int has_weight, const int* __restrict__ index, int has_index, r8* __restrict__ out_hi,
    r8* __restrict__ out_lo, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int ia = has_index ? index[i] : i;
    r8 aw = area[ia], aw_lo = 0.0;
    if (has_weight) two_prod(area[ia], weight[ia], &aw, &aw_lo);
    const r8 v = q[(size_t)ia * nq + kq];
    r8 p, e;
    two_prod(aw, v, &p, &e);
    e = A(e, M(aw_lo, v));
    two_sum(p, e, &out_hi[i], &out_lo[i]);
}

// The global sum: the cells' double-doubles in cell order, one thread
// (identical on every backend); out[0] + out[1] is the sum
extern "C" __global__ void x1_dd_sum(const r8* __restrict__ hi, const r8* __restrict__ lo, int n, r8* __restrict__ out)
{
    if (blockIdx.x * blockDim.x + threadIdx.x != 0) return;
    r8 s = 0.0, e = 0.0;
    for (int i = 0; i < n; ++i) dd_add(&s, &e, hi[i], lo[i]);
    out[0] = s;
    out[1] = e;
}

// Per cell, what the coupler gives the ocean over a window from x2o's
// (window-mean) fluxes, times the window's seconds: heat, the sum of the
// heat columns in order (-1 skipped) less (sum of the fusion columns) *
// latice (seq_diag_mct's hlatf and hioff: snow and ice runoff melted by the
// ocean); water, the sum of the water columns in order
extern "C" __global__ void x1_x2o_per_area(
    const r8* __restrict__ x2o, int nx, const int* __restrict__ heat, int nheat, const int* __restrict__ fusion,
    int nfusion, const int* __restrict__ water, int nwater, r8 latice, r8 seconds,
    r8* __restrict__ heat_out, r8* __restrict__ water_out, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const r8* x = x2o + (size_t)i * nx;
    r8 h = 0.0, f = 0.0, w = 0.0;
    for (int j = 0; j < nheat; ++j) if (heat[j] >= 0) h = A(h, x[heat[j]]);
    for (int j = 0; j < nfusion; ++j) if (fusion[j] >= 0) f = A(f, x[fusion[j]]);
    for (int j = 0; j < nwater; ++j) if (water[j] >= 0) w = A(w, x[water[j]]);
    heat_out[i] = M(S(h, M(f, latice)), seconds);
    water_out[i] = M(w, seconds);
}
