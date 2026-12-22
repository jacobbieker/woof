// WOOF-OPTIN: ppr
// MODIFIED VERSION. This file is not PPR as its author distributes it. It is a
// CUDA C++ port, made for WOOF in December 2026, of
// https://github.com/dengwirda/PPR (Darren Engwirda), commit
// 3c2246463d5de14f492139987bd84978b84e86ea, files src/rmap1d.f90, rcon1d.f90,
// pcm.f90, plm.f90, ppm.f90, pqm.f90, p1e.f90, p3e.f90, p5e.f90, pbc.f90,
// bfun1d.f90, oscl1d.f90, weno1d.f90, root1d.f90 and inv.f90.
// Modifications: rewritten from Fortran for one GPU thread per column and
// variable; one degree of freedom per cell; positions that increase with the
// index; free ("loose") ends only; each cell's polynomial made when the sweep
// reaches it instead of stored; every operation rounded explicitly, in the
// order gfortran -O0 -ffp-contract=off evaluates it.
// This file and its modifications remain under the copyright of PPR's author,
// under the terms below (PPR's header, kept whole).
//
// This program may be freely redistributed under the
// condition that the copyright notices (including this
// entire header) are not removed, and no compensation
// is received through use of the software.  Private,
// research, and institutional use is free.  You may
// distribute modified versions of this code UNDER THE
// CONDITION THAT THIS CODE AND ANY MODIFICATIONS MADE
// TO IT IN THE SAME FILE REMAIN UNDER COPYRIGHT OF THE
// ORIGINAL AUTHOR, BOTH SOURCE AND OBJECT CODE ARE
// MADE FREELY AVAILABLE WITHOUT CHARGE, AND CLEAR
// NOTICE IS GIVEN OF THE MODIFICATIONS.  Distribution
// of this code as part of a commercial system is
// permissible ONLY BY DIRECT ARRANGEMENT WITH THE
// AUTHOR.  (If you are not directly supplying this
// code to a customer, and you are instead telling them
// how they can obtain it for free, then you are not
// required to make any arrangement with me.)
//
// Disclaimer:  Neither I nor: Columbia University, the
// National Aeronautics and Space Administration, nor
// the Massachusetts Institute of Technology warrant
// or certify this code in any way whatsoever.  This
// code is provided "as-is" to be used at your own risk.
//
// The ported files' own titles, author and dates:
//   RMAP1D.f90: high-order integral re-mapping operators.
//     Darren Engwirda, 25-Oct-2021, d [dot] engwirda [at] gmail [dot] com
//   RCON1D.f90: conservative, polynomial reconstructions.
//     Darren Engwirda, 07-Sep-2016, d [dot] engwirda [at] gmail [dot] com
//   PCM.f90: 1d piecewise constant reconstruction .
//     Darren Engwirda, 08-Sep-2016, d [dot] engwirda [at] gmail [dot] com
//   PLM.f90: a 1d, slope-limited piecewise linear method.
//     Darren Engwirda, 25-Oct-2021, d [dot] engwirda [at] gmail [dot] com
//   PPM.f90: 1d slope-limited, piecewise parabolic recon.
//     Darren Engwirda, 06-Nov-2021, d [dot] engwirda [at] gmail [dot] com
//   PQM.f90: a 1d slope-limited, piecewise quartic recon.
//     Darren Engwirda, 06-Nov-2021, d [dot] engwirda [at] gmail [dot] com
//   P1E.f90: set edge estimates via degree-1 polynomials.
//     Darren Engwirda, 25-Oct-2021, d [dot] engwirda [at] gmail [dot] com
//   P3E.f90: set edge estimates via degree-3 polynomials.
//     Darren Engwirda, 09-Sep-2016, d [dot] engwirda [at] gmail [dot] com
//   P5E.f90: set edge estimates via degree-5 polynomials.
//     Darren Engwirda, 25-Mar-2019, d [dot] engwirda [at] gmail [dot] com
//   PBC.f90: setup polynomial B.C.'s at domain endpoints.
//     Darren Engwirda, 09-Sep-2016, d [dot] engwirda [at] gmail [dot] com
//   BFUN1D.f90: poly. basis-functions for reconstruction.
//     Darren Engwirda, 07-Sep-2016, d [dot] engwirda [at] gmail [dot] com
//   OSCL1D.f90: "oscillation-indicators" for WENO interp.
//     Darren Engwirda, 25-Oct-2021, d [dot] engwirda [at] gmail [dot] com
//   WENO1D.f90: WENO-style slope-limiting for 1d reconst.
//     Darren Engwirda, 08-Sep-2016, d [dot] engwirda [at] gmail [dot] com
//   ROOT1D.f90: find the "roots" of degree-k polynomials.
//     Darren Engwirda, 25-Mar-2019, d [dot] engwirda [at] gmail [dot] com
//   INV.f90: block-wise solution of small linear systems.
//     Darren Engwirda, 25-Jun-2020, d [dot] engwirda [at] gmail [dot] com

typedef double rk;
#define A(a,b) __dadd_rn((a),(b))
#define S(a,b) __dsub_rn((a),(b))
#define M(a,b) __dmul_rn((a),(b))
#define D(a,b) __ddiv_rn((a),(b))
#define P_ __device__ __forceinline__

// One column: x its np interface positions, f the means of its np-1 cells (nv
// words apart), uni whether the cells are PPR's uniform ones (PPR then passes
// a one-element delx). Indices are PPR's, from 1.
#define COL const rk *x, const rk *f, int nv, int np, int uni, rk dmin
#define PASS x, f, nv, np, uni, dmin
#define X(i) x[(i) - 1]
#define F(i) f[((i) - 1) * nv]
#define H(i) (uni ? S(X(2), X(1)) : S(X((i) + 1), X(i)))   // delx(i), or delx(1)

enum { PCM = 1, PLM = 2, PPM = 3, PQM = 5 };        // the order E3SM's option names
enum { LIM_NONE = 0, LIM_MONO = 1, LIM_WENO = 2 };  // cell_lims (wall_lims is mono_limit)

struct P2 { rk a, b; };
struct P5 { rk c[5]; };

P_ rk p_max(rk a, rk b) { return b > a ? b : a; }
P_ rk p_min(rk a, rk b) { return b < a ? b : a; }
P_ rk p_sq(rk a) { return M(a, a); }
P_ rk p_cu(rk a) { return M(M(a, a), a); }
// x**n as gfortran expands it: x3 = x2*x, x4 = x2*x2, x5 = x4*x, x6 = x4*x2
P_ rk p_pow(rk a, int n)
{
    switch (n) {
    case 1: return a;
    case 2: return p_sq(a);
    case 3: return p_cu(a);
    case 4: return p_sq(p_sq(a));
    case 5: return M(p_sq(p_sq(a)), a);
    default: return M(p_sq(a), p_sq(p_sq(a)));
    }
}

// inv.f90: inv_2x2 and inv_3x3 (row-major here), and one right-hand side of
// slv_3x3, slv_4x4 and slv_6x6. False when the matrix counts as singular.
P_ rk p_inv2(const rk *a, rk *v)
{
    v[0] = a[3]; v[1] = -a[1]; v[2] = -a[2]; v[3] = a[0];
    return S(M(a[0], a[3]), M(a[1], a[2]));
}
P_ rk p_inv3(const rk *a, rk *v)
{
    const rk c11 = S(M(a[4], a[8]), M(a[5], a[7]));
    const rk c12 = S(M(a[3], a[8]), M(a[5], a[6]));
    const rk c13 = S(M(a[3], a[7]), M(a[4], a[6]));
    v[0] = c11;
    v[1] = -S(M(a[1], a[8]), M(a[2], a[7]));
    v[2] = S(M(a[1], a[5]), M(a[2], a[4]));
    v[3] = -c12;
    v[4] = S(M(a[0], a[8]), M(a[2], a[6]));
    v[5] = -S(M(a[0], a[5]), M(a[2], a[3]));
    v[6] = c13;
    v[7] = -S(M(a[0], a[7]), M(a[1], a[6]));
    v[8] = S(M(a[0], a[4]), M(a[1], a[3]));
    return A(S(M(a[0], c11), M(a[1], c12)), M(a[2], c13));
}
// the n x n (2 or 3) product row i . r, over det
P_ rk p_row(const rk *a, int n, int i, const rk *r, rk det)
{
    rk s = A(M(a[i * n], r[0]), M(a[i * n + 1], r[1]));
    if (n == 3) s = A(s, M(a[i * n + 2], r[2]));
    return D(s, det);
}
P_ bool p_slv3(const rk *a, rk *r, rk eps)
{
    rk v[9], t[3];
    const rk det = p_inv3(a, v);
    if (!(fabs(det) > eps)) return false;
    for (int i = 0; i < 3; ++i) t[i] = p_row(v, 3, i, r, det);
    for (int i = 0; i < 3; ++i) r[i] = t[i];
    return true;
}
// slv_4x4 (n = 2) and slv_6x6 (n = 3): block LU of the 2n x 2n matrix a.
// slv_4x4 tests adet again where slv_6x6 tests sdet; both are kept.
P_ bool p_slv_block(const rk *a, int n, rk *r, rk eps)
{
    const int w = 2 * n;
    rk a11[9], ainv[9], lmat[9], umat[9], smat[9], sinv[9], t[3];
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) a11[i * n + j] = a[i * w + j];
    const rk adet = n == 2 ? p_inv2(a11, ainv) : p_inv3(a11, ainv);
    if (!(fabs(adet) > eps)) return false;
    const rk scal = D(-1.0, adet);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) {
            rk l = M(a[(n + i) * w], ainv[j]), u = M(ainv[i * n], a[n + j]);
            for (int k = 1; k < n; ++k) {
                l = A(l, M(a[(n + i) * w + k], ainv[k * n + j]));
                u = A(u, M(ainv[i * n + k], a[k * w + n + j]));
            }
            lmat[i * n + j] = A(0.0, l);
            umat[i * n + j] = A(0.0, u);
        }
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) {
            rk s = M(lmat[i * n], a[n + j]);
            for (int k = 1; k < n; ++k) s = A(s, M(lmat[i * n + k], a[k * w + n + j]));
            smat[i * n + j] = A(a[(n + i) * w + n + j], M(scal, s));
        }
    const rk sdet = n == 2 ? p_inv2(smat, sinv) : p_inv3(smat, sinv);
    if (n == 3 && !(fabs(sdet) > eps)) return false;
    for (int i = 0; i < n; ++i) r[n + i] = S(r[n + i], p_row(lmat, n, i, r, adet));
    for (int i = 0; i < n; ++i) t[i] = p_row(ainv, n, i, r, adet);
    for (int i = 0; i < n; ++i) r[i] = t[i];
    for (int i = 0; i < n; ++i) t[i] = p_row(sinv, n, i, r + n, sdet);
    for (int i = 0; i < n; ++i) r[n + i] = t[i];
    for (int i = 0; i < n; ++i) r[i] = S(r[i], p_row(umat, n, i, r + n, adet));
    return true;
}

// p1e.f90: the edge value (a) and slope (b) at interface i
P_ P2 p_p1e(COL, int i)
{
    P2 e;
    if (i == 1 || i == np) {
        e.a = F(i == 1 ? 1 : np - 1);
        e.b = 0.0;
        return e;
    }
    const rk hl = uni ? H(1) : p_max(H(i - 1), dmin), hr = uni ? H(1) : p_max(H(i), dmin);
    const rk dd = uni ? M(hl, 2.0) : A(hl, hr);
    e.a = D(A(M(hr, F(i - 1)), M(hl, F(i))), dd);
    e.b = D(A(M(-2.0, F(i - 1)), M(2.0, F(i))), dd);
    return e;
}

// pbc.f90, bcon_loose: lbc's interface i in 1..3 (up 0) or ubc's in np-2..np
// (up 1), from the parabola through the three cells at that end
P_ P2 p_pbc(COL, int i, int up)
{
    const int c = up ? np - 2 : 2;                 // the middle cell
    const int p = up ? i - (np - 2) + 1 : i - 1;   // xmap's place, 0..3
    const rk xhat = M(p_max(H(c), dmin), 0.5);
    const rk hl = H(c - 1), h0 = H(c), hr = H(c + 1);
    rk xmap[4], b[12], m[9], r[3];
    xmap[0] = D(-A(hl, M(h0, 0.5)), xhat);
    xmap[1] = -1.0;
    xmap[2] = 1.0;
    xmap[3] = D(A(hr, M(h0, 0.5)), xhat);
    for (int k = 0; k < 4; ++k) {
        b[k * 3] = xmap[k];
        b[k * 3 + 1] = D(p_sq(xmap[k]), 2.0);
        b[k * 3 + 2] = D(p_cu(xmap[k]), 3.0);
    }
    for (int k = 0; k < 3; ++k)
        for (int j = 0; j < 3; ++j) m[k * 3 + j] = S(b[(k + 1) * 3 + j], b[k * 3 + j]);
    r[0] = D(M(hl, F(c - 1)), xhat);
    r[1] = D(M(h0, F(c)), xhat);
    r[2] = D(M(hr, F(c + 1)), xhat);
    P2 e;
    if (p_slv3(m, r, M(1.e-14, dmin))) {
        const rk s = xmap[p];
        e.a = A(A(A(0.0, r[0]), M(s, r[1])), M(p_sq(s), r[2]));
        e.b = D(A(A(A(0.0, M(0.0, r[0])), r[1]), M(M(s, 2.0), r[2])), xhat);
        return e;
    }
    // singular: the cells' means and half differences
    if (up) {
        if (p == 1) {
            e.a = A(M(F(c - 1), 0.5), M(F(c), 0.5));
            e.b = S(M(F(c), 0.5), M(F(c - 1), 0.5));
        } else {
            e.a = p == 2 ? A(M(F(c), 0.5), M(F(c + 1), 0.5)) : F(c + 1);
            e.b = S(M(F(c + 1), 0.5), M(F(c), 0.5));
        }
    } else if (p == 2) {
        e.a = A(M(F(c), 0.5), M(F(c + 1), 0.5));
        e.b = S(M(F(c + 1), 0.5), M(F(c), 0.5));
    } else {
        e.a = p == 0 ? F(c - 1) : A(M(F(c - 1), 0.5), M(F(c), 0.5));
        e.b = S(M(F(c), 0.5), M(F(c - 1), 0.5));
    }
    e.b = D(e.b, xhat);
    return e;
}

// the general stencil of p3e.f90 (n = 2) and p5e.f90 (n = 3): the polynomial
// through the n cells on each side of interface i. p5e bounds each cell's
// thickness by dmin and p3e does not (but in xhat).
__device__ __noinline__ P2 p_edge_solve(COL, int i, int n)
{
    const int w = 2 * n;
    rk h[6], xmap[7], m[36], r[6];
    for (int k = 0; k < w; ++k) {
        h[k] = H(i - n + k);
        if (n == 3) h[k] = p_max(h[k], dmin);
    }
    const rk xhat = A(M(0.5, p_max(h[n - 1], dmin)), M(0.5, p_max(h[n], dmin)));
    xmap[n] = 0.0;
    for (int s = 1; s <= n; ++s) {
        // summed as the Fortran writes it, from the leftmost cell
        rk l = h[n - s], u = h[n];
        for (int k = n - s + 1; k < n; ++k) l = A(l, h[k]);
        for (int k = 1; k < s; ++k) u = A(u, h[n + k]);
        xmap[n - s] = D(-l, xhat);
        xmap[n + s] = D(u, xhat);
    }
    for (int k = 0; k < w; ++k)
        for (int j = 0; j < w; ++j)
            m[k * w + j] = S(D(p_pow(xmap[k + 1], j + 1), (rk)(j + 1)), D(p_pow(xmap[k], j + 1), (rk)(j + 1)));
    for (int k = 0; k < w; ++k) r[k] = D(M(H(i - n + k), F(i - n + k)), xhat);
    P2 e;
    if (p_slv_block(m, n, r, M(1.e-14, dmin))) {
        e.a = r[0];
        e.b = D(r[1], xhat);
        return e;
    }
    e.a = A(M(F(i - 1), 0.5), M(F(i), 0.5));
    e.b = n == 2 ? S(F(i), F(i - 1)) : S(M(F(i), 0.5), M(F(i - 1), 0.5));
    e.b = D(e.b, xhat);
    return e;
}

// the interface's edge value and slope: p3e for the PPM, p5e for the PQM,
// each falling to the one below it in a short column
P_ P2 p_edge(COL, int i, int order)
{
    int n = order == PQM ? 3 : 2;
    if (n == 3 && np <= 6) n = 2;
    if (n == 2 && np <= 4) return p_p1e(PASS, i);
    if (i > n && i <= np - n) {
        if (!uni) return p_edge_solve(PASS, i, n);
        P2 e;
        if (n == 2) {
            e.a = D(S(A(A(M(-1.0, F(i - 2)), M(7.0, F(i - 1))), M(7.0, F(i))), F(i + 1)), 12.0);
            e.b = D(S(A(S(F(i - 2), M(15.0, F(i - 1))), M(15.0, F(i))), F(i + 1)), 12.0);
        } else {
            e.a = A(S(A(A(S(M(1.0 / 60.0, F(i - 3)), M(8.0 / 60.0, F(i - 2))), M(37.0 / 60.0, F(i - 1))),
                        M(37.0 / 60.0, F(i))), M(8.0 / 60.0, F(i + 1))), M(1.0 / 60.0, F(i + 2)));
            e.b = A(S(A(S(A(-M(1.0 / 90.0, F(i - 3)), M(5.0 / 36.0, F(i - 2))), M(49.0 / 36.0, F(i - 1))),
                        M(49.0 / 36.0, F(i))), M(5.0 / 36.0, F(i + 1))), M(1.0 / 90.0, F(i + 2)));
        }
        e.b = D(e.b, H(1));
        return e;
    }
    return p_pbc(PASS, i, i >= np - 2);   // ubc is called last
}

// plm.f90: plsv and plsc; d the left, centred and right slopes of the cell
P_ void p_slopes(rk *d, int limited, int uni, rk fl, rk hl, rk f0, rk h0, rk fr, rk hr)
{
    const rk dl = S(f0, fl), dr = S(fr, f0);
    rk c = 0.0;
    if (!limited || M(dl, dr) > 0.0) {
        rk el, er;
        if (uni) {
            el = M(A(fl, f0), 0.5);
            er = M(A(f0, fr), 0.5);
        } else {
            el = D(A(M(h0, fl), M(hl, f0)), A(hl, h0));
            er = D(A(M(hr, f0), M(h0, fr)), A(h0, hr));
        }
        c = M(0.5, S(er, el));
        if (limited) c = M(p_min(D(p_min(fabs(dl), fabs(dr)), p_max(fabs(c), 1.e-14)), 1.0), c);
    }
    d[1] = c;
    d[0] = uni ? M(0.5, dl) : M(D(dl, A(hl, h0)), h0);
    d[2] = uni ? M(0.5, dr) : M(D(dr, A(h0, hr)), h0);
}

// oscl1d.f90: osclv and osclc, the cell's first (a) and second (b) derivatives
P_ P2 p_oscl(COL, int i)
{
    const int tail = np - 1;
    P2 o;
    o.a = o.b = 0.0;
    if (np < 3) return o;
    if (i == 1 || i == tail) {
        const int l = i == 1 ? 1 : tail - 1;
        if (uni) {
            o.a = S(M(0.5, F(l + 1)), M(0.5, F(l)));
        } else {
            // the head adds its two thicknesses left first, the tail right first
            const rk h = A(p_max(H(l), dmin), p_max(H(l + 1), dmin));
            o.a = A(M(D(-2.0, h), F(l)), M(D(2.0, h), F(l + 1)));
        }
        return o;
    }
    if (uni) {
        o.a = S(M(0.25, F(i + 1)), M(0.25, F(i - 1)));
        o.b = A(S(M(0.25, F(i + 1)), M(0.5, F(i))), M(0.25, F(i - 1)));
        return o;
    }
    const rk hl = p_max(H(i - 1), dmin), hc = p_max(H(i), dmin), hr = p_max(H(i + 1), dmin);
    const rk rc = A(hr, hc), lc = A(hl, hc), mm = A(A(hl, hc), hr);
    const rk lm = M(lc, mm), rm = M(rc, mm), lrm = M(M(lc, rc), mm);
    const rk c11 = D(-A(hc, M(2.0, hr)), lm);
    const rk c12 = D(M(-S(hl, hr), A(M(3.0, hc), M(2.0, A(hl, hr)))), lrm);
    const rk c13 = D(A(hc, M(2.0, hl)), rm);
    const rk c21 = D(3.0, lm), c22 = D(M(-3.0, A(A(M(2.0, hc), hl), hr)), lrm), c23 = D(3.0, rm);
    o.a = A(A(M(c11, F(i - 1)), M(c12, F(i))), M(c13, F(i + 1)));
    o.b = M(2.0, A(A(M(c21, F(i - 1)), M(c22, F(i))), M(c23, F(i + 1))));
    return o;
}

// weno1d.f90: wenoi (wenov, wenoc) with wall_lims mono_limit; halo 2 for the
// PPM's edges and 3 for the PQM's, whatever a short column's edges used
__device__ __noinline__ P2 p_weno(COL, int i, int halo)
{
    rk omin = 0.0, omax = 1.0;
    if (i - halo >= 1 && i + halo <= np - 1) {
        const rk h1 = uni ? 2.0 : H(i), h2 = uni ? 4.0 : p_sq(H(i));
        P2 o = p_oscl(PASS, i);
        omin = omax = A(p_sq(M(h1, o.a)), p_sq(M(h2, o.b)));
        for (int side = 0; side < 2; ++side) {
            rk delh = 0.0;
            for (int s = 1; s <= halo; ++s) {
                const int c = side ? i + s : i - s;
                const rk step = uni ? 2.0 : M(A(H(c), side ? H(c - 1) : H(c + 1)), 0.5);
                delh = side ? S(delh, step) : A(delh, step);
                o = p_oscl(PASS, c);
                const rk v = A(p_sq(M(h1, A(o.a, M(o.b, delh)))), p_sq(M(h2, o.b)));
                if (v < omin) omin = v;
                else if (v > omax) omax = v;
            }
        }
    }
    omax = A(omax, 1.e-16);
    omin = A(omin, 1.e-16);
    P2 w;
    w.a = D(halo >= 3 ? 1.e7 : 1.e5, p_cu(omax));
    w.b = D(1.0, p_cu(omin));
    w.a = D(w.a, A(A(w.a, w.b), 1.e-16));
    w.b = A(-w.a, 1.0);
    return w;
}

// ppm.f90: the parabola from a cell's mean and edge values
P_ void p_parabola(rk *c, rk f0, rk el, rk er)
{
    c[0] = S(M(1.5, f0), M(0.25, A(er, el)));
    c[1] = M(0.5, S(er, el));
    c[2] = A(-M(1.5, f0), M(0.75, A(er, el)));
}
P_ void p_linear(rk *c, rk f0, rk slope)
{
    c[0] = f0;
    c[1] = slope;
    c[2] = 0.0;
}
// ppmfn: its monotone parabola l (the unlimited one is p_parabola); returns mono
P_ int p_ppmfn(rk *l, rk f0, rk fl, rk fr, rk el, rk er, const rk *d)
{
    int mono = 0;
    if (M(S(fr, f0), S(f0, fl)) < 0.0) {
        p_linear(l, f0, 0.0);
        return 1;
    }
    if (M(S(fl, el), S(el, f0)) <= 0.0) {
        mono = 1;
        el = S(f0, d[1]);
    }
    if (M(S(fr, er), S(er, f0)) <= 0.0) {
        mono = 1;
        er = A(f0, d[1]);
    }
    p_parabola(l, f0, el, er);
    if (fabs(l[2]) > M(fabs(l[1]), 0.5)) {
        const rk turn = D(M(-0.5, l[1]), l[2]);
        if (turn >= -1.0 && turn <= 0.0) {
            mono = 2;
            el = A(M(0.5, fl), M(0.5, el));
            er = S(M(3.0, f0), M(2.0, el));
            if (M(S(fr, er), S(er, f0)) <= 0.0) p_linear(l, f0, d[1]);
            else p_parabola(l, f0, el, er);
        } else if (turn <= 1.0) {
            mono = 2;
            er = A(M(0.5, fr), M(0.5, er));
            el = S(M(3.0, f0), M(2.0, er));
            if (M(S(fl, el), S(el, f0)) <= 0.0) p_linear(l, f0, d[1]);
            else p_parabola(l, f0, el, er);
        }
    }
    return mono;
}

// pqm.f90: the quartic from a cell's mean, edge values and edge slopes
P_ void p_quartic(rk *c, rk f0, rk el, rk er, rk dl, rk dr)
{
    c[0] = A(S(M(1.875, f0), M(0.4375, A(er, el))), M(0.0625, S(dr, dl)));
    c[1] = S(M(0.75, S(er, el)), M(0.25, A(dr, dl)));
    c[2] = S(A(-M(3.75, f0), M(1.875, A(er, el))), M(0.375, S(dr, dl)));
    c[3] = -M(0.25, S(S(S(er, el), dr), dl));
    c[4] = A(S(M(1.875, f0), M(0.9375, A(er, el))), M(0.3125, S(dr, dl)));
}
// root1d.f90: roots_2
P_ bool p_roots2(rk a, rk b, rk c, rk *r)
{
    rk sq = S(M(b, b), M(M(4.0, a), c));
    if (!(sq >= 0.0)) return false;
    sq = __dsqrt_rn(sq);
    r[0] = A(-b, sq);
    r[1] = S(-b, sq);
    if (fabs(a) > M(1.e-14, p_max(fabs(r[0]), fabs(r[1])))) {
        const rk ia = D(0.5, a);
        r[0] = M(r[0], ia);
        r[1] = M(r[1], ia);
        return true;
    }
    if (fabs(b) > M(1.e-14, fabs(c))) {
        r[0] = r[1] = D(-c, b);
        return true;
    }
    return false;
}
// pqmfn: its monotone quartic l; returns mono. PPR leaves for the PPM at the
// first inflexion with a wrong-signed slope; the code after that return is dead.
P_ int p_pqmfn(rk *l, rk f0, rk fl, rk fr, rk el, rk er, rk dl, rk dr, const rk *d)
{
    int mono = 0;
    l[3] = l[4] = 0.0;
    if (M(S(fr, f0), S(f0, fl)) <= 0.0) {
        p_linear(l, f0, 0.0);
        return 1;
    }
    if (M(dl, d[0]) < 0.0 || M(dr, d[2]) < 0.0) {
        p_ppmfn(l, f0, fl, fr, el, er, d);
        return 1;
    }
    if (M(S(fl, el), S(el, f0)) <= 0.0) {
        mono = 1;
        el = S(f0, d[1]);
    }
    if (M(S(fr, er), S(er, f0)) <= 0.0) {
        mono = 1;
        er = A(f0, d[1]);
    }
    p_quartic(l, f0, el, er, dl, dr);
    rk root[2];
    if (p_roots2(M(12.0, l[4]), M(6.0, l[3]), M(2.0, l[2]), root)) {
        for (int k = 0; k < 2; ++k) {
            const rk s = root[k];
            if (!(s >= -1.0 && s <= 1.0)) continue;
            const rk grad = A(A(A(l[1], M(M(s, 2.0), l[2])), M(M(p_sq(s), 3.0), l[3])), M(M(p_cu(s), 4.0), l[4]));
            if (M(grad, d[1]) <= 0.0) {
                l[3] = l[4] = 0.0;
                p_ppmfn(l, f0, fl, fr, fl, fr, d);
                return 2;
            }
        }
    }
    return mono;
}

// pcm.f90, plm.f90, ppm.f90, pqm.f90: cell i's polynomial on [-1, 1]
P_ P5 p_cell(COL, int i, int order, int lim, P2 el, P2 er)
{
    P5 p;
    for (int k = 0; k < 5; ++k) p.c[k] = 0.0;
    const rk f0 = F(i);
    p.c[0] = f0;
    if (order == PCM || np <= 2) return p;
    const int l = i > 1 ? i - 1 : 1, r = i < np - 1 ? i + 1 : np - 1;
    const rk fl = F(l), fr = F(r);
    rk d[3];
    p_slopes(d, order != PLM || lim != LIM_NONE, uni, fl, H(l), f0, H(i), fr, H(r));
    if (order == PLM) {
        p.c[1] = d[1];
        return p;
    }
    rk u[5], m[5];
    int mono;
    if (order == PPM) {
        p_parabola(u, f0, el.a, er.a);
        mono = p_ppmfn(m, f0, fl, fr, el.a, er.a, d);
    } else {
        const rk xhat = M(H(i), 0.5), dl = M(el.b, xhat), dr = M(er.b, xhat);
        p_quartic(u, f0, el.a, er.a, dl, dr);
        mono = p_pqmfn(m, f0, fl, fr, el.a, er.a, dl, dr, d);
    }
    P2 w;
    w.a = 1.0;
    w.b = 0.0;
    if (lim == LIM_MONO) {
        w.a = 0.0;
        w.b = 1.0;
    } else if (lim == LIM_WENO && mono > 0) {
        w = p_weno(PASS, i, order == PQM ? 3 : 2);
    }
    for (int k = 0; k < order; ++k) p.c[k] = A(M(w.a, u[k]), M(w.b, m[k]));
    return p;
}

// one term of imap1d's compensated sums
P_ void p_kbn(rk *sum, rk *err, rk v)
{
    const rk t = A(*sum, v);
    *err = A(*err, fabs(*sum) >= fabs(v) ? A(S(*sum, t), v) : A(S(v, t), *sum));
    *sum = t;
}

// rmap1d.f90: xmap1d and imap1d on one variable of one column, a thread each.
// The cells' polynomials are made as the sweep reaches them, not stored.
extern "C" __global__ void woof_ppr_rmap1d(
    rk *fnew, const rk *fdat, const rk *depthNow, const rk *depthNew, const int *top, const int *bottom, int nc, int nl,
    int nv, int order, int lim)
{
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= nc * nv) return;
    const int col = t / nv, v = t - col * nv;
    const int kTop = top[col], np = bottom[col] - kTop + 2;
    if (np < 2) return;
    const rk *x = depthNow + (size_t)col * (nl + 1) + kTop - 1, *xn = depthNew + (size_t)col * (nl + 1) + kTop - 1;
    const size_t base = ((size_t)col * nl + kTop - 1) * nv + v;
    const rk *f = fdat + base;
    rk *g = fnew + base;
#define G(i) g[((i) - 1) * nv]
#define XN(i) xn[(i) - 1]

    const rk same = D(S(X(np), X(1)), (rk)(np - 1)), xtol = M(same, 1.e-14);
    int uni = 1;
    rk dmid = S(X(2), X(1));
    for (int i = 1; i < np; ++i) {
        const rk h = S(X(i + 1), X(i));
        if (fabs(S(h, same)) > xtol) uni = 0;
        if (i > 1) dmid = A(dmid, h);
    }
    dmid = uni ? S(X(2), X(1)) : D(dmid, (rk)(np - 1));
    const rk dmin = M(1.e-14, dmid);

    const int edges = order >= PPM && np > 2;
    int made = 0, kmin = 1, kmax = 1, pos0, pos1 = 1;
    P2 el, er;
    el.a = el.b = er.a = er.b = 0.0;
    P5 p;
    for (int k = 0; k < 5; ++k) p.c[k] = 0.0;
    for (int kpos = 1; kpos < np; ++kpos) {
        const rk lo = XN(kpos), hi = XN(kpos + 1);
        if (pos1 < 1) pos1 = 1;
        for (pos0 = pos1; pos0 < np; ++pos0)
            if (X(pos0 + 1) > lo) break;
        for (pos1 = pos0; pos1 < np; ++pos1)
            if (X(pos1) >= hi) break;
        --pos1;
        const rk khat = p_max(S(hi, lo), xtol);
        rk mean = 0.0;
        for (int i = pos0; i <= pos1; ++i) {
            if (made != i) {
                if (edges) {
                    el = made == i - 1 && made > 0 ? er : p_edge(PASS, i, order);
                    er = p_edge(PASS, i + 1, order);
                }
                p = p_cell(PASS, i, order, lim, el, er);
                made = i;
            }
            const rk xl = p_max(X(i), lo), xh = p_min(X(i + 1), hi);
            const rk xmid = A(M(X(i + 1), 0.5), M(X(i), 0.5)), xhat = S(M(X(i + 1), 0.5), M(X(i), 0.5));
            const rk sl = D(S(xl, xmid), p_max(xhat, xtol)), sh = D(S(xh, xmid), p_max(xhat, xtol));
            rk intf = 0.0;
            for (int k = 1; k <= order; ++k)
                intf = A(intf, M(S(D(p_pow(sh, k), (rk)k), D(p_pow(sl, k), (rk)k)), p.c[k - 1]));
            mean = A(mean, M(intf, xhat));
        }
        mean = D(mean, khat);
        G(kpos) = mean;
        if (mean > G(kmax)) kmax = kpos;
        else if (mean < G(kmin)) kmin = kpos;
    }

    // the conservation defect goes to the least or the greatest new mean
    rk sdat = 0.0, snew = 0.0, err = 0.0;
    for (int i = 1; i < np; ++i) p_kbn(&sdat, &err, M(S(X(i + 1), X(i)), F(i)));
    sdat = A(sdat, err);
    err = 0.0;
    for (int i = 1; i < np; ++i) p_kbn(&snew, &err, M(S(XN(i + 1), XN(i)), G(i)));
    snew = A(snew, err);
    err = S(sdat, snew);
    const int at = err > 0.0 ? kmin : kmax;
    G(at) = A(G(at), D(err, S(XN(at + 1), XN(at))));
}

// the remapped levels back into the field; the others stay
extern "C" __global__ void woof_ppr_store(rk *fdat, const rk *fnew, const int *top, const int *bottom, int nc, int nl, int nv)
{
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= nc * nl) return;
    const int col = t / nl, k = t - col * nl + 1;
    if (k < top[col] || k > bottom[col]) return;
    for (int v = 0; v < nv; ++v) fdat[(size_t)t * nv + v] = fnew[(size_t)t * nv + v];
}
