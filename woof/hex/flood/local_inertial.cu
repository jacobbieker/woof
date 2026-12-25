// SPDX-License-Identifier: Apache-2.0
// woof's own local-inertial 2-D floodplain routing, written from the
// published equations only: Bates, Horritt and Fewtrell (2010), J. Hydrol.
// 387, 33-45, eq. (11), p. 35 (momentum, semi-implicit friction), eq. (3), p. 34
// (continuity) and eq. (14), p. 36 (the adaptive time step); de Almeida, Bates, Freer and
// Souvignet (2012), WRR 48, W05528 (the q-centred theta weighting).  No GPL source was read or used.
// woof/hex/flood/local_inertial.py documents the scheme, the modes and the
// NumPy host reference this text matches word for word.
//
// The text is compiled twice, once per precision: the module prepends
// `#define LI_REAL float` (or double) and `#define LI_NAME(x) x##_f32` (or
// _f64), after woof's correctly rounded binary64 cbrt (cr_cbrt_flt64.cuh,
// CORE-MATH, MIT).  Every operation is rounded once, as written (no
// contraction); h^(7/3) is (h*h)*cbrt(h) in binary64, rounded once to
// LI_REAL.
//
// One block runs a whole step(): the max-depth reduction, the time step and
// the substep count are decided on the device, with barriers between the
// phases, so nothing returns to the host.  Max is exact and order-free; the
// outflow and volume sums run in a fixed order (per-thread strided sums,
// then a fixed tree), so every word is deterministic.

#define LI_THREADS 256

// header (ints)
#define LI_NX 0
#define LI_NY 1
#define LI_CORRECT 2
#define LI_MAX_SUBSTEPS 3

// parameters (LI_REAL)
#define LI_G 0
#define LI_DX 1
#define LI_DY 2
#define LI_ALPHA_DMIN 3
#define LI_HDRY 4
#define LI_THETA 5
#define LI_W 6

// face kinds
#define LI_CLOSED 0
#define LI_OPEN 1
#define LI_FREE_LOW -1   // free outflow through the west or south edge (outward is -x or -y)
#define LI_FREE_HIGH 2   // free outflow through the east or north edge (outward is +x or +y)

__device__ __forceinline__ LI_REAL LI_NAME(li_max)(LI_REAL a, LI_REAL b) { return a > b ? a : b; }

// (h*h)*cbrt(h) in binary64, rounded once
__device__ __forceinline__ LI_REAL LI_NAME(li_h73)(LI_REAL h) {
    const double hd = (double)h;
    return (LI_REAL)((hd * hd) * uw_cbrt(hd));
}

// Bates 2010 eq. (11) on one interior face: cells a (low side) and b (high side), flux q positive from a to b.
// qm and qp are the neighbouring faces along the flux direction (CI1 only).
__device__ __forceinline__ LI_REAL LI_NAME(li_face)(const LI_REAL *par, int correct, LI_REAL dts,
                                                   LI_REAL za, LI_REAL zb, LI_REAL ha, LI_REAL hb,
                                                   LI_REAL q, LI_REAL qm, LI_REAL qp, LI_REAL n2, LI_REAL d) {
    const LI_REAL g = par[LI_G];
    const LI_REAL eta_a = za + ha;
    const LI_REAL eta_b = zb + hb;
    const LI_REAL h_flow = LI_NAME(li_max)(eta_a, eta_b) - LI_NAME(li_max)(za, zb);
    if (!(h_flow > par[LI_HDRY])) return (LI_REAL)0;
    const LI_REAL slope = (eta_b - eta_a) / d;
    LI_REAL qc = q;
    if (correct) qc = par[LI_THETA] * q + par[LI_W] * (qm + qp);
    const LI_REAL num = qc - ((g * h_flow) * dts) * slope;
    const LI_REAL den = (LI_REAL)1 + ((g * dts) * n2) * fabs(q) / LI_NAME(li_h73)(h_flow);
    return num / den;
}

// Bates 2010 eq. (11) on a free-outflow edge face: the water surface falls outward at the given slope (normal depth).
// q is the outward flux (>= 0); the result is outward.
__device__ __forceinline__ LI_REAL LI_NAME(li_free)(const LI_REAL *par, LI_REAL dts, LI_REAL h, LI_REAL q,
                                                   LI_REAL n2, LI_REAL slope) {
    const LI_REAL g = par[LI_G];
    if (!(h > par[LI_HDRY])) return (LI_REAL)0;
    const LI_REAL num = q + ((g * h) * dts) * slope;
    const LI_REAL den = (LI_REAL)1 + ((g * dts) * n2) * fabs(q) / LI_NAME(li_h73)(h);
    return num / den;
}

extern "C" __global__ void LI_NAME(li_step)(
        const int *hdr, const LI_REAL *par, const LI_REAL *z, const int *active,
        const int *kind_x, const int *kind_y, const LI_REAL *n2_x, const LI_REAL *n2_y,
        const LI_REAL *slope_x, const LI_REAL *slope_y, const LI_REAL *source,
        LI_REAL *h, LI_REAL *qx, LI_REAL *qy, LI_REAL *qx_new, LI_REAL *qy_new, LI_REAL *fac,
        LI_REAL *h_max, double *stats, int *counts, const LI_REAL dt_total) {
    const int nx = hdr[LI_NX], ny = hdr[LI_NY], correct = hdr[LI_CORRECT];
    const int max_substeps = hdr[LI_MAX_SUBSTEPS];
    const int tid = threadIdx.x, nthreads = blockDim.x;
    const int n_cell = nx * ny, n_fx = ny * (nx + 1), n_fy = (ny + 1) * nx;
    const LI_REAL g = par[LI_G], dx = par[LI_DX], dy = par[LI_DY];
    __shared__ LI_REAL s_red[LI_THREADS];
    __shared__ double s_sum[LI_THREADS];
    __shared__ LI_REAL s_rem, s_dts;
    __shared__ int s_last, s_count;
    if (tid == 0) {
        s_rem = dt_total;
        s_count = 0;
        counts[1] = 0;
    }
    __syncthreads();
    while (true) {
        // phase 1: the deepest active cell, then Bates 2010 eq. (14)
        LI_REAL local = (LI_REAL)0;
        for (int c = tid; c < n_cell; c += nthreads)
            if (active[c] && h[c] > local) local = h[c];
        s_red[tid] = local;
        __syncthreads();
        for (int span = LI_THREADS / 2; span > 0; span >>= 1) {
            if (tid < span && s_red[tid + span] > s_red[tid]) s_red[tid] = s_red[tid + span];
            __syncthreads();
        }
        if (tid == 0) {
            const LI_REAL rem = s_rem;
            const LI_REAL h_top = s_red[0];
            LI_REAL dts = rem;
            int last = 1;
            if (h_top > (LI_REAL)0) {
                const LI_REAL dt_cfl = par[LI_ALPHA_DMIN] / sqrt(g * h_top);
                if (dt_cfl < rem) {
                    dts = dt_cfl;
                    last = 0;
                }
            }
            s_count = s_count + 1;
            if (!last && s_count >= max_substeps) {
                dts = rem;  // refused: the step is flagged and finished at the remaining time
                last = 1;
                counts[1] = 1;
            }
            s_dts = dts;
            s_rem = rem - dts;
            s_last = last;
        }
        __syncthreads();
        const LI_REAL dts = s_dts;

        // phase 2: momentum on every face from the old depth and flux
        for (int f = tid; f < n_fx; f += nthreads) {
            const int k = kind_x[f];
            LI_REAL qn = (LI_REAL)0;
            if (k == LI_OPEN) {
                const int j = f / (nx + 1), i = f - j * (nx + 1);
                const int a = j * nx + i - 1, b = a + 1;
                qn = LI_NAME(li_face)(par, correct, dts, z[a], z[b], h[a], h[b], qx[f], qx[f - 1], qx[f + 1],
                                      n2_x[f], dx);
            } else if (k == LI_FREE_LOW || k == LI_FREE_HIGH) {
                const int j = f / (nx + 1), i = f - j * (nx + 1);
                const int c = k == LI_FREE_HIGH ? j * nx + i - 1 : j * nx + i;
                const LI_REAL out = k == LI_FREE_HIGH ? qx[f] : -qx[f];
                const LI_REAL o = LI_NAME(li_free)(par, dts, h[c], out, n2_x[f], slope_x[f]);
                qn = k == LI_FREE_HIGH ? o : -o;
            }
            qx_new[f] = qn;
        }
        for (int f = tid; f < n_fy; f += nthreads) {
            const int k = kind_y[f];
            LI_REAL qn = (LI_REAL)0;
            if (k == LI_OPEN) {
                const int a = f - nx, b = f;
                qn = LI_NAME(li_face)(par, correct, dts, z[a], z[b], h[a], h[b], qy[f], qy[f - nx], qy[f + nx],
                                      n2_y[f], dy);
            } else if (k == LI_FREE_LOW || k == LI_FREE_HIGH) {
                const int c = k == LI_FREE_HIGH ? f - nx : f;
                const LI_REAL out = k == LI_FREE_HIGH ? qy[f] : -qy[f];
                const LI_REAL o = LI_NAME(li_free)(par, dts, h[c], out, n2_y[f], slope_y[f]);
                qn = k == LI_FREE_HIGH ? o : -o;
            }
            qy_new[f] = qn;
        }
        __syncthreads();

        // phase 3 (CI2): the fraction of each cell's outflow its water (and this substep's source) can supply
        if (correct) {
            for (int c = tid; c < n_cell; c += nthreads) {
                LI_REAL fc = (LI_REAL)1;
                if (active[c]) {
                    const int j = c / nx, i = c - j * nx;
                    const LI_REAL qw = qx_new[j * (nx + 1) + i], qe = qx_new[j * (nx + 1) + i + 1];
                    const LI_REAL qs = qy_new[c], qn = qy_new[c + nx];
                    const LI_REAL out_x = (qw < (LI_REAL)0 ? -qw : (LI_REAL)0) + (qe > (LI_REAL)0 ? qe : (LI_REAL)0);
                    const LI_REAL out_y = (qs < (LI_REAL)0 ? -qs : (LI_REAL)0) + (qn > (LI_REAL)0 ? qn : (LI_REAL)0);
                    const LI_REAL out_depth = dts * (out_x / dx + out_y / dy);
                    const LI_REAL avail = h[c] + dts * source[c];
                    if (out_depth > avail) fc = avail > (LI_REAL)0 ? avail / out_depth : (LI_REAL)0;
                }
                fac[c] = fc;
            }
            __syncthreads();
        }

        // phase 4: the substep's fluxes (scaled by the upwind cell's fraction under CI2)
        for (int f = tid; f < n_fx; f += nthreads) {
            LI_REAL qn = qx_new[f];
            if (correct) {
                const int k = kind_x[f];
                if (k != LI_CLOSED) {
                    const int j = f / (nx + 1), i = f - j * (nx + 1);
                    int up;
                    if (k == LI_OPEN) up = qn > (LI_REAL)0 ? j * nx + i - 1 : j * nx + i;
                    else up = k == LI_FREE_HIGH ? j * nx + i - 1 : j * nx + i;
                    qn = qn * fac[up];
                }
            }
            qx[f] = qn;
        }
        for (int f = tid; f < n_fy; f += nthreads) {
            LI_REAL qn = qy_new[f];
            if (correct) {
                const int k = kind_y[f];
                if (k != LI_CLOSED) {
                    int up;
                    if (k == LI_OPEN) up = qn > (LI_REAL)0 ? f - nx : f;
                    else up = k == LI_FREE_HIGH ? f - nx : f;
                    qn = qn * fac[up];
                }
            }
            qy[f] = qn;
        }
        __syncthreads();

        // phase 5: continuity (Bates 2010 eq. (3)), the running maximum, and the volume that left through free edges
        for (int c = tid; c < n_cell; c += nthreads) {
            if (!active[c]) continue;
            const int j = c / nx, i = c - j * nx;
            const LI_REAL qw = qx[j * (nx + 1) + i], qe = qx[j * (nx + 1) + i + 1];
            const LI_REAL qs = qy[c], qn = qy[c + nx];
            const LI_REAL dh = (qw - qe) / dx + (qs - qn) / dy + source[c];
            LI_REAL hn = h[c] + dts * dh;
            if (correct && !(hn > (LI_REAL)0)) hn = (LI_REAL)0;
            h[c] = hn;
            if (hn > h_max[c]) h_max[c] = hn;
        }
        double part = 0.0;
        for (int f = tid; f < n_fx; f += nthreads) {
            const int k = kind_x[f];
            if (k == LI_FREE_HIGH) part = part + (double)qx[f];
            else if (k == LI_FREE_LOW) part = part - (double)qx[f];
        }
        double part_y = 0.0;
        for (int f = tid; f < n_fy; f += nthreads) {
            const int k = kind_y[f];
            if (k == LI_FREE_HIGH) part_y = part_y + (double)qy[f];
            else if (k == LI_FREE_LOW) part_y = part_y - (double)qy[f];
        }
        s_sum[tid] = part * (double)dy + part_y * (double)dx;
        __syncthreads();
        for (int span = LI_THREADS / 2; span > 0; span >>= 1) {
            if (tid < span) s_sum[tid] = s_sum[tid] + s_sum[tid + span];
            __syncthreads();
        }
        if (tid == 0) stats[0] = stats[0] + s_sum[0] * (double)dts;
        const int last = s_last;
        __syncthreads();
        if (last) break;
    }
    if (tid == 0) counts[0] = s_count;
}

// sum of h * dx * dy over active cells in binary64, fixed order
extern "C" __global__ void LI_NAME(li_volume)(const int *hdr, const LI_REAL *par, const int *active,
                                             const LI_REAL *h, double *out) {
    const int n_cell = hdr[LI_NX] * hdr[LI_NY];
    const int tid = threadIdx.x, nthreads = blockDim.x;
    __shared__ double s_sum[LI_THREADS];
    double part = 0.0;
    for (int c = tid; c < n_cell; c += nthreads)
        if (active[c]) part = part + (double)h[c];
    s_sum[tid] = part;
    __syncthreads();
    for (int span = LI_THREADS / 2; span > 0; span >>= 1) {
        if (tid < span) s_sum[tid] = s_sum[tid] + s_sum[tid + span];
        __syncthreads();
    }
    if (tid == 0) out[0] = s_sum[0] * ((double)par[LI_DX] * (double)par[LI_DY]);
}
