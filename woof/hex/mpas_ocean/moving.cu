// The moving ocean member's state remap (woof.hex.mpas_ocean.moving, plan M1): woof-original.
//
// Every sum runs in one fixed order (the CSR row's sorted columns; a column's levels top down), with
// explicit round-to-nearest intrinsics so no compiler contracts a multiply-add: CUDA, Metal and the
// host backend give the same words. binary64 throughout (MPAS-Ocean's production RKIND 8).

#define A(a,b) __dadd_rn((a),(b))
#define S(a,b) __dsub_rn((a),(b))
#define M(a,b) __dmul_rn((a),(b))
#define D(a,b) __ddiv_rn((a),(b))

// Horizontal stacking, one thread per (target cell, donor level k):
//   vol[t,k]    = sum_j w[t,j] h[j,k]           over donors j wet at k (k < mlc[j])
//   con[t,k,q]  = sum_j w[t,j] h[j,k] f[j,k,q]  (q: tracers and the velocity's three components)
// w is the overlap area (m2) in CSR (rows = target cells, sorted columns).
extern "C" __global__ void ocn_move_stack(
    const long long* __restrict__ indptr, const long long* __restrict__ indices, const double* __restrict__ w,
    const double* __restrict__ h, const double* __restrict__ f, const int* __restrict__ mlc_src,
    double* __restrict__ vol, double* __restrict__ con, int n_target, int nl, int nq)
{
    long long id = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= (long long)n_target * nl) return;
    int t = (int)(id / nl);
    int k = (int)(id % nl);
    double v = 0.0;
    for (int q = 0; q < nq; ++q) con[((long long)t * nl + k) * nq + q] = 0.0;
    for (long long p = indptr[t]; p < indptr[t + 1]; ++p) {
        long long j = indices[p];
        if (k >= mlc_src[j]) continue;
        double wh = M(w[p], h[j * nl + k]);
        v = A(v, wh);
        for (int q = 0; q < nq; ++q) {
            long long o = ((long long)t * nl + k) * nq + q;
            con[o] = A(con[o], M(wh, f[(j * nl + k) * nq + q]));
        }
    }
    vol[(long long)t * nl + k] = v;
}

// The column, level by level (the z* frame: a common refBottomDepth, so a donor's level k is the target's
// level k): a target wet level takes the concentration its donors' level-k layers hold, con/vol (monotone,
// and a horizontally uniform level stays uniform); a wet level no donor reaches takes the concentration of
// the level above (new_levels counts them). Its thickness is the target's geometry, rest[k] (1 + ssh / H),
// ssh = s_ref[t] + delta: s_ref the area-weighted donor ssh, delta one band-wide offset that keeps the
// total volume exact (worked out on the host). One thread per target column.
extern "C" __global__ void ocn_move_level(
    const double* __restrict__ vol, const double* __restrict__ con, const double* __restrict__ rest,
    const int* __restrict__ mlc_tgt, const double* __restrict__ s_ref, double delta,
    double* __restrict__ h_out, double* __restrict__ f_out, double* __restrict__ ssh_out,
    int* __restrict__ new_levels, int* __restrict__ status, int n_target, int nl, int nq)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n_target) return;
    int ml = mlc_tgt[t];
    status[t] = 0;
    new_levels[t] = 0;
    for (int k = 0; k < nl; ++k) {
        h_out[(long long)t * nl + k] = 0.0;
        for (int q = 0; q < nq; ++q) f_out[((long long)t * nl + k) * nq + q] = 0.0;
    }
    if (ml < 1 || ml > nl) { status[t] = 1; return; }
    double H = 0.0;
    for (int k = 0; k < ml; ++k) H = A(H, rest[(long long)t * nl + k]);
    double ssh = A(s_ref[t], delta);
    ssh_out[t] = ssh;
    double stretch = A(1.0, D(ssh, H));
    if (!(H > 0.0) || !(stretch > 0.0)) { status[t] = 2; return; }
    for (int k = 0; k < ml; ++k) {
        long long c = (long long)t * nl + k;
        h_out[c] = M(rest[c], stretch);
        double v = vol[c];
        if (v > 0.0) {
            for (int q = 0; q < nq; ++q) f_out[c * nq + q] = D(con[c * nq + q], v);
        } else if (k > 0) {
            for (int q = 0; q < nq; ++q) f_out[c * nq + q] = f_out[(c - 1) * nq + q];
            new_levels[t] += 1;
        } else {
            status[t] = 3;                        // the top level has no donor: no water reaches this column
            return;
        }
    }
}

// The monotone content fixer: f <- f + lam[q] (bound[q] - f) on band cells' wet levels, for the tracers
// q < nt only (lam in [0, 1], bound the donors' max where content is missing, min where in excess).
extern "C" __global__ void ocn_move_fix(
    double* __restrict__ f, const int* __restrict__ mlc_tgt, const unsigned char* __restrict__ band,
    const double* __restrict__ lam, const double* __restrict__ bound, int n_target, int nl, int nq, int nt)
{
    long long id = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= (long long)n_target * nl) return;
    int t = (int)(id / nl);
    int k = (int)(id % nl);
    if (!band[t] || k >= mlc_tgt[t]) return;
    for (int q = 0; q < nt; ++q) {
        long long o = id * nq + q;
        if (lam[q] != 0.0) f[o] = A(f[o], M(lam[q], S(bound[q], f[o])));
    }
}

// The donors' range per target cell and level (M1b: the content fixer's per-cell bound): lo/hi[t,k,q] the
// least and greatest of the tracer q < nt over the donors wet at level k with a positive overlap; a wet level
// no donor reaches takes the level above's range (its value is the level above's, ocn_move_level). Only
// comparisons, so every backend gives the same words. One thread per target column. Level 0 always has a
// donor: a band column without a wet donor at its top level is refused before the fixer (ocn_move_level,
// status 3).
extern "C" __global__ void ocn_move_range(
    const long long* __restrict__ indptr, const long long* __restrict__ indices, const double* __restrict__ w,
    const double* __restrict__ f, const int* __restrict__ mlc_src, const int* __restrict__ mlc_tgt,
    double* __restrict__ lo, double* __restrict__ hi, int n_target, int nl, int nq, int nt)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n_target) return;
    int ml = mlc_tgt[t];
    if (ml > nl) ml = nl;
    for (int k = 0; k < nl; ++k) {
        for (int q = 0; q < nt; ++q) {
            long long o = ((long long)t * nl + k) * nt + q;
            lo[o] = 0.0;
            hi[o] = 0.0;
        }
    }
    for (int k = 0; k < ml; ++k) {
        int any = 0;
        for (long long p = indptr[t]; p < indptr[t + 1]; ++p) {
            long long j = indices[p];
            if (k >= mlc_src[j] || !(w[p] > 0.0)) continue;
            for (int q = 0; q < nt; ++q) {
                double v = f[(j * nl + k) * nq + q];
                long long o = ((long long)t * nl + k) * nt + q;
                if (!any) { lo[o] = v; hi[o] = v; }
                else { if (v < lo[o]) lo[o] = v; if (v > hi[o]) hi[o] = v; }
            }
            any = 1;
        }
        if (!any && k > 0) {
            for (int q = 0; q < nt; ++q) {
                long long o = ((long long)t * nl + k) * nt + q;
                lo[o] = lo[o - nt];
                hi[o] = hi[o - nt];
            }
        }
    }
}

// The monotone content fixer with a per-cell bound: f <- f + lam[q] (bound[t,k,q] - f) on band cells' wet
// levels, tracers q < nt only (bound: the cell's own donors' max where content is missing, min in excess).
extern "C" __global__ void ocn_move_fix_cells(
    double* __restrict__ f, const int* __restrict__ mlc_tgt, const unsigned char* __restrict__ band,
    const double* __restrict__ lam, const double* __restrict__ bound, int n_target, int nl, int nq, int nt)
{
    long long id = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= (long long)n_target * nl) return;
    int t = (int)(id / nl);
    int k = (int)(id % nl);
    if (!band[t] || k >= mlc_tgt[t]) return;
    for (int q = 0; q < nt; ++q) {
        long long o = id * nq + q;
        if (lam[q] != 0.0) f[o] = A(f[o], M(lam[q], S(bound[id * nt + q], f[o])));
    }
}
