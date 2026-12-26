// WRFPLUS's simplified cumulus DUCU (woof/grad/wrfplus/ducu.py, the spec:
// _levels and _record) as fused kernels: the 4D-Var L0 route on CUDA
// outside exact mode (woof/grad/wrfplus/_fused.py).
//
// One block holds DUCU_CPB columns, one thread per (origin level ki,
// column).  A thread runs its parcel: the lift (k = ki+1 .. nz-1, until
// the buoyancy falls under cincap), the trigger, the top's heating and
// moistening at kt, the subsidence (ki .. kt-1) and the rain (kt down to
// the surface, evaporating below kb), every branch following the base
// state.  It keeps its contribution to each level in local arrays; the
// block then sums them over the origins in shared memory, origin 0
// first, one writer per output word (deterministic, no atomics).  The
// sums run in another order than the tape route's (the per-parcel
// top + subsidence - rain first, then the origins), so the words differ
// from it in the last bits.
//
//   ducu_base  the tendencies rthcuten, rqvcuten;
//   ducu_tl    their tangents (dual numbers carry value and tangent);
//   ducu_ad    the adjoint: per parcel the base recomputed, then its
//              transpose (rain, subsidence, top, lift) into per-level
//              adjoints of th, t, qv, rho, dz8w and of the per-level
//              quantities qs, hs, x (h at the parcel's own origin); summed
//              over the origins, then chained per level (es, the qv
//              floor) to the seven inputs.
//
// The per-level quantities (h, qs, hs, x, es and their tangents) are
// computed once per column into shared memory, one level per thread.
//
// Arrays (nz, columns), C order; inputs th, t, qv, p, rho, z, dz8w.
// DUCU_NZ (<= 64: the per-parcel branch masks are 64-bit) is the level
// count, DUCU_CPB the columns per block.

#ifndef WRFPLUS_REAL
#define WRFPLUS_REAL double
#endif

// WRFPLUS_TL 0 builds the base-only module (model.step_base): the tangent
// stores are skipped; the base words are unchanged.
#ifndef WRFPLUS_TL
#define WRFPLUS_TL 1
#endif
#ifndef DUCU_NZ
#error "ducu.cu needs -DDUCU_NZ=<levels>"
#endif
#ifndef DUCU_CPB
#define DUCU_CPB 1
#endif
#if DUCU_NZ > 64
#error "ducu.cu takes at most 64 levels"
#endif
#define NZ DUCU_NZ
// the reduction buffer's row stride (odd: no bank conflicts on the row stores)
#define NZP (DUCU_NZ + 1)

typedef WRFPLUS_REAL wreal;

#define ALPHA 2.0e-5
#define EPS 0.5
#define VFALL 5.0
#define CINCAP (-10.0)
#define CAPEMIN 10.0
#define DPTHMIN 1000.0
#define QV_FLOOR 1.0e-8

enum { I_TH = 0, I_T, I_QV, I_P, I_RHO, I_Z, I_DZ, NIN };

struct Prm {
    wreal cp, rv, g, xlv, ep2, svp1, svp2, svp3, svpt0;
    wreal es0, g_cp, s3_s2, inv_s2, xlv_cp, xlv2, cprv;
};

#define PRM_ARGS wreal cp, wreal rv, wreal g, wreal xlv, wreal ep2, wreal svp1, \
    wreal svp2, wreal svp3, wreal svpt0, wreal es0, wreal g_cp, wreal s3_s2, \
    wreal inv_s2, wreal xlv_cp, wreal xlv2, wreal cprv
#define PRM_MAKE const Prm P = {cp, rv, g, xlv, ep2, svp1, svp2, svp3, svpt0, \
    es0, g_cp, s3_s2, inv_s2, xlv_cp, xlv2, cprv}

// ------------------------------------------------------------ dual numbers

struct Dl { wreal v; wreal d; };

static __device__ __forceinline__ Dl dl(wreal v, wreal d)
{
    Dl r;
    r.v = v;
    r.d = d;
    return r;
}
static __device__ __forceinline__ Dl operator+(Dl a, Dl b) { return dl(a.v + b.v, a.d + b.d); }
static __device__ __forceinline__ Dl operator-(Dl a, Dl b) { return dl(a.v - b.v, a.d - b.d); }
static __device__ __forceinline__ Dl operator*(Dl a, Dl b)
{
    return dl(a.v * b.v, a.d * b.v + a.v * b.d);
}
static __device__ __forceinline__ Dl operator/(Dl a, Dl b)
{
    const wreal r = a.v / b.v;
    return dl(r, (a.d - r * b.d) / b.v);
}
static __device__ __forceinline__ Dl operator*(wreal a, Dl b) { return dl(a * b.v, a * b.d); }
static __device__ __forceinline__ Dl operator*(Dl a, wreal b) { return dl(a.v * b, a.d * b); }
static __device__ __forceinline__ Dl operator/(Dl a, wreal b) { return dl(a.v / b, a.d / b); }
static __device__ __forceinline__ Dl operator+(wreal a, Dl b) { return dl(a + b.v, b.d); }
static __device__ __forceinline__ Dl operator-(Dl a, wreal b) { return dl(a.v - b, a.d); }
static __device__ __forceinline__ Dl dexp(Dl a)
{
    const wreal e = exp(a.v);
    return dl(e, e * a.d);
}

// ------------------------------------------------------------ one column

struct Col {
    const wreal* f[NIN];
    const wreal* fd[NIN];
    int C;
    int c;
    wreal* ls;      // the column's per-level quantities (shared, LS_* x NZ)
};

// slots of the shared per-level store: values, then tangents, then es
enum { LS_QV = 0, LS_QS, LS_H, LS_HS, LS_X, LS_D, LS_ES = 2 * LS_D, LS_N };

static __device__ __forceinline__ wreal bv(const Col& q, int n, int k)
{
    return q.f[n][(size_t)k * q.C + q.c];
}

template <bool TL>
static __device__ __forceinline__ Dl ldv(const Col& q, int n, int k)
{
    const size_t i = (size_t)k * q.C + q.c;
    return dl(q.f[n][i], TL ? q.fd[n][i] : (wreal)0);
}

// qv floored at QV_FLOOR (its tangent zeroed there)
template <bool TL>
static __device__ __forceinline__ Dl qvf(const Col& q, int k)
{
    const Dl v = ldv<TL>(q, I_QV, k);
    return v.v < (wreal)QV_FLOOR ? dl((wreal)QV_FLOOR, (wreal)0) : v;
}

struct Lev { Dl qv, qs, h, hs, x; };

// DUCU1D's first loop at level k (ducu._levels)
template <bool TL>
static __device__ Lev level(const Col& q, const Prm& P, int k, wreal& esv)
{
    Lev L;
    L.qv = qvf<TL>(q, k);
    const Dl t = ldv<TL>(q, I_T, k), z = ldv<TL>(q, I_Z, k), p = ldv<TL>(q, I_P, k);
    const Dl arg1 = P.svp2 * (t - P.svpt0) / (t - P.svp3);
    const Dl es = P.es0 * dexp(arg1);
    esv = es.v;
    L.qs = P.ep2 * es / (p - es);
    L.h = P.cp * t + P.g * z + P.xlv * L.qv;
    L.hs = P.cp * t + P.g * z + P.xlv * L.qs;
    L.x = P.xlv2 * L.qs / (P.cprv * t * t);
    return L;
}

// Every thread of the block stores its level's quantities (thread ki
// computes level ki), so each exp is taken once per column.
template <bool TL>
static __device__ void fill_levels(const Col& q, const Prm& P)
{
    const int k = threadIdx.x;
    wreal es;
    const Lev L = level<TL>(q, P, k, es);
    q.ls[LS_QV * NZ + k] = L.qv.v;
    q.ls[LS_QS * NZ + k] = L.qs.v;
    q.ls[LS_H * NZ + k] = L.h.v;
    q.ls[LS_HS * NZ + k] = L.hs.v;
    q.ls[LS_X * NZ + k] = L.x.v;
    if (TL) {
        q.ls[(LS_D + LS_QV) * NZ + k] = L.qv.d;
        q.ls[(LS_D + LS_QS) * NZ + k] = L.qs.d;
        q.ls[(LS_D + LS_H) * NZ + k] = L.h.d;
        q.ls[(LS_D + LS_HS) * NZ + k] = L.hs.d;
        q.ls[(LS_D + LS_X) * NZ + k] = L.x.d;
    }
    q.ls[LS_ES * NZ + k] = es;
    __syncthreads();
}

template <bool TL>
static __device__ __forceinline__ Lev lev(const Col& q, int k)
{
#define LSV(s) dl(q.ls[(s) * NZ + k], TL ? q.ls[(LS_D + (s)) * NZ + k] : (wreal)0)
    Lev L;
    L.qv = LSV(LS_QV);
    L.qs = LSV(LS_QS);
    L.h = LSV(LS_H);
    L.hs = LSV(LS_HS);
    L.x = LSV(LS_X);
    return L;
#undef LSV
}

// The lift of origin ki: the condensate cond[k] (its tangent condd[k] when
// TL), qp - qsp at each saturated level (qm), the saturated levels (satm),
// cloud base kb and top kt; returns the trigger.
template <bool TL>
static __device__ bool lift(const Col& q, const Prm& P, int ki, Dl& mp, Lev& L0, int& kt,
                            int& kb, unsigned long long& satm, wreal* cond, wreal* condd,
                            wreal* qm)
{
    for (int k = 0; k < NZ; ++k) {
        cond[k] = 0;
        qm[k] = 0;
        if (TL) condd[k] = 0;
    }
    L0 = lev<TL>(q, ki);
    mp = (wreal)ALPHA * ldv<TL>(q, I_RHO, ki) * ldv<TL>(q, I_DZ, ki);
    const wreal t0 = bv(q, I_T, ki), z0 = bv(q, I_Z, ki), qv0 = L0.qv.v;
    Dl qp = L0.qv;
    bool isat = false, ipos = false;
    kt = -1;
    kb = -1;
    satm = 0;
    wreal zt = 0, zb = 0, buoy = 0, cape = 0, dtm = 0;
    for (int k = ki + 1; k < NZ; ++k) {
        const wreal zk = bv(q, I_Z, k), dzk = bv(q, I_DZ, k), tk = bv(q, I_T, k);
        const wreal tadp = t0 + P.g_cp * (z0 - zk);
        const wreal ep = bv(q, I_P, k) * qv0 / (P.ep2 + qv0);
        const wreal lg = log((wreal)0.001 * ep / P.svp1);
        const wreal tdp = (P.svpt0 - P.s3_s2 * lg) / ((wreal)1.0 - P.inv_s2 * lg);
        const bool unsat = tadp >= tdp;
        if (!unsat && !isat) {
            kb = k;
            zb = zk - (wreal)0.5 * dzk;
        }
        isat = isat || !unsat;
        wreal dtk = tadp - tk;
        if (!unsat) {
            const Lev L = lev<TL>(q, k);
            const Dl dh = L0.h - L.hs;
            const Dl onex = (wreal)1.0 + L.x;
            dtk = dh.v / P.cp / onex.v;
            const Dl qsp = L.qs + dh / P.xlv * L.x / onex;
            const Dl cd = mp * (qp - qsp);
            cond[k] = cd.v;
            qm[k] = qp.v - qsp.v;
            if (TL) condd[k] = cd.d;
            qp = qsp;
            satm |= 1ull << k;
        }
        buoy = buoy + P.g * dtk * dzk / tk;
        if (cape < buoy) cape = buoy;
        if ((dtk >= (wreal)0) || ((dtk < (wreal)0) && (dtm >= (wreal)0) && (fabs(dtk) < fabs(dtm)))) {
            kt = k;
            zt = zk + (wreal)0.5 * dzk;
        }
        dtm = dtk;
        if (buoy < (wreal)CINCAP) break;
        if (buoy > (wreal)0) ipos = true;
    }
    return isat && (zt - zb > (wreal)DPTHMIN) && ipos && (cape > (wreal)CAPEMIN);
}

// One parcel's contributions to every level of the column: value (cv_*)
// and, when TL, tangent (cd_*).
template <bool TL>
static __device__ void parcel(const Col& q, const Prm& P, int ki, wreal* cv_th, wreal* cv_qv,
                              wreal* cd_th, wreal* cd_qv, wreal* cond, wreal* condd, wreal* qm)
{
    for (int k = 0; k < NZ; ++k) {
        cv_th[k] = 0;
        cv_qv[k] = 0;
        if (TL) {
            cd_th[k] = 0;
            cd_qv[k] = 0;
        }
    }
    Dl mp;
    Lev L0;
    int kt, kb;
    unsigned long long satm;
    if (!lift<TL>(q, P, ki, mp, L0, kt, kb, satm, cond, condd, qm)) return;
    // the cloud top's heating and moistening
    const Lev Lt = lev<TL>(q, kt);
    const Dl tht = ldv<TL>(q, I_TH, kt), tt = ldv<TL>(q, I_T, kt);
    {
        const Dl dh = L0.h - Lt.hs;
        const Dl onex = (wreal)1.0 + Lt.x;
        const Dl dtt = dh / P.cp / onex;
        const Dl dq = Lt.qs + dh / P.xlv * Lt.x / onex - Lt.qv;
        const Dl den = ldv<TL>(q, I_RHO, kt) * ldv<TL>(q, I_DZ, kt);
        const Dl ath = mp * (tht / tt) * dtt / den;
        const Dl aqv = mp * dq / den;
        cv_th[kt] += ath.v;
        cv_qv[kt] += aqv.v;
        if (TL) {
            cd_th[kt] += ath.d;
            cd_qv[kt] += aqv.d;
        }
    }
    // subsidence, k = ki .. kt-1
    for (int k = ki; k < kt; ++k) {
        const Dl dlv = ldv<TL>(q, I_RHO, k) * ldv<TL>(q, I_DZ, k);
        const Dl sth = mp * (ldv<TL>(q, I_TH, k + 1) - ldv<TL>(q, I_TH, k)) / dlv;
        const Dl sqv = mp * (qvf<TL>(q, k + 1) - qvf<TL>(q, k)) / dlv;
        cv_th[k] += sth.v;
        cv_qv[k] += sqv.v;
        if (TL) {
            cd_th[k] += sth.d;
            cd_qv[k] += sqv.d;
        }
    }
    // the rain, kt down to the surface, evaporating below kb
    const Dl fac = tht / tt;
    Dl rrkp = dl(0, 0);
    for (int k = kt; k >= 0; --k) {
        Dl rrk = rrkp + dl(cond[k], TL ? condd[k] : (wreal)0);
        const Dl dzk = ldv<TL>(q, I_DZ, k);
        Dl ev = dl(0, 0);
        if (k < kb) {
            const Lev Lk = lev<TL>(q, k);
            ev = dzk * rrkp / (wreal)VFALL * (wreal)EPS * (Lk.qs - Lk.qv);
        }
        if (!(rrk.v > ev.v)) ev = rrk;
        rrk = rrk - ev;
        const Dl dk = ldv<TL>(q, I_RHO, k) * dzk;
        const Dl rqv = ev / dk;
        const Dl rth = P.xlv_cp * fac * ev / dk;
        cv_th[k] -= rth.v;
        cv_qv[k] += rqv.v;
        if (TL) {
            cd_th[k] -= rth.d;
            cd_qv[k] += rqv.d;
        }
        rrkp = rrk;
    }
}

// The block's sum over origins of each thread's row (origin 0 first),
// stored at out[k, c]; every thread of the block calls it.
// The block's sum over origins of each thread's row at level threadIdx.x
// (origin 0 first); every thread of the block calls it.
static __device__ __forceinline__ wreal reduce_sum(wreal* sh, const wreal* row)
{
    const int ki = threadIdx.x;
    for (int k = 0; k < NZ; ++k) sh[ki * NZP + k] = row[k];
    __syncthreads();
    wreal s = 0;
    for (int o = 0; o < NZ; ++o) s += sh[o * NZP + ki];
    __syncthreads();
    return s;
}

static __device__ __forceinline__ void reduce_store(wreal* sh, const wreal* row, wreal* out,
                                                    int C, int c, bool live)
{
    const int ki = threadIdx.x;
    for (int k = 0; k < NZ; ++k) sh[ki * NZP + k] = row[k];
    __syncthreads();
    if (live) {
        wreal s = 0;
        for (int o = 0; o < NZ; ++o) s += sh[o * NZP + ki];
        out[(size_t)ki * C + c] = s;
    }
    __syncthreads();
}

#define COL_SETUP                                                              \
    __shared__ wreal shm[DUCU_CPB][NZ * NZP];                                   \
    __shared__ wreal lsm[DUCU_CPB][LS_N * NZ];                                 \
    const int ki = threadIdx.x;                                                \
    const int c = blockIdx.x * DUCU_CPB + threadIdx.y;                         \
    const bool live = c < C;                                                   \
    wreal* sh = shm[threadIdx.y];                                              \
    Col q;                                                                     \
    q.f[I_TH] = th; q.f[I_T] = t; q.f[I_QV] = qv; q.f[I_P] = p;                \
    q.f[I_RHO] = rho; q.f[I_Z] = z; q.f[I_DZ] = dz;                            \
    q.C = C;                                                                   \
    q.c = live ? c : 0;                                                        \
    q.ls = lsm[threadIdx.y]

#define BASE_ARGS const wreal* __restrict__ th, const wreal* __restrict__ t,   \
    const wreal* __restrict__ qv, const wreal* __restrict__ p,                 \
    const wreal* __restrict__ rho, const wreal* __restrict__ z,                \
    const wreal* __restrict__ dz

extern "C" __global__ void ducu_base(BASE_ARGS, wreal* __restrict__ rth,
                                     wreal* __restrict__ rqv, int C, PRM_ARGS)
{
    PRM_MAKE;
    COL_SETUP;
    for (int n = 0; n < NIN; ++n) q.fd[n] = 0;
    fill_levels<false>(q, P);
    wreal cv_th[NZ], cv_qv[NZ], cond[NZ], qm[NZ];
    if (live) {
        parcel<false>(q, P, ki, cv_th, cv_qv, 0, 0, cond, 0, qm);
    } else {
        for (int k = 0; k < NZ; ++k) cv_th[k] = cv_qv[k] = 0;
    }
    reduce_store(sh, cv_th, rth, C, c, live);
    reduce_store(sh, cv_qv, rqv, C, c, live);
}

extern "C" __global__ void ducu_tl(BASE_ARGS, const wreal* __restrict__ th_d,
                                   const wreal* __restrict__ t_d, const wreal* __restrict__ qv_d,
                                   const wreal* __restrict__ p_d, const wreal* __restrict__ rho_d,
                                   const wreal* __restrict__ z_d, const wreal* __restrict__ dz_d,
                                   wreal* __restrict__ rth_d, wreal* __restrict__ rqv_d, int C,
                                   PRM_ARGS)
{
    PRM_MAKE;
    COL_SETUP;
    q.fd[I_TH] = th_d; q.fd[I_T] = t_d; q.fd[I_QV] = qv_d; q.fd[I_P] = p_d;
    q.fd[I_RHO] = rho_d; q.fd[I_Z] = z_d; q.fd[I_DZ] = dz_d;
    fill_levels<true>(q, P);
    wreal cv_th[NZ], cv_qv[NZ], cd_th[NZ], cd_qv[NZ], cond[NZ], condd[NZ], qm[NZ];
    if (live) {
        parcel<true>(q, P, ki, cv_th, cv_qv, cd_th, cd_qv, cond, condd, qm);
    } else {
        for (int k = 0; k < NZ; ++k) cd_th[k] = cd_qv[k] = 0;
    }
#if WRFPLUS_TL
    reduce_store(sh, cd_th, rth_d, C, c, live);
    reduce_store(sh, cd_qv, rqv_d, C, c, live);
#endif
}

// The adjoint: g_th, g_qv the tendencies' adjoints; a_* the inputs'
// adjoints (overwritten).
extern "C" __global__ void ducu_ad(BASE_ARGS, const wreal* __restrict__ g_th,
                                   const wreal* __restrict__ g_qv, wreal* __restrict__ a_th,
                                   wreal* __restrict__ a_t, wreal* __restrict__ a_qv,
                                   wreal* __restrict__ a_p, wreal* __restrict__ a_rho,
                                   wreal* __restrict__ a_z, wreal* __restrict__ a_dz, int C,
                                   PRM_ARGS)
{
    PRM_MAKE;
    COL_SETUP;
    for (int n = 0; n < NIN; ++n) q.fd[n] = 0;
    fill_levels<false>(q, P);
    // per-level adjoints: th, t, qv (floored), qs, hs, x, rho, dz8w
    wreal Ath[NZ], At[NZ], Aqv[NZ], Aqs[NZ], Ahs[NZ], Ax[NZ], Arho[NZ], Adz[NZ];
    wreal cond[NZ], qm[NZ], rrs[NZ];
    for (int k = 0; k < NZ; ++k)
        Ath[k] = At[k] = Aqv[k] = Aqs[k] = Ahs[k] = Ax[k] = Arho[k] = Adz[k] = 0;
    wreal Ah = 0;
    Dl mpl;
    Lev L0;
    int kt = -1, kb = -1;
    unsigned long long satm = 0;
    const bool trig = live && lift<false>(q, P, ki, mpl, L0, kt, kb, satm, cond, 0, qm);
    if (trig) {
        const wreal mp = mpl.v;
        const size_t C_ = (size_t)C;
        const Lev Lt = lev<false>(q, kt);
        const wreal tht = bv(q, I_TH, kt), tt = bv(q, I_T, kt);
        const wreal fac = tht / tt;
        // the rain's base, kt down to 0: rrkp entering each level, the caps
        unsigned long long capm = 0;
        {
            wreal rrkp = 0;
            for (int k = kt; k >= 0; --k) {
                rrs[k] = rrkp;
                const wreal rrk = rrkp + cond[k];
                wreal ev = 0;
                if (k < kb) {
                    const Lev Lk = lev<false>(q, k);
                    ev = bv(q, I_DZ, k) * rrkp / (wreal)VFALL * (wreal)EPS * (Lk.qs.v - Lk.qv.v);
                }
                if (!(rrk > ev)) {
                    ev = rrk;
                    capm |= 1ull << k;
                }
                rrkp = rrk - ev;
            }
        }
        // the rain's transpose, 0 up to kt; cond[] becomes its adjoint
        wreal anew = 0, afac = 0;
        for (int k = 0; k <= kt; ++k) {
            const wreal Gq = g_qv[k * C_ + c], Gt = g_th[k * C_ + c];
            const wreal rp = rrs[k], rrk1 = rp + cond[k];
            const wreal dzk = bv(q, I_DZ, k), rhok = bv(q, I_RHO, k);
            const bool below = k < kb, cap = (capm >> k) & 1ull;
            wreal dq = 0, ev0 = 0;
            if (below && !cap) {
                const Lev Lk = lev<false>(q, k);
                dq = Lk.qs.v - Lk.qv.v;
                ev0 = dzk * rp / (wreal)VFALL * (wreal)EPS * dq;
            }
            const wreal ev = cap ? rrk1 : ev0;
            const wreal dk = rhok * dzk;
            const wreal aev = Gq / dk - Gt * P.xlv_cp * fac / dk - anew;
            const wreal adk = (-Gq * ev + Gt * P.xlv_cp * fac * ev) / (dk * dk);
            afac -= Gt * P.xlv_cp * ev / dk;
            wreal arrk1 = anew, arp = 0;
            if (cap) {
                arrk1 += aev;
            } else if (below) {
                const wreal e = (wreal)EPS / (wreal)VFALL;
                arp += aev * e * dq * dzk;
                Adz[k] += aev * e * dq * rp;
                Aqs[k] += aev * e * dzk * rp;
                Aqv[k] -= aev * e * dzk * rp;
            }
            arp += arrk1;
            cond[k] = arrk1;
            Arho[k] += adk * dzk;
            Adz[k] += adk * rhok;
            anew = arp;
        }
        for (int k = kt + 1; k < NZ; ++k) cond[k] = 0;
        Ath[kt] += afac / tt;
        At[kt] -= afac * fac / tt;
        // subsidence's transpose
        wreal amp = 0;
        for (int k = ki; k < kt; ++k) {
            const wreal Gt = g_th[k * C_ + c], Gq = g_qv[k * C_ + c];
            const wreal dzk = bv(q, I_DZ, k), rhok = bv(q, I_RHO, k);
            const wreal dlv = rhok * dzk;
            const wreal dth = bv(q, I_TH, k + 1) - bv(q, I_TH, k);
            const wreal dqv = qvf<false>(q, k + 1).v - qvf<false>(q, k).v;
            amp += (Gt * dth + Gq * dqv) / dlv;
            const wreal at = Gt * mp / dlv, aq = Gq * mp / dlv;
            Ath[k + 1] += at;
            Ath[k] -= at;
            Aqv[k + 1] += aq;
            Aqv[k] -= aq;
            const wreal adlv = -mp * (Gt * dth + Gq * dqv) / (dlv * dlv);
            Arho[k] += adlv * dzk;
            Adz[k] += adlv * rhok;
        }
        // the top's transpose
        {
            const wreal Gt = g_th[kt * C_ + c], Gq = g_qv[kt * C_ + c];
            const wreal dh = L0.h.v - Lt.hs.v, xt = Lt.x.v, onex = (wreal)1.0 + xt;
            const wreal dtt = dh / P.cp / onex;
            const wreal dq = Lt.qs.v + dh / P.xlv * xt / onex - Lt.qv.v;
            const wreal rhot = bv(q, I_RHO, kt), dzt = bv(q, I_DZ, kt);
            const wreal den = rhot * dzt, r = tht / tt;
            const wreal ath = mp * r * dtt / den, aqv = mp * dq / den;
            amp += Gt * r * dtt / den + Gq * dq / den;
            const wreal ar = Gt * mp * dtt / den, adtt = Gt * mp * r / den, adq = Gq * mp / den;
            const wreal aden = -(Gt * ath + Gq * aqv) / den;
            Ath[kt] += ar / tt;
            At[kt] -= ar * r / tt;
            Arho[kt] += aden * dzt;
            Adz[kt] += aden * rhot;
            Aqs[kt] += adq;
            Aqv[kt] -= adq;
            const wreal adh = adq * xt / (P.xlv * onex) + adtt / (P.cp * onex);
            Ax[kt] += adq * dh / (P.xlv * onex * onex) - adtt * dh / (P.cp * onex * onex);
            Ah += adh;
            Ahs[kt] -= adh;
        }
        // the lift's transpose
        wreal aqp = 0;
        for (int k = NZ - 1; k > ki; --k) {
            if (!((satm >> k) & 1ull)) continue;
            const Lev L = lev<false>(q, k);
            const wreal dh = L0.h.v - L.hs.v, xk = L.x.v, onex = (wreal)1.0 + xk;
            const wreal ac = cond[k];
            amp += ac * qm[k];
            const wreal aqsp = aqp - ac * mp;
            aqp = ac * mp;
            Aqs[k] += aqsp;
            const wreal adh = aqsp * xk / (P.xlv * onex);
            Ax[k] += aqsp * dh / (P.xlv * onex * onex);
            Ah += adh;
            Ahs[k] -= adh;
        }
        Aqv[ki] += aqp;
        Arho[ki] += amp * (wreal)ALPHA * bv(q, I_DZ, ki);
        Adz[ki] += amp * (wreal)ALPHA * bv(q, I_RHO, ki);
    }
    // the sums over origins; then thread k chains its level's quantities
    // (h at its own origin, hs, x, qs) to the inputs, once per column
    const int k = ki;
    reduce_store(sh, Ath, a_th, C, c, live);
    reduce_store(sh, Arho, a_rho, C, c, live);
    reduce_store(sh, Adz, a_dz, C, c, live);
    const wreal st = reduce_sum(sh, At), sqv = reduce_sum(sh, Aqv), sqs = reduce_sum(sh, Aqs);
    const wreal shs = reduce_sum(sh, Ahs), sx = reduce_sum(sh, Ax);
    if (live) {
        const wreal tk = bv(q, I_T, k), pk = bv(q, I_P, k);
        const wreal es = q.ls[LS_ES * NZ + k];
        const wreal pme = pk - es;
        const wreal xk = q.ls[LS_X * NZ + k];
        const wreal hh = Ah + shs;
        wreal atk = st + P.cp * hh;
        const wreal aqvk = sqv + P.xlv * Ah;
        wreal aqs = sqs + P.xlv * shs;
        aqs += P.xlv2 / (P.cprv * tk * tk) * sx;
        atk -= (wreal)2.0 * xk / tk * sx;
        const wreal aes = P.ep2 * pk / (pme * pme) * aqs;
        const wreal tm3 = tk - P.svp3;
        atk += es * (P.svp2 * (P.svpt0 - P.svp3)) / (tm3 * tm3) * aes;
        const size_t o = (size_t)k * C + c;
        a_t[o] = atk;
        a_p[o] = -P.ep2 * es / (pme * pme) * aqs;
        a_z[o] = P.g * hh;
        a_qv[o] = bv(q, I_QV, k) < (wreal)QV_FLOOR ? (wreal)0 : aqvk;
    }
}
