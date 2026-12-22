// E3SM v3.2.0's atmosphere-ocean flux on the coupler's flux grid:
// seq_flux_atmocn_mct (driver-mct/main/seq_flux_mct.F90:1333-1727) over
// shr_flux_atmOcn (share/util/shr_flux_mod.F90:144-703: the E3SMv1 scheme,
// ocn_surface_flux_scheme = 0, and COARE, 1, with cor30a, psiuo and psit_30,
// 2576-2880), shr_flux_atmOcn_UA (704-1169, 2: psi_ua, qsat_ua, rough_ua),
// shr_flux_atmOcn_diurnal (1305-2117, flux_diurnal: cuberoot) and
// shr_flux_update_stress (2498-2554), with seq_flux_init_mct's mask
// (217-500). real(r8); every operation an explicit
// round-to-nearest intrinsic, in the Fortran's order (gfortran -O0
// -ffp-contract=off).
//
// libm: exp and log are glibc's (glibc_exp, glibc_log), x**0.5 is pow
// (glibc_pow), x**2 x*x, x**3 and x**4 libgcc's __powidf2, x*(x*x) and
// (x*x)*(x*x) (the call gfortran -O0 makes). Constant expressions gfortran
// folds (log(10/1e-4), (-zetam)**(1/3), the diurnal's pexp and swpen) arrive
// folded in the constants array. psimhu calls glibc's binary64 atan on every iteration, which is not
// correctly rounded and is LGPL: the flux compiles only behind
// WOOF_GLIBC239_TRIG64, with g239::g239_atan the opt-in transcription
// (word-exact) or, in corrected mode without it, cr_trig64_g239.cuh's
// correctly rounded wcr_atan (flux_atmocn_e3sm.py refuses exact mode
// without the opt-in). log(zref/ztref) is folded by
// gfortran and arrives as an argument, folded on the host.
//
// max_first(a, b) and min_first(a, b) keep a unless b is strictly greater
// (smaller), so on a NaN or a +0/-0 tie they give a; SIGN(a, b) is
// copysign(a, b). Which operand gfortran 16 -O0 gives there depends on the
// call (maxsd/minsd return their source operand): in shr_flux_atmOcn's
// compiled code MAX(minwind, vmag) gives vmag, MIN(abs(hol), 10.0) gives
// 10.0, MAX(1.0 + ..., 1.e-3) gives 1.e-3, and the other calls give what the
// order written here gives. Exact mode (F_EXACT) swaps those three calls to
// match; otherwise they keep the order they had.
//
// Attribute vectors are MCT's rAttr(nflds, lsize): field k of point n at
// av[n * nflds + k]. One thread per point.

typedef double r8;
#define A(a,b) __dadd_rn((a),(b))
#define S(a,b) __dsub_rn((a),(b))
#define M(a,b) __dmul_rn((a),(b))
#define D(a,b) __ddiv_rn((a),(b))

// seq_flux_init_mct: mask = 0 where the domain's mask rounds to 0 (< 0.5) or
// ofrac + ifrac <= 0, else 1
extern "C" __global__ void flux_init_mask(
    int* __restrict__ mask, const r8* __restrict__ dom, int ndom, int kmask, const r8* __restrict__ fr, int nfr,
    int ko, int ki, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int m = 1;
    if (dom[(size_t)i * ndom + kmask] < 0.5) m = 0;
    if (A(fr[(size_t)i * nfr + ko], fr[(size_t)i * nfr + ki]) <= 0.0) m = 0;
    mask[i] = m;
}

// everything below calls (or serves what calls) glibc's double atan: opt-in only
#ifdef WOOF_GLIBC239_TRIG64

__device__ __forceinline__ r8 max_first(r8 a, r8 b) {
    return __longlong_as_double(b > a ? __double_as_longlong(b) : __double_as_longlong(a));
}
__device__ __forceinline__ r8 min_first(r8 a, r8 b) {
    return __longlong_as_double(b < a ? __double_as_longlong(b) : __double_as_longlong(a));
}

// shr_flux_mod's parameters
#define ZREF 10.0
#define ZTREF 2.0
#define DTAUMIN 0.01
#define ALPHA 1.4
#define MAXSCL 2.0
#define TD0 (-10.0)
#define SPVAL 1.0e30

// the flags
#define F_DEAD 1
#define F_IMPLICIT 2
#define F_GUST 4
#define F_COLDAIR 8
#define F_EXACT 128

// the constants array: shr_flux_mod's loc_* (as shr_flux_adjust_constants
// leaves them), log(zref/ztref) folded, seq_flux_atmocn_minwind and
// flux_con_tol, in this order
// flux_con_tol, in this order; then the schemes': shr_const_rgas and _tkfrz,
// and what gfortran folds (flux_atmocn_e3sm.py's folded())
enum { C_ZVIR, C_CPDAIR, C_CPVIR, C_KARMAN, C_G, C_LATVAP, C_STEBOL, C_AL2, C_MINWIND, C_TOL,
       C_RGAS, C_TKFRZ, C_LOG1E5, C_ATAN1X2, C_SQRT3, C_PSIC0, C_NZETAM13, C_NZETATM13, C_PEXP, C_SWPEN,
       C_OCNSAL, NC };

// the fields read, as their columns in a2x / o2x (-1: not read)
enum { I_Z, I_U, I_V, I_WSRESP, I_TAU_EST, I_UGUST, I_PTEM, I_SHUM, I_DENS, I_TBOT, I_PSLV, I_LWDN, I_RAINC,
       I_RAINL, I_SNOWC, I_SNOWL, NA2X };
enum { O_T, O_U, O_V, O_FSWPEN, O_S, NO2X };
// the diurnal cycle's state, as its columns in xao (and the state row)
enum { D_WARM, D_SALT, D_SPEED, D_REGIME, D_TSKIN, D_TSKIN_DAY, D_TSKIN_NIGHT, D_CSKIN, D_CSKIN_NIGHT, D_TBULK,
       D_WARMMAX, D_WINDMAX, D_QSOLAVG, D_WINDAVG, D_WARMMAXINC, D_WINDMAXINC, D_QSOLINC, D_WINDINC, D_NINC, ND };
// the fields written, as their columns in xao
enum { X_SEN, X_LAT, X_TAUX, X_TAUY, X_EVAP, X_TREF, X_QREF, X_USTAR, X_RE, X_SSQ, X_LWUP, X_DUU10N,
       X_U10, X_U10G, X_FSWPEN, NXOUT };
// the scratch row per point: the outputs of shr_flux_atmOcn, then fswpen
enum { W_SEN, W_LAT, W_TAUX, W_TAUY, W_EVAP, W_TREF, W_QREF, W_USTAR, W_RE, W_SSQ, W_LWUP, W_DUU10N,
       W_U10RES, W_FSWPEN, NW };

// statement functions
__device__ __forceinline__ r8 qsat(r8 tk) { return D(640380.0, glibc_exp(D(5107.4, tk))); }
__device__ __forceinline__ r8 cdn(r8 umps) {
    return A(A(D(0.0027, umps), 0.000142), M(0.0000764, umps));
}
__device__ __forceinline__ r8 psimhu(r8 xd) {
    return A(S(glibc_log(D(M(A(1.0, M(xd, A(2.0, xd))), A(1.0, M(xd, xd))), 8.0)),
               M(2.0, g239::g239_atan(xd))), 1.571);
}
__device__ __forceinline__ r8 psixhu(r8 xd) { return M(2.0, glibc_log(D(A(1.0, M(xd, xd)), 2.0))); }
// x**4: libgcc's __powidf2 (y = 1; x = x*x; x = x*x; y = y*x)
__device__ __forceinline__ r8 pow4(r8 x) { const r8 x2 = M(x, x); return M(1.0, M(x2, x2)); }

// shr_flux_update_stress
__device__ __forceinline__ void update_stress(r8 wind0, r8 wsresp, r8 tau_est, r8* tau, r8* prev_tau,
                                              r8* tau_diff, r8* prev_tau_diff, r8* wind_adj)
{
    const r8 wsresp_applied = M(0.5, wsresp);
    if (M(S(*tau, tau_est), wsresp_applied) > M(0.99, wind0))
        *tau = A(tau_est, D(M(0.99, wind0), wsresp_applied));
    *prev_tau_diff = *tau_diff;
    *tau_diff = S(*tau, *prev_tau);
    const r8 tau_diff_fac = M(*tau_diff, *prev_tau_diff) < 0.0 ? 0.6 : 0.95;
    if (fabs(*tau_diff) > fabs(M(tau_diff_fac, *prev_tau_diff))) {
        *tau_diff = copysign(M(tau_diff_fac, *prev_tau_diff), *tau_diff);
        *tau = A(*prev_tau, *tau_diff);
    }
    *prev_tau = *tau;
    *wind_adj = S(wind0, M(S(*tau, tau_est), wsresp_applied));
}

// the wind the iteration sees after a stress update (gustiness, then the minimum)
__device__ __forceinline__ r8 gusted(r8 v, r8 ugust, int flags, r8 minwind) {
    if (flags & F_GUST) v = sqrt(A(M(v, v), M(ugust, ugust)));
    return (flags & F_EXACT) ? max_first(v, minwind) : max_first(minwind, v);
}

// a point as seq_flux_atmocn_mct gathers it
struct Point {
    r8 zbot, ubot, vbot, wsresp, tau_est, ugust, thbot, qbot, rbot, tbot, pslv, ts, us, vs, fswpen, lwdn, prec, ocnsal;
};

// seq_flux_atmocn_mct's gather (or the dead models' constants) and emask:
// returns emask, or -1 where the flux grid's mask drops the point (live models)
__device__ int gather(Point* p, int i, int* __restrict__ mask, const r8* __restrict__ a2x, int na,
                      const int* __restrict__ ka, const r8* __restrict__ o2x, int no, const int* __restrict__ ko,
                      int flags)
{
    int emask = mask[i];
    p->wsresp = 0.0; p->tau_est = 0.0; p->ugust = 0.0;
    if (flags & F_DEAD) {
        mask[i] = 1;
        p->ts = 290.0; p->us = 0.0; p->vs = 0.0; p->zbot = 55.0; p->ubot = 0.0; p->vbot = 2.0;
        p->thbot = 301.0; p->qbot = 1.e-2; p->rbot = 1.0; p->tbot = 300.0; p->pslv = 101300.0;
        p->lwdn = 0.0; p->prec = 0.0; p->fswpen = 0.0; p->ocnsal = 0.0;
        return emask;
    }
    if (!mask[i]) return -1;
    const r8* a = a2x + (size_t)i * na;
    const r8* o = o2x + (size_t)i * no;
    p->zbot = a[ka[I_Z]]; p->ubot = a[ka[I_U]]; p->vbot = a[ka[I_V]];
    if (flags & F_IMPLICIT) { p->wsresp = a[ka[I_WSRESP]]; p->tau_est = a[ka[I_TAU_EST]]; }
    if (flags & F_GUST) p->ugust = a[ka[I_UGUST]];
    p->thbot = a[ka[I_PTEM]]; p->qbot = a[ka[I_SHUM]]; p->rbot = a[ka[I_DENS]]; p->tbot = a[ka[I_TBOT]];
    p->pslv = a[ka[I_PSLV]];
    p->ts = o[ko[O_T]]; p->us = o[ko[O_U]]; p->vs = o[ko[O_V]];
    // dens(n) < 1.0e-12: a default-real literal, float32(1e-12) widened
    if (p->rbot < (r8)1.0e-12f || p->ts < 1.0) emask = 0;
    p->lwdn = a[ka[I_LWDN]];
    p->prec = A(A(A(a[ka[I_RAINC]], a[ka[I_RAINL]]), a[ka[I_SNOWC]]), a[ka[I_SNOWL]]);
    p->fswpen = o[ko[O_FSWPEN]];
    p->ocnsal = o[ko[O_S]];
    return emask;
}

// seq_flux_atmocn_mct up to the write: gather (or the dead models'
// constants), emask, shr_flux_atmOcn. work[n * NW + w]; noiter[i] = 1 where
// a point did no iteration (shr_flux_atmOcn stops)
extern "C" __global__ void flux_atmocn(
    r8* __restrict__ work, int* __restrict__ noiter, int* __restrict__ mask,
    const r8* __restrict__ a2x, int na, const int* __restrict__ ka,
    const r8* __restrict__ o2x, int no, const int* __restrict__ ko,
    const r8* __restrict__ cst, int max_iter, int flags, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    struct { r8 zvir, cpdair, cpvir, karman, g, latvap, stebol, al2, minwind, tol; int max_iter; } c = {
        cst[C_ZVIR], cst[C_CPDAIR], cst[C_CPVIR], cst[C_KARMAN], cst[C_G], cst[C_LATVAP], cst[C_STEBOL],
        cst[C_AL2], cst[C_MINWIND], cst[C_TOL], max_iter};
    Point p;
    const int emask = gather(&p, i, mask, a2x, na, ka, o2x, no, ko, flags);
    noiter[i] = 0;
    if (emask < 0) return;
    const r8 zbot = p.zbot, ubot = p.ubot, vbot = p.vbot, wsresp = p.wsresp, tau_est = p.tau_est, ugust = p.ugust;
    const r8 thbot = p.thbot, qbot = p.qbot, rbot = p.rbot, tbot = p.tbot, ts = p.ts, us = p.us, vs = p.vs;
    r8* w = work + (size_t)i * NW;
    w[W_FSWPEN] = p.fswpen;
    if (!emask) {
        for (int k = 0; k < W_FSWPEN; ++k) w[k] = SPVAL;
        return;
    }
    // shr_flux_atmOcn, ocn_surface_flux_scheme = 0, no wave coupling
    const r8 tdiff = S(tbot, ts);
    const r8 wind0 = max_first(sqrt(A(M(S(ubot, us), S(ubot, us)), M(S(vbot, vs), S(vbot, vs)))), 0.01);
    r8 vmag = gusted(wind0, ugust, flags, c.minwind);
    if ((flags & F_COLDAIR) && tdiff < TD0) {
        const r8 vscl = min_first(A(1.0, M(ALPHA, D(glibc_pow(fabs(S(tdiff, TD0)), 0.5), fabs(vmag)))), MAXSCL);
        vmag = M(vmag, vscl);
    }
    const r8 ssq = D(M(0.98, qsat(ts)), rbot);
    const r8 delt = S(thbot, ts);
    const r8 delq = S(qbot, ssq);
    const r8 alz = glibc_log(D(zbot, ZREF));
    const r8 cp = M(c.cpdair, A(1.0, M(c.cpvir, ssq)));
    r8 stable = A(0.5, copysign(0.5, delt));
    r8 rdn = sqrt(cdn(vmag));
    r8 rhn = A(M(S(1.0, stable), 0.0327), M(stable, 0.018));
    r8 ren = 0.0346;
    r8 ustar = M(rdn, vmag);
    r8 tstar = M(rhn, delt);
    r8 qstar = M(ren, delq);
    r8 ustar_prev = M(ustar, 2.0);
    r8 prev_tau = 0.0, prev_tau_diff = 0.0, tau = 0.0;
    if (flags & F_IMPLICIT) prev_tau = tau_est;
    r8 tau_diff = 1.e100;
    r8 wind_adj = wind0;
    if (flags & F_IMPLICIT) {
        tau = M(M(M(rbot, ustar), rdn), wind_adj);
        update_stress(wind0, wsresp, tau_est, &tau, &prev_tau, &tau_diff, &prev_tau_diff, &wind_adj);
        vmag = gusted(wind_adj, ugust, flags, c.minwind);
    } else {
        tau_diff = 0.0;
    }
    r8 hol = SPVAL, psixh = SPVAL, rd = 0.0, rh = SPVAL, re = 0.0, u10n = SPVAL;
    int iter = 0;
    while ((fabs(D(S(ustar, ustar_prev), ustar)) > c.tol || fabs(tau_diff) > DTAUMIN) && iter < c.max_iter) {
        iter = iter + 1;
        ustar_prev = ustar;
        hol = D(M(M(M(c.karman, c.g), zbot), A(D(tstar, thbot), D(qstar, A(D(1.0, c.zvir), qbot)))),
                M(ustar, ustar));
        const r8 ahol = fabs(hol);
        hol = copysign((flags & F_EXACT) ? min_first(10.0, ahol) : min_first(ahol, 10.0), hol);
        stable = A(0.5, copysign(0.5, hol));
        const r8 xsq = max_first(sqrt(fabs(S(1.0, M(16.0, hol)))), 1.0);
        const r8 xqq = sqrt(xsq);
        const r8 psimh = A(M(M(-5.0, hol), stable), M(S(1.0, stable), psimhu(xqq)));
        psixh = A(M(M(-5.0, hol), stable), M(S(1.0, stable), psixhu(xqq)));
        const r8 den = A(1.0, M(D(rdn, c.karman), S(alz, psimh)));
        rd = D(rdn, (flags & F_EXACT) ? max_first(1.e-3, den) : max_first(den, 1.e-3));
        u10n = D(M(vmag, rd), rdn);
        rdn = sqrt(cdn(u10n));
        ren = 0.0346;
        rhn = A(M(S(1.0, stable), 0.0327), M(stable, 0.018));
        const r8 den10 = A(1.0, M(D(rdn, c.karman), S(alz, psimh)));
        rd = D(rdn, (flags & F_EXACT) ? max_first(1.e-3, den10) : max_first(den10, 1.e-3));
        rh = D(rhn, A(1.0, M(D(rhn, c.karman), S(alz, psixh))));
        re = D(ren, A(1.0, M(D(ren, c.karman), S(alz, psixh))));
        ustar = M(rd, vmag);
        tstar = M(rh, delt);
        qstar = M(re, delq);
        if (flags & F_IMPLICIT) {
            tau = M(M(M(rbot, ustar), rd), wind_adj);
            update_stress(wind0, wsresp, tau_est, &tau, &prev_tau, &tau_diff, &prev_tau_diff, &wind_adj);
            vmag = gusted(wind_adj, ugust, flags, c.minwind);
        }
    }
    if (iter < 1) {
        noiter[i] = 1;
        return;
    }
    tau = M(M(rbot, ustar), ustar);
    w[W_TAUX] = M(D(M(tau, S(ubot, us)), vmag), D(wind_adj, wind0));
    w[W_TAUY] = M(D(M(tau, S(vbot, vs)), vmag), D(wind_adj, wind0));
    w[W_SEN] = D(M(M(cp, tau), tstar), ustar);
    w[W_LAT] = D(M(M(c.latvap, tau), qstar), ustar);
    w[W_LWUP] = -M(c.stebol, pow4(ts));
    w[W_EVAP] = D(w[W_LAT], c.latvap);
    hol = D(M(hol, ZTREF), zbot);
    const r8 xsq = max_first(1.0, sqrt(fabs(S(1.0, M(16.0, hol)))));
    const r8 xqq = sqrt(xsq);
    const r8 psix2 = A(M(M(-5.0, hol), stable), M(S(1.0, stable), psixhu(xqq)));
    r8 fac = M(D(rh, c.karman), A(S(A(alz, c.al2), psixh), psix2));
    w[W_TREF] = S(S(thbot, M(delt, fac)), M(0.01, ZTREF));
    fac = M(D(re, c.karman), A(S(A(alz, c.al2), psixh), psix2));
    w[W_QREF] = S(qbot, M(delq, fac));
    w[W_DUU10N] = M(u10n, u10n);
    w[W_U10RES] = D(M(u10n, wind_adj), vmag);
    w[W_USTAR] = ustar;
    w[W_RE] = re;
    w[W_SSQ] = ssq;
}

// The new schemes' MAX and MIN, as gfortran 16 -O0 compiles them (measured):
// MAX(a, b) = a > b ? a : b and MIN(a, b) = a < b ? a : b, so a tie (+0, -0)
// or a NaN gives the second argument; a constant (a literal or a parameter)
// goes first wherever the Fortran writes it, so there the other operand wins.
// (The E3SMv1 kernel takes its own calls' order in exact mode only: above.)
__device__ __forceinline__ r8 gmax(r8 a, r8 b) {
    return __longlong_as_double(a > b ? __double_as_longlong(a) : __double_as_longlong(b));
}
__device__ __forceinline__ r8 gmin(r8 a, r8 b) {
    return __longlong_as_double(a < b ? __double_as_longlong(a) : __double_as_longlong(b));
}

// ---------------------------------------------------------------- COARE v3.0 (cor30a)
// The folded constants the schemes read
struct Folded { r8 rgas, tkfrz, log1e5, atan1x2, sqrt3, psic0, nzetam13, nzetatm13, pexp, swpen, ocnsal; };
__device__ __forceinline__ Folded folded(const r8* __restrict__ cst) {
    Folded f = {cst[C_RGAS], cst[C_TKFRZ], cst[C_LOG1E5], cst[C_ATAN1X2], cst[C_SQRT3], cst[C_PSIC0],
                cst[C_NZETAM13], cst[C_NZETATM13], cst[C_PEXP], cst[C_SWPEN], cst[C_OCNSAL]};
    return f;
}
__device__ __forceinline__ r8 pow3(r8 x) { return M(x, M(x, x)); }

// psiuo and psit_30's strong-instability part (Fairall et al. 1996)
__device__ __forceinline__ r8 psic_30(r8 x, const Folded& f) {
    return A(S(M(1.5, glibc_log(D(A(A(1.0, x), M(x, x)), 3.0))),
               M(f.sqrt3, g239::g239_atan(D(A(1.0, M(2.0, x)), f.sqrt3)))), f.psic0);
}
__device__ r8 psiuo(r8 zet, const Folded& f) {
    if (zet > 0.0) {
        const r8 c = gmin(50.0, M(0.35, zet));
        return -A(A(glibc_pow(A(1.0, M(1.0, zet)), 1.0), D(M(0.667, S(zet, 14.28)), glibc_exp(c))), 8.525);
    }
    r8 x = glibc_pow(S(1.0, M(15.0, zet)), 0.25);
    const r8 psik = A(S(A(M(2.0, glibc_log(D(A(1.0, x), 2.0))), glibc_log(D(A(1.0, M(x, x)), 2.0))),
                        M(2.0, g239::g239_atan(x))), f.atan1x2);
    x = glibc_pow(S(1.0, M(10.15, zet)), 0.3333);
    const r8 psic = psic_30(x, f);
    const r8 fz = D(M(zet, zet), A(1.0, M(zet, zet)));
    return A(M(S(1.0, fz), psik), M(fz, psic));
}
__device__ r8 psit_30(r8 zet, const Folded& f) {
    if (zet > 0.0) {
        const r8 c = gmin(50.0, M(0.35, zet));
        return -A(A(glibc_pow(A(1.0, M(0.66666666666666663, zet)), 1.5), D(M(0.667, S(zet, 14.28)), glibc_exp(c))), 8.525);
    }
    r8 x = glibc_pow(S(1.0, M(15.0, zet)), 0.5);
    const r8 psik = M(2.0, glibc_log(D(A(1.0, x), 2.0)));
    x = glibc_pow(S(1.0, M(34.15, zet)), 0.3333);
    const r8 psic = psic_30(x, f);
    const r8 fz = D(M(zet, zet), A(1.0, M(zet, zet)));
    return A(M(S(1.0, fz), psik), M(fz, psic));
}

struct Coare { r8 tau, hsb, hlb, L, usr, tsr, qsr, Cd, Ch, Ce, trf, qrf, urf, vrf; };

// cor30a with the stress parameters present (the implicit stress; E3SM's
// explicit call passes an absent optional's element, refused), no waves
__device__ Coare cor30a(r8 ua, r8 va, r8 ta, r8 Q, r8 rb, r8 us, r8 vs, r8 ts, r8 qs, r8 zi, r8 zu, r8 zt, r8 zru,
                        r8 zrq, r8 zrt, r8 wsresp, r8 tau_est, const Folded& f, r8 grav, r8 cpa, r8 latvap)
{
    Coare o;
    const r8 zq = zt;
    const r8 Beta = 1.2, von = 0.4, Rgas = f.rgas;
    const r8 Le = S(latvap, M(.00237e6, S(ts, 273.16)));
    const r8 rhoa = rb;
    const r8 t = S(ta, 273.16);
    const r8 visa = M(1.326e-5, S(A(A(1.0, M(6.542e-3, t)), M(M(8.301e-6, t), t)), M(M(M(4.84e-9, t), t), t)));
    r8 du = sqrt(A(M(S(ua, us), S(ua, us)), M(S(va, vs), S(va, vs))));
    const r8 dt = S(S(ts, ta), M(.0098, zt));
    const r8 dq = S(qs, Q);
    const int jcool = 0;
    const r8 dter = 0.3;
    const r8 wetc = D(M(M(0.622, Le), qs), M(Rgas, M(ts, ts)));
    const r8 dqer = M(wetc, dter);
    r8 ug = 0.5;
    r8 ut = sqrt(A(M(du, du), M(ug, ug)));
    const r8 wind0 = du;
    const r8 u10 = D(M(ut, f.log1e5), glibc_log(D(zu, 1.0e-4)));
    r8 usr = M(.035, u10);
    const r8 zo10 = A(D(M(M(0.011, usr), usr), grav), D(M(0.11, visa), usr));
    const r8 Cd10 = D(von, glibc_log(D(10.0, zo10)));
    const r8 cd10 = M(Cd10, Cd10);
    const r8 Ch10 = 0.00115;
    const r8 Ct10 = D(Ch10, sqrt(cd10));
    const r8 zot10 = D(10.0, glibc_exp(D(von, Ct10)));
    const r8 cdr = D(von, glibc_log(D(zu, zo10)));
    const r8 Cd = M(cdr, cdr);
    const r8 Ct = D(von, glibc_log(D(zt, zot10)));
    const r8 CC = D(M(von, Ct), Cd);
    const r8 dtc = S(dt, M(dter, (r8)jcool));
    const r8 dqc = S(dq, M(dqer, (r8)jcool));
    const r8 Ribu = -D(M(D(M(grav, zu), ta), A(dtc, M(M(.61, ta), dq))), M(ut, ut));
    r8 zetu;
    if (Ribu < 0.0)
        zetu = D(M(CC, Ribu), S(1.0, M(D(M(M(.004, pow3(Beta)), zi), zu), Ribu)));
    else
        zetu = M(M(CC, Ribu), A(1.0, D(M(3.0, Ribu), CC)));
    const r8 L10 = D(zu, zetu);
    const int nits = zetu > 50.0 ? 1 : 3;
    usr = D(M(ut, von), S(glibc_log(D(zu, zo10)), psiuo(D(zu, L10), f)));
    r8 tsr = D(M(dtc, von), S(glibc_log(D(zt, zot10)), psit_30(D(zt, L10), f)));
    r8 qsr = D(M(dqc, von), S(glibc_log(D(zq, zot10)), psit_30(D(zq, L10), f)));
    r8 charn = 0.011;
    if (ut > 10.0) charn = A(0.011, M(D(S(ut, 10.0), 8.0), 0.0069999999999999993));
    if (ut > 18.0) charn = 0.018;
    r8 prev_tau = tau_est, tau_diff = 1.e100, prev_tau_diff = 0.0;
    r8 tau = M(M(M(rhoa, usr), usr), D(du, ut));
    update_stress(wind0, wsresp, tau_est, &tau, &prev_tau, &tau_diff, &prev_tau_diff, &du);
    r8 zo = 0.0, L = 0.0, zoq = 0.0, zot = 0.0;
    for (int it = 1; it <= nits; ++it) {
        const r8 zet = -D(D(M(D(M(M(von, grav), zu), ta), A(M(tsr, A(1.0, M(0.61, Q))), M(M(.61, ta), qsr))),
                            M(usr, usr)), A(1.0, M(0.61, Q)));
        zo = A(D(M(M(charn, usr), usr), grav), D(M(0.11, visa), usr));
        L = D(zu, zet);
        const r8 rr = D(M(zo, usr), visa);
        zoq = gmin(1.15e-4, D(5.5e-5, glibc_pow(rr, .6)));
        zot = zoq;
        usr = D(M(ut, von), S(glibc_log(D(zu, zo)), psiuo(D(zu, L), f)));
        tsr = D(M(dtc, von), S(glibc_log(D(zt, zot)), psit_30(D(zt, L), f)));
        qsr = D(M(dqc, von), S(glibc_log(D(zq, zoq)), psit_30(D(zq, L), f)));
        tau = M(M(M(rhoa, usr), usr), D(du, ut));
        update_stress(wind0, wsresp, tau_est, &tau, &prev_tau, &tau_diff, &prev_tau_diff, &du);
        const r8 Bf = -M(M(D(grav, ta), usr), A(tsr, M(M(.61, ta), qsr)));
        if (Bf > 0.0)
            ug = M(Beta, glibc_pow(M(Bf, zi), .333));
        else
            ug = .2;
        ut = sqrt(A(M(du, du), M(ug, ug)));
    }
    o.tau = D(M(M(M(rhoa, usr), usr), du), ut);
    o.hsb = -M(M(M(rhoa, cpa), usr), tsr);
    o.hlb = -M(M(M(rhoa, Le), usr), qsr);
    o.Cd = D(D(D(o.tau, rhoa), ut), gmax(.1, du));
    if (tsr != 0.0)
        o.Ch = D(M(D(usr, ut), tsr), dtc);
    else
        o.Ch = D(M(D(usr, ut), von), S(glibc_log(D(zt, zot)), psit_30(D(zt, L), f)));
    if (qsr != 0.0)
        o.Ce = D(M(D(usr, ut), qsr), dqc);
    else
        o.Ce = D(M(D(usr, ut), von), S(glibc_log(D(zq, zoq)), psit_30(D(zq, L), f)));
    const r8 lu = S(glibc_log(D(zu, zo)), psiuo(D(zu, L), f));
    o.urf = A(us, D(M(S(ua, us), S(glibc_log(D(zru, zo)), psiuo(D(zru, L), f))), lu));
    o.vrf = A(vs, D(M(S(va, vs), S(glibc_log(D(zru, zo)), psiuo(D(zru, L), f))), S(glibc_log(D(zu, zo)),
                                                                                         psiuo(D(zu, L), f))));
    o.qrf = S(qs, D(M(dq, S(glibc_log(D(zrq, zoq)), psit_30(D(zrq, L), f))),
                    S(glibc_log(D(zq, zoq)), psit_30(D(zq, L), f))));
    r8 trf = S(ts, D(M(dt, S(glibc_log(D(zrt, zot)), psit_30(D(zrt, L), f))),
                     S(glibc_log(D(zt, zot)), psit_30(D(zt, L), f))));
    o.trf = A(trf, M(.0098, zrt));
    o.L = L; o.usr = usr; o.tsr = tsr; o.qsr = qsr;
    return o;
}

// shr_flux_atmOcn's COARE branch (ocn_surface_flux_scheme = 1) with the
// implicit stress: the outputs into work as flux_atmocn writes them
extern "C" __global__ void flux_atmocn_coare(
    r8* __restrict__ work, int* __restrict__ mask,
    const r8* __restrict__ a2x, int na, const int* __restrict__ ka,
    const r8* __restrict__ o2x, int no, const int* __restrict__ ko,
    const r8* __restrict__ cst, int flags, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const Folded f = folded(cst);
    Point p;
    const int emask = gather(&p, i, mask, a2x, na, ka, o2x, no, ko, flags);
    if (emask < 0) return;
    r8* w = work + (size_t)i * NW;
    w[W_FSWPEN] = p.fswpen;
    if (!emask) {
        for (int k = 0; k < W_FSWPEN; ++k) w[k] = SPVAL;
        return;
    }
    const r8 wind0 = gmax(0.01, sqrt(A(M(S(p.ubot, p.us), S(p.ubot, p.us)), M(S(p.vbot, p.vs), S(p.vbot, p.vs)))));
    // vmag (and the cold-air scaling of it) reaches only the explicit stress
    const r8 ssq = D(M(0.98, qsat(p.ts)), p.rbot);
    const Coare o = cor30a(p.ubot, p.vbot, p.tbot, p.qbot, p.rbot, p.us, p.vs, p.ts, ssq, 700.0, p.zbot, p.zbot,
                           ZREF, ZTREF, ZTREF, p.wsresp, p.tau_est, f, cst[C_G], cst[C_CPDAIR], cst[C_LATVAP]);
    const r8 re = sqrt(o.Ce);
    w[W_TAUX] = D(M(o.tau, S(p.ubot, p.us)), wind0);
    w[W_TAUY] = D(M(o.tau, S(p.vbot, p.vs)), wind0);
    w[W_SEN] = o.hsb;
    w[W_LAT] = o.hlb;
    w[W_LWUP] = -M(cst[C_STEBOL], pow4(p.ts));
    w[W_EVAP] = D(w[W_LAT], cst[C_LATVAP]);
    w[W_TREF] = o.trf;
    w[W_QREF] = o.qrf;
    w[W_DUU10N] = A(M(o.urf, o.urf), M(o.vrf, o.vrf));
    w[W_U10RES] = sqrt(w[W_DUU10N]);
    w[W_USTAR] = o.usr;
    w[W_RE] = re;
    w[W_SSQ] = ssq;
}

// ---------------------------------------------------------------- UA (shr_flux_atmOcn_UA)
#define ZETAM (-1.574)
#define ZETAT (-0.465)
#define UMIN 0.1
#define BETA_UA 1.0
#define ZPBL_UA 1000.0
#define ONETHIRD 0.33333333333333331

__device__ r8 psi_ua(int k, r8 zeta, const Folded& f) {
    const r8 chik = glibc_pow(S(1.0, M(16.0, zeta)), 0.25);
    if (k == 1)
        return A(S(A(M(2.0, glibc_log(M(A(1.0, chik), 0.5))), glibc_log(M(A(1.0, M(chik, chik)), 0.5))),
                   M(2.0, g239::g239_atan(chik))), f.atan1x2);
    return M(2.0, glibc_log(M(A(1.0, M(chik, chik)), 0.5)));
}
__device__ __forceinline__ r8 qsat_ua(r8 t, r8 p, r8 eps, r8 tkfrz) {
    const r8 esat = M(M(A(1.0007, M(0.00000346, D(p, 100.0))), 6.1121),
                      glibc_exp(D(M(17.502, S(t, tkfrz)), A(240.97, S(t, tkfrz)))));
    return D(M(eps, esat), S(D(p, 100.0), M(S(1.0, eps), esat)));
}

// shr_flux_atmOcn_UA, the explicit stress (with the implicit one it reads its
// vscl unset: refused)
extern "C" __global__ void flux_atmocn_ua(
    r8* __restrict__ work, int* __restrict__ mask,
    const r8* __restrict__ a2x, int na, const int* __restrict__ ka,
    const r8* __restrict__ o2x, int no, const int* __restrict__ ko,
    const r8* __restrict__ cst, int flags, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const Folded f = folded(cst);
    const r8 zvir = cst[C_ZVIR], cpdair = cst[C_CPDAIR], cpvir = cst[C_CPVIR], karman = cst[C_KARMAN], g = cst[C_G];
    Point p;
    const int emask = gather(&p, i, mask, a2x, na, ka, o2x, no, ko, flags);
    if (emask < 0) return;
    r8* w = work + (size_t)i * NW;
    w[W_FSWPEN] = p.fswpen;
    if (!emask) {
        for (int k = 0; k < W_U10RES; ++k) w[k] = SPVAL;
        w[W_U10RES] = sqrt(SPVAL);
        return;
    }
    const r8 zbot = p.zbot, ubot = p.ubot, vbot = p.vbot, thbot = p.thbot, qbot = p.qbot, rbot = p.rbot;
    const r8 ts = p.ts, us = p.us, vs = p.vs;
    const r8 eps = D(1.0, A(1.0, zvir));
    const r8 tdiff = S(p.tbot, ts);
    const r8 vmag_abs = sqrt(A(M(ubot, ubot), M(vbot, vbot)));
    r8 vmag_rel = sqrt(A(M(S(ubot, us), S(ubot, us)), M(S(vbot, vs), S(vbot, vs))));
    if ((flags & F_COLDAIR) && tdiff < TD0) {
        const r8 vscl = gmin(MAXSCL, A(1.0, M(ALPHA, D(glibc_pow(fabs(S(tdiff, TD0)), 0.5), fabs(vmag_rel)))));
        vmag_rel = M(vmag_rel, vscl);
    }
    const r8 delth = S(thbot, ts);
    const r8 thv = M(thbot, A(1.0, M(0.61, qbot)));
    const r8 ssq = M(0.98, qsat_ua(ts, p.pslv, eps, f.tkfrz));
    const r8 delq = S(qbot, ssq);
    const r8 delthv = A(M(delth, A(1.0, M(0.61, qbot))), M(M(0.61, thbot), delq));
    const r8 xlv = M(1.0e+6, S(2.501, M(0.00237, S(ts, f.tkfrz))));
    const r8 t = S(p.tbot, f.tkfrz);
    const r8 visa = M(1.326e-5, S(A(A(1.0, M(6.542e-3, t)), M(M(8.301e-6, t), t)), M(M(M(4.84e-9, t), t), t)));
    const r8 cp = M(cpdair, A(1.0, M(cpvir, ssq)));
    r8 ustar = 0.06, wstar = 0.5, vmag, zo = 0.0, zot, zoq;
    if (delthv < 0.0)
        vmag = sqrt(A(M(vmag_rel, vmag_rel), M(M(M(BETA_UA, BETA_UA), wstar), wstar)));
    else
        vmag = gmax(UMIN, vmag_rel);
    for (int it = 1; it <= 5; ++it) {
        zo = A(D(M(M(0.013, ustar), ustar), g), D(M(0.11, visa), ustar));
        ustar = D(M(karman, vmag), glibc_log(D(zbot, zo)));
    }
    const r8 rb = D(M(M(g, zbot), delthv), M(M(thv, vmag), vmag));
    r8 zeta;
    if (rb >= 0.0)
        zeta = D(M(rb, glibc_log(D(zbot, zo))), S(1.0, M(5.0, gmin(0.19, rb))));
    else
        zeta = M(rb, glibc_log(D(zbot, zo)));
    r8 obu = D(zbot, zeta);
    obu = copysign(gmax(D(zbot, 10.0), fabs(obu)), obu);
    r8 tstar = 0.0, qstar = 0.0, re = 0.0;
    for (int it = 1; it <= 10; ++it) {
        // rough_ua
        zo = A(D(M(M(0.013, ustar), ustar), g), D(M(0.11, visa), ustar));
        const r8 re_rough = D(M(ustar, zo), visa);
        const r8 xq = S(M(2.67, glibc_pow(re_rough, 0.25)), 2.57);
        zoq = D(zo, glibc_exp(xq));
        zot = D(zo, glibc_exp(xq));
        zeta = D(zbot, obu);
        if (zeta < ZETAM)
            ustar = D(M(karman, vmag), A(A(S(glibc_log(D(M(ZETAM, obu), zo)), psi_ua(1, ZETAM, f)),
                                           psi_ua(1, D(zo, obu), f)),
                                         M(1.14, S(glibc_pow(-zeta, ONETHIRD), f.nzetam13))));
        else if (zeta < 0.0)
            ustar = D(M(karman, vmag), A(S(glibc_log(D(zbot, zo)), psi_ua(1, zeta, f)), psi_ua(1, D(zo, obu), f)));
        else if (zeta <= 1.0)
            ustar = D(M(karman, vmag), S(A(glibc_log(D(zbot, zo)), M(5.0, zeta)), D(M(5.0, zo), obu)));
        else
            ustar = D(M(karman, vmag), A(S(A(glibc_log(D(obu, zo)), 5.0), D(M(5.0, zo), obu)),
                                         S(A(M(5.0, glibc_log(zeta)), zeta), 1.0)));
        if (zeta < ZETAT)
            tstar = D(M(karman, delth), A(A(S(glibc_log(D(M(ZETAT, obu), zot)), psi_ua(2, ZETAT, f)),
                                            psi_ua(2, D(zot, obu), f)),
                                          M(0.8, S(f.nzetatm13, glibc_pow(-zeta, -ONETHIRD)))));
        else if (zeta < 0.0)
            tstar = D(M(karman, delth), A(S(glibc_log(D(zbot, zot)), psi_ua(2, zeta, f)), psi_ua(2, D(zot, obu), f)));
        else if (zeta <= 1.0)
            tstar = D(M(karman, delth), S(A(glibc_log(D(zbot, zot)), M(5.0, zeta)), D(M(5.0, zot), obu)));
        else
            tstar = D(M(karman, delth), A(S(A(glibc_log(D(obu, zot)), 5.0), D(M(5.0, zot), obu)),
                                          S(A(M(5.0, glibc_log(zeta)), zeta), 1.0)));
        if (zeta < ZETAT)
            re = D(karman, A(A(S(glibc_log(D(M(ZETAT, obu), zoq)), psi_ua(2, ZETAT, f)), psi_ua(2, D(zoq, obu), f)),
                             M(0.8, S(f.nzetatm13, glibc_pow(-zeta, -ONETHIRD)))));
        else if (zeta < 0.0)
            re = D(karman, A(S(glibc_log(D(zbot, zoq)), psi_ua(2, zeta, f)), psi_ua(2, D(zoq, obu), f)));
        else if (zeta <= 1.0)
            re = D(karman, S(A(glibc_log(D(zbot, zoq)), M(5.0, zeta)), D(M(5.0, zoq), obu)));
        else
            re = D(karman, A(S(A(glibc_log(D(obu, zoq)), 5.0), D(M(5.0, zoq), obu)),
                             S(A(M(5.0, glibc_log(zeta)), zeta), 1.0)));
        qstar = M(re, delq);
        const r8 thvstar = A(M(tstar, A(1.0, M(0.61, qbot))), M(M(0.61, thbot), qstar));
        obu = D(M(M(ustar, ustar), thv), M(M(karman, g), thvstar));
        obu = copysign(gmax(D(zbot, 10.0), fabs(obu)), obu);
        if (delthv < 0.0) {
            wstar = M(BETA_UA, glibc_pow(-D(M(M(M(g, ustar), thvstar), ZPBL_UA), thv), ONETHIRD));
            vmag = sqrt(A(M(vmag_rel, vmag_rel), M(wstar, wstar)));
        } else {
            vmag = gmax(UMIN, vmag_rel);
        }
    }
    const r8 tau = M(M(rbot, ustar), ustar);
    w[W_TAUX] = D(M(tau, S(ubot, us)), gmax(UMIN, vmag_rel));
    w[W_TAUY] = D(M(tau, S(vbot, vs)), gmax(UMIN, vmag_rel));
    w[W_SEN] = M(M(M(cp, rbot), tstar), ustar);
    w[W_LAT] = M(M(M(xlv, rbot), qstar), ustar);
    w[W_LWUP] = -M(cst[C_STEBOL], pow4(ts));
    w[W_EVAP] = D(w[W_LAT], xlv);
    zeta = D(zbot, obu);
    r8 u10, tref, qref;
    if (zeta < ZETAT) {
        if (zeta < ZETAM)
            u10 = A(vmag_abs, M(M(D(ustar, karman), 1.14),
                                S(glibc_pow(-D(ZREF, obu), ONETHIRD), glibc_pow(-zeta, ONETHIRD))));
        else
            u10 = A(vmag_abs, M(D(ustar, karman), S(glibc_log(D(ZREF, zbot)),
                                                    S(psi_ua(1, D(ZREF, obu), f), psi_ua(1, zeta, f)))));
        tref = A(thbot, M(M(D(tstar, karman), 0.8),
                          S(glibc_pow(-zeta, -ONETHIRD), glibc_pow(-D(ZTREF, obu), -ONETHIRD))));
        qref = A(qbot, M(M(D(qstar, karman), 0.8),
                         S(glibc_pow(-zeta, -ONETHIRD), glibc_pow(-D(ZTREF, obu), -ONETHIRD))));
    } else if (zeta < 0.0) {
        u10 = A(vmag_abs, M(D(ustar, karman), S(glibc_log(D(ZREF, zbot)),
                                                S(psi_ua(1, D(ZREF, obu), f), psi_ua(1, zeta, f)))));
        tref = A(thbot, M(D(tstar, karman), S(glibc_log(D(ZTREF, zbot)),
                                              S(psi_ua(2, D(ZTREF, obu), f), psi_ua(2, zeta, f)))));
        qref = A(qbot, M(D(qstar, karman), S(glibc_log(D(ZTREF, zbot)),
                                             S(psi_ua(2, D(ZTREF, obu), f), psi_ua(2, zeta, f)))));
    } else if (zeta <= 1.0) {
        u10 = A(vmag_abs, M(D(ustar, karman), S(A(glibc_log(D(ZREF, zbot)), D(50.0, obu)), M(5.0, zeta))));
        tref = A(thbot, M(D(tstar, karman), S(A(glibc_log(D(ZTREF, zbot)), D(10.0, obu)), M(5.0, zeta))));
        qref = A(qbot, M(D(qstar, karman), S(A(glibc_log(D(ZTREF, zbot)), D(10.0, obu)), M(5.0, zeta))));
    } else {
        u10 = A(vmag_abs, M(D(ustar, karman), S(A(M(5.0, glibc_log(D(ZREF, zbot))), D(ZREF, obu)), zeta)));
        tref = A(thbot, M(D(tstar, karman), S(A(M(5.0, glibc_log(D(ZTREF, zbot))), D(ZTREF, obu)), zeta)));
        qref = A(qbot, M(D(qstar, karman), S(A(M(5.0, glibc_log(D(ZTREF, zbot))), D(ZTREF, obu)), zeta)));
    }
    w[W_TREF] = S(tref, 0.0196);
    w[W_QREF] = qref;
    w[W_DUU10N] = M(u10, u10);
    w[W_U10RES] = sqrt(w[W_DUU10N]);
    w[W_USTAR] = ustar;
    w[W_RE] = re;
    w[W_SSQ] = ssq;
}

// ---------------------------------------------------------------- the diurnal cycle (shr_flux_atmOcn_diurnal)
#define LAMBDAC 6.0
#define PWR 0.2
#define RIZERO 1.0
#define NUZERO 40.0e-4
#define PRANDTL 1.0
#define KAPPA0 0.2e-4
#define AMP 1.0
#define RICR 0.30
#define TINY 1.0e-12
#define ZSRFLYR 3.0
#define HOLMAX 10.0
// the diurnal flags
#define F_COLD_START 16
#define F_NOT_PROGNOSTIC 32
#define F_FIRST_CALL 64

__device__ __forceinline__ r8 molvisc(r8 tk) { return M(1.623e-6, glibc_exp(D(M(-1.0, S(tk, 273.15)), 45.2))); }
__device__ __forceinline__ r8 molpr(r8 tk) { return M(11.64, glibc_exp(D(M(-1.0, S(tk, 273.15)), 40.7))); }
__device__ __forceinline__ r8 cuberoot(r8 a) { return copysign(glibc_pow(fabs(a), ONETHIRD), a); }

// shr_flux_atmOcn_diurnal over seq_flux_atmocn_mct's gather: the outputs into
// work, the state (read from xao, or a cold start's) into dstate; noiter[i] =
// 1 where a point did no iteration, 2 where the scheme is neither 0 nor 1
// (E3SM stops at the first). scheme 0 runs the explicit stress only (with
// the implicit one it reads vscl unset), COARE the implicit one only.
extern "C" __global__ void flux_atmocn_diurnal(
    r8* __restrict__ work, r8* __restrict__ dstate, int* __restrict__ noiter, int* __restrict__ mask,
    const r8* __restrict__ a2x, int na, const int* __restrict__ ka,
    const r8* __restrict__ o2x, int no, const int* __restrict__ ko,
    const r8* __restrict__ xao, int nx, const int* __restrict__ kout, const int* __restrict__ kdiurnal, int ksw_dn,
    int ksw_up, const r8* __restrict__ lons, const r8* __restrict__ cst, int max_iter, int flags, int scheme, int secs, int dt,
    int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const Folded f = folded(cst);
    const r8 zvir = cst[C_ZVIR], cpdair = cst[C_CPDAIR], cpvir = cst[C_CPVIR], karman = cst[C_KARMAN], g = cst[C_G];
    const r8 latvap = cst[C_LATVAP], stebol = cst[C_STEBOL], al2 = cst[C_AL2], minwind = cst[C_MINWIND];
    const r8 tol = cst[C_TOL];
    noiter[i] = 0;
    Point p;
    const int emask = gather(&p, i, mask, a2x, na, ka, o2x, no, ko, flags);
    if (emask < 0) return;
    // the state as seq_flux_atmocn_mct reads it (0 with dead models), then a cold start's
    r8 st[ND], swdn = 0.0, swup = 0.0;
    for (int d = 0; d < ND; ++d) st[d] = 0.0;
    if (!(flags & F_DEAD)) {
        const r8* x = xao + (size_t)i * nx;
        for (int d = 0; d < ND; ++d) st[d] = x[kdiurnal[d]];
        swdn = x[ksw_dn];
        swup = x[ksw_up];
    }
    r8 swpen = p.fswpen, ocnsal = p.ocnsal;
    if (flags & F_NOT_PROGNOSTIC) { swpen = f.swpen; ocnsal = f.ocnsal; }
    if (flags & F_COLD_START) {
        st[D_WARM] = 0.0; st[D_SALT] = 0.0; st[D_SPEED] = 0.0; st[D_REGIME] = 0.0;
        st[D_QSOLAVG] = 0.0; st[D_WINDAVG] = 0.0; st[D_WARMMAX] = 0.0; st[D_WINDMAX] = 0.0;
        st[D_WARMMAXINC] = 0.0; st[D_WINDMAXINC] = 0.0; st[D_QSOLINC] = 0.0; st[D_WINDINC] = 0.0;
        st[D_NINC] = 0.0;
        st[D_TSKIN_DAY] = p.ts; st[D_TSKIN_NIGHT] = p.ts; st[D_CSKIN_NIGHT] = 0.0;
    }
    r8* w = work + (size_t)i * NW;
    r8* so = dstate + (size_t)i * ND;
    w[W_FSWPEN] = swpen;
    if (!emask) {
        // nothing written: the module's arrays, 0 on the first call, then what
        // the last call wrote into xao (XAO_OUT's first fields are W_*'s order)
        if (flags & F_FIRST_CALL)
            for (int k = 0; k < W_U10RES; ++k) w[k] = 0.0;
        else
            for (int k = 0; k < W_U10RES; ++k) w[k] = xao[(size_t)i * nx + kout[k]];
        w[W_U10RES] = sqrt(w[W_DUU10N]);
        for (int d = 0; d < ND; ++d) so[d] = st[d];
        return;
    }
    const r8 zbot = p.zbot, ubot = p.ubot, vbot = p.vbot, thbot = p.thbot, qbot = p.qbot, rbot = p.rbot;
    const r8 ts = p.ts, us = p.us, vs = p.vs;
    const r8 tdiff = S(p.tbot, ts);
    const r8 wind0 = gmax(0.01, sqrt(A(M(S(ubot, us), S(ubot, us)), M(S(vbot, vs), S(vbot, vs)))));
    r8 vmag = gmax(minwind, wind0);
    if ((flags & F_COLDAIR) && tdiff < TD0) {
        const r8 vscl = gmin(MAXSCL, A(1.0, M(ALPHA, D(glibc_pow(fabs(S(tdiff, TD0)), 0.5), fabs(vmag)))));
        vmag = M(vmag, vscl);
    }
    const r8 alz = glibc_log(D(zbot, ZREF));
    r8 hol = 0.0, psimh = 0.0, psixh = 0.0;
    r8 rdn = sqrt(cdn(vmag));
    r8 tbulk = A(ts, st[D_WARM]);
    r8 tskin = tbulk;
    const r8 qsol = A(swdn, swup);
    const r8 sss = A(M(1000.0, ocnsal), st[D_SALT]);
    r8 lambdav = LAMBDAC;
    const r8 alphat = M(0.000297, A(A(1.0, M(0.0256, S(ts, 298.15))), M(0.003, S(sss, 35.0))));
    const r8 betas = M(0.000756, S(1.0, M(0.0016, S(ts, 298.15))));
    const r8 rhocn = M(1023.342, A(S(1.0, M(0.000297, S(ts, 298.15))), M(0.000756, S(sss, 35.0))));
    const r8 rcpocn = M(M(rhocn, 3990.0), S(1.0, M(0.0012, S(sss, 35.0))));
    const r8 spd0 = M(PWR, gmax(TINY, st[D_SPEED]));
    r8 rid = D(M(M(M(g, S(M(alphat, st[D_WARM]), M(betas, st[D_SALT]))), PWR), ZSRFLYR), M(spd0, spd0));
    r8 ribulk = 0.0;
    const int lonsecs = __double2int_ru(M(D(lons[i], 360.0), 86400.0));
    const int lsecs = (secs + lonsecs) % 86400;
    const bool lmidnight = lsecs >= 0 && lsecs < dt;
    const bool ltwopm = lsecs >= 48600 && lsecs < 48600 + dt;
    const bool ltwoam = lsecs >= 5400 && lsecs < 5400 + dt;
    const bool lfullday = lsecs > 86400 - dt && lsecs <= 86400;
    int nsum = __double2int_rz(round(st[D_NINC]));
    if (lmidnight) {
        st[D_REGIME] = 1.0;
        st[D_WARM] = 0.0;
        st[D_SALT] = 0.0;
        st[D_SPEED] = 0.0;
    }
    r8 ssq = D(M(0.98, qsat(tbulk)), rbot);
    r8 delt = S(thbot, tbulk);
    r8 delq = S(qbot, ssq);
    const r8 cp = M(cpdair, A(1.0, M(cpvir, ssq)));
    r8 stable = 0.0, rd = 0.0, u10n = 0.0, rhn, ren, rh = SPVAL, re = 0.0, ustar, tstar, qstar, tau = 0.0;
    r8 sen = 0.0, lat = 0.0;
    Coare o;
    if (scheme == 0) {
        stable = A(0.5, copysign(0.5, delt));
        rd = D(rdn, A(1.0, M(D(rdn, karman), S(alz, psimh))));
        u10n = D(M(vmag, rd), rdn);
        rdn = sqrt(cdn(u10n));
        rhn = A(M(S(1.0, stable), 0.0327), M(stable, 0.018));
        ren = 0.0346;
        ustar = M(rdn, vmag);
        tstar = M(rhn, delt);
        qstar = M(ren, delq);
    } else if (scheme == 1) {
        o = cor30a(ubot, vbot, p.tbot, qbot, rbot, us, vs, tbulk, ssq, 700.0, zbot, zbot, ZREF, ZTREF, ZTREF,
                   p.wsresp, p.tau_est, f, g, cpdair, latvap);
        tau = o.tau; ustar = o.usr; tstar = o.tsr; qstar = o.qsr;
        rh = sqrt(o.Ch);
        re = sqrt(o.Ce);
    } else {
        noiter[i] = 2;
        return;
    }
    r8 ustar_prev = M(ustar, 2.0);
    int iter = 0;
    r8 dtiter = SPVAL, dsiter = SPVAL, dviter = SPVAL, cskin = st[D_CSKIN];
    // tau_diff is 0 here: the implicit stress is refused with scheme 0, and COARE sets it 0
    while (fabs(D(S(ustar, ustar_prev), ustar)) > tol && iter <= max_iter) {
        iter = iter + 1;
        ustar_prev = ustar;
        r8 smult = 0.0, sfact = 0.0, kdiff = 0.0, kvisc = 0.0;
        const r8 ustarw = M(ustar, sqrt(gmax(TINY, D(rbot, rhocn))));
        const r8 qnsol = A(S(p.lwdn, M(stebol, pow4(tskin))), M(M(rbot, ustar), A(M(cp, tstar), M(latvap, qstar))));
        const r8 hd = D(A(qnsol, M(qsol, S(1.0, swpen))), rcpocn);
        const r8 fd = D(M(A(p.prec, M(M(rbot, ustar), qstar)), sss), rhocn);
        const r8 dcool = D(M(lambdav, molvisc(tbulk)), ustarw);
        // 6.6e-5 and 8.0e-4: default-real literals, float32 widened
        const r8 qdel = A(qnsol, M(qsol, S(A(0.137, M(11.0, dcool)),
                                           M(D((r8)6.6e-5f, dcool), S(1.0, glibc_exp(D(M(-1.0, dcool), (r8)8.0e-4f)))))));
        lambdav = 6.5;
        cskin = gmin(0.0, D(D(M(M(lambdav, molpr(tbulk)), qdel), ustarw), rcpocn));
        const r8 dol = D(M(M(M(ZSRFLYR, karman), g), A(M(alphat, hd), M(betas, fd))), pow3(ustarw));
        rid = gmax(0.0, rid);
        smult = D(M((r8)dt, A(PWR, 1.0)), M(ZSRFLYR, PWR));
        sfact = D(M((r8)dt, A(PWR, 1.0)), M(ZSRFLYR, ZSRFLYR));
        r8 fofri = D(1.0, A(1.0, M(AMP, glibc_pow(D(rid, RIZERO), f.pexp))));
        if (dol > 0.0 && qsol > 0.0) {
            // (doL <= lambdaL = 0 cannot hold here: E3SM's regime 2 is unreachable)
            fofri = D(1.0, A(1.0, M(AMP, glibc_pow(D(rid, RIZERO), f.pexp))));
            st[D_REGIME] = 3.0;
            kdiff = A(KAPPA0, M(NUZERO, fofri));
            kvisc = A(M(PRANDTL, KAPPA0), M(NUZERO, fofri));
        } else {
            if (st[D_REGIME] == 1.0) {
                smult = 0.0;
            } else if (ribulk > RICR) {
                st[D_REGIME] = 3.0;
                kdiff = A(KAPPA0, M(NUZERO, fofri));
                kvisc = A(M(PRANDTL, KAPPA0), M(NUZERO, fofri));
            } else {
                st[D_REGIME] = 4.0;
                kdiff = M(M(M(karman, ustarw), ZSRFLYR), cuberoot(S(1.0, M(7.0, dol))));
                kvisc = kdiff;
            }
        }
        dtiter = D(A(st[D_WARM], M(smult, hd)), A(1.0, M(sfact, kdiff)));
        dsiter = D(S(st[D_SALT], M(smult, fd)), A(1.0, M(sfact, kdiff)));
        dviter = D(A(st[D_SPEED], M(M(smult, ustarw), ustarw)), A(1.0, M(sfact, kvisc)));
        dtiter = gmax(0.0, dtiter);
        dviter = gmax(0.0, dviter);
        const r8 spd = M(PWR, gmax(TINY, dviter));
        rid = D(M(M(M(g, S(M(alphat, dtiter), M(betas, dsiter))), PWR), ZSRFLYR), M(spd, spd));
        ribulk = 0.0;
        tbulk = A(ts, dtiter);
        tskin = A(tbulk, cskin);
        ssq = D(M(0.98, qsat(tbulk)), rbot);
        delt = S(thbot, tbulk);
        delq = S(qbot, ssq);
        if (scheme == 0) {
            hol = D(M(M(M(karman, g), zbot), A(D(tstar, thbot), D(qstar, A(D(1.0, zvir), qbot)))), M(ustar, ustar));
            hol = copysign(gmin(HOLMAX, fabs(hol)), hol);
            stable = A(0.5, copysign(0.5, hol));
            const r8 xsq = gmax(1.0, sqrt(fabs(S(1.0, M(16.0, hol)))));
            const r8 xqq = sqrt(xsq);
            psimh = A(M(M(-5.0, hol), stable), M(S(1.0, stable), psimhu(xqq)));
            psixh = A(M(M(-5.0, hol), stable), M(S(1.0, stable), psixhu(xqq)));
            rd = D(rdn, A(1.0, M(D(rdn, karman), S(alz, psimh))));
            u10n = D(M(vmag, rd), rdn);
            rdn = sqrt(cdn(u10n));
            rhn = A(M(S(1.0, stable), 0.0327), M(stable, 0.018));
            ren = 0.0346;
            rd = D(rdn, A(1.0, M(D(rdn, karman), S(alz, psimh))));
            rh = D(rhn, A(1.0, M(D(rhn, karman), S(alz, psixh))));
            re = D(ren, A(1.0, M(D(ren, karman), S(alz, psixh))));
            ustar = M(rd, vmag);
            tstar = M(rh, delt);
            qstar = M(re, delq);
            tau = M(M(rbot, ustar), ustar);
            sen = D(M(M(cp, tau), tstar), ustar);
            lat = D(M(M(latvap, tau), qstar), ustar);
        } else {
            o = cor30a(ubot, vbot, p.tbot, qbot, rbot, us, vs, tbulk, ssq, 700.0, zbot, zbot, ZREF, ZTREF, ZTREF,
                       p.wsresp, p.tau_est, f, g, cpdair, latvap);
            tau = o.tau; ustar = o.usr; tstar = o.tsr; qstar = o.qsr;
            rh = sqrt(o.Ch);
            re = sqrt(o.Ce);
            sen = o.hsb;
            lat = o.hlb;
        }
    }
    if (iter < 1) {
        noiter[i] = 1;
        return;
    }
    if (flags & F_IMPLICIT) {
        w[W_TAUX] = D(M(tau, S(ubot, us)), wind0);
        w[W_TAUY] = D(M(tau, S(vbot, vs)), wind0);
    } else {
        w[W_TAUX] = D(M(tau, S(ubot, us)), vmag);
        w[W_TAUY] = D(M(tau, S(vbot, vs)), vmag);
    }
    w[W_SEN] = sen;
    w[W_LAT] = lat;
    w[W_LWUP] = -M(stebol, pow4(tskin));
    w[W_EVAP] = D(lat, latvap);
    if (scheme == 0) {
        hol = D(M(hol, ZTREF), zbot);
        const r8 xsq = gmax(1.0, sqrt(fabs(S(1.0, M(16.0, hol)))));
        const r8 xqq = sqrt(xsq);
        const r8 psix2 = A(M(M(-5.0, hol), stable), M(S(1.0, stable), psixhu(xqq)));
        r8 fac = M(D(rh, karman), A(S(A(alz, al2), psixh), psix2));
        w[W_TREF] = S(S(thbot, M(delt, fac)), M(0.01, ZTREF));
        fac = M(D(re, karman), A(S(A(alz, al2), psixh), psix2));
        w[W_QREF] = S(qbot, M(delq, fac));
        w[W_DUU10N] = M(u10n, u10n);
    } else {
        w[W_TREF] = o.trf;
        w[W_QREF] = o.qrf;
        w[W_DUU10N] = A(M(o.urf, o.urf), M(o.vrf, o.vrf));
        u10n = sqrt(w[W_DUU10N]);
    }
    w[W_U10RES] = sqrt(w[W_DUU10N]);
    w[W_USTAR] = ustar;
    w[W_RE] = re;
    w[W_SSQ] = ssq;
    st[D_WARM] = dtiter;
    st[D_SALT] = dsiter;
    st[D_SPEED] = dviter;
    st[D_TBULK] = tbulk;
    st[D_TSKIN] = tskin;
    st[D_CSKIN] = cskin;
    if (ltwopm) {
        st[D_TSKIN_DAY] = tskin;
        st[D_WARMMAX] = gmax(0.0, dtiter);
    }
    if (ltwoam) {
        st[D_TSKIN_NIGHT] = tskin;
        st[D_CSKIN_NIGHT] = cskin;
    }
    if (lmidnight && lfullday) {
        st[D_QSOLAVG] = D(st[D_QSOLINC], __int2double_rn(nsum + 1));
        st[D_WINDAVG] = D(st[D_WINDINC], __int2double_rn(nsum + 1));
        st[D_WINDMAX] = gmax(u10n, st[D_WINDMAXINC]);
        nsum = 0;
        st[D_QSOLINC] = qsol;
        st[D_WINDINC] = u10n;
        st[D_WINDMAXINC] = 0.0;
    } else if (lmidnight) {
        nsum = 0;
        st[D_QSOLINC] = qsol;
        st[D_WINDINC] = u10n;
        st[D_WINDMAXINC] = 0.0;
    } else {
        nsum = nsum + 1;
        st[D_WINDMAXINC] = gmax(u10n, st[D_WINDMAXINC]);
        st[D_QSOLINC] = A(st[D_QSOLINC], qsol);
        st[D_WINDINC] = A(st[D_WINDINC], u10n);
    }
    st[D_NINC] = __int2double_rn(nsum);
    for (int d = 0; d < ND; ++d) so[d] = st[d];
}

// seq_flux_atmocn_mct's write into xao where mask /= 0; the dead models'
// diurnal fields are 0 (otherwise they are written back as read), and with
// the diurnal cycle they are its state (dstate[n * ND + d])
extern "C" __global__ void flux_atmocn_write(
    r8* __restrict__ xao, int nx, const int* __restrict__ kx, const int* __restrict__ kdiurnal, int ndiurnal,
    const r8* __restrict__ work, const int* __restrict__ mask, int dead, const r8* __restrict__ dstate,
    int diurnal, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || !mask[i]) return;
    r8* x = xao + (size_t)i * nx;
    const r8* w = work + (size_t)i * NW;
    x[kx[X_SEN]] = w[W_SEN];
    x[kx[X_LAT]] = w[W_LAT];
    x[kx[X_TAUX]] = w[W_TAUX];
    x[kx[X_TAUY]] = w[W_TAUY];
    x[kx[X_EVAP]] = w[W_EVAP];
    x[kx[X_TREF]] = w[W_TREF];
    x[kx[X_QREF]] = w[W_QREF];
    x[kx[X_USTAR]] = w[W_USTAR];
    x[kx[X_RE]] = w[W_RE];
    x[kx[X_SSQ]] = w[W_SSQ];
    x[kx[X_LWUP]] = w[W_LWUP];
    x[kx[X_DUU10N]] = w[W_DUU10N];
    x[kx[X_U10]] = w[W_U10RES];
    x[kx[X_U10G]] = sqrt(w[W_DUU10N]);
    if (diurnal)
        for (int k = 0; k < ndiurnal; ++k) x[kdiurnal[k]] = dstate[(size_t)i * ND + k];
    else if (dead)
        for (int k = 0; k < ndiurnal; ++k) x[kdiurnal[k]] = 0.0;
    x[kx[X_FSWPEN]] = w[W_FSWPEN];
}

#endif  // WOOF_GLIBC239_TRIG64
