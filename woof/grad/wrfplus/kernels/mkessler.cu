// WRFPLUS's modified Kessler TL/AD fused (4D-Var L0, the fused route of
// woof/grad/wrfplus/_fused.py): MKESSLER, G_MKESSLER and A_MKESSLER
// (wrftladj/module_mp_mkessler*.F) as woof/grad/wrfplus/mkessler.py's
// tape route records them, one thread per column.
//
// mk_fwd: the base state (nl) and its TL (tl) of SMALLSTEP, the column's
// own nfall RFALL_D substeps, AUTOCA_D and SATADJ_D.  mk_ad: the adjoint,
// written (not added) into every input's adjoint.  The AD replays the
// sedimentation from checkpoints: q at every K-th substep (K =
// ceil(nfall / MK_NCK)), each segment's states recomputed into a buffer
// of MK_SEG levels-columns (or, for a segment longer than MK_SEG, each
// state recomputed from its checkpoint).
//
// Every branch follows the base state, and the two quirks of the routine
// are kept as mkessler.py documents them: rdzk is the last column's 1/dz
// for every column (passed in, computed by the caller), and AUTOCA's
// no-cloud-left branch moves no rain.  Words: the tape route's operation
// order, statement by statement (--fmad=false); sums of the linear terms
// keep the tape's term order, so the words differ from it in the last
// bits only.
//
// Layout: (k, col) C order, col over the driver's columns; rdzk (nz);
// rain (col).  MK_NZMAX bounds nz (the caller refuses larger).

#ifndef WRFPLUS_REAL
#define WRFPLUS_REAL double
#endif

// WRFPLUS_TL 0 builds the base-only forward (model.step_base): every
// perturbation store is skipped; the base words are unchanged.
#ifndef WRFPLUS_TL
#define WRFPLUS_TL 1
#endif

#ifndef MK_NZMAX
#define MK_NZMAX 64
#endif
#define MK_NCK 8
#define MK_SEG 8

typedef WRFPLUS_REAL wreal;

// The routine's scalars: Python doubles, combined in double where the tape
// combines them as Python scalars, then rounded to wreal.
struct MKc {
    wreal dt, rhowat;
    wreal c3dt, c1dt;          // C3*dt, C1*dt
    wreal f5, xlvcp, svp1k, svp2, svp3, svpt0, ep2, mep2, kes;
};

#define MK_C1 0.001
#define MK_C2 0.001
#define MK_C3 2.2
#define MK_C4 0.875
#define MK_MAX_CR 0.75
#define MK_QRRC 1.0e-5

static __device__ __forceinline__ MKc mk_consts(double dt, double rhowater, double xlv,
                                                double cp, double ep2, double svp1,
                                                double svp2, double svp3, double svpt0)
{
    MKc c;
    c.dt = (wreal)dt;
    c.rhowat = (wreal)rhowater;
    c.c3dt = (wreal)(MK_C3 * dt);
    c.c1dt = (wreal)(MK_C1 * dt);
    c.f5 = (wreal)(svp2 * (svpt0 - svp3) * xlv / cp);
    c.xlvcp = (wreal)(xlv / cp);
    c.svp1k = (wreal)(1000.0 * svp1);
    c.svp2 = (wreal)svp2;
    c.svp3 = (wreal)svp3;
    c.svpt0 = (wreal)svpt0;
    c.ep2 = (wreal)ep2;
    c.mep2 = (wreal)(-ep2);
    c.kes = (wreal)(svp2 * (svpt0 - svp3));
    return c;
}

// ------------------------------------------------------------ fall speed

struct Fall {
    wreal vt;
    wreal a;     // d vt / d qrr
    wreal hv;    // d vt / d arg1
};

// RFALL_D's fall speed at one level (q clipped); the coefficients when
// coef (mkessler._fall_speed).
static __device__ __forceinline__ Fall mk_fall(wreal q, wreal rho, wreal rho1, bool coef)
{
    Fall f;
    const wreal qrr = q * (wreal)0.001 * rho;
    const wreal arg1 = rho1 / rho;
    const wreal vtden = sqrt(arg1);
    const bool sel = qrr / ((wreal)0.001 * rho) >= (wreal)1e-5;
    const wreal qs = sel ? qrr : (wreal)1;
    f.vt = sel ? (wreal)36.34 * pow(qs, (wreal)0.1364) * vtden : (wreal)0;
    f.a = f.hv = (wreal)0;
    if (coef && sel) {
        f.a = (wreal)36.34 * ((wreal)0.1364 * pow(qs, (wreal)(-0.8636))) * vtden;
        const wreal b = (wreal)36.34 * pow(qs, (wreal)0.1364);
        f.hv = b / ((wreal)2.0 * vtden);
    }
    return f;
}

// SMALLSTEP: the column's nfall (before any clip), as a real.
static __device__ __forceinline__ wreal mk_nfall(const wreal* qr, const wreal* rh,
                                                 const wreal* dz8w, int nz, int ncol,
                                                 int col, wreal dt)
{
    const wreal rho1 = rh[0];
    wreal crmax = (wreal)0;
    bool first = true;
    for (int k = 0; k < nz - 1; ++k) {
        const wreal r = rh[k];
        const wreal q = qr[(size_t)k * ncol + col];
        const wreal qrr = q * (wreal)0.001 * r;
        const wreal vtden = sqrt(rho1 / r);
        const bool sel = qrr / ((wreal)0.001 * r) >= (wreal)1e-5;
        const wreal qs = sel ? qrr : (wreal)1;
        const wreal vt = sel ? (wreal)36.34 * pow(qs, (wreal)0.1364) * vtden : (wreal)0;
        const wreal rdzw = (wreal)1.0 / dz8w[(size_t)k * ncol + col];
        const wreal cr = vt * dt * rdzw;
        if (first || cr > crmax) crmax = cr;
        first = false;
    }
    crmax = crmax > (wreal)0 ? crmax : (wreal)0;
    return floor((wreal)0.5 + crmax / (wreal)MK_MAX_CR + (wreal)0.5);
}

// ------------------------------------------------- one RFALL_D substep

// q (and qd, when TL) in place; the substep's surface rain into rain
// (raind).  vt/vtd are scratch of nz.
template <bool TL>
static __device__ __forceinline__ void mk_rfall(wreal* q, wreal* qd, const wreal* rh,
                                                const wreal* rhd, const wreal* rdzk,
                                                wreal dtfall, wreal rhowat, int nz,
                                                wreal* vt, wreal* vtd, wreal* rain,
                                                wreal* raind)
{
    const wreal rho1 = rh[0];
    const wreal rho1d = TL ? rhd[0] : (wreal)0;
    for (int k = 0; k < nz; ++k) {
        if (q[k] < (wreal)0) {
            q[k] = (wreal)0;
            if (TL) qd[k] = (wreal)0 * qd[k];
        }
        const Fall f = mk_fall(q[k], rh[k], rho1, TL);
        vt[k] = f.vt;
        if (TL) {
            vtd[k] = f.a * ((wreal)0.001 * rh[k]) * qd[k]
                + (f.a * ((wreal)0.001 * q[k]) - f.hv * rho1 / (rh[k] * rh[k])) * rhd[k]
                + (f.hv / rh[k]) * rho1d;
        }
    }
    const wreal ppt = rho1 * q[0] * vt[0] * dtfall / rhowat;
    *rain = *rain + ppt * (wreal)1000.0;
    if (TL) {
        const wreal c = (wreal)1000.0 * dtfall / rhowat;
        const wreal r0d = c * q[0] * vt[0] * rho1d + c * rho1 * vt[0] * qd[0]
            + c * rho1 * q[0] * vtd[0];
        *raind = *raind + r0d;
    }
    const wreal fac_top = dtfall * rdzk[nz - 1];
    // ascending: level k reads the old k and k+1 and writes k only
    for (int k = 0; k < nz; ++k) {
        const wreal flux = rh[k] * q[k] * vt[k];
        wreal qn, qnd = (wreal)0;
        if (k < nz - 1) {
            const wreal flux1 = rh[k + 1] * q[k + 1] * vt[k + 1];
            const wreal fac = dtfall * rdzk[k] / rh[k];
            qn = q[k] - fac * (flux - flux1);
            if (TL) {
                const wreal fd = q[k] * vt[k] * rhd[k] + rh[k] * vt[k] * qd[k]
                    + rh[k] * q[k] * vtd[k];
                const wreal fd1 = q[k + 1] * vt[k + 1] * rhd[k + 1]
                    + rh[k + 1] * vt[k + 1] * qd[k + 1] + rh[k + 1] * q[k + 1] * vtd[k + 1];
                const wreal dflux = fd - fd1;
                const wreal facd = (-(dtfall * rdzk[k]) / (rh[k] * rh[k])) * rhd[k];
                qnd = qd[k] + (-(flux - flux1)) * facd + (-fac) * dflux;
            }
        } else {
            qn = q[k] - fac_top * q[k] * vt[k];
            if (TL) {
                qnd = ((wreal)1.0 - fac_top * vt[k]) * qd[k]
                    + (-(fac_top * q[k])) * vtd[k];
            }
        }
        if (qn < (wreal)0) {
            qn = (wreal)0;
            qnd = (wreal)0 * qnd;
        }
        q[k] = qn;
        if (TL) qd[k] = qnd;
    }
}

// The adjoint of one substep: qin the substep's input (before its first
// clip); gq the output's adjoint in, the input's out; grain the rain
// adjoint; grho accumulates.  qcl/vt scratch of nz.
static __device__ __forceinline__ void mk_rfall_ad(const wreal* qin, wreal* gq, wreal grain,
                                                   wreal* grho, const wreal* rh,
                                                   const wreal* rdzk, wreal dtfall,
                                                   wreal rhowat, int nz, wreal* qcl, wreal* vt)
{
    const wreal rho1 = rh[0];
    for (int k = 0; k < nz; ++k) {
        qcl[k] = qin[k] < (wreal)0 ? (wreal)0 : qin[k];
        vt[k] = mk_fall(qcl[k], rh[k], rho1, false).vt;
    }
    const wreal fac_top = dtfall * rdzk[nz - 1];
    const wreal c = (wreal)1000.0 * dtfall / rhowat;
    wreal grho1 = (wreal)0;
    wreal gdflux_prev = (wreal)0;    // the adjoint of level k-1's flux difference
    for (int k = 0; k < nz; ++k) {
        const wreal flux = rh[k] * qcl[k] * vt[k];
        wreal gqc = (wreal)0, gvt = (wreal)0, gflux = (wreal)0;
        if (k < nz - 1) {
            const wreal flux1 = rh[k + 1] * qcl[k + 1] * vt[k + 1];
            const wreal fac = dtfall * rdzk[k] / rh[k];
            const wreal qn = qcl[k] - fac * (flux - flux1);
            const wreal gqn = qn < (wreal)0 ? (wreal)0 : gq[k];
            gqc += gqn;
            const wreal gfac = (-(flux - flux1)) * gqn;
            grho[k] += (-(dtfall * rdzk[k]) / (rh[k] * rh[k])) * gfac;
            const wreal gdflux = (-fac) * gqn;
            gflux += gdflux;
            if (k > 0) gflux -= gdflux_prev;
            gdflux_prev = gdflux;
        } else {
            const wreal qn = qcl[k] - fac_top * qcl[k] * vt[k];
            const wreal gqn = qn < (wreal)0 ? (wreal)0 : gq[k];
            gqc += ((wreal)1.0 - fac_top * vt[k]) * gqn;
            gvt += (-(fac_top * qcl[k])) * gqn;
            if (k > 0) gflux -= gdflux_prev;
        }
        grho[k] += qcl[k] * vt[k] * gflux;
        gqc += rh[k] * vt[k] * gflux;
        gvt += rh[k] * qcl[k] * gflux;
        if (k == 0) {
            grho1 += c * qcl[0] * vt[0] * grain;
            gqc += c * rho1 * vt[0] * grain;
            gvt += c * rho1 * qcl[0] * grain;
        }
        const Fall f = mk_fall(qcl[k], rh[k], rho1, true);
        gqc += f.a * ((wreal)0.001 * rh[k]) * gvt;
        grho[k] += (f.a * ((wreal)0.001 * qcl[k]) - f.hv * rho1 / (rh[k] * rh[k])) * gvt;
        grho1 += (f.hv / rh[k]) * gvt;
        gq[k] = qin[k] < (wreal)0 ? (wreal)0 : gqc;
    }
    grho[0] += grho1;
}

// ------------------------------------------------- AUTOCA_D, SATADJ_D

struct Auto {
    wreal qc, qr;          // the outputs
    wreal mqc, mqr;        // the clips' TL coefficients
    wreal f, c_qc, c_qr;
};

static __device__ __forceinline__ Auto mk_autoca(wreal qc, wreal qr, const MKc& K, bool coef)
{
    Auto r;
    r.mqr = qr < (wreal)0 ? (wreal)0 : (wreal)1;
    r.mqc = qc < (wreal)0 ? (wreal)0 : (wreal)1;
    if (qr < (wreal)0) qr = (wreal)0;
    if (qc < (wreal)0) qc = (wreal)0;
    const bool s1 = qr >= (wreal)MK_QRRC;
    const wreal qrs = s1 ? qr : (wreal)1;
    const wreal pwr1 = pow(qrs, (wreal)MK_C4);
    const wreal den = (wreal)1.0 + K.c3dt * pwr1;
    const wreal factorn = s1 ? (wreal)1.0 / den : (wreal)1;
    wreal qrprod = qc * ((wreal)1.0 - factorn);
    const bool s2 = qc - (wreal)MK_C2 > (wreal)0;
    const wreal q2 = factorn * (wreal)MK_C1 * K.dt * (qc - (wreal)MK_C2);
    const bool cap = s2 && (q2 > qc - (wreal)MK_C2);
    const wreal qrprod2 = cap ? qc - (wreal)MK_C2 : (s2 ? q2 : (wreal)0);
    qrprod = qrprod + qrprod2;
    const bool s3 = qc - qrprod > (wreal)0;
    r.qc = s3 ? qc - qrprod : (wreal)0;
    r.qr = s3 ? qr + qrprod : qr;
    r.f = s3 ? (wreal)1 : (wreal)0;
    r.c_qc = r.c_qr = (wreal)0;
    if (coef) {
        const wreal dfac = s1 ? -(K.c3dt * ((wreal)MK_C4 * pow(qrs, (wreal)(MK_C4 - 1))))
            / (den * den) : (wreal)0;
        const wreal s2n = (s2 && !cap) ? (wreal)1 : (wreal)0;
        r.c_qc = ((wreal)1.0 - factorn) + s2n * (K.c1dt * factorn) + (cap ? (wreal)1 : (wreal)0);
        r.c_qr = -qc * dfac + s2n * (K.c1dt * (qc - (wreal)MK_C2)) * dfac;
    }
    return r;
}

struct Sat {
    wreal qv, qc, qr, tmp;                   // the outputs
    wreal mqv, mqc, mqr;                     // the clips
    wreal c_tp, c_tt;                        // tempd = c_tp piid + c_tt tmpd
    wreal ces, cqe, cqp, cwp, cwe, cdw, cdq, cdt;
    wreal cv1, cv2, cv3;                     // qv2cld
    wreal cxr, cxq, dnum, cdp, cdq2;
    wreal cr1, cr2, cr3, cr4;                // rrd
    wreal cn, cdn, crr, scap;
    wreal sem, se, sre, sp, keep;
    wreal ct1, ct2;                          // tmpd_new
};

static __device__ __forceinline__ Sat mk_satadj(wreal qv, wreal qc, wreal qr, wreal tmp,
                                                wreal p, wreal pii, wreal rho, const MKc& K,
                                                bool coef)
{
    Sat s;
    const wreal rcgs = (wreal)0.001 * rho;
    const wreal temp = pii * tmp;
    const wreal tm3 = temp - K.svp3;
    const wreal arg1 = K.svp2 * (temp - K.svpt0) / tm3;
    const wreal es = K.svp1k * exp(arg1);
    const wreal pme = p - es;
    const wreal qvs = K.ep2 * es / pme;
    s.mqr = qr < (wreal)0 ? (wreal)0 : (wreal)1;
    s.mqv = qv < (wreal)0 ? (wreal)0 : (wreal)1;
    s.mqc = qc < (wreal)0 ? (wreal)0 : (wreal)1;
    if (qr < (wreal)0) qr = (wreal)0;
    if (qv < (wreal)0) qv = (wreal)0;
    if (qc < (wreal)0) qc = (wreal)0;
    const wreal tm32 = tm3 * tm3;
    const wreal dd = (wreal)1.0 + p / pme * qvs * K.f5 / tm32;
    const wreal qv2cl = (qv - qvs) / dd;
    const bool sub = qvs > qv;
    const bool s_r = sub && (qr >= (wreal)1e-5);
    const wreal x = s_r ? rcgs * qr : (wreal)1;
    const wreal num = ((wreal)1.6 + (wreal)124.9 * pow(x, (wreal)0.2046)) * pow(x, (wreal)0.525);
    const wreal dn = (wreal)2.55e8 / (p * qvs) + (wreal)5.4e5;
    const wreal rr = (qvs - qv) / (rcgs * qvs);
    wreal rn = s_r ? K.dt * (num / dn) * rr : (wreal)0;
    const bool s_cap = sub && (rn > qr);
    if (s_cap) rn = qr;
    const bool s_em = sub && (-qv2cl - qc > (wreal)0.0);
    const wreal ernmax = s_em ? -qv2cl - qc : (wreal)0;
    const bool s_e = sub && (rn > ernmax);
    const wreal ern = s_e ? ernmax : (sub ? rn : (wreal)0);
    const bool s_p = qv2cl < -qc;
    const wreal product = s_p ? -qc : qv2cl;
    const wreal qv1 = qv - product + ern;
    const bool s_v = qv1 < (wreal)0;
    s.qv = s_v ? (wreal)0 : qv1;
    s.qc = qc + product;
    s.qr = qr - ern;
    const wreal temp_new = temp + K.xlvcp * (product - ern);
    s.tmp = temp_new / pii;
    if (!coef) return s;
    s.c_tp = tmp;
    s.c_tt = pii;
    s.ces = es * (K.kes / (tm3 * tm3));
    const wreal pme2 = pme * pme;
    s.cqe = K.ep2 * p / pme2;
    s.cqp = K.mep2 * es / pme2;
    s.cwp = -es / pme2;
    s.cwe = p / pme2;
    s.cdw = qvs * K.f5 / tm32;
    s.cdq = p / pme * K.f5 / tm32;
    s.cdt = (wreal)(-2.0) * (p / pme * qvs * K.f5) / (tm32 * tm3);
    s.cv1 = (wreal)1.0 / dd;
    s.cv2 = (wreal)(-1.0) / dd;
    s.cv3 = -(qv - qvs) / (dd * dd);
    s.cxr = (wreal)0.001 * qr;
    s.cxq = rcgs;
    s.dnum = ((wreal)(124.9 * 0.2046) * pow(x, (wreal)(-0.7954))) * pow(x, (wreal)0.525)
        + ((wreal)1.6 + (wreal)124.9 * pow(x, (wreal)0.2046)) * ((wreal)0.525 * pow(x, (wreal)(-0.475)));
    const wreal pq2 = (p * qvs) * (p * qvs);
    s.cdp = (wreal)(-2.55e8) / pq2 * qvs;
    s.cdq2 = (wreal)(-2.55e8) / pq2 * p;
    const wreal rcq = rcgs * qvs;
    s.cr1 = (wreal)1.0 / rcq;
    s.cr2 = (wreal)(-1.0) / rcq;
    s.cr3 = -(qvs - qv) / (rcq * rcq) * qvs * (wreal)0.001;
    s.cr4 = -(qvs - qv) / (rcq * rcq) * rcgs;
    const wreal sr = (s_r && !s_cap) ? (wreal)1 : (wreal)0;
    s.cn = sr * K.dt * rr / dn;
    s.cdn = -sr * K.dt * rr * num / (dn * dn);
    s.crr = sr * K.dt * num / dn;
    s.scap = s_cap ? (wreal)1 : (wreal)0;
    s.sem = s_em ? (wreal)1 : (wreal)0;
    s.se = s_e ? (wreal)1 : (wreal)0;
    s.sre = (sub && !s_e) ? (wreal)1 : (wreal)0;
    s.sp = s_p ? (wreal)1 : (wreal)0;
    s.keep = s_v ? (wreal)0 : (wreal)1;
    s.ct1 = (wreal)1.0 / pii;
    s.ct2 = -temp_new / (pii * pii);
    return s;
}

// ------------------------------------------------------------- kernels

#define MK_AT(a, k) (a)[(size_t)(k) * ncol + col]

// The base state (nl: th_o .. rain_o) and the TL (tl: from the tangents
// th_d .. pii_d into th_od .. rain_od) on ncol columns.  Pointers a mode
// does not use may be anything.
extern "C" __global__ void mk_fwd(
    const wreal* th, const wreal* qv, const wreal* qc, const wreal* qr, const wreal* p,
    const wreal* rho, const wreal* pii, const wreal* dz8w, const wreal* rdzk,
    const wreal* th_d, const wreal* qv_d, const wreal* qc_d, const wreal* qr_d,
    const wreal* p_d, const wreal* rho_d, const wreal* pii_d,
    wreal* th_o, wreal* qv_o, wreal* qc_o, wreal* qr_o, wreal* rain_o,
    wreal* th_od, wreal* qv_od, wreal* qc_od, wreal* qr_od, wreal* rain_od,
    int nz, int ncol, int nl, int tl, double dt, double rhowater, double xlv, double cp,
    double ep2, double svp1, double svp2, double svp3, double svpt0)
{
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= ncol) return;
    const MKc K = mk_consts(dt, rhowater, xlv, cp, ep2, svp1, svp2, svp3, svpt0);
    const bool dtl = WRFPLUS_TL && tl;
    wreal q[MK_NZMAX], rh[MK_NZMAX], vt[MK_NZMAX];
#if WRFPLUS_TL
    wreal qd[MK_NZMAX], rhd[MK_NZMAX], vtd[MK_NZMAX];
#else
    wreal* qd = q;
    wreal* rhd = rh;
    wreal* vtd = vt;
#endif
    for (int k = 0; k < nz; ++k) {
        rh[k] = MK_AT(rho, k);
        q[k] = MK_AT(qr, k);
        if (dtl) {
            rhd[k] = MK_AT(rho_d, k);
            qd[k] = MK_AT(qr_d, k);
        }
    }
    const wreal nfall = mk_nfall(qr, rh, dz8w, nz, ncol, col, K.dt);
    const wreal dtfall = K.dt / nfall;
    const int nf = (int)nfall;
    wreal rain = (wreal)0, raind = (wreal)0;
    for (int n = 0; n < nf; ++n) {
        if (dtl)
            mk_rfall<true>(q, qd, rh, rhd, rdzk, dtfall, K.rhowat, nz, vt, vtd, &rain, &raind);
        else
            mk_rfall<false>(q, qd, rh, rhd, rdzk, dtfall, K.rhowat, nz, vt, vtd, &rain, &raind);
    }
    for (int k = 0; k < nz; ++k) {
        const Auto A = mk_autoca(MK_AT(qc, k), q[k], K, dtl);
        const wreal tk = MK_AT(th, k), pk = MK_AT(p, k), pik = MK_AT(pii, k);
        const Sat S = mk_satadj(MK_AT(qv, k), A.qc, A.qr, tk, pk, pik, rh[k], K, dtl);
        if (nl) {
            MK_AT(th_o, k) = S.tmp;
            MK_AT(qv_o, k) = S.qv;
            MK_AT(qc_o, k) = S.qc;
            MK_AT(qr_o, k) = S.qr;
        }
#if WRFPLUS_TL
        if (dtl) {
            // AUTOCA_D's TL
            const wreal qrd1 = A.mqr * qd[k];
            const wreal qcd1 = A.mqc * MK_AT(qc_d, k);
            const wreal prodd = A.c_qc * qcd1 + A.c_qr * qrd1;
            const wreal qcd2 = A.f * qcd1 + (-A.f) * prodd;
            const wreal qrd2 = qrd1 + A.f * prodd;
            // SATADJ_D's TL
            const wreal pd = MK_AT(p_d, k), piid = MK_AT(pii_d, k), rhod = rhd[k];
            const wreal tmpd = MK_AT(th_d, k);
            const wreal qrd = S.mqr * qrd2;
            const wreal qvd = S.mqv * MK_AT(qv_d, k);
            const wreal qcd = S.mqc * qcd2;
            const wreal tempd = S.c_tp * piid + S.c_tt * tmpd;
            const wreal esd = S.ces * tempd;
            const wreal qvsd = S.cqe * esd + S.cqp * pd;
            const wreal wd = S.cwp * pd + S.cwe * esd;
            const wreal ddd = S.cdw * wd + S.cdq * qvsd + S.cdt * tempd;
            const wreal qv2cld = S.cv1 * qvd + S.cv2 * qvsd + S.cv3 * ddd;
            const wreal xd = S.cxr * rhod + S.cxq * qrd;
            const wreal numd = S.dnum * xd;
            const wreal dnd = S.cdp * pd + S.cdq2 * qvsd;
            const wreal rrd = S.cr1 * qvsd + S.cr2 * qvd + S.cr3 * rhod + S.cr4 * qvsd;
            const wreal rnd = S.cn * numd + S.cdn * dnd + S.crr * rrd + S.scap * qrd;
            const wreal ernmaxd = (-S.sem) * qv2cld + (-S.sem) * qcd;
            const wreal ernd = S.se * ernmaxd + S.sre * rnd;
            const wreal productd = (-S.sp) * qcd + ((wreal)1.0 - S.sp) * qv2cld;
            MK_AT(qv_od, k) = S.keep * qvd + (-S.keep) * productd + S.keep * ernd;
            MK_AT(qc_od, k) = qcd + productd;
            MK_AT(qr_od, k) = qrd + (wreal)(-1.0) * ernd;
            const wreal tempdn = tempd + K.xlvcp * productd + (-K.xlvcp) * ernd;
            MK_AT(th_od, k) = S.ct1 * tempdn + S.ct2 * piid;
        }
#endif
    }
    if (nl) rain_o[col] = rain;
#if WRFPLUS_TL
    if (dtl) rain_od[col] = raind;
#endif
}

// The adjoint: from the outputs' adjoints (g_th .. g_rain) into the
// inputs' (a_th .. a_pii, written).
extern "C" __global__ void mk_ad(
    const wreal* th, const wreal* qv, const wreal* qc, const wreal* qr, const wreal* p,
    const wreal* rho, const wreal* pii, const wreal* dz8w, const wreal* rdzk,
    const wreal* g_th, const wreal* g_qv, const wreal* g_qc, const wreal* g_qr,
    const wreal* g_rain,
    wreal* a_th, wreal* a_qv, wreal* a_qc, wreal* a_qr, wreal* a_p, wreal* a_rho,
    wreal* a_pii,
    int nz, int ncol, double dt, double rhowater, double xlv, double cp, double ep2,
    double svp1, double svp2, double svp3, double svpt0)
{
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= ncol) return;
    const MKc K = mk_consts(dt, rhowater, xlv, cp, ep2, svp1, svp2, svp3, svpt0);
    wreal rh[MK_NZMAX], q[MK_NZMAX], gq[MK_NZMAX], grho[MK_NZMAX];
    wreal s1[MK_NZMAX], s2[MK_NZMAX];
    wreal ck[MK_NCK][MK_NZMAX];
    wreal seg[MK_SEG][MK_NZMAX];
    for (int k = 0; k < nz; ++k) {
        rh[k] = MK_AT(rho, k);
        q[k] = MK_AT(qr, k);
        grho[k] = (wreal)0;
    }
    const wreal nfall = mk_nfall(qr, rh, dz8w, nz, ncol, col, K.dt);
    const wreal dtfall = K.dt / nfall;
    const int nf = (int)nfall;
    const int step = nf > 0 ? (nf + MK_NCK - 1) / MK_NCK : 1;
    const int nseg = (nf + step - 1) / step;
    wreal rain = (wreal)0;
    for (int n = 0; n < nf; ++n) {
        if (n % step == 0)
            for (int k = 0; k < nz; ++k) ck[n / step][k] = q[k];
        mk_rfall<false>(q, q, rh, rh, rdzk, dtfall, K.rhowat, nz, s1, s2, &rain, &rain);
    }
    // AUTOCA_D and SATADJ_D, level by level, reversed
    for (int k = 0; k < nz; ++k) {
        const wreal qck = MK_AT(qc, k);
        const Auto A = mk_autoca(qck, q[k], K, true);
        const wreal tk = MK_AT(th, k), pk = MK_AT(p, k), pik = MK_AT(pii, k);
        const Sat S = mk_satadj(MK_AT(qv, k), A.qc, A.qr, tk, pk, pik, rh[k], K, true);
        const wreal gtmpn = MK_AT(g_th, k);
        const wreal gqvn = MK_AT(g_qv, k), gqcn = MK_AT(g_qc, k), gqrn = MK_AT(g_qr, k);
        wreal gpii = S.ct2 * gtmpn;
        const wreal gtempn = S.ct1 * gtmpn;
        wreal gtempd = gtempn;
        wreal gprod = K.xlvcp * gtempn;
        wreal gern = (-K.xlvcp) * gtempn;
        wreal gqrd = gqrn;
        gern += (wreal)(-1.0) * gqrn;
        wreal gqcd = gqcn;
        gprod += gqcn;
        wreal gqvd = S.keep * gqvn;
        gprod += (-S.keep) * gqvn;
        gern += S.keep * gqvn;
        gqcd += (-S.sp) * gprod;
        wreal gqv2cl = ((wreal)1.0 - S.sp) * gprod;
        const wreal gernmax = S.se * gern;
        const wreal grn = S.sre * gern;
        gqv2cl += (-S.sem) * gernmax;
        gqcd += (-S.sem) * gernmax;
        const wreal gnum = S.cn * grn, gdn = S.cdn * grn, grr = S.crr * grn;
        gqrd += S.scap * grn;
        wreal gqvs = S.cr1 * grr + S.cr4 * grr;
        gqvd += S.cr2 * grr;
        wreal grhok = S.cr3 * grr;
        wreal gp = S.cdp * gdn;
        gqvs += S.cdq2 * gdn;
        const wreal gx = S.dnum * gnum;
        grhok += S.cxr * gx;
        gqrd += S.cxq * gx;
        gqvd += S.cv1 * gqv2cl;
        gqvs += S.cv2 * gqv2cl;
        const wreal gdd = S.cv3 * gqv2cl;
        const wreal gw = S.cdw * gdd;
        gqvs += S.cdq * gdd;
        gtempd += S.cdt * gdd;
        gp += S.cwp * gw;
        wreal ges = S.cwe * gw;
        ges += S.cqe * gqvs;
        gp += S.cqp * gqvs;
        gtempd += S.ces * ges;
        const wreal gtmp = S.c_tt * gtempd;
        gpii += S.c_tp * gtempd;
        // the clips inside SATADJ_D
        const wreal gqr2 = S.mqr * gqrd;
        const wreal gqv0 = S.mqv * gqvd;
        const wreal gqc2 = S.mqc * gqcd;
        // AUTOCA_D
        const wreal gpr = (-A.f) * gqc2 + A.f * gqr2;
        const wreal gqc1 = A.f * gqc2 + A.c_qc * gpr;
        const wreal gqr1 = gqr2 + A.c_qr * gpr;
        MK_AT(a_qc, k) = A.mqc * gqc1;
        gq[k] = A.mqr * gqr1;
        MK_AT(a_th, k) = gtmp;
        MK_AT(a_qv, k) = gqv0;
        MK_AT(a_p, k) = gp;
        MK_AT(a_pii, k) = gpii;
        grho[k] = grhok;
    }
    // the sedimentation, reversed
    const wreal grain = g_rain[col];
    for (int c = nseg - 1; c >= 0; --c) {
        const int n0 = c * step;
        const int n1 = min(n0 + step, nf);
        if (n1 - n0 <= MK_SEG) {
            for (int k = 0; k < nz; ++k) {
                seg[0][k] = ck[c][k];
                q[k] = ck[c][k];
            }
            for (int n = n0 + 1; n < n1; ++n) {
                mk_rfall<false>(q, q, rh, rh, rdzk, dtfall, K.rhowat, nz, s1, s2, &rain, &rain);
                for (int k = 0; k < nz; ++k) seg[n - n0][k] = q[k];
            }
            for (int n = n1 - 1; n >= n0; --n)
                mk_rfall_ad(seg[n - n0], gq, grain, grho, rh, rdzk, dtfall, K.rhowat, nz, s1, s2);
        } else {
            for (int n = n1 - 1; n >= n0; --n) {
                for (int k = 0; k < nz; ++k) q[k] = ck[c][k];
                for (int m = n0; m < n; ++m)
                    mk_rfall<false>(q, q, rh, rh, rdzk, dtfall, K.rhowat, nz, s1, s2, &rain, &rain);
                for (int k = 0; k < nz; ++k) seg[0][k] = q[k];
                mk_rfall_ad(seg[0], gq, grain, grho, rh, rdzk, dtfall, K.rhowat, nz, s1, s2);
            }
        }
    }
    for (int k = 0; k < nz; ++k) {
        MK_AT(a_qr, k) = gq[k];
        MK_AT(a_rho, k) = grho[k];
    }
}
