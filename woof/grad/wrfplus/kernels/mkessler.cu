// WRFPLUS's modified Kessler TL/AD fused (4D-Var L0, the fused route of
// woof/grad/wrfplus/_fused.py): MKESSLER, G_MKESSLER and A_MKESSLER
// (wrftladj/module_mp_mkessler*.F) as woof/grad/wrfplus/mkessler.py's
// tape route records them: one block per column, one thread per level
// (blockDim.x = MK_NZP, nz rounded up to a warp multiple).
//
// mk_fwd: the base state (nl) and its TL (tl) of SMALLSTEP, the column's
// own nfall RFALL_D substeps (the block loops its column's count; the
// levels exchange the flux through shared memory), AUTOCA_D and SATADJ_D.
// mk_ad: the adjoint, written (not added) into every input's adjoint.  The
// AD replays the sedimentation from checkpoints: each level keeps q at
// every K-th substep (K = ceil(nfall / MK_NCK)) and recomputes a
// segment's states into MK_SEG slots (a segment longer than that
// recomputes each state from its checkpoint).  Reductions over the levels
// (nfall's max, the surface density's adjoint) run in level order on one
// thread, so the words do not depend on the launch.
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
// rain (col).  MK_NZP bounds nz (the caller refuses larger).

#ifndef WRFPLUS_REAL
#define WRFPLUS_REAL double
#endif

// WRFPLUS_TL 0 builds the base-only forward (model.step_base): every
// perturbation store is skipped; the base words are unchanged.
#ifndef WRFPLUS_TL
#define WRFPLUS_TL 1
#endif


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

// A level's terms that hold over the substeps (rho, rho1, dtfall do not
// change): the same words as the tape's per-substep expressions.
struct Lv {
    wreal r, r001, vtden, inv2v, fac, facc;
};

static __device__ __forceinline__ Lv mk_level(wreal r, wreal rho1, wreal rdzk_k,
                                              wreal rdzk_top, wreal dtfall, int k, int nz)
{
    Lv v;
    v.r = r;
    v.r001 = (wreal)0.001 * r;
    v.vtden = sqrt(rho1 / r);
    v.inv2v = (wreal)1 / ((wreal)2.0 * v.vtden);
    v.fac = k < nz - 1 ? dtfall * rdzk_k / r : dtfall * rdzk_top;
    v.facc = -(dtfall * rdzk_k) / (r * r);
    return v;
}

// RFALL_D's fall speed at one level (q clipped), from qs**0.1364 (p1:
// computed when p1in is null, stored to p1out); the coefficients when
// coef (mkessler._fall_speed; qs**-0.8636 is p1/qs and hv is b/(2 vtden)
// by a reciprocal, the TL's last bits only).
static __device__ __forceinline__ Fall mk_fall(wreal q, const Lv& v, bool coef,
                                               const wreal* p1in, wreal* p1out)
{
    Fall f;
    const wreal qrr = q * (wreal)0.001 * v.r;
    const bool sel = qrr / v.r001 >= (wreal)1e-5;
    const wreal qs = sel ? qrr : (wreal)1;
    wreal p1 = (wreal)1;
    if (sel) p1 = p1in ? *p1in : pow(qs, (wreal)0.1364);
    if (p1out) *p1out = p1;
    f.vt = sel ? (wreal)36.34 * p1 * v.vtden : (wreal)0;
    f.a = f.hv = (wreal)0;
    if (coef && sel) {
        f.a = (wreal)36.34 * ((wreal)0.1364 * (p1 / qs)) * v.vtden;
        f.hv = ((wreal)36.34 * p1) * v.inv2v;
    }
    return f;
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


#ifndef MK_NZP
#define MK_NZP 64
#endif
#define MK_NCK 16
#define MK_SEG 16

// ------------------------------------------------------------- the block

// SMALLSTEP: the column's nfall (before any clip), as a real; every level
// computes its Courant number, thread 0 takes the max in level order.
static __device__ __forceinline__ wreal mk_nfall(wreal q, wreal r, wreal vtden, wreal dz,
                                                 int k, int nz, wreal dt, wreal* s_red)
{
    wreal cr = (wreal)0;
    if (k < nz - 1) {
        const wreal qrr = q * (wreal)0.001 * r;
        const bool sel = qrr / ((wreal)0.001 * r) >= (wreal)1e-5;
        const wreal qs = sel ? qrr : (wreal)1;
        const wreal vt = sel ? (wreal)36.34 * pow(qs, (wreal)0.1364) * vtden : (wreal)0;
        const wreal rdzw = (wreal)1.0 / dz;
        cr = vt * dt * rdzw;
    }
    s_red[k] = cr;
    __syncthreads();
    if (k == 0) {
        wreal crmax = s_red[0];
        for (int j = 1; j < nz - 1; ++j)
            if (s_red[j] > crmax) crmax = s_red[j];
        crmax = crmax > (wreal)0 ? crmax : (wreal)0;
        s_red[0] = floor((wreal)0.5 + crmax / (wreal)MK_MAX_CR + (wreal)0.5);
    }
    __syncthreads();
    const wreal nf = s_red[0];
    __syncthreads();
    return nf;
}

// One RFALL_D substep at level k: q (qd) in place, the surface rain into
// rain (raind) on level 0; the input's qs**0.1364 to p1out when given.
// Every thread of the block calls it.
template <bool TL>
static __device__ __forceinline__ void mk_rfall(wreal& q, wreal& qd, const Lv& v, wreal rd,
                                                wreal rho1, wreal rho1d, wreal dtfall,
                                                wreal rhowat, int k, int nz, wreal* s_f,
                                                wreal* s_fd, wreal& rain, wreal& raind,
                                                wreal* p1out)
{
    const wreal r = v.r;
    if (q < (wreal)0) {
        q = (wreal)0;
        if (TL) qd = (wreal)0 * qd;
    }
    const Fall f = mk_fall(q, v, TL, nullptr, p1out);
    const wreal vt = f.vt;
    wreal vtd = (wreal)0;
    if (TL) {
        vtd = f.a * v.r001 * qd
            + (f.a * ((wreal)0.001 * q) - f.hv * rho1 / (r * r)) * rd
            + (f.hv / r) * rho1d;
    }
    const wreal flux = r * q * vt;
    s_f[k] = flux;
    wreal fd = (wreal)0;
    if (TL) {
        fd = q * vt * rd + r * vt * qd + r * q * vtd;
        s_fd[k] = fd;
    }
    if (k == 0) {
        const wreal ppt = rho1 * q * vt * dtfall / rhowat;
        rain = rain + ppt * (wreal)1000.0;
        if (TL) {
            const wreal c = (wreal)1000.0 * dtfall / rhowat;
            raind = raind + (c * q * vt * rho1d + c * rho1 * vt * qd + c * rho1 * q * vtd);
        }
    }
    __syncthreads();
    wreal qn, qnd = (wreal)0;
    if (k < nz - 1) {
        const wreal flux1 = s_f[k + 1];
        qn = q - v.fac * (flux - flux1);
        if (TL) {
            const wreal dflux = fd - s_fd[k + 1];
            const wreal facd = v.facc * rd;
            qnd = qd + (-(flux - flux1)) * facd + (-v.fac) * dflux;
        }
    } else {
        qn = q - v.fac * q * vt;
        if (TL) qnd = ((wreal)1.0 - v.fac * vt) * qd + (-(v.fac * q)) * vtd;
    }
    if (qn < (wreal)0) {
        qn = (wreal)0;
        qnd = (wreal)0 * qnd;
    }
    __syncthreads();
    q = qn;
    if (TL) qd = qnd;
}

// The adjoint of one substep at level k: qin the substep's input (before
// its first clip) and p1 its qs**0.1364; gq the output's adjoint in, the
// input's out; grho and grho1 (this level's share of the surface
// density's) accumulate.
static __device__ __forceinline__ void mk_rfall_ad(wreal qin, wreal p1, wreal& gq, wreal grain,
                                                   wreal& grho, wreal& grho1, const Lv& v,
                                                   wreal rho1, wreal dtfall, wreal rhowat,
                                                   int k, int nz, wreal* s_f, wreal* s_g)
{
    const wreal r = v.r;
    const wreal qcl = qin < (wreal)0 ? (wreal)0 : qin;
    const Fall f = mk_fall(qcl, v, true, &p1, nullptr);
    const wreal vt = f.vt;
    const wreal flux = r * qcl * vt;
    s_f[k] = flux;
    __syncthreads();
    wreal gqc = (wreal)0, gvt = (wreal)0, gdflux = (wreal)0;
    if (k < nz - 1) {
        const wreal flux1 = s_f[k + 1];
        const wreal qn = qcl - v.fac * (flux - flux1);
        const wreal gqn = qn < (wreal)0 ? (wreal)0 : gq;
        gqc += gqn;
        const wreal gfac = (-(flux - flux1)) * gqn;
        grho += v.facc * gfac;
        gdflux = (-v.fac) * gqn;
    } else if (k < nz) {
        const wreal qn = qcl - v.fac * qcl * vt;
        const wreal gqn = qn < (wreal)0 ? (wreal)0 : gq;
        gqc += ((wreal)1.0 - v.fac * vt) * gqn;
        gvt += (-(v.fac * qcl)) * gqn;
    }
    s_g[k] = gdflux;
    __syncthreads();
    wreal gflux = gdflux;
    if (k > 0) gflux -= s_g[k - 1];
    grho += qcl * vt * gflux;
    gqc += r * vt * gflux;
    gvt += r * qcl * gflux;
    if (k == 0) {
        const wreal c = (wreal)1000.0 * dtfall / rhowat;
        grho1 += c * qcl * vt * grain;
        gqc += c * rho1 * vt * grain;
        gvt += c * rho1 * qcl * grain;
    }
    gqc += f.a * v.r001 * gvt;
    grho += (f.a * ((wreal)0.001 * qcl) - f.hv * rho1 / (r * r)) * gvt;
    grho1 += (f.hv / r) * gvt;
    gq = qin < (wreal)0 ? (wreal)0 : gqc;
    __syncthreads();
}

// ------------------------------------------------------------- kernels

#define MK_AT(a, k) (a)[(size_t)(k) * ncol + col]

// The base state (nl: th_o .. rain_o) and the TL (tl: from the tangents
// th_d .. pii_d into th_od .. rain_od).  One block per column, thread k
// level k (k >= nz idle but in step).  Pointers a mode does not use may
// be anything.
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
    __shared__ wreal s_f[MK_NZP + 1], s_fd[MK_NZP + 1];
    const int col = blockIdx.x;
    const int k = threadIdx.x;
    const bool act = k < nz;
    const MKc K = mk_consts(dt, rhowater, xlv, cp, ep2, svp1, svp2, svp3, svpt0);
    const bool dtl = WRFPLUS_TL && tl;
    const wreal rho1 = rho[col];
    const wreal r = act ? MK_AT(rho, k) : (wreal)1;
    wreal q = act ? MK_AT(qr, k) : (wreal)0;
    const wreal dz = act ? MK_AT(dz8w, k) : (wreal)1;
    const wreal rdzk_k = act ? rdzk[k] : (wreal)0;
    const wreal rdzk_top = rdzk[nz - 1];
    wreal qd = (wreal)0, rd = (wreal)0, rho1d = (wreal)0;
    if (dtl) {
        rho1d = rho_d[col];
        if (act) {
            rd = MK_AT(rho_d, k);
            qd = MK_AT(qr_d, k);
        }
    }
    const wreal nfall = mk_nfall(q, r, sqrt(rho1 / r), dz, k, nz, K.dt, s_f);
    const wreal dtfall = K.dt / nfall;
    const int nf = (int)nfall;
    const Lv v = mk_level(r, rho1, rdzk_k, rdzk_top, dtfall, k, nz);
    wreal rain = (wreal)0, raind = (wreal)0;
    for (int n = 0; n < nf; ++n) {
        if (dtl)
            mk_rfall<true>(q, qd, v, rd, rho1, rho1d, dtfall, K.rhowat, k, nz, s_f, s_fd,
                           rain, raind, nullptr);
        else
            mk_rfall<false>(q, qd, v, rd, rho1, rho1d, dtfall, K.rhowat, k, nz, s_f, s_fd,
                            rain, raind, nullptr);
    }
    if (!act) return;
    const Auto A = mk_autoca(MK_AT(qc, k), q, K, dtl);
    const Sat S = mk_satadj(MK_AT(qv, k), A.qc, A.qr, MK_AT(th, k), MK_AT(p, k),
                            MK_AT(pii, k), r, K, dtl);
    if (nl) {
        MK_AT(th_o, k) = S.tmp;
        MK_AT(qv_o, k) = S.qv;
        MK_AT(qc_o, k) = S.qc;
        MK_AT(qr_o, k) = S.qr;
        if (k == 0) rain_o[col] = rain;
    }
#if WRFPLUS_TL
    if (dtl) {
        // AUTOCA_D's TL
        const wreal qrd1 = A.mqr * qd;
        const wreal qcd1 = A.mqc * MK_AT(qc_d, k);
        const wreal prodd = A.c_qc * qcd1 + A.c_qr * qrd1;
        const wreal qcd2 = A.f * qcd1 + (-A.f) * prodd;
        const wreal qrd2 = qrd1 + A.f * prodd;
        // SATADJ_D's TL
        const wreal pd = MK_AT(p_d, k), piid = MK_AT(pii_d, k), rhod = rd;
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
        if (k == 0) rain_od[col] = raind;
    }
#endif
}

// The adjoint: from the outputs' adjoints (g_th .. g_rain) into the
// inputs' (a_th .. a_pii, written).  The fwd's launch shape.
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
    __shared__ wreal s_f[MK_NZP + 1], s_g[MK_NZP + 1];
    const int col = blockIdx.x;
    const int k = threadIdx.x;
    const bool act = k < nz;
    const MKc K = mk_consts(dt, rhowater, xlv, cp, ep2, svp1, svp2, svp3, svpt0);
    const wreal rho1 = rho[col];
    const wreal r = act ? MK_AT(rho, k) : (wreal)1;
    const wreal q0 = act ? MK_AT(qr, k) : (wreal)0;
    const wreal dz = act ? MK_AT(dz8w, k) : (wreal)1;
    const wreal rdzk_k = act ? rdzk[k] : (wreal)0;
    const wreal rdzk_top = rdzk[nz - 1];
    wreal ck[MK_NCK], seg[MK_SEG], segp[MK_SEG];
    const wreal nfall = mk_nfall(q0, r, sqrt(rho1 / r), dz, k, nz, K.dt, s_f);
    const wreal dtfall = K.dt / nfall;
    const int nf = (int)nfall;
    const Lv v = mk_level(r, rho1, rdzk_k, rdzk_top, dtfall, k, nz);
    const int step = nf > 0 ? (nf + MK_NCK - 1) / MK_NCK : 1;
    const int nseg = (nf + step - 1) / step;
    wreal q = q0, dummy = (wreal)0, rain = (wreal)0;
    for (int n = 0; n < nf; ++n) {
        if (n % step == 0) ck[n / step] = q;
        mk_rfall<false>(q, dummy, v, dummy, rho1, dummy, dtfall, K.rhowat, k, nz, s_f, s_g,
                        rain, dummy, nullptr);
    }
    // AUTOCA_D and SATADJ_D at this level, reversed
    wreal gq = (wreal)0, grho = (wreal)0, grho1 = (wreal)0;
    if (act) {
        const Auto A = mk_autoca(MK_AT(qc, k), q, K, true);
        const Sat S = mk_satadj(MK_AT(qv, k), A.qc, A.qr, MK_AT(th, k), MK_AT(p, k),
                                MK_AT(pii, k), r, K, true);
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
        grho = S.cr3 * grr;
        wreal gp = S.cdp * gdn;
        gqvs += S.cdq2 * gdn;
        const wreal gx = S.dnum * gnum;
        grho += S.cxr * gx;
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
        gq = A.mqr * gqr1;
        MK_AT(a_th, k) = gtmp;
        MK_AT(a_qv, k) = gqv0;
        MK_AT(a_p, k) = gp;
        MK_AT(a_pii, k) = gpii;
    }
    // the sedimentation, reversed
    const wreal grain = g_rain[col];
    for (int c = nseg - 1; c >= 0; --c) {
        const int n0 = c * step;
        const int n1 = min(n0 + step, nf);
        if (n1 - n0 <= MK_SEG) {
            // the segment's states and their qs**0.1364 (its last step's
            // output is not needed: the AD starts from that state)
            q = ck[c];
            for (int n = n0; n < n1; ++n) {
                seg[n - n0] = q;
                mk_rfall<false>(q, dummy, v, dummy, rho1, dummy, dtfall, K.rhowat, k, nz, s_f,
                                s_g, rain, dummy, &segp[n - n0]);
            }
            for (int n = n1 - 1; n >= n0; --n)
                mk_rfall_ad(seg[n - n0], segp[n - n0], gq, grain, grho, grho1, v, rho1, dtfall,
                            K.rhowat, k, nz, s_f, s_g);
        } else {
            for (int n = n1 - 1; n >= n0; --n) {
                q = ck[c];
                wreal p1 = (wreal)1;
                for (int m = n0; m <= n; ++m) {
                    if (m == n) seg[0] = q;
                    mk_rfall<false>(q, dummy, v, dummy, rho1, dummy, dtfall, K.rhowat, k, nz,
                                    s_f, s_g, rain, dummy, &p1);
                }
                mk_rfall_ad(seg[0], p1, gq, grain, grho, grho1, v, rho1, dtfall, K.rhowat, k,
                            nz, s_f, s_g);
            }
        }
    }
    // the surface density's adjoint, summed over the levels in order
    s_g[k] = act ? grho1 : (wreal)0;
    __syncthreads();
    if (k == 0)
        for (int j = 0; j < nz; ++j) grho += s_g[j];
    if (act) {
        MK_AT(a_qr, k) = gq;
        MK_AT(a_rho, k) = grho;
    }
}
