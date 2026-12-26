// WRF-Chem's subgrid convective transport of the chem species (chem_conv_tr
// = 1), WRF 4.8.1 chem/module_ctrans_grell.F: GRELLDRVCT and CUP_ct with the
// deep cloud only (ishallow = 0), conv_tr_aqchem = 0, and conv_tr_wetscav 0
// or 1 for the non-MOZART packages.  The Grell-Devenyi cloud routines CUP_ct
// calls are WRF 4.8.1 phys/module_cu_gd.F's (cup_env, cup_env_clev,
// cup_MAXIMI, cup_kbcon, cup_minimi, cup_up_he, cup_ktop, cup_up_nms,
// cup_dd_nms, cup_dd_he, cup_dd_moisture, cup_up_moisture, cup_dd_edt),
// transcribed here as in kernels/gd.cu (cu_physics = 93), with
// cup_up_moisture's clw_all, which CUP_ct reads and GRELLDRV does not.
//
// One CUDA thread per column.  The cloud (k22, kbcon, ktop, jmin, the
// up/downdraft mass fluxes zu/zd, the entrainment/detrainment rates, the
// rain evaporation fraction pwdper and the closure xmb = pre/(pwav +
// edt*pwev)) depends only on the column's met, so it is computed once; the
// species are then taken one at a time through cup_env_clev_tr,
// cup_up_tracer, cup_dd_tracer, cup_dellabot_tr, cup_dellas_tr, neg_check_ct
// and GRELLDRVCT's update, which WRF runs for every species with no
// coupling between them (the wet-deposition diagnostics wd_* and cu_co_ten
// are not chem and are not computed).
//
// GRELLDRVCT reads, per column (chem/chem_driver.F:1158): pret =
// RAINCV_B/dt (convtrans_prep's average; the launcher's raincv), psur =
// p_phy(kts)*.01, z1 = z_at_w(kts), p = p_phy*.01, t_phy, qv floored at
// 1e-8, U_phy and V_phy.  Its k_end is the patch top kpe = kde = nz + 1, so
// neg_check_ct's extrema run over k = 1..nz and every column array has
// nz + 1 levels; every computed loop ends at ktf = kde - 1 = nz.
//
// Every float32 operation is an explicit round-to-nearest intrinsic
// (FADD/FSUB/FMUL/FDIV, no FMA), evaluated in gfortran -O0's order: left
// to right inside parentheses, unary minus last.  exp and log are glibc
// 2.39's (gfk_exp/gfk_log, glibc_flt32.cuh, prepended by the loader).
// tests/test_chem_ctrans_wrf481_parity.py grades every chem word against
// the compiled Fortran (tools/chem_wrf471_oracle/ctrans).
//
// cup_dellas_tr stops WRF (wrf_error_fatal) when a level's mass budget
// |totmas| > 1e-6; here the column sets err[0] = 1 and leaves its species
// untouched, and the launcher raises.
//
// Wet scavenging (conv_tr_wetscav = 1): each row's aq_gas_ratio rule comes
// from the host (woof/core/chem_ctrans.py): mode 0 a fixed ratio
// aq[2r], mode 1 aq_frac(p, T, clw_all*dens, aq[2r], aq[2r+1]).

#define CT_NCLOUD 33
#define CT_NSPEC 7
#define CT_NSLOT (CT_NCLOUD + CT_NSPEC)
// cloud slots
#define S_T 0
#define S_Q 1
#define S_P 2
#define S_US 3
#define S_VS 4
#define S_Z 5
#define S_QES 6
#define S_HE 7
#define S_HES 8
#define S_TV 9
#define S_QESC 10
#define S_QC_ 11
#define S_HEC 12
#define S_HESC 13
#define S_ZC 14
#define S_PC 15
#define S_GAMC 16
#define S_TC 17
#define S_DBY 18
#define S_QC 19
#define S_QRCD 20
#define S_PWD 21
#define S_PW 22
#define S_HCD 23
#define S_QCD 24
#define S_HC 25
#define S_QRC 26
#define S_ZU 27
#define S_ZD 28
#define S_CLW 29
#define S_CD 30
#define S_CDD 31
#define S_PWDPER 32
// species slots
#define S_TR (CT_NCLOUD + 0)
#define S_TRE (CT_NCLOUD + 1)
#define S_TRUP (CT_NCLOUD + 2)
#define S_TRPW (CT_NCLOUD + 3)
#define S_TRPWD (CT_NCLOUD + 4)
#define S_TRDD (CT_NCLOUD + 5)
#define S_TRT (CT_NCLOUD + 6)

// 1.0/298 (aq_frac's van 't Hoff reference, folded by gfortran's front end
// in binary32) and 1.e-30 (epsilc).
#define CT_INV298 __uint_as_float(0x3b5beb62u)

struct CtCol {
    float* p;
    int s;
    __device__ __forceinline__ float& operator[](int k) const { return p[k * s]; }
};

__device__ __forceinline__ float ct_max(float a, float b) { return (a > b) ? a : b; }
__device__ __forceinline__ float ct_min(float a, float b) { return (a < b) ? a : b; }

// cup_env (module_cu_gd.F:2345), itest 0.
__device__ void ct_cup_env(CtCol z, CtCol qes, CtCol he, CtCol hes, CtCol t,
                           CtCol q, CtCol p, CtCol tv, float z1, float psur,
                           float tcrit, float xl, float cp, int ktf)
{
    float ht1 = FDIV(xl, cp);
    float ht2 = FDIV(2.834E6f, cp);
    float be1 = FDIV(FMUL(.622f, ht1), .286f);
    float ae1 = FADD(FDIV(be1, 273.f), __uint_as_float(0x40cd4496u));  // ALOG(610.71)
    float be2 = FDIV(FMUL(.622f, ht2), .286f);
    float ae2 = FADD(FDIV(be2, 273.f), __uint_as_float(0x40cd4496u));
    for (int k = 1; k <= ktf; ++k) {
        float ae = ae1, be = be1;
        if (t[k] <= tcrit) { ae = ae2; be = be2; }
        float e = gfk_exp(FSUB(ae, FDIV(be, t[k])));
        float qs = FDIV(FMUL(.622f, e), FSUB(FMUL(100.f, p[k]), e));
        if (qs <= 1.E-08f) qs = 1.E-08f;
        qes[k] = qs;
        if (q[k] > qs) q[k] = qs;
        tv[k] = FADD(t[k], FMUL(FMUL(.608f, q[k]), t[k]));
    }
    z[1] = FSUB(ct_max(0.f, z1),
                FDIV(FMUL(FMUL(FSUB(gfk_log(p[1]), gfk_log(psur)), 287.f),
                          tv[1]), 9.81f));
    for (int k = 2; k <= ktf; ++k) {
        float tvbar = FADD(FMUL(.5f, tv[k]), FMUL(.5f, tv[k - 1]));
        z[k] = FSUB(z[k - 1],
                    FDIV(FMUL(FMUL(FSUB(gfk_log(p[k]), gfk_log(p[k - 1])),
                                   287.f), tvbar), 9.81f));
    }
    for (int k = 1; k <= ktf; ++k) {
        he[k] = FADD(FADD(FMUL(9.81f, z[k]), FMUL(1004.f, t[k])),
                     FMUL(2.5E06f, q[k]));
        hes[k] = FADD(FADD(FMUL(9.81f, z[k]), FMUL(1004.f, t[k])),
                      FMUL(2.5E06f, qes[k]));
        if (he[k] >= hes[k]) he[k] = hes[k];
    }
}

// cup_env_clev (2483)
__device__ void ct_cup_env_clev(CtCol t, CtCol qes, CtCol q, CtCol he,
                                CtCol hes, CtCol z, CtCol p, CtCol qes_cup,
                                CtCol q_cup, CtCol he_cup, CtCol hes_cup,
                                CtCol z_cup, CtCol p_cup, CtCol gamma_cup,
                                CtCol t_cup, float psur, float z1,
                                float xl, float rv, float cp, int ktf)
{
    float xlcp = FDIV(xl, cp);
    for (int k = 2; k <= ktf; ++k) {
        qes_cup[k] = FMUL(.5f, FADD(qes[k - 1], qes[k]));
        q_cup[k] = FMUL(.5f, FADD(q[k - 1], q[k]));
        hes_cup[k] = FMUL(.5f, FADD(hes[k - 1], hes[k]));
        he_cup[k] = FMUL(.5f, FADD(he[k - 1], he[k]));
        if (he_cup[k] > hes_cup[k]) he_cup[k] = hes_cup[k];
        z_cup[k] = FMUL(.5f, FADD(z[k - 1], z[k]));
        p_cup[k] = FMUL(.5f, FADD(p[k - 1], p[k]));
        t_cup[k] = FMUL(.5f, FADD(t[k - 1], t[k]));
        gamma_cup[k] = FMUL(FMUL(xlcp, FDIV(xl, FMUL(FMUL(rv, t_cup[k]),
                                                     t_cup[k]))), qes_cup[k]);
    }
    qes_cup[1] = qes[1];
    q_cup[1] = q[1];
    hes_cup[1] = hes[1];
    he_cup[1] = he[1];
    z_cup[1] = FMUL(.5f, FADD(z[1], z1));
    p_cup[1] = FMUL(.5f, FADD(p[1], psur));
    t_cup[1] = t[1];
    gamma_cup[1] = FMUL(FMUL(xlcp, FDIV(xl, FMUL(FMUL(rv, t_cup[1]),
                                                 t_cup[1]))), qes_cup[1]);
}

// cup_MAXIMI (3336)
__device__ int ct_maximi(CtCol a, int ks, int ke, int ierr)
{
    int maxx = ks;
    if (ierr == 0) {
        float x = a[ks];
        for (int k = ks; k <= ke; ++k) {
            float xar = a[k];
            if (xar >= x) { x = xar; maxx = k; }
        }
    }
    return maxx;
}

// cup_minimi (3397)
__device__ int ct_minimi(CtCol a, int ks, int kend, int ierr)
{
    int kt = ks;
    if (ierr == 0) {
        float x = a[ks];
        int kstop = (ks + 1 > kend) ? ks + 1 : kend;
        for (int k = ks + 1; k <= kstop; ++k)
            if (a[k] < x) { x = a[k]; kt = k; }
    }
    return kt;
}

// cup_kbcon (3084); k22 and ierr are inout.
__device__ int ct_cup_kbcon(float cap_inc, int iloop, int& k22, CtCol he_cup,
                            CtCol hes_cup, int& ierr, int kbmax, CtCol p_cup,
                            float cap_max)
{
    int kbcon = 1;
    if (ierr != 0) return kbcon;
    kbcon = k22;
    for (;;) {
        while (he_cup[k22] < hes_cup[kbcon]) {
            kbcon = kbcon + 1;
            if (kbcon > kbmax + 2) {
                if (iloop < 4) ierr = 3;
                return kbcon;
            }
        }
        if (kbcon - k22 == 1) return kbcon;
        float pbcdif = FADD(-p_cup[kbcon], p_cup[k22]);
        float plus = ct_max(25.f, FSUB(cap_max, FMUL((float)(iloop - 1), cap_inc)));
        if (iloop == 4) plus = cap_max;
        if (pbcdif > plus) {
            k22 = k22 + 1;
            kbcon = k22;
            continue;
        }
        return kbcon;
    }
}

// cup_up_he (3810)
__device__ void ct_cup_up_he(int k22, CtCol z_cup, CtCol cd, float entr,
                             CtCol he_cup, CtCol hc, int kbcon, int ierr,
                             CtCol dby, CtCol he, CtCol hes_cup, int ktf)
{
    if (ierr != 0) return;
    float hkb = he_cup[k22];
    for (int k = 1; k <= k22; ++k) { hc[k] = he_cup[k]; dby[k] = 0.f; }
    for (int k = k22; k <= kbcon - 1; ++k) { hc[k] = hkb; dby[k] = 0.f; }
    hc[kbcon] = hkb;
    dby[kbcon] = FSUB(hkb, hes_cup[kbcon]);
    for (int k = 2; k <= ktf; ++k) {
        if (k > kbcon) {
            float dz = FSUB(z_cup[k], z_cup[k - 1]);
            float hcd = FMUL(FMUL(.5f, cd[k]), dz);
            float num = FADD(FMUL(hc[k - 1], FSUB(1.f, hcd)),
                             FMUL(FMUL(entr, dz), he[k - 1]));
            float den = FSUB(FADD(1.f, FMUL(entr, dz)), hcd);
            hc[k] = FDIV(num, den);
            dby[k] = FSUB(hc[k], hes_cup[k]);
        }
    }
}

// cup_ktop (3264)
__device__ int ct_cup_ktop(int ilo, CtCol dby, int kbcon, int& ierr, int ktf)
{
    int ktop = 1;
    if (ierr != 0) return ktop;
    for (int k = kbcon + 1; k <= ktf - 1; ++k) {
        if (dby[k] <= 0.f) {
            ktop = k - 1;
            for (int kk = ktop + 1; kk <= ktf; ++kk) dby[kk] = 0.f;
            return ktop;
        }
    }
    if (ilo == 1) ierr = 5;
    return ktop;
}

// cup_up_nms (4063)
__device__ void ct_cup_up_nms(CtCol zu, CtCol z_cup, float entr, CtCol cd,
                              int kbcon, int ktop, int ierr, int k22, int ktf)
{
    for (int k = 1; k <= ktf; ++k) zu[k] = 0.f;
    if (ierr != 0) return;
    for (int k = k22; k <= kbcon; ++k) zu[k] = 1.f;
    for (int k = kbcon + 1; k <= ktop; ++k) {
        float dz = FSUB(z_cup[k], z_cup[k - 1]);
        zu[k] = FMUL(zu[k - 1], FADD(1.f, FMUL(FSUB(entr, cd[k]), dz)));
    }
}

// cup_dd_nms (1826), itest 0.
__device__ void ct_cup_dd_nms(CtCol zd, CtCol z_cup, CtCol cdd, float entr,
                              int jmin, int ierr, int kdet, float z1, int ktf)
{
    const float perc = .03f;
    for (int k = 1; k <= ktf; ++k) { zd[k] = 0.f; cdd[k] = 0.f; }
    const float a = FSUB(1.f, perc);
    if (ierr != 0) return;
    zd[jmin] = 1.f;
    for (int ki = jmin - 1; ki >= 1; --ki) {
        float dz = FSUB(z_cup[ki + 1], z_cup[ki]);
        if (ki <= kdet) {
            float b = FMUL(perc, FSUB(z_cup[kdet], z1));
            float num = FADD(FMUL(a, FSUB(z_cup[ki], z1)), b);
            float den = FADD(FMUL(a, FSUB(z_cup[ki + 1], z1)), b);
            cdd[ki] = FADD(entr, FDIV(FSUB(1.f, FDIV(num, den)), dz));
        }
        zd[ki] = FMUL(zd[ki + 1], FADD(1.f, FMUL(FSUB(entr, cdd[ki]), dz)));
    }
}

// cup_dd_he (1600); dby is not read after it in CUP_ct.
__device__ void ct_cup_dd_he(CtCol hes_cup, CtCol hcd, CtCol z_cup, CtCol cdd,
                             float entr, int jmin, int ierr, CtCol he, int ktf)
{
    if (ierr != 0) return;
    for (int k = 2; k <= ktf; ++k) hcd[k] = hes_cup[k];
    hcd[jmin] = hes_cup[jmin];
    for (int ki = jmin - 1; ki >= 1; --ki) {
        float dz = FSUB(z_cup[ki + 1], z_cup[ki]);
        float hc = FMUL(FMUL(.5f, cdd[ki]), dz);
        hcd[ki] = FDIV(FADD(FMUL(hcd[ki + 1], FSUB(1.f, hc)),
                            FMUL(FMUL(entr, dz), he[ki])),
                       FSUB(FADD(1.f, FMUL(entr, dz)), hc));
    }
}

// cup_dd_moisture (1696), iloop 1 (may set ierr 7).
__device__ void ct_cup_dd_moisture(CtCol zd, CtCol hcd, CtCol hes_cup,
                                   CtCol qcd, CtCol qes_cup, CtCol pwd,
                                   CtCol q_cup, CtCol z_cup, CtCol cdd,
                                   float entr, int jmin, int& ierr,
                                   CtCol gamma_cup, float& pwev, CtCol qrcd,
                                   CtCol q, float xl, int ktf)
{
    float bu = 0.f;
    pwev = 0.f;
    for (int k = 1; k <= ktf; ++k) { qcd[k] = 0.f; qrcd[k] = 0.f; pwd[k] = 0.f; }
    if (ierr != 0) return;
    int k = jmin;
    float dz = FSUB(z_cup[k + 1], z_cup[k]);
    qcd[k] = q_cup[k];
    qrcd[k] = qes_cup[k];
    pwd[jmin] = ct_min(0.f, FSUB(qcd[k], qrcd[k]));
    pwev = FADD(pwev, pwd[jmin]);
    qcd[k] = qes_cup[k];
    float dh = FSUB(hcd[k], hes_cup[k]);
    bu = FMUL(dz, dh);
    for (int ki = jmin - 1; ki >= 1; --ki) {
        dz = FSUB(z_cup[ki + 1], z_cup[ki]);
        float hc = FMUL(FMUL(.5f, cdd[ki]), dz);
        qcd[ki] = FDIV(FADD(FMUL(qcd[ki + 1], FSUB(1.f, hc)),
                            FMUL(FMUL(entr, dz), q[ki])),
                       FSUB(FADD(1.f, FMUL(entr, dz)), hc));
        dh = FSUB(hcd[ki], hes_cup[ki]);
        bu = FADD(bu, FMUL(dz, dh));
        qrcd[ki] = FADD(qes_cup[ki],
                        FMUL(FMUL(FDIV(1.f, xl), FDIV(gamma_cup[ki],
                                                      FADD(1.f, gamma_cup[ki]))), dh));
        float dqeva = FSUB(qcd[ki], qrcd[ki]);
        if (dqeva > 0.f) dqeva = 0.f;
        pwd[ki] = FMUL(zd[ki], dqeva);
        qcd[ki] = qrcd[ki];
        pwev = FADD(pwev, pwd[ki]);
    }
    if (pwev == 0.f) ierr = 7;
    if (bu >= 0.f) ierr = 7;
}

// cup_up_moisture (3911), with clw_all.
__device__ float ct_cup_up_moisture(int ierr, CtCol z_cup, CtCol qc, CtCol qrc,
                                    CtCol pw, int kbcon, int ktop, CtCol cd,
                                    CtCol dby, float mentr_rate, CtCol clw_all,
                                    CtCol q, CtCol gamma_cup, CtCol zu,
                                    CtCol qes_cup, int k22, CtCol qe_cup,
                                    float xl, int ktf)
{
    float c0 = .002f;
    if (mentr_rate > 0.f) {
        float radius = FDIV(.2f, mentr_rate);
        if (radius < 900.f) c0 = 0.f;
    }
    float pwav = 0.f;
    for (int k = 1; k <= ktf; ++k) {
        pw[k] = 0.f;
        if (ierr == 0) qc[k] = qes_cup[k];
        clw_all[k] = 0.f;
        qrc[k] = 0.f;
    }
    if (ierr == 0) {
        for (int k = k22; k <= kbcon - 1; ++k) qc[k] = qe_cup[k22];
        for (int k = 2; k <= ktf; ++k) {
            if (k < kbcon || k > ktop) continue;
            float dz = FSUB(z_cup[k], z_cup[k - 1]);
            float hc = FMUL(FMUL(.5f, cd[k]), dz);
            qc[k] = FDIV(FADD(FMUL(qc[k - 1], FSUB(1.f, hc)),
                              FMUL(FMUL(mentr_rate, dz), q[k - 1])),
                         FSUB(FADD(1.f, FMUL(mentr_rate, dz)), hc));
            float qrch = FADD(qes_cup[k],
                              FMUL(FMUL(FDIV(1.f, xl),
                                        FDIV(gamma_cup[k], FADD(1.f, gamma_cup[k]))),
                                   dby[k]));
            clw_all[k] = FSUB(qc[k], qrch);
            float r = FDIV(FSUB(qc[k], qrch),
                           FADD(1.f, FMUL(FMUL(c0, dz), zu[k])));
            if (r < 0.f) r = 0.f;
            qrc[k] = r;
            pw[k] = FMUL(FMUL(FMUL(c0, dz), r), zu[k]);
            qc[k] = FADD(r, qrch);
            pwav = FADD(pwav, pw[k]);
        }
    }
    return pwav;
}

// cup_dd_edt (1479), maxens2 = 3 -> edtc[0..2]
__device__ void ct_cup_dd_edt(int ierr, CtCol us, CtCol vs, CtCol z, int ktop,
                              int kbcon, CtCol p, float pwav, float pwev,
                              float edtmax, float edtmin, float* edtc, int ktf)
{
    if (ierr != 0) return;
    float vws = 0.f, sdp = 0.f, vshear = 0.f;
    int ktopc = (ktop < ktf) ? ktop : ktf;
    for (int kk = 1; kk <= ktf - 1; ++kk) {
        if (kk <= ktopc && kk >= kbcon) {
            float dzz = FSUB(z[kk + 1], z[kk]);
            float a = fabsf(FDIV(FSUB(us[kk + 1], us[kk]), dzz));
            float b = fabsf(FDIV(FSUB(vs[kk + 1], vs[kk]), dzz));
            vws = FADD(vws, FMUL(FADD(a, b), FSUB(p[kk], p[kk + 1])));
            sdp = FSUB(FADD(sdp, p[kk]), p[kk + 1]);
        }
        if (kk == ktf - 1) vshear = FDIV(FMUL(1.e3f, vws), sdp);
    }
    float v2 = FMUL(vshear, vshear);
    float v3 = FMUL(v2, vshear);
    float pef = FSUB(FADD(FSUB(1.591f, FMUL(.639f, vshear)), FMUL(.0953f, v2)),
                     FMUL(.00496f, v3));
    if (pef > edtmax) pef = edtmax;
    if (pef < edtmin) pef = edtmin;
    float zkbc = FMUL(z[kbcon], 3.281e-3f);
    float prezk = .02f;
    if (zkbc > 3.f) {
        float r = FSUB(4.2772E-4f, FMUL(zkbc, 5.44E-6f));
        r = FADD(-1.2569798E-2f, FMUL(zkbc, r));
        r = FADD(.162179896f, FMUL(zkbc, r));
        r = FADD(-.70034167f, FMUL(zkbc, r));
        prezk = FADD(.96729352f, FMUL(zkbc, r));
    }
    if (zkbc > 25.f) prezk = 2.4f;
    float pefb = FDIV(1.f, FADD(1.f, prezk));
    if (pefb > edtmax) pefb = edtmax;
    if (pefb < edtmin) pefb = edtmin;
    float edt = FSUB(1.f, FMUL(.5f, FADD(pefb, pef)));
    float einc = FMUL(.2f, edt);
    for (int k = 1; k <= 3; ++k)
        edtc[k - 1] = FADD(edt, FMUL((float)(k - 2), einc));
    for (int k = 1; k <= 3; ++k) {
        float e = -FDIV(FMUL(edtc[k - 1], pwav), pwev);
        if (e > edtmax) e = edtmax;
        if (e < edtmin) e = edtmin;
        edtc[k - 1] = e;
    }
}

// aq_frac (module_ctrans_grell.F, after cup_up_tracer).  p is unused there.
__device__ float ct_aq_frac(float t, float q, float kh298, float dhor)
{
    float kh = FMUL(FMUL(kh298, gfk_exp(FMUL(dhor, FSUB(FDIV(1.0f, t), CT_INV298)))),
                    101.325f);
    float tr_air = FDIV(1.f, FMUL(8.31446f, t));
    float tr_aq = FMUL(kh, FDIV(q, 1000.0f));
    return ct_min(1.0f, ct_max(0.0f, FDIV(tr_aq, FADD(tr_aq, tr_air))));
}

extern "C" __global__ void chem_ctrans_grell(
    const unsigned long long* __restrict__ rows,  // float* (nz, ny, nx), nrows
    const int* __restrict__ aq_mode,              // (nrows): 0 fixed, 1 aq_frac
    const float* __restrict__ aq,                 // (nrows, 2)
    const float* __restrict__ t_phy,              // (nz, ny, nx) K
    const float* __restrict__ p_phy,              // (nz, ny, nx) Pa
    const float* __restrict__ qv,                 // (nz, ny, nx) kg/kg
    const float* __restrict__ u_phy,              // (nz, ny, nx) m/s
    const float* __restrict__ v_phy,              // (nz, ny, nx) m/s
    const float* __restrict__ z1in,               // (ny, nx) z_at_w(kts), m
    const float* __restrict__ raincv,             // (ny, nx) mm per step
    float* __restrict__ ws,                       // workspace, CT_NSLOT*(nz+2) per lane
    int* __restrict__ err,                        // [0]: cup_dellas_tr budget fault
    const int nrows, const int wetscav, const float dt,
    const float xl, const float cp, const float g, const float rv,
    const long long col0, const int ncol, const int ncol_total, const int nz)
{
    const int lane = blockIdx.x * blockDim.x + threadIdx.x;
    if (lane >= ncol) return;
    const long long c = col0 + lane;
    const int nb = blockDim.x;
    float* base = ws + (long long)blockIdx.x * CT_NSLOT * (nz + 2) * nb + threadIdx.x;
#define COL(slot) CtCol{base + (long long)(slot) * (nz + 2) * nb, nb}
    CtCol t = COL(S_T), q = COL(S_Q), p = COL(S_P), us = COL(S_US), vs = COL(S_VS);
    CtCol z = COL(S_Z), qes = COL(S_QES), he = COL(S_HE), hes = COL(S_HES), tv = COL(S_TV);
    CtCol qes_cup = COL(S_QESC), q_cup = COL(S_QC_), he_cup = COL(S_HEC);
    CtCol hes_cup = COL(S_HESC), z_cup = COL(S_ZC), p_cup = COL(S_PC);
    CtCol gamma_cup = COL(S_GAMC), t_cup = COL(S_TC), dby = COL(S_DBY);
    CtCol qc = COL(S_QC), qrcd = COL(S_QRCD), pwd = COL(S_PWD), pw = COL(S_PW);
    CtCol hcd = COL(S_HCD), qcd = COL(S_QCD), hc = COL(S_HC), qrc = COL(S_QRC);
    CtCol zu = COL(S_ZU), zd = COL(S_ZD), clw_all = COL(S_CLW), cd = COL(S_CD);
    CtCol cdd = COL(S_CDD), pwdper = COL(S_PWDPER);
    CtCol tracer = COL(S_TR), tre_cup = COL(S_TRE), tr_up = COL(S_TRUP);
    CtCol tr_pw = COL(S_TRPW), tr_pwd = COL(S_TRPWD), tr_dd = COL(S_TRDD);
    CtCol tracert = COL(S_TRT);
#undef COL
    const int ktf = nz;          // MIN(kte, kde-1), kte = kde = nz + 1
    const int kte = nz + 1;
    const float epsilc = 1.e-30f;
    const float tcrit = 258.f;

    // GRELLDRVCT (:228-262)
    float pret = FDIV(raincv[c], dt);
    float aaeq = 0.f;
    if (pret <= 0.f) aaeq = 20.f;
    if (aaeq != 0.f) return;   // ierr = 20 -> pre = 0 -> chem untouched
    const float psur = FMUL(p_phy[c], .01f);
    const float z1 = z1in[c];
    for (int k = 1; k <= ktf; ++k) {
        long long o = (long long)(k - 1) * ncol_total + c;
        p[k] = FMUL(p_phy[o], .01f);
        us[k] = u_phy[o];
        vs[k] = v_phy[o];
        t[k] = t_phy[o];
        float qq = qv[o];
        if (qq < 1.E-08f) qq = 1.E-08f;
        q[k] = qq;
    }

    // CUP_ct (:598-1209), deep cloud.
    const float radius = 12000.f;
    const float entr_rate = FDIV(.2f, radius);
    const float mentrd_rate = 0.f;
    const float mentr_rate = entr_rate;
    for (int k = 1; k <= ktf; ++k) {
        cd[k] = FMUL(0.1f, entr_rate);
        cdd[k] = 0.f;
        clw_all[k] = 0.f;
    }
    const float edtmax = .8f, edtmin = .2f, depth_min = 500.f, cap_maxs = 175.f;
    int kbmax = 1;
    float cap_max_increment = 0.f;
    float edt = 0.f;
    int kstabm = ktf - 1;
    int ierr = 0;
    float cap_max = cap_maxs;
    const float zkbmax = 4000.f, zcutdown = 3000.f, z_detr = 1250.f;
    ct_cup_env(z, qes, he, hes, t, q, p, tv, z1, psur, tcrit, xl, cp, ktf);
    ct_cup_env_clev(t, qes, q, he, hes, z, p, qes_cup, q_cup, he_cup, hes_cup,
                    z_cup, p_cup, gamma_cup, t_cup, psur, z1, xl, rv, cp, ktf);
    int kdet = 0;
    for (int k = 1; k <= ktf - 2; ++k)
        if (z_cup[k] > FADD(zkbmax, z1)) { kbmax = k; break; }
    for (int k = 1; k <= ktf; ++k)
        if (z_cup[k] > FADD(z_detr, z1)) { kdet = k; break; }
    int k22 = ct_maximi(he_cup, 3, kbmax, ierr);
    if (ierr == 0 && k22 >= kbmax) ierr = 2;
    // aaeq is 0 here (the pret <= 0 columns returned above).
    int kbcon = ct_cup_kbcon(cap_max_increment, 1, k22, he_cup, hes_cup, ierr,
                             kbmax, p_cup, cap_max);
    int kstabi = ct_minimi(hes_cup, kbcon, kstabm, ierr);
    if (ierr == 0 && kstabm - 1 > kstabi) {
        for (int k = kstabi; k <= kstabm - 1; ++k) {
            cd[k] = FADD(cd[k - 1], FMUL(1.5f, entr_rate));
            if (cd[k] > FMUL(10.0f, entr_rate)) cd[k] = FMUL(10.0f, entr_rate);
        }
    }
    ct_cup_up_he(k22, z_cup, cd, mentr_rate, he_cup, hc, kbcon, ierr, dby, he,
                 hes_cup, ktf);
    int ktop = ct_cup_ktop(1, dby, kbcon, ierr, ktf);
    int kzdown = 0;
    if (ierr == 0) {
        float zktop = FMUL(FSUB(z_cup[ktop], z1), .6f);
        zktop = ct_min(FADD(zktop, z1), FADD(zcutdown, z1));
        for (int k = 1; k <= ktf; ++k)
            if (z_cup[k] > zktop) { kzdown = k; break; }
    }
    int jmin = ct_minimi(hes_cup, k22, kzdown, ierr);
    // the downdraft-start search (:977-1012, labels 100/101)
    if (ierr == 0) {
        if (jmin <= 3) {
            ierr = 9;
        } else {
            bool again = true;
            while (again) {
                again = false;
                if (jmin - 1 < kdet) kdet = jmin - 1;
                if (jmin >= ktop - 1) jmin = ktop - 2;
                int ki = jmin;
                hcd[ki] = hes_cup[ki];
                float dh = 0.f;
                bool out = false;
                for (int k = ki - 1; k >= 1; --k) {
                    hcd[k] = hes_cup[jmin];
                    float dz = FSUB(z_cup[k + 1], z_cup[k]);
                    dh = FADD(dh, FMUL(dz, FSUB(hcd[k], hes_cup[k])));
                    if (dh > 0.f) {
                        jmin = jmin - 1;
                        if (jmin > 3) { again = true; }
                        else { ierr = 9; }
                        out = true;
                        break;
                    }
                }
                if (!out && jmin <= 3) ierr = 4;
            }
        }
    }
    if (ierr == 0) {
        if (jmin <= 3) ierr = 9;
        if (FADD(-z_cup[kbcon], z_cup[ktop]) < depth_min) ierr = 6;
    }
    ct_cup_up_nms(zu, z_cup, mentr_rate, cd, kbcon, ktop, ierr, k22, ktf);
    ct_cup_dd_nms(zd, z_cup, cdd, mentrd_rate, jmin, ierr, kdet, z1, ktf);
    ct_cup_dd_he(hes_cup, hcd, z_cup, cdd, mentrd_rate, jmin, ierr, he, ktf);
    float pwev = 0.f;
    ct_cup_dd_moisture(zd, hcd, hes_cup, qcd, qes_cup, pwd, q_cup, z_cup, cdd,
                       mentrd_rate, jmin, ierr, gamma_cup, pwev, qrcd, q, xl, ktf);
    float pwav = ct_cup_up_moisture(ierr, z_cup, qc, qrc, pw, kbcon, ktop, cd,
                                    dby, mentr_rate, clw_all, q, gamma_cup, zu,
                                    qes_cup, k22, q_cup, xl, ktf);
    float edtc[3];
    ct_cup_dd_edt(ierr, us, vs, z, ktop, kbcon, p, pwav, pwev, edtmax, edtmin,
                  edtc, ktf);
    if (ierr == 0) edt = edtc[1];
    // pre(i) = 0 where ierr > 0: GRELLDRVCT then zeroes tracert and leaves
    // the column's chem as it was.
    if (ierr != 0) return;
    float pre = pret;
    for (int k = 1; k <= kte; ++k) pwdper[k] = 0.f;
    const float xmb = FDIV(pre, FADD(pwav, FMUL(edt, pwev)));
    for (int k = 1; k <= ktop; ++k)
        pwdper[k] = -FDIV(FMUL(edt, pwd[k]), pwav);
    // cup_up_tracer floors cupclw (= pw) and clw_all on the levels it visits
    // (k = kts+1..ktf-1 within kbcon..ktop+1) before any species reads them.
    for (int k = 2; k <= ktf - 1; ++k) {
        if (k < kbcon || k > ktop + 1) continue;
        if (pw[k] <= 0.f) pw[k] = 0.f;
        if (clw_all[k] <= 0.f) clw_all[k] = 0.f;
    }
    const float c0 = .002f;

    for (int r = 0; r < nrows; ++r) {
        float* chem = reinterpret_cast<float*>(rows[r]);
        const int mode = aq_mode[r];
        const float a0 = aq[2 * r], a1 = aq[2 * r + 1];
        for (int k = 1; k <= ktf; ++k) {
            float x = chem[(long long)(k - 1) * ncol_total + c];
            tracer[k] = ct_max(epsilc, x);
        }
        // cup_env_clev_tr (:1446)
        for (int k = 2; k <= ktf; ++k)
            tre_cup[k] = FMUL(.5f, FADD(tracer[k - 1], tracer[k]));
        tre_cup[1] = tracer[1];
        // cup_up_tracer (:1495), deep: c0 = .002
        for (int k = 1; k <= ktf; ++k) { tr_pw[k] = 0.f; tr_up[k] = tre_cup[k]; }
        for (int k = k22; k <= kbcon - 1; ++k) tr_up[k] = tre_cup[k22];
        for (int k = 2; k <= ktf - 1; ++k) {
            if (k < kbcon || k > ktop + 1) continue;
            float dz = FSUB(z_cup[k], z_cup[k - 1]);
            float num = FADD(FMUL(tr_up[k - 1], FSUB(1.f, FMUL(FMUL(.5f, cd[k]), dz))),
                             FMUL(FMUL(mentr_rate, dz), tracer[k - 1]));
            float den = FSUB(FADD(1.f, FMUL(mentr_rate, dz)), FMUL(FMUL(.5f, cd[k]), dz));
            float up = FDIV(num, den);
            tr_up[k] = ct_max(1.e-16f, up);
            if (wetscav == 1) {
                float dens = FDIV(FMUL(FDIV(FMUL(0.1f, p[k]), t[k]), 28.966f), 8.314472f);
                float ratio = (mode == 1)
                    ? ct_aq_frac(t[k], FMUL(clw_all[k], dens), a0, a1) : a0;
                if (ratio > 0.0f) {
                    float trc = FMUL(ratio, tr_up[k]);
                    float trch = FSUB(tr_up[k], trc);
                    float trcc = FDIV(FSUB(tr_up[k], trch),
                                      FADD(1.f, FMUL(FMUL(c0, dz), zu[k])));
                    tr_pw[k] = FMUL(FMUL(FMUL(c0, dz), trcc), zu[k]);
                    tr_up[k] = FADD(trcc, trch);
                }
            }
        }
        // cup_dd_tracer (:2151): rain re-evaporation, then the downdraft.
        for (int k = 1; k <= ktf; ++k) tr_pwd[k] = 0.f;
        for (int k = ktf; k >= 1; --k) {
            float condensate = tr_pw[k];
            for (int kj = k; kj >= 1; --kj) {
                float evaporate = FMUL(condensate, pwdper[kj]);
                tr_pwd[kj] = FADD(tr_pwd[kj], evaporate);
                condensate = ct_max(0.0f, FSUB(condensate, evaporate));
            }
        }
        for (int k = jmin; k <= ktf; ++k) tr_dd[k] = tre_cup[k];
        for (int ki = jmin - 1; ki >= 1; --ki) {
            float dz = FSUB(z_cup[ki + 1], z_cup[ki]);
            float hcdd = FMUL(FMUL(.5f, cdd[ki]), dz);
            tr_dd[ki] = FDIV(FADD(FMUL(tr_dd[ki + 1], FSUB(1.f, hcdd)),
                                  FMUL(FMUL(mentrd_rate, dz), tracer[ki])),
                             FSUB(FADD(1.f, FMUL(mentrd_rate, dz)), hcdd));
        }
        for (int k = 1; k <= ktf; ++k) tr_dd[k] = FADD(tr_dd[k], tr_pwd[k]);
        // cup_dellabot_tr (:1212)
        for (int k = 1; k <= kte; ++k) tracert[k] = 0.f;
        {
            float dz = FSUB(z_cup[2], z_cup[1]);
            // CUP_ct hands cup_dellabot_tr the layer pressures p, not p_cup,
            // as its p_cup argument (module_ctrans_grell.F:1179).
            float dp = FMUL(100.f, FSUB(p[1], p[2]));
            float detdo1 = FMUL(FMUL(FMUL(edt, zd[2]), cdd[1]), dz);
            float detdo2 = FMUL(edt, zd[1]);
            float entdo = FMUL(FMUL(FMUL(edt, zd[2]), mentrd_rate), dz);
            float subin = -FMUL(edt, zd[2]);
            float s = FADD(FADD(FMUL(FMUL(detdo1, .5f), FADD(tr_dd[1], tr_dd[2])),
                                FMUL(detdo2, tr_dd[1])),
                           FMUL(subin, tre_cup[2]));
            s = FSUB(s, FMUL(entdo, tracer[1]));
            tracert[1] = FMUL(FDIV(FMUL(s, g), dp), xmb);
        }
        // cup_dellas_tr (:1286), deep: kstart = kts + 1
        for (int k = 2; k <= kte; ++k) tracert[k] = 0.f;
        for (int k = 2; k <= ktf - 1; ++k) {
            if (k > ktop) continue;
            float dz = FSUB(z_cup[k + 1], z_cup[k]);
            float detdo = FMUL(FMUL(FMUL(edt, cdd[k]), dz), zd[k + 1]);
            float entdo = FMUL(FMUL(FMUL(edt, mentrd_rate), dz), zd[k + 1]);
            float subin = FSUB(zu[k + 1], FMUL(zd[k + 1], edt));
            float entup = 0.f, detup = 0.f;
            if (k >= kbcon && k < ktop) {
                entup = FMUL(FMUL(mentr_rate, dz), zu[k]);
                detup = FMUL(FMUL(cd[k + 1], dz), zu[k]);
            }
            float subdown = FSUB(zu[k], FMUL(zd[k], edt));
            float entdoj = 0.f, entupk = 0.f, detupk = 0.f;
            if (k == jmin) entdoj = FMUL(edt, zd[k]);
            if (k == k22 - 1) entupk = zu[k22];
            if (k > kdet) detdo = 0.f;
            if (k == ktop) { detupk = zu[ktop]; subin = 0.f; }
            if (k < kbcon) detup = 0.f;
            float totmas = FSUB(subin, subdown);
            totmas = FADD(totmas, detup);
            totmas = FSUB(totmas, entup);
            totmas = FSUB(totmas, entdo);
            totmas = FADD(totmas, detdo);
            totmas = FSUB(totmas, entupk);
            totmas = FSUB(totmas, entdoj);
            totmas = FADD(totmas, detupk);
            if (fabsf(totmas) > 1.e-6f) { err[0] = 1; return; }
            float dp = FMUL(100.f, FSUB(p_cup[k - 1], p_cup[k]));
            float s = FSUB(FMUL(subin, tracer[k + 1]), FMUL(subdown, tracer[k]));
            s = FADD(s, FMUL(FMUL(detup, .5f), FADD(tr_up[k + 1], tr_up[k])));
            s = FADD(s, FMUL(FMUL(detdo, .5f), FADD(tr_dd[k + 1], tr_dd[k])));
            s = FSUB(s, FMUL(entup, tracer[k]));
            s = FSUB(s, FMUL(entdo, tracer[k]));
            s = FSUB(s, FMUL(entupk, tre_cup[k22]));
            s = FSUB(s, FMUL(entdoj, tre_cup[jmin]));
            s = FADD(s, FMUL(detupk, tr_up[ktop]));
            tracert[k] = FMUL(FDIV(FMUL(s, g), dp), xmb);
        }
        // neg_check_ct('deep', iopt 0) (:2324): pret > 0 here.
        {
            float tmin = tracer[1], tmax = tracer[1];
            for (int k = 2; k <= kte - 1; ++k) {
                tmin = ct_min(tmin, tracer[k]);
                tmax = ct_max(tmax, tracer[k]);
            }
            tmin = ct_max(tmin, epsilc);
            float qmemf = 1.f;
            for (int k = 1; k <= ktop; ++k) {
                float qmem = tracert[k];
                if (qmem < 0.f) {
                    float qtest = FADD(tracer[k], FMUL(tracert[k], dt));
                    if (qtest < tmin) {
                        float qmem1 = tracert[k];
                        float qmem2 = FDIV(FSUB(tmin, tracer[k]), dt);
                        qmemf = ct_min(qmemf, FDIV(qmem2, qmem1));
                        qmemf = ct_max(qmemf, 0.f);
                    }
                }
            }
            for (int k = 1; k <= ktop; ++k) tracert[k] = FMUL(tracert[k], qmemf);
            qmemf = 1.f;
            for (int k = 1; k <= ktop; ++k) {
                float qmem = tracert[k];
                if (qmem > 0.f) {
                    float qtest = FADD(tracer[k], FMUL(tracert[k], dt));
                    if (qtest > tmax) {
                        float qmem1 = tracert[k];
                        float qmem2 = FDIV(FSUB(tmax, tracer[k]), dt);
                        qmemf = ct_min(qmemf, FDIV(qmem2, qmem1));
                        qmemf = ct_max(qmemf, 0.f);
                    }
                }
            }
            for (int k = 1; k <= ktop; ++k) tracert[k] = FMUL(tracert[k], qmemf);
        }
        // GRELLDRVCT's deep update (:303-308)
        for (int k = 1; k <= ktf; ++k) {
            long long o = (long long)(k - 1) * ncol_total + c;
            chem[o] = ct_max(epsilc, FADD(chem[o], FMUL(tracert[k], dt)));
        }
    }
}
