// WOOF-OPTIN: gotm
// Copyright by the GOTM-team under the GNU Public License - www.gnu.org
// Original author(s): Karsten Bolding, Hans Burchard, Manuel Ruiz Villarreal, Lars Umlauf
// Original author(s): Lars Umlauf
// Original author(s): Karsten Bolding, Hans Burchard, Lars Umlauf
// Original author(s): Hans Burchard, Karsten Bollding, Lars Umlauf
// Original author(s): Karsten Bolding
// Original author(s): Jorn Bruggeman
// Translated in 2026 to CUDA C++ from GOTM's src/turbulence/turbulence.F90 by optional/gotm/tools/translate.py;
// do not edit. GNU General Public License: see ../../LICENSE and ../../NOTICE.md.

// the module's scalars, in g
enum {
    G_CM0, G_CMSF, G_CDE, G_RCM, G_B1, G_PRANDTL0, G_CRAIG_M, G_SIG_E0, G_TURB_METHOD, G_TKE_METHOD,
    G_LEN_SCALE_METHOD, G_STAB_METHOD, G_K_UBC, G_K_LBC, G_KB_UBC, G_KB_LBC, G_PSI_UBC, G_PSI_LBC, G_UBC_TYPE,
    G_LBC_TYPE, G_CM0_FIX, G_PRANDTL0_FIX, G_CW, G_COMPUTE_KAPPA, G_KAPPA, G_COMPUTE_C3, G_RI_ST, G_LENGTH_LIM,
    G_GALP, G_CONST_NUM, G_CONST_NUH, G_K_MIN, G_EPS_MIN, G_KB_MIN, G_EPSB_MIN, G_COMPUTE_PARAM, G_GEN_M, G_GEN_N,
    G_GEN_P, G_CPSI1, G_CPSI2, G_CPSI3MINUS, G_CPSI3PLUS, G_SIG_KPSI, G_SIG_PSI, G_GEN_D, G_GEN_ALPHA, G_GEN_L,
    G_CE1, G_CE2, G_CE3MINUS, G_CE3PLUS, G_SIG_K, G_SIG_E, G_SIG_PEPS, G_E1, G_E2, G_E3, G_SQ, G_SL, G_MY_LENGTH,
    G_NEW_CONSTR, G_SCND_METHOD, G_KB_METHOD, G_EPSB_METHOD, G_SCND_COEFF, G_CC1, G_CT1, G_CTT, G_CC2, G_CC3, G_CC4,
    G_CC5, G_CC6, G_CT2, G_CT3, G_CT4, G_CT5, G_A1, G_A2, G_A3, G_A4, G_A5, G_AT1, G_AT2, G_AT3, G_AT4, G_AT5,
    G_IW_MODEL, G_ALPHA, G_KLIMIW, G_RICH_CR, G_NUMIW, G_NUHIW, G_NUMSHEAR, G_L_MIN, G_STATUS, G_COUNT,
};
enum {
    GOTM_CONVECTIVE = 0, GOTM_ALGEBRAIC = 1, GOTM_FIRST_ORDER = 2, GOTM_SECOND_ORDER = 3, GOTM_TKE_LOCAL_EQ = 1,
    GOTM_TKE_KEPS = 2, GOTM_TKE_MY = 3, GOTM_CONSTANT = 1, GOTM_MUNKANDERSON = 2, GOTM_SCHUMGERZ = 3,
    GOTM_EIFLERSCHRIMPF = 4, GOTM_PARABOLA = 1, GOTM_TRIANGLE = 2, GOTM_XING = 3, GOTM_ROBERTOUELLET = 4,
    GOTM_BLACKADAR = 5, GOTM_BOUGEAULTANDRE = 6, GOTM_ISPRA_LENGTH = 7, GOTM_DISS_EQ = 8, GOTM_LENGTH_EQ = 9,
    GOTM_GENERIC_EQ = 10, GOTM_DIRICHLET = 0, GOTM_NEUMANN = 1, GOTM_VISCOUS = 0, GOTM_LOGARITHMIC = 1,
    GOTM_INJECTION = 2, GOTM_QUASIEQ = 1, GOTM_WEAKEQKBEQ = 2, GOTM_WEAKEQKB = 3, GOTM_KB_ALGEBRAIC = 1,
    GOTM_KB_DYNAMIC = 2, GOTM_EPSB_ALGEBRAIC = 1, GOTM_EPSB_DYNAMIC = 2,
};

__device__ void init_scnd(COLUMN_ARGS, int scnd_coeff)
{
    rk cc1 = g[G_CC1];
    rk cc2 = g[G_CC2];
    rk cc3 = g[G_CC3];
    rk cc4 = g[G_CC4];
    rk cc5 = g[G_CC5];
    rk cc6 = g[G_CC6];
    rk ct1 = g[G_CT1];
    rk ct2 = g[G_CT2];
    rk ct3 = g[G_CT3];
    rk ct4 = g[G_CT4];
    rk ct5 = g[G_CT5];
    rk ctt = g[G_CTT];
    rk a1 = g[G_A1];
    rk a2 = g[G_A2];
    rk a3 = g[G_A3];
    rk a4 = g[G_A4];
    rk a5 = g[G_A5];
    rk at1 = g[G_AT1];
    rk at2 = g[G_AT2];
    rk at3 = g[G_AT3];
    rk at4 = g[G_AT4];
    rk at5 = g[G_AT5];
    switch (scnd_coeff) {
    case 0: {
        break;
    }
    case 1: {
        cc1 = 3.5999999046325684;
        cc2 = 0.800000011920929;
        cc3 = 1.2000000476837158;
        cc4 = 1.2000000476837158;
        cc5 = 0.0;
        cc6 = 0.5;
        ct1 = 3.0;
        ct2 = 0.33329999446868896;
        ct3 = 0.33329999446868896;
        ct4 = 0.0;
        ct5 = 0.33329999446868896;
        ctt = 0.800000011920929;
        break;
    }
    case 2: {
        cc1 = 6.0;
        cc2 = 0.3199999928474426;
        cc3 = 0.0;
        cc4 = 0.0;
        cc5 = 0.0;
        cc6 = 0.0;
        ct1 = 3.7279999256134033;
        ct2 = 0.0;
        ct3 = 0.0;
        ct4 = 0.0;
        ct5 = 0.0;
        ctt = 0.6101999878883362;
        break;
    }
    case 3: {
        cc1 = 6.0;
        cc2 = 0.3199999928474426;
        cc3 = 0.0;
        cc4 = 0.0;
        cc5 = 0.0;
        cc6 = 0.0;
        ct1 = 3.7279999256134033;
        ct2 = 0.699999988079071;
        ct3 = 0.699999988079071;
        ct4 = 0.0;
        ct5 = 0.20000000298023224;
        ctt = 0.6101999878883362;
        break;
    }
    case 4: {
        cc1 = 3.0;
        cc2 = 0.800000011920929;
        cc3 = 2.0;
        cc4 = 1.1180000305175781;
        cc5 = 0.0;
        cc6 = 0.5;
        ct1 = 3.0;
        ct2 = 0.33329999446868896;
        ct3 = 0.33329999446868896;
        ct4 = 0.0;
        ct5 = 0.33329999446868896;
        ctt = 0.800000011920929;
        break;
    }
    case 5: {
        cc1 = 5.0;
        cc2 = 0.800000011920929;
        cc3 = 1.968000054359436;
        cc4 = 1.1360000371932983;
        cc5 = 0.0;
        cc6 = 0.4000000059604645;
        ct1 = 5.949999809265137;
        ct2 = 0.6000000238418579;
        ct3 = 1.0;
        ct4 = 0.0;
        ct5 = 0.33329999446868896;
        ctt = 0.7200000286102295;
        break;
    }
    case 6: {
        cc1 = 5.0;
        cc2 = 0.6983000040054321;
        cc3 = 1.9664000272750854;
        cc4 = 1.093999981880188;
        cc5 = 0.0;
        cc6 = 0.4950000047683716;
        ct1 = 5.599999904632568;
        ct2 = 0.6000000238418579;
        ct3 = 1.0;
        ct4 = 0.0;
        ct5 = 0.33329999446868896;
        ctt = 0.47699999809265137;
        break;
    }
    case 7: {
        cc1 = 5.0;
        cc2 = 0.79830002784729;
        cc3 = 1.968000054359436;
        cc4 = 1.1360000371932983;
        cc5 = 0.0;
        cc6 = 0.5;
        ct1 = 5.519999980926514;
        ct2 = 0.2134000062942505;
        ct3 = 0.3569999933242798;
        ct4 = 0.0;
        ct5 = 0.33329999446868896;
        ctt = 0.8199999928474426;
        break;
    }
    default: {
        { g[G_STATUS] = 1.0; return; }
        break;
    }
    }
    a1 = S(0.6666666865348816, D(cc2, 2.0));
    a2 = S(1.0, D(cc3, 2.0));
    a3 = S(1.0, D(cc4, 2.0));
    a4 = D(cc5, 2.0);
    a5 = S(0.5, D(cc6, 2.0));
    at1 = S(1.0, ct2);
    at2 = S(1.0, ct3);
    at3 = M(2.0, S(1.0, ct4));
    at4 = M(2.0, S(1.0, ct5));
    at5 = M(M(2.0, ctt), S(1.0, ct5));
    g[G_CC1] = cc1;
    g[G_CT1] = ct1;
    g[G_CTT] = ctt;
    g[G_CC2] = cc2;
    g[G_CC3] = cc3;
    g[G_CC4] = cc4;
    g[G_CC5] = cc5;
    g[G_CC6] = cc6;
    g[G_CT2] = ct2;
    g[G_CT3] = ct3;
    g[G_CT4] = ct4;
    g[G_CT5] = ct5;
    g[G_A1] = a1;
    g[G_A2] = a2;
    g[G_A3] = a3;
    g[G_A4] = a4;
    g[G_A5] = a5;
    g[G_AT1] = at1;
    g[G_AT2] = at2;
    g[G_AT3] = at3;
    g[G_AT4] = at4;
    g[G_AT5] = at5;
}

__device__ void generate_model(COLUMN_ARGS)
{
    const int tke_method = (int)g[G_TKE_METHOD];
    const rk gen_d = g[G_GEN_D];
    const rk gen_alpha = g[G_GEN_ALPHA];
    const rk gen_l = g[G_GEN_L];
    rk cpsi1 = g[G_CPSI1];
    const rk gen_m = g[G_GEN_M];
    rk sig_kpsi = g[G_SIG_KPSI];
    const rk rcm = g[G_RCM];
    const rk cm0 = g[G_CM0];
    rk sig_k = g[G_SIG_K];
    const rk kappa = g[G_KAPPA];
    rk gen_n = g[G_GEN_N];
    rk sig_psi = g[G_SIG_PSI];
    rk cpsi2 = g[G_CPSI2];
    const bool compute_c3 = g[G_COMPUTE_C3] != 0.0;
    rk cpsi3minus = g[G_CPSI3MINUS];
    rk ri_st = g[G_RI_ST];
    rk cpsi3plus = g[G_CPSI3PLUS];
    const rk ce3plus = g[G_CE3PLUS];
    rk rad = 0.0;
    if (tke_method != GOTM_TKE_KEPS) {
        { g[G_STATUS] = 1.0; return; }
    }
    if (gen_d > 0.0) {
        { g[G_STATUS] = 1.0; return; }
    }
    if (gen_alpha > 0.0) {
        { g[G_STATUS] = 1.0; return; }
    }
    if (gen_l < 0.0) {
        { g[G_STATUS] = 1.0; return; }
    }
    cpsi1 = gen_m;
    sig_kpsi = D(M(1.5, gotm_square(M(gen_alpha, gen_l))), M(rcm, gotm_square(cm0)));
    sig_k = sig_kpsi;
    rad = A(M(M(M(M(M(M(8.0, glibc_pow(gen_alpha, 2.0)), glibc_pow(gen_l, 2.0)), glibc_pow(A(2.0, gen_d), 2.0)), S(M(rcm, glibc_pow(kappa, 2.0)), glibc_pow(gen_l, 2.0))), gen_m), A(1.0, M(2.0, gen_m))), glibc_pow(A(-M(M(M(M(4.0, gen_d), rcm), glibc_pow(kappa, 2.0)), gen_m), M(M(M(gen_alpha, glibc_pow(gen_l, 2.0)), A(2.0, gen_d)), A(1.0, M(4.0, gen_m)))), 2.0));
    if (rad > 0.0) {
        gen_n = -M(D(1.0, M(M(4.0, A(2.0, gen_d)), S(M(rcm, glibc_pow(kappa, 2.0)), glibc_pow(gen_l, 2.0)))), A(S(M(M(M(M(4.0, gen_d), rcm), glibc_pow(kappa, 2.0)), gen_m), M(M(M(gen_alpha, glibc_pow(gen_l, 2.0)), A(2.0, gen_d)), A(1.0, M(4.0, gen_m)))), SQRT(rad)));
    } else {
        { g[G_STATUS] = 1.0; return; }
    }
    if (gen_n > 0.0) {
        { g[G_STATUS] = 1.0; return; }
    }
    sig_psi = D(M(M(M(2.0, glibc_pow(kappa, 2.0)), gen_d), gen_n), M(gotm_square(cm0), A(gen_d, 2.0)));
    if (sig_psi < 0.0) {
        { g[G_STATUS] = 1.0; return; }
    }
    cpsi2 = A(D(M(gotm_square(gen_n), gotm_square(kappa)), M(gotm_square(cm0), sig_psi)), cpsi1);
    if (compute_c3) {
        cpsi3minus = compute_cpsi3(COLUMN, cpsi1, cpsi2, ri_st);
    } else {
        ri_st = compute_rist(COLUMN, cpsi1, cpsi2, cpsi3minus);
    }
    cpsi3plus = A(M(S(1.5, ce3plus), gen_n), gen_m);
    g[G_RI_ST] = ri_st;
    g[G_GEN_N] = gen_n;
    g[G_CPSI1] = cpsi1;
    g[G_CPSI2] = cpsi2;
    g[G_CPSI3MINUS] = cpsi3minus;
    g[G_CPSI3PLUS] = cpsi3plus;
    g[G_SIG_KPSI] = sig_kpsi;
    g[G_SIG_PSI] = sig_psi;
    g[G_SIG_K] = sig_k;
}

__device__ void analyse_model(COLUMN_ARGS)
{
    const int len_scale_method = (int)g[G_LEN_SCALE_METHOD];
    rk kappa = g[G_KAPPA];
    const bool compute_kappa = g[G_COMPUTE_KAPPA] != 0.0;
    rk gen_l = g[G_GEN_L];
    rk gen_alpha = g[G_GEN_ALPHA];
    const rk cm0 = g[G_CM0];
    const rk rcm = g[G_RCM];
    rk sig_k = g[G_SIG_K];
    rk sig_e = g[G_SIG_E];
    const rk ce2 = g[G_CE2];
    const rk ce1 = g[G_CE1];
    const bool sig_peps = g[G_SIG_PEPS] != 0.0;
    rk sig_e0 = g[G_SIG_E0];
    rk craig_m = g[G_CRAIG_M];
    const rk cmsf = g[G_CMSF];
    rk gen_d = g[G_GEN_D];
    const bool compute_c3 = g[G_COMPUTE_C3] != 0.0;
    rk ce3minus = g[G_CE3MINUS];
    rk ri_st = g[G_RI_ST];
    const rk sig_psi = g[G_SIG_PSI];
    const rk cpsi2 = g[G_CPSI2];
    const rk cpsi1 = g[G_CPSI1];
    const rk gen_n = g[G_GEN_N];
    const rk sig_kpsi = g[G_SIG_KPSI];
    const rk gen_m = g[G_GEN_M];
    rk cpsi3minus = g[G_CPSI3MINUS];
    rk cpsi3plus = g[G_CPSI3PLUS];
    const rk ce3plus = g[G_CE3PLUS];
    rk e2 = g[G_E2];
    const rk e1 = g[G_E1];
    const rk sl = g[G_SL];
    const rk b1 = g[G_B1];
    const rk sq = g[G_SQ];
    rk e3 = g[G_E3];
    rk rad = 0.0;
    rk one = 1.0;
    switch (len_scale_method) {
    case GOTM_PARABOLA: {
        if (compute_kappa) kappa = 0.4000000059604645;
        gen_l = kappa;
        gen_alpha = -SQRT(D(M(M(M(0.6666666865348816, glibc_pow(cm0, 2.0)), rcm), sig_k), glibc_pow(gen_l, 2.0)));
        break;
    }
    case GOTM_TRIANGLE: {
        if (compute_kappa) kappa = 0.4000000059604645;
        gen_l = kappa;
        gen_alpha = -SQRT(D(M(M(M(0.6666666865348816, glibc_pow(cm0, 2.0)), rcm), sig_k), glibc_pow(gen_l, 2.0)));
        break;
    }
    case GOTM_XING: {
        if (compute_kappa) kappa = 0.4000000059604645;
        gen_l = kappa;
        gen_alpha = -SQRT(D(M(M(M(0.6666666865348816, glibc_pow(cm0, 2.0)), rcm), sig_k), glibc_pow(gen_l, 2.0)));
        break;
    }
    case GOTM_ROBERTOUELLET: {
        if (compute_kappa) kappa = 0.4000000059604645;
        break;
    }
    case GOTM_BLACKADAR: {
        if (compute_kappa) kappa = 0.4000000059604645;
        gen_l = kappa;
        gen_alpha = -SQRT(D(M(M(M(0.6666666865348816, glibc_pow(cm0, 2.0)), rcm), sig_k), glibc_pow(gen_l, 2.0)));
        break;
    }
    case GOTM_BOUGEAULTANDRE: {
        if (compute_kappa) kappa = 0.4000000059604645;
        gen_l = kappa;
        gen_alpha = -SQRT(D(M(M(M(0.6666666865348816, glibc_pow(cm0, 2.0)), rcm), sig_k), glibc_pow(gen_l, 2.0)));
        break;
    }
    case GOTM_ISPRA_LENGTH: {
        if (compute_kappa) kappa = 0.4000000059604645;
        gen_l = kappa;
        gen_alpha = -SQRT(D(M(M(M(0.6666666865348816, glibc_pow(cm0, 2.0)), rcm), sig_k), glibc_pow(gen_l, 2.0)));
        break;
    }
    case GOTM_DISS_EQ: {
        if (compute_kappa) {
            rad = M(sig_e, S(ce2, ce1));
            if (rad > 0.0) {
                kappa = M(cm0, SQRT(rad));
            } else {
                { g[G_STATUS] = 1.0; return; }
            }
            if (sig_peps) {
                { g[G_STATUS] = 1.0; return; }
            }
            sig_e0 = sig_e;
        } else {
            sig_e = D(D(gotm_square(kappa), S(ce2, ce1)), gotm_square(cm0));
            if (sig_peps) {
                craig_m = SQRT(D(M(M(1.5, gotm_square(cmsf)), sig_k), gotm_square(kappa)));
                sig_e0 = D(M(M(A(M(1.3333333730697632, craig_m), 1.0), A(craig_m, 1.0)), gotm_square(kappa)), M(ce2, gotm_square(cmsf)));
            } else {
                sig_e0 = sig_e;
            }
        }
        gen_d = D(1.0, S(1.0, ce2));
        gen_alpha = D(M(4.0, SQRT(sig_k)), S(M(7.0, SQRT(sig_k)), SQRT(A(sig_k, M(M(24.0, sig_e0), ce2)))));
        gen_l = M(M(cm0, SQRT(rcm)), SQRT(D(S(A(M(25.0, sig_k), M(M(12.0, sig_e0), ce2)), M(7.0, SQRT(M(sig_k, A(sig_k, M(M(24.0, sig_e0), ce2)))))), 12.0)));
        if (compute_c3) {
            ce3minus = compute_cpsi3(COLUMN, ce1, ce2, ri_st);
        } else {
            ri_st = compute_rist(COLUMN, ce1, ce2, ce3minus);
        }
        break;
    }
    case GOTM_GENERIC_EQ: {
        rad = D(M(sig_psi, S(cpsi2, cpsi1)), glibc_pow(gen_n, 2.0));
        if (rad > 0.0) {
            kappa = M(cm0, SQRT(rad));
        } else {
            { g[G_STATUS] = 1.0; return; }
        }
        sig_k = sig_kpsi;
        gen_d = -D(M(2.0, gen_n), S(A(M(2.0, gen_m), gen_n), M(2.0, cpsi2)));
        gen_alpha = -D(M(M(4.0, gen_n), SQRT(sig_k)), S(M(A(1.0, M(4.0, gen_m)), SQRT(sig_k)), SQRT(A(sig_k, M(M(24.0, sig_psi), cpsi2)))));
        gen_l = M(M(cm0, SQRT(rcm)), SQRT(D(S(A(M(A(A(1.0, M(4.0, gen_m)), M(8.0, gotm_square(gen_m))), sig_k), M(M(12.0, sig_psi), cpsi2)), M(A(1.0, M(4.0, gen_m)), SQRT(M(sig_k, A(sig_k, M(M(24.0, sig_psi), cpsi2)))))), M(12.0, glibc_pow(gen_n, 2.0)))));
        if (compute_c3) {
            cpsi3minus = compute_cpsi3(COLUMN, cpsi1, cpsi2, ri_st);
        } else {
            ri_st = compute_rist(COLUMN, cpsi1, cpsi2, cpsi3minus);
        }
        cpsi3plus = A(M(S(1.5, ce3plus), gen_n), gen_m);
        break;
    }
    case GOTM_LENGTH_EQ: {
        if (compute_kappa) {
            rad = D(A(S(e2, e1), 1.0), M(sl, b1));
            if (rad > 0.0) {
                kappa = SQRT(rad);
            } else {
                { g[G_STATUS] = 1.0; return; }
            }
        } else {
            e2 = S(A(M(M(gotm_square(kappa), b1), sl), e1), 1.0);
        }
        gen_d = (-1.0);
        gen_alpha = D(A(M(M(M(5.0, kappa), SQRT(b1)), sl), SQRT(A(M(M(12.0, e2), S(M(2.0, sl), sq)), M(M(M(b1, glibc_pow(kappa, 2.0)), sl), A(sl, M(12.0, sq)))))), M(M(M(3.0, kappa), SQRT(b1)), S(sq, M(2.0, sl))));
        gen_l = M(kappa, SQRT(D(S(A(M(M(6.0, e2), S(M(2.0, sl), sq)), M(M(M(b1, glibc_pow(kappa, 2.0)), sl), A(M(13.0, sl), M(6.0, sq)))), M(M(M(M(5.0, SQRT(b1)), kappa), sl), SQRT(A(M(M(12.0, e2), S(M(2.0, sl), sq)), M(M(M(b1, glibc_pow(kappa, 2.0)), sl), A(sl, M(12.0, sq))))))), M(M(6.0, sq), glibc_pow(S(e2, M(M(b1, glibc_pow(kappa, 2.0)), sl)), 2.0)))));
        if (compute_c3) {
            e3 = compute_cpsi3(COLUMN, e1, one, ri_st);
        } else {
            ri_st = compute_rist(COLUMN, e1, one, e3);
        }
        break;
    }
    default: {
        break;
    }
    }
    g[G_CRAIG_M] = craig_m;
    g[G_SIG_E0] = sig_e0;
    g[G_KAPPA] = kappa;
    g[G_RI_ST] = ri_st;
    g[G_CPSI3MINUS] = cpsi3minus;
    g[G_CPSI3PLUS] = cpsi3plus;
    g[G_GEN_D] = gen_d;
    g[G_GEN_ALPHA] = gen_alpha;
    g[G_GEN_L] = gen_l;
    g[G_CE3MINUS] = ce3minus;
    g[G_SIG_K] = sig_k;
    g[G_SIG_E] = sig_e;
    g[G_E2] = e2;
    g[G_E3] = e3;
}

__device__ void do_turbulence(COLUMN_ARGS, int nlev, rk dt, rk depth, rk u_taus, rk u_taub, rk z0s, rk z0b)
{
    const int turb_method = (int)g[G_TURB_METHOD];
    const int scnd_method = (int)g[G_SCND_METHOD];
    switch (turb_method) {
    case GOTM_ALGEBRAIC: {
        { g[G_STATUS] = 1.0; return; }
        break;
    }
    case GOTM_FIRST_ORDER: {
        production(COLUMN, nlev);
        alpha_mnb(COLUMN, nlev);
        stabilityfunctions(COLUMN, nlev);
        do_tke(COLUMN, nlev, dt, u_taus, u_taub, z0s, z0b);
        do_lengthscale(COLUMN, nlev, dt, depth, u_taus, u_taub, z0s, z0b);
        kolpran(COLUMN, nlev);
        internal_wave(COLUMN, nlev);
        break;
    }
    case GOTM_SECOND_ORDER: {
        production(COLUMN, nlev);
        switch (scnd_method) {
        case GOTM_QUASIEQ: {
            alpha_mnb(COLUMN, nlev);
            cmue_d(COLUMN, nlev);
            do_tke(COLUMN, nlev, dt, u_taus, u_taub, z0s, z0b);
            do_kb(COLUMN, nlev, dt, u_taus, u_taub, z0s, z0b);
            do_lengthscale(COLUMN, nlev, dt, depth, u_taus, u_taub, z0s, z0b);
            do_epsb(COLUMN, nlev, dt, u_taus, u_taub, z0s, z0b);
            alpha_mnb(COLUMN, nlev);
            kolpran(COLUMN, nlev);
            break;
        }
        case GOTM_WEAKEQKBEQ: {
            alpha_mnb(COLUMN, nlev);
            cmue_c(COLUMN, nlev);
            do_tke(COLUMN, nlev, dt, u_taus, u_taub, z0s, z0b);
            do_kb(COLUMN, nlev, dt, u_taus, u_taub, z0s, z0b);
            do_lengthscale(COLUMN, nlev, dt, depth, u_taus, u_taub, z0s, z0b);
            do_epsb(COLUMN, nlev, dt, u_taus, u_taub, z0s, z0b);
            alpha_mnb(COLUMN, nlev);
            kolpran(COLUMN, nlev);
            break;
        }
        case GOTM_WEAKEQKB: {
            { g[G_STATUS] = 1.0; return; }
            break;
        }
        default: {
            { g[G_STATUS] = 1.0; return; }
            break;
        }
        }
        break;
    }
    default: {
        { g[G_STATUS] = 1.0; return; }
        break;
    }
    }
}

__device__ void do_tke(COLUMN_ARGS, int nlev, rk dt, rk u_taus, rk u_taub, rk z0s, rk z0b)
{
    const int tke_method = (int)g[G_TKE_METHOD];
    switch (tke_method) {
    case GOTM_TKE_LOCAL_EQ: {
        tkealgebraic(COLUMN, nlev, u_taus, u_taub);
        break;
    }
    case GOTM_TKE_KEPS: {
        tkeeq(COLUMN, nlev, dt, u_taus, u_taub, z0s, z0b);
        break;
    }
    case GOTM_TKE_MY: {
        q2over2eq(COLUMN, nlev, dt, u_taus, u_taub, z0s, z0b);
        break;
    }
    default: {
        break;
    }
    }
}

__device__ void do_kb(COLUMN_ARGS, int nlev, rk dt, rk u_taus, rk u_taub, rk z0s, rk z0b)
{
    const int kb_method = (int)g[G_KB_METHOD];
    switch (kb_method) {
    case GOTM_KB_ALGEBRAIC: {
        kbalgebraic(COLUMN, nlev);
        break;
    }
    case GOTM_KB_DYNAMIC: {
        kbeq(COLUMN, nlev, dt, u_taus, u_taub, z0s, z0b);
        break;
    }
    default: {
        { g[G_STATUS] = 1.0; return; }
        break;
    }
    }
}

__device__ void do_lengthscale(COLUMN_ARGS, int nlev, rk dt, rk depth, rk u_taus, rk u_taub, rk z0s, rk z0b)
{
    const int len_scale_method = (int)g[G_LEN_SCALE_METHOD];
    switch (len_scale_method) {
    case GOTM_DISS_EQ: {
        dissipationeq(COLUMN, nlev, dt, u_taus, u_taub, z0s, z0b);
        break;
    }
    case GOTM_GENERIC_EQ: {
        genericeq(COLUMN, nlev, dt, u_taus, u_taub, z0s, z0b);
        break;
    }
    case GOTM_LENGTH_EQ: {
        lengthscaleeq(COLUMN, nlev, dt, depth, u_taus, u_taub, z0s, z0b);
        break;
    }
    case GOTM_BOUGEAULTANDRE: {
        potentialml(COLUMN, nlev, z0b, z0s, depth);
        break;
    }
    default: {
        algebraiclength(COLUMN, len_scale_method, nlev, z0b, z0s, depth);
        break;
    }
    }
}

__device__ void do_epsb(COLUMN_ARGS, int nlev, rk dt, rk u_taus, rk u_taub, rk z0s, rk z0b)
{
    const int epsb_method = (int)g[G_EPSB_METHOD];
    switch (epsb_method) {
    case GOTM_EPSB_ALGEBRAIC: {
        epsbalgebraic(COLUMN, nlev);
        break;
    }
    case GOTM_EPSB_DYNAMIC: {
        { g[G_STATUS] = 1.0; return; }
        break;
    }
    default: {
        { g[G_STATUS] = 1.0; return; }
        break;
    }
    }
}

__device__ void kolpran(COLUMN_ARGS, int nlev)
{
    int i = 0;
    rk x = 0.0;
    for (i = 0; i <= nlev; ++i) {
        x = M(SQRT(V(F_TKE, i)), V(F_L, i));
        V(F_NUM, i) = M(V(F_CMUE1, i), x);
        V(F_NUH, i) = M(V(F_CMUE2, i), x);
    }
}

__device__ void stabilityfunctions(COLUMN_ARGS, int nlev)
{
    const int stab_method = (int)g[G_STAB_METHOD];
    const rk cm0_fix = g[G_CM0_FIX];
    const rk prandtl0_fix = g[G_PRANDTL0_FIX];
    switch (stab_method) {
    case GOTM_CONSTANT: {
        for (int k = 0; k <= nlev; ++k) V(F_CMUE1, k) = cm0_fix;
        for (int k = 0; k <= nlev; ++k) V(F_CMUE2, k) = D(cm0_fix, prandtl0_fix);
        break;
    }
    case GOTM_MUNKANDERSON: {
        cmue_ma(COLUMN, nlev);
        break;
    }
    case GOTM_SCHUMGERZ: {
        cmue_sg(COLUMN, nlev);
        break;
    }
    case GOTM_EIFLERSCHRIMPF: {
        cmue_rf(COLUMN, nlev);
        break;
    }
    default: {
        { g[G_STATUS] = 1.0; return; }
        break;
    }
    }
    V(F_CMUE1, 0) = V(F_CMUE1, 1);
    V(F_CMUE1, nlev) = V(F_CMUE1, nlev - 1);
    V(F_CMUE2, 0) = V(F_CMUE2, 1);
    V(F_CMUE2, nlev) = V(F_CMUE2, nlev - 1);
}

__device__ void compute_cm0(COLUMN_ARGS, int turb_method, int stab_method, int scnd_method)
{
    rk cm0 = g[G_CM0];
    const rk cm0_fix = g[G_CM0_FIX];
    rk cmsf = g[G_CMSF];
    const rk cc2 = g[G_CC2];
    const rk cc4 = g[G_CC4];
    const rk cc1 = g[G_CC1];
    const rk a2 = g[G_A2];
    rk a1 = 0.0;
    rk a3 = 0.0;
    rk n = 0.0;
    if (turb_method == GOTM_FIRST_ORDER) {
        switch (stab_method) {
        case GOTM_CONSTANT: {
            cm0 = cm0_fix;
            cmsf = cm0_fix;
            break;
        }
        case GOTM_MUNKANDERSON: {
            cm0 = cm0_fix;
            cmsf = cm0_fix;
            break;
        }
        case GOTM_SCHUMGERZ: {
            cm0 = cm0_fix;
            cmsf = cm0_fix;
            break;
        }
        case GOTM_EIFLERSCHRIMPF: {
            cm0 = cm0_fix;
            cmsf = cm0_fix;
            break;
        }
        default: {
            { g[G_STATUS] = 1.0; return; }
            break;
        }
        }
    }
    if (turb_method == GOTM_SECOND_ORDER) {
        a1 = S(0.6666666865348816, D(cc2, 2.0));
        a3 = S(1.0, D(cc4, 2.0));
        n = D(cc1, 2.0);
        cm0 = glibc_pow(D(A(S(glibc_pow(a2, 2.0), M(3.0, glibc_pow(a3, 2.0))), M(M(3.0, a1), n)), M(3.0, glibc_pow(n, 2.0))), 0.25);
        cmsf = D(D(a1, n), gotm_powi(cm0, 3));
    }
    g[G_CM0] = cm0;
    g[G_CMSF] = cmsf;
}

__device__ rk k_bc(COLUMN_ARGS, int bc, int type, rk zi, rk z0, rk u_tau)
{
    const rk cm0 = g[G_CM0];
    const rk cw = g[G_CW];
    const rk sig_k = g[G_SIG_K];
    const rk cmsf = g[G_CMSF];
    const rk gen_alpha = g[G_GEN_ALPHA];
    const rk gen_l = g[G_GEN_L];
    rk k = 0.0;
    rk f_k = 0.0;
    rk result = 0.0;
    switch (type) {
    case GOTM_VISCOUS: {
        { g[G_STATUS] = 1.0; return result; }
        break;
    }
    case GOTM_LOGARITHMIC: {
        if (bc == GOTM_DIRICHLET) {
            result = D(glibc_pow(u_tau, 2.0), glibc_pow(cm0, 2.0));
        } else {
            result = 0.0;
        }
        break;
    }
    case GOTM_INJECTION: {
        f_k = fk_craig(COLUMN, u_tau, cw);
        k = D(glibc_pow(-D(M(sig_k, f_k), M(M(cmsf, gen_alpha), gen_l)), 0.6666666865348816), glibc_pow(z0, gen_alpha));
        if (bc == GOTM_DIRICHLET) {
            result = M(k, glibc_pow(A(zi, z0), gen_alpha));
        } else {
            result = -M(M(M(M(D(cmsf, sig_k), glibc_pow(k, 1.5)), gen_alpha), gen_l), glibc_pow(A(zi, z0), M(1.5, gen_alpha)));
        }
        break;
    }
    default: {
        break;
    }
    }
    return result;
}

__device__ rk q2over2_bc(COLUMN_ARGS, int bc, int type, rk zi, rk z0, rk u_tau)
{
    const rk b1 = g[G_B1];
    const rk cw = g[G_CW];
    const rk sq = g[G_SQ];
    const rk gen_alpha = g[G_GEN_ALPHA];
    const rk gen_l = g[G_GEN_L];
    rk k = 0.0;
    rk f_k = 0.0;
    rk result = 0.0;
    switch (type) {
    case GOTM_VISCOUS: {
        { g[G_STATUS] = 1.0; return result; }
        break;
    }
    case GOTM_LOGARITHMIC: {
        if (bc == GOTM_DIRICHLET) {
            result = D(M(glibc_pow(u_tau, 2.0), glibc_pow(b1, 0.6666666865348816)), 2.0);
        } else {
            result = 0.0;
        }
        break;
    }
    case GOTM_INJECTION: {
        f_k = fk_craig(COLUMN, u_tau, cw);
        k = D(glibc_pow(-D(f_k, M(M(M(1.4142135381698608, sq), gen_alpha), gen_l)), 0.6666666865348816), glibc_pow(z0, gen_alpha));
        if (bc == GOTM_DIRICHLET) {
            result = M(k, glibc_pow(A(zi, z0), gen_alpha));
        } else {
            result = -M(M(M(M(M(1.4142135381698608, sq), glibc_pow(k, 1.5)), gen_alpha), gen_l), glibc_pow(A(zi, z0), M(1.5, gen_alpha)));
        }
        break;
    }
    default: {
        break;
    }
    }
    return result;
}

__device__ rk epsilon_bc(COLUMN_ARGS, int bc, int type, rk zi, rk ki, rk z0, rk u_tau)
{
    const rk cde = g[G_CDE];
    const rk kappa = g[G_KAPPA];
    const rk cm0 = g[G_CM0];
    const rk sig_e = g[G_SIG_E];
    const rk cw = g[G_CW];
    const rk sig_k = g[G_SIG_K];
    const rk cmsf = g[G_CMSF];
    const rk gen_alpha = g[G_GEN_ALPHA];
    const rk gen_l = g[G_GEN_L];
    const rk sig_e0 = g[G_SIG_E0];
    rk k = 0.0;
    rk f_k = 0.0;
    rk result = 0.0;
    switch (type) {
    case GOTM_VISCOUS: {
        { g[G_STATUS] = 1.0; return result; }
        break;
    }
    case GOTM_LOGARITHMIC: {
        if (bc == GOTM_DIRICHLET) {
            result = D(M(cde, glibc_pow(ki, 1.5)), M(kappa, A(zi, z0)));
        } else {
            result = D(M(glibc_pow(cm0, 4.0), glibc_pow(ki, 2.0)), M(sig_e, A(zi, z0)));
        }
        break;
    }
    case GOTM_INJECTION: {
        f_k = fk_craig(COLUMN, u_tau, cw);
        k = D(glibc_pow(-D(M(sig_k, f_k), M(M(cmsf, gen_alpha), gen_l)), 0.6666666865348816), glibc_pow(z0, gen_alpha));
        if (bc == GOTM_DIRICHLET) {
            result = M(D(M(cde, glibc_pow(k, 1.5)), gen_l), glibc_pow(A(zi, z0), S(M(1.5, gen_alpha), 1.0)));
        } else {
            result = -M(M(M(D(M(cmsf, cde), sig_e0), glibc_pow(k, 2.0)), S(M(1.5, gen_alpha), 1.0)), glibc_pow(A(zi, z0), S(M(2.0, gen_alpha), 1.0)));
        }
        break;
    }
    default: {
        break;
    }
    }
    return result;
}

__device__ rk psi_bc(COLUMN_ARGS, int bc, int type, rk zi, rk ki, rk z0, rk u_tau)
{
    const rk cm0 = g[G_CM0];
    const rk gen_p = g[G_GEN_P];
    const rk kappa = g[G_KAPPA];
    const rk gen_n = g[G_GEN_N];
    const rk gen_m = g[G_GEN_M];
    const rk sig_psi = g[G_SIG_PSI];
    const rk cw = g[G_CW];
    const rk sig_k = g[G_SIG_K];
    const rk cmsf = g[G_CMSF];
    const rk gen_alpha = g[G_GEN_ALPHA];
    const rk gen_l = g[G_GEN_L];
    rk k = 0.0;
    rk f_k = 0.0;
    rk result = 0.0;
    switch (type) {
    case GOTM_VISCOUS: {
        { g[G_STATUS] = 1.0; return result; }
        break;
    }
    case GOTM_LOGARITHMIC: {
        if (bc == GOTM_DIRICHLET) {
            result = M(M(M(glibc_pow(cm0, gen_p), glibc_pow(kappa, gen_n)), glibc_pow(ki, gen_m)), glibc_pow(A(zi, z0), gen_n));
        } else {
            result = -M(M(D(M(M(gen_n, glibc_pow(cm0, A(gen_p, 1.0))), glibc_pow(kappa, A(gen_n, 1.0))), sig_psi), glibc_pow(ki, A(gen_m, 0.5))), glibc_pow(A(zi, z0), gen_n));
        }
        break;
    }
    case GOTM_INJECTION: {
        f_k = fk_craig(COLUMN, u_tau, cw);
        k = D(glibc_pow(-D(M(sig_k, f_k), M(M(cmsf, gen_alpha), gen_l)), 0.6666666865348816), glibc_pow(z0, gen_alpha));
        if (bc == GOTM_DIRICHLET) {
            result = M(M(M(glibc_pow(cm0, gen_p), glibc_pow(k, gen_m)), glibc_pow(gen_l, gen_n)), glibc_pow(A(zi, z0), A(M(gen_m, gen_alpha), gen_n)));
        } else {
            result = -M(M(M(D(M(M(A(M(gen_m, gen_alpha), gen_n), cmsf), glibc_pow(cm0, gen_p)), sig_psi), glibc_pow(k, A(gen_m, 0.5))), glibc_pow(gen_l, A(gen_n, 1.0))), glibc_pow(A(zi, z0), A(M(A(gen_m, 0.5), gen_alpha), gen_n)));
        }
        break;
    }
    default: {
        break;
    }
    }
    return result;
}

__device__ rk q2l_bc(COLUMN_ARGS, int bc, int type, rk zi, rk ki, rk z0, rk u_tau)
{
    const rk kappa = g[G_KAPPA];
    const rk sl = g[G_SL];
    const rk cw = g[G_CW];
    const rk sq = g[G_SQ];
    const rk gen_alpha = g[G_GEN_ALPHA];
    const rk gen_l = g[G_GEN_L];
    rk k = 0.0;
    rk f_k = 0.0;
    rk result = 0.0;
    switch (type) {
    case GOTM_VISCOUS: {
        { g[G_STATUS] = 1.0; return result; }
        break;
    }
    case GOTM_LOGARITHMIC: {
        if (bc == GOTM_DIRICHLET) {
            result = M(M(M(2.0, kappa), ki), A(zi, z0));
        } else {
            result = -M(M(M(M(2.8284270763397217, sl), glibc_pow(kappa, 2.0)), glibc_pow(ki, 1.5)), A(zi, z0));
        }
        break;
    }
    case GOTM_INJECTION: {
        f_k = fk_craig(COLUMN, u_tau, cw);
        k = D(glibc_pow(-D(f_k, M(M(M(1.4142135381698608, sq), gen_alpha), gen_l)), 0.6666666865348816), glibc_pow(z0, gen_alpha));
        if (bc == GOTM_DIRICHLET) {
            result = M(M(M(2.0, k), gen_l), glibc_pow(A(zi, z0), A(gen_alpha, 1.0)));
        } else {
            result = -M(M(M(M(M(2.8284270763397217, sl), A(gen_alpha, 1.0)), glibc_pow(k, 1.5)), glibc_pow(gen_l, 2.0)), glibc_pow(A(zi, z0), A(M(1.5, gen_alpha), 1.0)));
        }
        break;
    }
    default: {
        break;
    }
    }
    return result;
}
