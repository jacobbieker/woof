// WOOF-OPTIN: gotm
// Copyright by the GOTM-team under the GNU Public License - www.gnu.org
// Original author(s): Lars Umlauf and Hans Burchard
// Translated in 2026 to CUDA C++ from GOTM's src/turbulence/genericeq.F90 by optional/gotm/tools/translate.py;
// do not edit. GNU General Public License: see ../../LICENSE and ../../NOTICE.md.

__device__ void genericeq(COLUMN_ARGS, int nlev, rk dt, rk u_taus, rk u_taub, rk z0s, rk z0b)
{
    const rk gen_p = g[G_GEN_P];
    const rk gen_n = g[G_GEN_N];
    const rk gen_m = g[G_GEN_M];
    const rk cm0 = g[G_CM0];
    const rk sig_psi = g[G_SIG_PSI];
    const rk cpsi3plus = g[G_CPSI3PLUS];
    const rk cpsi3minus = g[G_CPSI3MINUS];
    const rk cpsi1 = g[G_CPSI1];
    const rk cpsi2 = g[G_CPSI2];
    const int psi_ubc = (int)g[G_PSI_UBC];
    const int ubc_type = (int)g[G_UBC_TYPE];
    const int psi_lbc = (int)g[G_PSI_LBC];
    const int lbc_type = (int)g[G_LBC_TYPE];
    const rk eps_min = g[G_EPS_MIN];
    const rk cde = g[G_CDE];
    const bool length_lim = g[G_LENGTH_LIM] != 0.0;
    const rk galp = g[G_GALP];
    rk diffpsiup = 0.0;
    rk diffpsidw = 0.0;
    rk pos_bc = 0.0;
    rk prod = 0.0;
    rk buoyan = 0.0;
    rk diss = 0.0;
    rk ki = 0.0;
    rk epslim = 0.0;
    rk psiovertke = 0.0;
    rk nn_pos = 0.0;
    rk cnpar = 1.0;
    rk exp1 = 0.0;
    rk exp2 = 0.0;
    rk exp3 = 0.0;
    rk cpsi3 = 0.0;
    int i = 0;
    exp1 = A(3.0, D(gen_p, gen_n));
    exp2 = A(1.5, D(gen_m, gen_n));
    exp3 = -D(1.0, gen_n);
    for (i = 0; i <= nlev; ++i) {
        V(F_LOCAL + 0, i) = M(M(glibc_pow(cm0, gen_p), glibc_pow(V(F_TKEO, i), gen_m)), glibc_pow(V(F_L, i), gen_n));
    }
    for (i = 1; i <= nlev - 1; ++i) {
        V(F_LOCAL + 1, i) = D(V(F_NUM, i), sig_psi);
        if (V(F_B, i) > 0.0) {
            cpsi3 = cpsi3plus;
        } else {
            cpsi3 = cpsi3minus;
        }
        psiovertke = D(V(F_LOCAL + 0, i), V(F_TKEO, i));
        prod = M(M(cpsi1, psiovertke), V(F_P, i));
        buoyan = M(M(cpsi3, psiovertke), V(F_B, i));
        diss = M(M(cpsi2, psiovertke), V(F_EPS, i));
        if (A(prod, buoyan) > 0.0) {
            V(F_LOCAL + 3, i) = A(prod, buoyan);
            V(F_LOCAL + 2, i) = -D(diss, V(F_LOCAL + 0, i));
        } else {
            V(F_LOCAL + 3, i) = prod;
            V(F_LOCAL + 2, i) = -D(S(diss, buoyan), V(F_LOCAL + 0, i));
        }
    }
    if (psi_ubc == GOTM_NEUMANN) {
        ki = V(F_TKE, nlev - 1);
        pos_bc = M(0.5, V(F_H, nlev));
    } else {
        ki = V(F_TKE, nlev - 1);
        pos_bc = V(F_H, nlev);
    }
    diffpsiup = psi_bc(COLUMN, psi_ubc, ubc_type, pos_bc, ki, z0s, u_taus);
    if (psi_lbc == GOTM_NEUMANN) {
        ki = V(F_TKE, 1);
        pos_bc = M(0.5, V(F_H, 1));
    } else {
        ki = V(F_TKE, 1);
        pos_bc = V(F_H, 1);
    }
    diffpsidw = psi_bc(COLUMN, psi_lbc, lbc_type, pos_bc, ki, z0b, u_taub);
    diff_face(COLUMN, nlev, dt, cnpar, psi_ubc, psi_lbc, diffpsiup, diffpsidw, F_LOCAL + 1, F_LOCAL + 2, F_LOCAL + 3, F_LOCAL + 0);
    V(F_LOCAL + 0, nlev) = psi_bc(COLUMN, GOTM_DIRICHLET, ubc_type, z0s, V(F_TKE, nlev), z0s, u_taus);
    V(F_LOCAL + 0, 0) = psi_bc(COLUMN, GOTM_DIRICHLET, lbc_type, z0b, V(F_TKE, 0), z0b, u_taub);
    for (i = 0; i <= nlev; ++i) {
        V(F_EPS, i) = M(M(glibc_pow(cm0, exp1), glibc_pow(V(F_TKE, i), exp2)), glibc_pow(V(F_LOCAL + 0, i), exp3));
        V(F_EPS, i) = gotm_max(eps_min, V(F_EPS, i));
        V(F_L, i) = D(M(cde, SQRT(M(M(V(F_TKE, i), V(F_TKE, i)), V(F_TKE, i)))), V(F_EPS, i));
    }
    if (length_lim) {
        for (i = 0; i <= nlev; ++i) {
            nn_pos = M(0.5, A(V(F_NN, i), fabs(V(F_NN, i))));
            epslim = M(M(D(D(cde, 1.4142135381698608), galp), V(F_TKE, i)), SQRT(nn_pos));
            V(F_EPS, i) = gotm_max(V(F_EPS, i), epslim);
            V(F_L, i) = D(M(cde, SQRT(M(M(V(F_TKE, i), V(F_TKE, i)), V(F_TKE, i)))), V(F_EPS, i));
        }
    }
}
