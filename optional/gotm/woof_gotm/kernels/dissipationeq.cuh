// WOOF-OPTIN: gotm
// Copyright by the GOTM-team under the GNU Public License - www.gnu.org
// Original author(s): Lars Umlauf (re-write after first version of H. Burchard and K. Bolding
// Translated in 2026 to CUDA C++ from GOTM's src/turbulence/dissipationeq.F90 by optional/gotm/tools/translate.py;
// do not edit. GNU General Public License: see ../../LICENSE and ../../NOTICE.md.

__device__ void dissipationeq(COLUMN_ARGS, int nlev, rk dt, rk u_taus, rk u_taub, rk z0s, rk z0b)
{
    const bool sig_peps = g[G_SIG_PEPS] != 0.0;
    const rk sig_e0 = g[G_SIG_E0];
    const rk sig_e = g[G_SIG_E];
    const rk ce3plus = g[G_CE3PLUS];
    const rk ce3minus = g[G_CE3MINUS];
    const rk ce1 = g[G_CE1];
    const rk ce2 = g[G_CE2];
    const int psi_ubc = (int)g[G_PSI_UBC];
    const int ubc_type = (int)g[G_UBC_TYPE];
    const int psi_lbc = (int)g[G_PSI_LBC];
    const int lbc_type = (int)g[G_LBC_TYPE];
    const rk eps_min = g[G_EPS_MIN];
    const bool length_lim = g[G_LENGTH_LIM] != 0.0;
    const rk cde = g[G_CDE];
    const rk galp = g[G_GALP];
    rk diffepsup = 0.0;
    rk diffepsdw = 0.0;
    rk pos_bc = 0.0;
    rk prod = 0.0;
    rk buoyan = 0.0;
    rk diss = 0.0;
    rk ki = 0.0;
    rk epslim = 0.0;
    rk peps = 0.0;
    rk epsovertke = 0.0;
    rk nn_pos = 0.0;
    rk cnpar = 1.0;
    rk ce3 = 0.0;
    int i = 0;
    if (sig_peps) {
        V(F_LOCAL + 1, nlev) = sig_e0;
        for (i = 1; i <= nlev - 1; ++i) {
            peps = D(A(V(F_P, i), V(F_B, i)), V(F_EPS, i));
            if (peps > 1.0) peps = 1.0;
            V(F_LOCAL + 1, i) = A(M(peps, sig_e), M(S(1.0, peps), sig_e0));
        }
        V(F_LOCAL + 1, 0) = sig_e;
    } else {
        for (i = 1; i <= nlev - 1; ++i) {
            V(F_LOCAL + 1, i) = sig_e;
        }
    }
    for (i = 1; i <= nlev - 1; ++i) {
        V(F_LOCAL + 0, i) = D(V(F_NUM, i), V(F_LOCAL + 1, i));
        if (V(F_B, i) > 0.0) {
            ce3 = ce3plus;
        } else {
            ce3 = ce3minus;
        }
        epsovertke = D(V(F_EPS, i), V(F_TKEO, i));
        prod = M(M(ce1, epsovertke), V(F_P, i));
        buoyan = M(M(ce3, epsovertke), V(F_B, i));
        diss = M(M(ce2, epsovertke), V(F_EPS, i));
        if (A(prod, buoyan) > 0.0) {
            V(F_LOCAL + 3, i) = A(prod, buoyan);
            V(F_LOCAL + 2, i) = -D(diss, V(F_EPS, i));
        } else {
            V(F_LOCAL + 3, i) = prod;
            V(F_LOCAL + 2, i) = -D(S(diss, buoyan), V(F_EPS, i));
        }
    }
    if (psi_ubc == GOTM_NEUMANN) {
        ki = V(F_TKE, nlev - 1);
        pos_bc = M(0.5, V(F_H, nlev));
    } else {
        ki = V(F_TKE, nlev - 1);
        pos_bc = V(F_H, nlev);
    }
    diffepsup = epsilon_bc(COLUMN, psi_ubc, ubc_type, pos_bc, ki, z0s, u_taus);
    if (psi_lbc == GOTM_NEUMANN) {
        ki = V(F_TKE, 1);
        pos_bc = M(0.5, V(F_H, 1));
    } else {
        ki = V(F_TKE, 1);
        pos_bc = V(F_H, 1);
    }
    diffepsdw = epsilon_bc(COLUMN, psi_lbc, lbc_type, pos_bc, ki, z0b, u_taub);
    diff_face(COLUMN, nlev, dt, cnpar, psi_ubc, psi_lbc, diffepsup, diffepsdw, F_LOCAL + 0, F_LOCAL + 2, F_LOCAL + 3, F_EPS);
    V(F_EPS, nlev) = epsilon_bc(COLUMN, GOTM_DIRICHLET, ubc_type, z0s, V(F_TKE, nlev), z0s, u_taus);
    V(F_EPS, 0) = epsilon_bc(COLUMN, GOTM_DIRICHLET, lbc_type, z0b, V(F_TKE, 0), z0b, u_taub);
    for (i = 0; i <= nlev; ++i) {
        V(F_EPS, i) = gotm_max(eps_min, V(F_EPS, i));
    }
    if (length_lim) {
        for (i = 0; i <= nlev; ++i) {
            nn_pos = M(0.5, A(V(F_NN, i), fabs(V(F_NN, i))));
            epslim = M(M(D(D(cde, 1.4142135381698608), galp), V(F_TKE, i)), SQRT(nn_pos));
            V(F_EPS, i) = gotm_max(V(F_EPS, i), epslim);
        }
    }
    for (i = 0; i <= nlev; ++i) {
        V(F_L, i) = D(M(cde, SQRT(M(M(V(F_TKE, i), V(F_TKE, i)), V(F_TKE, i)))), V(F_EPS, i));
    }
}
