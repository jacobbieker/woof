// WOOF-OPTIN: gotm
// Copyright by the GOTM-team under the GNU Public License - www.gnu.org
// Original author(s): Lars Umlauf (re-write after first version of H. Burchard and K. Bolding
// Translated in 2026 to CUDA C++ from GOTM's src/turbulence/lengthscaleeq.F90 by optional/gotm/tools/translate.py;
// do not edit. GNU General Public License: see ../../LICENSE and ../../NOTICE.md.

__device__ void lengthscaleeq(COLUMN_ARGS, int nlev, rk dt, rk depth, rk u_taus, rk u_taub, rk z0s, rk z0b)
{
    const rk cde = g[G_CDE];
    const rk k_min = g[G_K_MIN];
    const rk eps_min = g[G_EPS_MIN];
    const rk kappa = g[G_KAPPA];
    const int my_length = (int)g[G_MY_LENGTH];
    const rk sl = g[G_SL];
    const rk e1 = g[G_E1];
    const rk e3 = g[G_E3];
    const rk b1 = g[G_B1];
    const rk e2 = g[G_E2];
    const int psi_ubc = (int)g[G_PSI_UBC];
    const int ubc_type = (int)g[G_UBC_TYPE];
    const int psi_lbc = (int)g[G_PSI_LBC];
    const int lbc_type = (int)g[G_LBC_TYPE];
    const bool length_lim = g[G_LENGTH_LIM] != 0.0;
    const rk galp = g[G_GALP];
    rk diffq2lup = 0.0;
    rk diffq2ldw = 0.0;
    rk pos_bc = 0.0;
    rk prod = 0.0;
    rk buoyan = 0.0;
    rk diss = 0.0;
    rk ki = 0.0;
    rk ds = 0.0;
    rk db = 0.0;
    rk lcrit = 0.0;
    rk cnpar = 1.0;
    rk l_min = 0.0;
    int i = 0;
    l_min = D(M(cde, glibc_pow(k_min, 1.5)), eps_min);
    for (i = 1; i <= nlev - 1; ++i) {
        V(F_LOCAL + 0, i) = M(M(2.0, V(F_TKEO, i)), V(F_L, i));
        V(F_LOCAL + 1, i) = SQRT(M(M(M(8.0, V(F_TKE, i)), V(F_TKE, i)), V(F_TKE, i)));
    }
    db = 0.0;
    ds = 0.0;
    for (i = 1; i <= nlev - 1; ++i) {
        db = A(db, V(F_H, i));
        ds = S(depth, db);
        if (my_length == 1) V(F_LOCAL + 3, i) = D(M(M(kappa, A(ds, z0s)), A(db, z0b)), A(A(A(ds, z0s), db), z0b));
        if (my_length == 2) V(F_LOCAL + 3, i) = M(kappa, gotm_min(A(ds, z0s), A(db, z0b)));
        if (my_length == 3) V(F_LOCAL + 3, i) = M(kappa, A(ds, z0s));
    }
    for (i = 1; i <= nlev - 1; ++i) {
        V(F_LOCAL + 2, i) = M(M(sl, SQRT(M(2.0, V(F_TKE, i)))), V(F_L, i));
        prod = M(M(e1, V(F_L, i)), V(F_P, i));
        buoyan = M(M(e3, V(F_L, i)), V(F_B, i));
        diss = M(D(V(F_LOCAL + 1, i), b1), A(1.0, M(M(e2, D(V(F_L, i), V(F_LOCAL + 3, i))), D(V(F_L, i), V(F_LOCAL + 3, i)))));
        if (A(prod, buoyan) > 0.0) {
            V(F_LOCAL + 5, i) = A(prod, buoyan);
            V(F_LOCAL + 4, i) = -D(diss, V(F_LOCAL + 0, i));
        } else {
            V(F_LOCAL + 5, i) = prod;
            V(F_LOCAL + 4, i) = -D(S(diss, buoyan), V(F_LOCAL + 0, i));
        }
    }
    if (psi_ubc == GOTM_NEUMANN) {
        ki = V(F_TKE, nlev - 1);
        pos_bc = M(0.5, V(F_H, nlev));
    } else {
        ki = V(F_TKE, nlev - 1);
        pos_bc = V(F_H, nlev);
    }
    diffq2lup = q2l_bc(COLUMN, psi_ubc, ubc_type, pos_bc, ki, z0s, u_taus);
    if (psi_lbc == GOTM_NEUMANN) {
        ki = V(F_TKE, 1);
        pos_bc = M(0.5, V(F_H, 1));
    } else {
        ki = V(F_TKE, 1);
        pos_bc = V(F_H, 1);
    }
    diffq2ldw = q2l_bc(COLUMN, psi_lbc, lbc_type, pos_bc, ki, z0b, u_taub);
    diff_face(COLUMN, nlev, dt, cnpar, psi_ubc, psi_lbc, diffq2lup, diffq2ldw, F_LOCAL + 2, F_LOCAL + 4, F_LOCAL + 5, F_LOCAL + 0);
    V(F_LOCAL + 0, nlev) = q2l_bc(COLUMN, GOTM_DIRICHLET, ubc_type, z0s, V(F_TKE, nlev), z0s, u_taus);
    V(F_LOCAL + 0, 0) = q2l_bc(COLUMN, GOTM_DIRICHLET, lbc_type, z0b, V(F_TKE, 0), z0b, u_taub);
    for (i = 0; i <= nlev; ++i) {
        V(F_L, i) = D(V(F_LOCAL + 0, i), M(2.0, V(F_TKE, i)));
        if ((V(F_NN, i) > 0.0) && (length_lim)) {
            lcrit = SQRT(D(M(M(M(2.0, galp), galp), V(F_TKE, i)), V(F_NN, i)));
            if (V(F_L, i) > lcrit) V(F_L, i) = lcrit;
        }
        V(F_EPS, i) = D(M(cde, SQRT(M(M(V(F_TKE, i), V(F_TKE, i)), V(F_TKE, i)))), V(F_L, i));
        if (V(F_L, i) < l_min) V(F_L, i) = l_min;
        if (V(F_EPS, i) < eps_min) {
            V(F_EPS, i) = eps_min;
            V(F_L, i) = D(M(cde, SQRT(M(M(V(F_TKE, i), V(F_TKE, i)), V(F_TKE, i)))), eps_min);
        }
    }
}
