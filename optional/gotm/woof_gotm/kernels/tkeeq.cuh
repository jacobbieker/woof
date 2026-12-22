// WOOF-OPTIN: gotm
// Copyright by the GOTM-team under the GNU Public License - www.gnu.org
// Original author(s): Lars Umlauf (re-write after first version of H. Burchard and K. Bolding)
// Translated in 2026 to CUDA C++ from GOTM's src/turbulence/tkeeq.F90 by optional/gotm/tools/translate.py;
// do not edit. GNU General Public License: see ../../LICENSE and ../../NOTICE.md.

__device__ void tkeeq(COLUMN_ARGS, int nlev, rk dt, rk u_taus, rk u_taub, rk z0s, rk z0b)
{
    const rk sig_k = g[G_SIG_K];
    const int k_ubc = (int)g[G_K_UBC];
    const int ubc_type = (int)g[G_UBC_TYPE];
    const int k_lbc = (int)g[G_K_LBC];
    const int lbc_type = (int)g[G_LBC_TYPE];
    const rk k_min = g[G_K_MIN];
    rk diffkup = 0.0;
    rk diffkdw = 0.0;
    rk pos_bc = 0.0;
    rk prod = 0.0;
    rk buoyan = 0.0;
    rk diss = 0.0;
    rk cnpar = 1.0;
    int i = 0;
    for (int k = 0; k <= nlev; ++k) V(F_TKEO, k) = V(F_TKE, k);
    for (i = 1; i <= nlev - 1; ++i) {
        V(F_LOCAL + 0, i) = D(V(F_NUM, i), sig_k);
        prod = V(F_P, i);
        buoyan = V(F_B, i);
        diss = V(F_EPS, i);
        if (A(prod, buoyan) > 0.0) {
            V(F_LOCAL + 2, i) = A(prod, buoyan);
            V(F_LOCAL + 1, i) = -D(diss, V(F_TKE, i));
        } else {
            V(F_LOCAL + 2, i) = prod;
            V(F_LOCAL + 1, i) = -D(S(diss, buoyan), V(F_TKE, i));
        }
    }
    if (k_ubc == GOTM_NEUMANN) {
        pos_bc = M(0.5, V(F_H, nlev));
    } else {
        pos_bc = V(F_H, nlev);
    }
    diffkup = k_bc(COLUMN, k_ubc, ubc_type, pos_bc, z0s, u_taus);
    if (k_lbc == GOTM_NEUMANN) {
        pos_bc = M(0.5, V(F_H, 1));
    } else {
        pos_bc = V(F_H, 1);
    }
    diffkdw = k_bc(COLUMN, k_lbc, lbc_type, pos_bc, z0b, u_taub);
    diff_face(COLUMN, nlev, dt, cnpar, k_ubc, k_lbc, diffkup, diffkdw, F_LOCAL + 0, F_LOCAL + 1, F_LOCAL + 2, F_TKE);
    V(F_TKE, nlev) = k_bc(COLUMN, GOTM_DIRICHLET, ubc_type, z0s, z0s, u_taus);
    V(F_TKE, 0) = k_bc(COLUMN, GOTM_DIRICHLET, lbc_type, z0b, z0b, u_taub);
    for (i = 0; i <= nlev; ++i) {
        V(F_TKE, i) = gotm_max(k_min, V(F_TKE, i));
    }
}
