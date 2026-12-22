// WOOF-OPTIN: gotm
// Copyright by the GOTM-team under the GNU Public License - www.gnu.org
// Original author(s): Lars Umlauf
// Translated in 2026 to CUDA C++ from GOTM's src/turbulence/kbeq.F90 by optional/gotm/tools/translate.py;
// do not edit. GNU General Public License: see ../../LICENSE and ../../NOTICE.md.

__device__ void kbeq(COLUMN_ARGS, int nlev, rk dt, rk u_taus, rk u_taub, rk z0s, rk z0b)
{
    const int k_ubc = (int)g[G_K_UBC];
    const int k_lbc = (int)g[G_K_LBC];
    const rk kb_min = g[G_KB_MIN];
    rk diffkbup = 0.0;
    rk diffkbdw = 0.0;
    rk pos_bc = 0.0;
    rk prod = 0.0;
    rk diss = 0.0;
    rk prod_pos = 0.0;
    rk prod_neg = 0.0;
    rk cnpar = 1.0;
    int i = 0;
    for (int k = 0; k <= nlev; ++k) V(F_LOCAL + 0, k) = V(F_NUH, k);
    for (i = 1; i <= nlev - 1; ++i) {
        prod = V(F_PB, i);
        diss = V(F_EPSB, i);
        prod_pos = M(0.5, A(prod, fabs(prod)));
        prod_neg = S(prod, prod_pos);
        V(F_LOCAL + 2, i) = prod_pos;
        V(F_LOCAL + 1, i) = D(S(prod_neg, diss), V(F_KB, i));
    }
    if (k_ubc == GOTM_NEUMANN) {
        pos_bc = M(0.5, V(F_H, nlev));
    } else {
        pos_bc = V(F_H, nlev);
    }
    diffkbup = 0.0;
    if (k_lbc == GOTM_NEUMANN) {
        pos_bc = M(0.5, V(F_H, 1));
    } else {
        pos_bc = V(F_H, 1);
    }
    diffkbdw = 0.0;
    diff_face(COLUMN, nlev, dt, cnpar, k_ubc, k_lbc, diffkbup, diffkbdw, F_LOCAL + 0, F_LOCAL + 1, F_LOCAL + 2, F_KB);
    V(F_KB, nlev) = 0.0;
    V(F_KB, 0) = 0.0;
    for (i = 0; i <= nlev; ++i) {
        V(F_KB, i) = gotm_max(kb_min, V(F_KB, i));
    }
}
