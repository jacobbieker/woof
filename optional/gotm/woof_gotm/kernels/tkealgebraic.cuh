// WOOF-OPTIN: gotm
// Copyright by the GOTM-team under the GNU Public License - www.gnu.org
// Original author(s): Hans Burchard & Karsten Bolding
// Translated in 2026 to CUDA C++ from GOTM's src/turbulence/tkealgebraic.F90 by optional/gotm/tools/translate.py;
// do not edit. GNU General Public License: see ../../LICENSE and ../../NOTICE.md.

__device__ void tkealgebraic(COLUMN_ARGS, int nlev, rk u_taus, rk u_taub)
{
    const rk cde = g[G_CDE];
    const rk cm0 = g[G_CM0];
    const rk k_min = g[G_K_MIN];
    int i = 0;
    for (int k = 0; k <= nlev; ++k) V(F_TKEO, k) = V(F_TKE, k);
    for (i = 1; i <= nlev - 1; ++i) {
        V(F_TKE, i) = A(M(1.0, M(D(M(V(F_L, i), V(F_L, i)), cde), S(M(V(F_CMUE1, i), V(F_SS, i)), M(V(F_CMUE2, i), V(F_NN, i))))), M(0.0, V(F_TKEO, i)));
    }
    V(F_TKE, 0) = D(M(u_taub, u_taub), SQRT(M(cm0, cde)));
    V(F_TKE, nlev) = D(M(u_taus, u_taus), SQRT(M(cm0, cde)));
    for (i = 0; i <= nlev; ++i) {
        V(F_TKE, i) = gotm_max(k_min, V(F_TKE, i));
    }
}
