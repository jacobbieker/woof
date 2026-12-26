// WOOF-OPTIN: gotm
// Copyright by the GOTM-team under the GNU Public License - www.gnu.org
// Original author(s): Karsten Bolding, Hans Burchard
// Translated in 2026 to CUDA C++ from GOTM's src/turbulence/production.F90 by optional/gotm/tools/translate.py;
// do not edit. GNU General Public License: see ../../LICENSE and ../../NOTICE.md.

__device__ void production(COLUMN_ARGS, int nlev)
{
    const int iw_model = (int)g[G_IW_MODEL];
    const rk alpha = g[G_ALPHA];
    rk alpha_eff = 0.0;
    int i = 0;
    alpha_eff = 0.0;
    if (iw_model == 1) {
        alpha_eff = alpha;
    }
    for (i = 0; i <= nlev; ++i) {
        V(F_P, i) = M(V(F_NUM, i), A(V(F_SS, i), M(alpha_eff, V(F_NN, i))));
        V(F_B, i) = -M(V(F_NUH, i), V(F_NN, i));
        V(F_PB, i) = -M(V(F_B, i), V(F_NN, i));
    }
}
