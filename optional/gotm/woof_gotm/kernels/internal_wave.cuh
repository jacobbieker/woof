// WOOF-OPTIN: gotm
// Copyright by the GOTM-team under the GNU Public License - www.gnu.org
// Original author(s): Karsten Bolding, Hans Burchard, Manuel Ruiz Villarreal
// Translated in 2026 to CUDA C++ from GOTM's src/turbulence/internal_wave.F90 by optional/gotm/tools/translate.py;
// do not edit. GNU General Public License: see ../../LICENSE and ../../NOTICE.md.

__device__ void internal_wave(COLUMN_ARGS, int nlev)
{
    const int iw_model = (int)g[G_IW_MODEL];
    const rk rich_cr = g[G_RICH_CR];
    const rk klimiw = g[G_KLIMIW];
    const rk numshear = g[G_NUMSHEAR];
    const rk numiw = g[G_NUMIW];
    const rk nuhiw = g[G_NUHIW];
    rk rich2 = 0.0;
    rk pot = 0.0;
    rk x = 0.0;
    int i = 0;
    if (iw_model == 2) {
        rich2 = M(rich_cr, rich_cr);
        for (i = 1; i <= nlev - 1; ++i) {
            if (V(F_TKE, i) <= klimiw) {
                V(F_LOCAL + 0, i) = D(V(F_NN, i), A(V(F_SS, i), 1.000000013351432e-10));
                if (V(F_LOCAL + 0, i) < rich_cr) {
                    if (V(F_LOCAL + 0, i) > 0.0) {
                        pot = S(1.0, D(M(V(F_LOCAL + 0, i), V(F_LOCAL + 0, i)), rich2));
                        x = M(M(M(numshear, pot), pot), pot);
                        V(F_NUM, i) = A(numiw, x);
                        V(F_NUH, i) = A(nuhiw, x);
                    } else {
                        V(F_NUM, i) = A(numiw, numshear);
                        V(F_NUH, i) = A(nuhiw, numshear);
                    }
                } else {
                    V(F_NUM, i) = numiw;
                    V(F_NUH, i) = nuhiw;
                }
            }
        }
    }
}
