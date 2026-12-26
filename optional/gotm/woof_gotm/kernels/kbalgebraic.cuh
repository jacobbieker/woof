// WOOF-OPTIN: gotm
// Copyright by the GOTM-team under the GNU Public License - www.gnu.org
// Original author(s): Lars Umlauf
// Translated in 2026 to CUDA C++ from GOTM's src/turbulence/kbalgebraic.F90 by optional/gotm/tools/translate.py;
// do not edit. GNU General Public License: see ../../LICENSE and ../../NOTICE.md.

__device__ void kbalgebraic(COLUMN_ARGS, int nlev)
{
    const rk ctt = g[G_CTT];
    const rk kb_min = g[G_KB_MIN];
    int i = 0;
    for (i = 0; i <= nlev; ++i) {
        V(F_KB, i) = M(D(M(ctt, V(F_TKE, i)), V(F_EPS, i)), V(F_PB, i));
        V(F_KB, i) = gotm_max(kb_min, V(F_KB, i));
    }
}
