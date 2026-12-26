// WOOF-OPTIN: gotm
// Copyright by the GOTM-team under the GNU Public License - www.gnu.org
// Original author(s): Lars Umlauf
// Translated in 2026 to CUDA C++ from GOTM's src/turbulence/epsbalgebraic.F90 by optional/gotm/tools/translate.py;
// do not edit. GNU General Public License: see ../../LICENSE and ../../NOTICE.md.

__device__ void epsbalgebraic(COLUMN_ARGS, int nlev)
{
    const rk ctt = g[G_CTT];
    const rk epsb_min = g[G_EPSB_MIN];
    rk one_over_ctt = 0.0;
    int i = 0;
    one_over_ctt = D(1.0, ctt);
    for (i = 0; i <= nlev; ++i) {
        V(F_EPSB, i) = M(D(M(one_over_ctt, V(F_EPS, i)), V(F_TKE, i)), V(F_KB, i));
        V(F_EPSB, i) = gotm_max(epsb_min, V(F_EPSB, i));
    }
}
