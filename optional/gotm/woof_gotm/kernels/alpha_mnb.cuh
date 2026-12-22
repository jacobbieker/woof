// WOOF-OPTIN: gotm
// Copyright by the GOTM-team under the GNU Public License - www.gnu.org
// Original author(s): Lars Umlauf
// Translated in 2026 to CUDA C++ from GOTM's src/turbulence/alpha_mnb.F90 by optional/gotm/tools/translate.py;
// do not edit. GNU General Public License: see ../../LICENSE and ../../NOTICE.md.

__device__ void alpha_mnb(COLUMN_ARGS, int nlev)
{
    int i = 0;
    rk tau2 = 0.0;
    for (i = 0; i <= nlev; ++i) {
        tau2 = D(M(V(F_TKE, i), V(F_TKE, i)), M(V(F_EPS, i), V(F_EPS, i)));
        V(F_AS, i) = M(tau2, V(F_SS, i));
        V(F_AN, i) = M(tau2, V(F_NN, i));
        V(F_AT, i) = D(M(D(V(F_TKE, i), V(F_EPS, i)), V(F_KB, i)), V(F_EPS, i));
        V(F_AS, i) = gotm_max(1.000000013351432e-10, V(F_AS, i));
        V(F_AT, i) = gotm_max(1.000000013351432e-10, V(F_AT, i));
    }
}
