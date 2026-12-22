// WOOF-OPTIN: gotm
// Copyright by the GOTM-team under the GNU Public License - www.gnu.org
// Original author(s): Hans Burchard & Karsten Bolding
// Translated in 2026 to CUDA C++ from GOTM's src/turbulence/cmue_ma.F90 by optional/gotm/tools/translate.py;
// do not edit. GNU General Public License: see ../../LICENSE and ../../NOTICE.md.

__device__ void cmue_ma(COLUMN_ARGS, int nlev)
{
    const rk prandtl0_fix = g[G_PRANDTL0_FIX];
    const rk cm0_fix = g[G_CM0_FIX];
    int i = 0;
    rk ri = 0.0;
    rk prandtl = 0.0;
    for (i = 1; i <= nlev - 1; ++i) {
        ri = D(V(F_AN, i), A(V(F_AS, i), 9.99999993922529e-09));
        if (ri >= 1.000000013351432e-10) {
            prandtl = D(M(prandtl0_fix, glibc_pow(A(1.0, M(3.3299999237060547, ri)), 1.5)), SQRT(A(1.0, M(10.0, ri))));
        } else {
            prandtl = prandtl0_fix;
        }
        V(F_CMUE1, i) = cm0_fix;
        V(F_CMUE2, i) = D(cm0_fix, prandtl);
    }
}
