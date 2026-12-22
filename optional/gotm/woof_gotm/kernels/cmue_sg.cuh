// WOOF-OPTIN: gotm
// Copyright by the GOTM-team under the GNU Public License - www.gnu.org
// Original author(s): Hans Burchard & Karsten Bolding
// Translated in 2026 to CUDA C++ from GOTM's src/turbulence/cmue_sg.F90 by optional/gotm/tools/translate.py;
// do not edit. GNU General Public License: see ../../LICENSE and ../../NOTICE.md.

__device__ void cmue_sg(COLUMN_ARGS, int nlev)
{
    const rk prandtl0_fix = g[G_PRANDTL0_FIX];
    const rk cm0_fix = g[G_CM0_FIX];
    int i = 0;
    rk ri = 0.0;
    rk prandtl = 0.0;
    for (i = 1; i <= nlev - 1; ++i) {
        ri = D(V(F_AN, i), A(V(F_AS, i), 9.99999993922529e-09));
        if (ri >= 1.000000013351432e-10) {
            prandtl = A(M(prandtl0_fix, glibc_exp(-D(ri, M(prandtl0_fix, 0.25)))), D(ri, 0.25));
        } else {
            prandtl = prandtl0_fix;
        }
        V(F_CMUE1, i) = cm0_fix;
        V(F_CMUE2, i) = D(cm0_fix, gotm_min(3.0, prandtl));
    }
}
