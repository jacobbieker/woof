// WOOF-OPTIN: gotm
// Copyright by the GOTM-team under the GNU Public License - www.gnu.org
// Original author(s): Manuel Ruiz Villarreal, Hans Burchard
// Translated in 2026 to CUDA C++ from GOTM's src/turbulence/cmue_rf.F90 by optional/gotm/tools/translate.py;
// do not edit. GNU General Public License: see ../../LICENSE and ../../NOTICE.md.

__device__ void cmue_rf(COLUMN_ARGS, int nlev)
{
    const rk prandtl0_fix = g[G_PRANDTL0_FIX];
    const rk cm0_fix = g[G_CM0_FIX];
    int i = 0;
    rk ri = 0.0;
    rk prandtl_inv = 0.0;
    for (i = 1; i <= nlev - 1; ++i) {
        ri = D(M(D(0.5, prandtl0_fix), V(F_AN, i)), A(V(F_AS, i), 9.99999993922529e-09));
        V(F_XRF, i) = gotm_square(S(SQRT(A(M(ri, ri), 1.0)), ri));
        if (V(F_XRF, i) > 2.0) V(F_XRF, i) = 2.0;
        prandtl_inv = M(D(1.0, prandtl0_fix), SQRT(V(F_XRF, i)));
        if (prandtl_inv < 0.18000000715255737) prandtl_inv = 0.18000000715255737;
        if (prandtl_inv > 2.0) prandtl_inv = 2.0;
        V(F_CMUE1, i) = cm0_fix;
        V(F_CMUE2, i) = M(cm0_fix, prandtl_inv);
    }
}
