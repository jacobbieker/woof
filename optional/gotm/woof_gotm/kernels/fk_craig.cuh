// WOOF-OPTIN: gotm
// Copyright by the GOTM-team under the GNU Public License - www.gnu.org
// Original author(s): Lars Umlauf
// Translated in 2026 to CUDA C++ from GOTM's src/turbulence/fk_craig.F90 by optional/gotm/tools/translate.py;
// do not edit. GNU General Public License: see ../../LICENSE and ../../NOTICE.md.

__device__ rk fk_craig(COLUMN_ARGS, rk u_tau, rk eta)
{
    rk result = 0.0;
    result = M(eta, glibc_pow(u_tau, 3.0));
    return result;
}
