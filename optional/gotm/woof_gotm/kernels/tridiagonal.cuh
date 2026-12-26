// WOOF-OPTIN: gotm
// Copyright by the GOTM-team under the GNU Public License - www.gnu.org
// Original author(s): Hans Burchard & Karsten Bolding
// Original author(s): Karsten Bolding
// Translated in 2026 to CUDA C++ from GOTM's src/util/tridiagonal.F90 by optional/gotm/tools/translate.py;
// do not edit. GNU General Public License: see ../../LICENSE and ../../NOTICE.md.

__device__ void tridiagonal(COLUMN_ARGS, int n, int fi, int lt, int value)
{
    int i = 0;
    V(F_RU, lt) = D(V(F_AU, lt), V(F_BU, lt));
    V(F_QU, lt) = D(V(F_DU, lt), V(F_BU, lt));
    for (i = lt - 1; i >= fi + 1; --i) {
        V(F_RU, i) = D(V(F_AU, i), S(V(F_BU, i), M(V(F_CU, i), V(F_RU, i + 1))));
        V(F_QU, i) = D(S(V(F_DU, i), M(V(F_CU, i), V(F_QU, i + 1))), S(V(F_BU, i), M(V(F_CU, i), V(F_RU, i + 1))));
    }
    V(F_QU, fi) = D(S(V(F_DU, fi), M(V(F_CU, fi), V(F_QU, fi + 1))), S(V(F_BU, fi), M(V(F_CU, fi), V(F_RU, fi + 1))));
    V(value, fi) = V(F_QU, fi);
    for (i = fi + 1; i <= lt; ++i) {
        V(value, i) = S(V(F_QU, i), M(V(F_RU, i), V(value, i - 1)));
    }
}
