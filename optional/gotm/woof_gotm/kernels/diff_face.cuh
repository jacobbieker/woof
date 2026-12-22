// WOOF-OPTIN: gotm
// Copyright by the GOTM-team under the GNU Public License - www.gnu.org
// Original author(s): Lars Umlauf
// Translated in 2026 to CUDA C++ from GOTM's src/util/diff_face.F90 by optional/gotm/tools/translate.py;
// do not edit. GNU General Public License: see ../../LICENSE and ../../NOTICE.md.

__device__ void diff_face(COLUMN_ARGS, int n, rk dt, rk cnpar, int bcup, int bcdw, rk yup, rk ydw, int nuy, int lsour, int qsour, int y)
{
    int i = 0;
    rk a = 0.0;
    rk c = 0.0;
    rk l = 0.0;
    for (i = 2; i <= n - 2; ++i) {
        c = D(D(M(dt, A(V(nuy, i + 1), V(nuy, i))), A(V(F_H, i), V(F_H, i + 1))), V(F_H, i + 1));
        a = D(D(M(dt, A(V(nuy, i), V(nuy, i - 1))), A(V(F_H, i), V(F_H, i + 1))), V(F_H, i));
        l = M(dt, V(lsour, i));
        V(F_CU, i) = -M(cnpar, c);
        V(F_AU, i) = -M(cnpar, a);
        V(F_BU, i) = S(A(1.0, M(cnpar, A(a, c))), l);
        V(F_DU, i) = A(A(M(S(1.0, M(S(1.0, cnpar), A(a, c))), V(y, i)), M(S(1.0, cnpar), A(M(a, V(y, i - 1)), M(c, V(y, i + 1))))), M(dt, V(qsour, i)));
    }
    switch (bcup) {
    case GOTM_NEUMANN: {
        a = D(D(M(dt, A(V(nuy, n - 1), V(nuy, n - 2))), A(V(F_H, n - 1), V(F_H, n))), V(F_H, n - 1));
        l = M(dt, V(lsour, n - 1));
        V(F_AU, n - 1) = -M(cnpar, a);
        V(F_BU, n - 1) = S(A(1.0, M(cnpar, a)), l);
        V(F_DU, n - 1) = A(A(A(M(S(1.0, M(S(1.0, cnpar), a)), V(y, n - 1)), M(M(S(1.0, cnpar), a), V(y, n - 2))), M(dt, V(qsour, n - 1))), D(M(M(2.0, dt), yup), A(V(F_H, n - 1), V(F_H, n))));
        break;
    }
    case GOTM_DIRICHLET: {
        V(F_AU, n - 1) = 0.0;
        V(F_BU, n - 1) = 1.0;
        V(F_DU, n - 1) = yup;
        break;
    }
    default: {
        { g[G_STATUS] = 1.0; return; }
        break;
    }
    }
    switch (bcdw) {
    case GOTM_NEUMANN: {
        c = D(D(M(dt, A(V(nuy, 2), V(nuy, 1))), A(V(F_H, 1), V(F_H, 2))), V(F_H, 2));
        l = M(dt, V(lsour, 1));
        V(F_CU, 1) = -M(cnpar, c);
        V(F_BU, 1) = S(A(1.0, M(cnpar, c)), l);
        V(F_DU, 1) = A(A(A(M(S(1.0, M(S(1.0, cnpar), c)), V(y, 1)), M(M(S(1.0, cnpar), c), V(y, 2))), M(dt, V(qsour, 1))), D(M(M(2.0, dt), ydw), A(V(F_H, 1), V(F_H, 2))));
        break;
    }
    case GOTM_DIRICHLET: {
        V(F_BU, 1) = 1.0;
        V(F_CU, 1) = 0.0;
        V(F_DU, 1) = ydw;
        break;
    }
    default: {
        { g[G_STATUS] = 1.0; return; }
        break;
    }
    }
    tridiagonal(COLUMN, n, 1, n - 1, y);
}
