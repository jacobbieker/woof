// WOOF-OPTIN: gotm
// Copyright by the GOTM-team under the GNU Public License - www.gnu.org
// Original author(s): Manuel Ruiz Villarreal, Hans Burchard
// Translated in 2026 to CUDA C++ from GOTM's src/turbulence/algebraiclength.F90 by optional/gotm/tools/translate.py;
// do not edit. GNU General Public License: see ../../LICENSE and ../../NOTICE.md.

__device__ void algebraiclength(COLUMN_ARGS, int method, int nlev, rk z0b, rk z0s, rk depth)
{
    const rk kappa = g[G_KAPPA];
    const bool length_lim = g[G_LENGTH_LIM] != 0.0;
    const rk galp = g[G_GALP];
    const rk cde = g[G_CDE];
    const rk eps_min = g[G_EPS_MIN];
    int i = 0;
    rk ds = 0.0;
    rk db = 0.0;
    rk dbxing = 0.0;
    rk beta = 0.0;
    rk gamma = 0.0;
    rk la = 0.0;
    rk int_qz = 0.0;
    rk int_q = 0.0;
    rk lcrit = 0.0;
    db = 0.0;
    ds = 0.0;
    switch (method) {
    case 1: {
        for (i = 1; i <= nlev - 1; ++i) {
            db = A(db, V(F_H, i));
            ds = S(depth, db);
            V(F_L, i) = D(M(M(kappa, A(ds, z0s)), A(db, z0b)), A(A(A(ds, db), z0b), z0s));
        }
        V(F_L, 0) = M(kappa, z0b);
        V(F_L, nlev) = M(kappa, z0s);
        break;
    }
    case 2: {
        for (i = 1; i <= nlev - 1; ++i) {
            db = A(db, V(F_H, i));
            ds = S(depth, db);
            V(F_L, i) = M(kappa, gotm_min(A(ds, z0s), A(db, z0b)));
        }
        V(F_L, 0) = M(kappa, z0b);
        V(F_L, nlev) = M(kappa, z0s);
        break;
    }
    case 3: {
        beta = 2.0;
        for (i = 1; i <= nlev - 1; ++i) {
            db = A(db, V(F_H, i));
            ds = S(depth, db);
            dbxing = M(db, glibc_exp(-D(M(beta, db), depth)));
            V(F_L, i) = D(M(M(kappa, A(ds, z0s)), A(dbxing, z0b)), A(A(A(ds, dbxing), z0s), z0b));
        }
        V(F_L, 0) = M(kappa, z0b);
        V(F_L, nlev) = M(kappa, z0s);
        break;
    }
    case 4: {
        for (i = 1; i <= nlev - 1; ++i) {
            db = A(db, V(F_H, i));
            ds = S(depth, db);
            V(F_L, i) = M(M(kappa, A(db, z0b)), SQRT(S(1.0, D(S(db, z0s), depth))));
        }
        V(F_L, 0) = M(kappa, z0b);
        V(F_L, nlev) = M(M(kappa, A(depth, z0b)), SQRT(D(z0s, depth)));
        break;
    }
    case 5: {
        int_qz = 0.0;
        int_q = 0.0;
        for (i = 1; i <= nlev - 1; ++i) {
            db = A(db, V(F_H, i));
            int_qz = A(int_qz, M(M(SQRT(V(F_TKE, i)), A(db, z0b)), V(F_H, i)));
            int_q = A(int_q, M(SQRT(V(F_TKE, i)), V(F_H, i)));
        }
        gamma = 0.20000000298023224;
        la = D(M(gamma, int_qz), int_q);
        db = 0.0;
        for (i = 1; i <= nlev - 1; ++i) {
            db = A(db, V(F_H, i));
            ds = S(depth, db);
            V(F_L, i) = D(1.0, A(A(D(1.0, M(kappa, A(ds, z0s))), D(1.0, M(kappa, A(db, z0b)))), D(1.0, la)));
        }
        V(F_L, 0) = M(kappa, z0b);
        V(F_L, nlev) = M(kappa, z0s);
        break;
    }
    case 7: {
        ispralength(COLUMN, nlev, depth);
        V(F_L, 0) = M(kappa, z0b);
        V(F_L, nlev) = M(kappa, z0s);
        break;
    }
    default: {
        break;
    }
    }
    for (i = 0; i <= nlev; ++i) {
        if ((V(F_NN, i) > 0.0) && (length_lim)) {
            lcrit = SQRT(D(M(M(M(2.0, galp), galp), V(F_TKE, i)), V(F_NN, i)));
            if (V(F_L, i) > lcrit) V(F_L, i) = lcrit;
        }
        V(F_EPS, i) = D(M(cde, SQRT(M(M(V(F_TKE, i), V(F_TKE, i)), V(F_TKE, i)))), V(F_L, i));
        if (V(F_EPS, i) < eps_min) {
            V(F_EPS, i) = eps_min;
            V(F_L, i) = D(M(cde, SQRT(M(M(V(F_TKE, i), V(F_TKE, i)), V(F_TKE, i)))), eps_min);
        }
    }
}
