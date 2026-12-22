// WOOF-OPTIN: gotm
// Copyright by the GOTM-team under the GNU Public License - www.gnu.org
// Original author(s): Manuel Ruiz Villarreal, Hans Burchard
// Translated in 2026 to CUDA C++ from GOTM's src/turbulence/ispralength.F90 by optional/gotm/tools/translate.py;
// do not edit. GNU General Public License: see ../../LICENSE and ../../NOTICE.md.

__device__ void ispralength(COLUMN_ARGS, int nlev, rk depth)
{
    const rk cde = g[G_CDE];
    const rk k_min = g[G_K_MIN];
    const rk eps_min = g[G_EPS_MIN];
    const rk kappa = g[G_KAPPA];
    int i = 0;
    int slind = 0;
    int blind = 0;
    int index = 0;
    int index2 = 0;
    rk hms = 0.0;
    rk hmb = 0.0;
    rk db = 0.0;
    rk ds = 0.0;
    rk kml = 0.0;
    rk c2_i = 0.0;
    rk c3_i = 0.0;
    rk l_min = 0.0;
    l_min = D(M(cde, glibc_pow(k_min, 1.5)), eps_min);
    kml = 9.999999747378752e-06;
    c2_i = 0.06499999761581421;
    hms = 0.0;
    slind = 1;
    for (i = nlev; i >= 1; --i) {
        hms = A(hms, V(F_H, i));
        if (V(F_TKE, i) <= kml) {
            slind = i;
            break;
        }
    }
    hmb = 0.0;
    blind = nlev;
    for (i = 1; i <= nlev; ++i) {
        hmb = A(hmb, V(F_H, i));
        if (V(F_TKE, i) <= kml) {
            blind = i;
            break;
        }
    }
    if (blind > slind) {
        hms = M(0.5, depth);
        hmb = M(0.5, depth);
        blind = ((nlev) / (2));
        slind = ((nlev) / (2)) + 1;
    }
    db = 0.0;
    for (i = 1; i <= blind; ++i) {
        db = A(db, V(F_H, i));
        V(F_L, i) = M(D(M(kappa, db), A(1.0, D(M(kappa, db), A(M(c2_i, hmb), l_min)))), gotm_powi(V(F_XRF, i), 3));
        if (V(F_L, i) < l_min) V(F_L, i) = l_min;
    }
    ds = V(F_H, nlev);
    for (i = nlev - 1; i >= slind; --i) {
        ds = A(ds, V(F_H, i));
        V(F_L, i) = M(D(M(kappa, ds), A(1.0, D(M(kappa, ds), A(M(c2_i, hms), l_min)))), gotm_powi(V(F_XRF, i), 3));
        if (V(F_L, i) < l_min) V(F_L, i) = l_min;
    }
    c3_i = M(V(F_L, slind), SQRT(D(V(F_NN, slind), V(F_TKE, slind))));
    if (c3_i < 1.000000013351432e-10) c3_i = 0.0;
    index = slind - 1;
    for (i = slind - 1; i >= blind + 1; --i) {
        if (V(F_NN, i) <= 0.0) {
            V(F_L, i) = l_min;
        } else {
            V(F_L, i) = gotm_max(M(c3_i, SQRT(D(V(F_TKE, i), V(F_NN, i)))), l_min);
            if (V(F_L, i) > V(F_L, slind)) V(F_L, i) = V(F_L, slind);
        }
        if (V(F_L, i) == l_min) {
            index = i;
            break;
        }
    }
    c3_i = M(V(F_L, blind), SQRT(D(V(F_NN, blind), V(F_TKE, blind))));
    if (c3_i < 1.000000013351432e-10) c3_i = 0.0;
    index2 = blind + 1;
    for (i = blind + 1; i <= index; ++i) {
        if (V(F_NN, i) <= 0.0) {
            V(F_L, i) = l_min;
        } else {
            V(F_L, i) = gotm_max(M(c3_i, SQRT(D(V(F_TKE, i), V(F_NN, i)))), l_min);
            if (V(F_L, i) > V(F_L, blind)) V(F_L, i) = V(F_L, blind);
        }
        if (V(F_L, i) == l_min) {
            index2 = i;
            break;
        }
    }
    for (i = index2 + 1; i <= index - 1; ++i) {
        V(F_L, i) = l_min;
    }
}
