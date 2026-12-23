// WOOF-OPTIN: gotm
// Copyright by the GOTM-team under the GNU Public License - www.gnu.org
// Original author(s): Manuel Ruiz Villarreal, Hans Burchard
// Translated in 2026 to CUDA C++ from GOTM's src/turbulence/potentialml.F90 by optional/gotm/tools/translate.py;
// do not edit. GNU General Public License: see ../../LICENSE and ../../NOTICE.md.

__device__ void potentialml(COLUMN_ARGS, int nlev, rk z0b, rk z0s, rk depth)
{
    const rk kappa = g[G_KAPPA];
    const bool length_lim = g[G_LENGTH_LIM] != 0.0;
    const rk galp = g[G_GALP];
    const rk cde = g[G_CDE];
    const rk eps_min = g[G_EPS_MIN];
    // woof, 2026: woof_e3sm_gotm_length_search. Both searches end where the parcel's energy is used up
    const bool energy = g[G_LENGTH_SEARCH] != 0.0;
    int i = 0;
    int j = 0;
    rk lcrit = 0.0;
    rk buoydiff = 0.0;
    rk integral = 0.0;
    rk ceps = 0.0;
    V(F_LOCAL + 1, 0) = 0.0;
    V(F_LOCAL + 0, nlev) = 0.0;
    for (i = 1; i <= nlev - 1; ++i) {
        V(F_LOCAL + 1, i) = A(V(F_LOCAL + 1, i - 1), V(F_H, i));
        V(F_LOCAL + 0, i) = S(depth, V(F_LOCAL + 1, i));
    }
    for (i = 1; i <= nlev - 1; ++i) {
        V(F_LOCAL + 2, i) = 0.0;
        integral = 0.0;
        buoydiff = 0.0;
        for (j = i + 1; j <= nlev; ++j) {
            buoydiff = A(buoydiff, M(M(V(F_NN, j - 1), 0.5), A(V(F_H, j), V(F_H, j - 1))));
            integral = A(integral, M(buoydiff, V(F_H, j)));
            if (integral >= V(F_TKE, i)) {
                if (j != nlev) {
                    if (j != i + 1) {
                        V(F_LOCAL + 2, i) = S(V(F_LOCAL + 2, i), D(S(integral, V(F_TKE, i)), buoydiff));
                        // woof, 2026: woof_e3sm_gotm_length. The level sought is in layer j, whose thickness lu lacks
                        if (energy || (g[G_LENGTH_LAYER] != 0.0 && V(F_LOCAL + 2, i) <= 0.0))
                            V(F_LOCAL + 2, i) = A(V(F_LOCAL + 2, i), V(F_H, j));
                    } else {
                        if (V(F_NN, i) > 9.99999993922529e-09) {
                            V(F_LOCAL + 2, i) = D(M(1.4142135381698608, SQRT(V(F_TKE, i))), SQRT(V(F_NN, i)));
                        } else {
                            V(F_LOCAL + 2, i) = V(F_H, i);
                        }
                    }
                    break;
                }
            }
            V(F_LOCAL + 2, i) = A(V(F_LOCAL + 2, i), V(F_H, j));
        }
    }
    for (i = nlev - 1; i >= 1; --i) {
        V(F_LOCAL + 3, i) = 0.0;
        integral = 0.0;
        buoydiff = 0.0;
        for (j = energy ? i : i - 1; j >= 1; --j) {  // woof: layer i is the first below interface i
            buoydiff = A(buoydiff, M(M(V(F_NN, j), 0.5), A(V(F_H, j + 1), V(F_H, j))));
            integral = energy ? A(integral, M(buoydiff, V(F_H, j))) : S(integral, M(buoydiff, V(F_H, j)));
            if (integral >= V(F_TKE, i)) {
                if (j != (energy ? 1 : 0)) {
                    if (j != (energy ? i : i - 1)) {
                        V(F_LOCAL + 3, i) = S(V(F_LOCAL + 3, i), D(S(integral, V(F_TKE, i)), buoydiff));
                        if (energy) V(F_LOCAL + 3, i) = A(V(F_LOCAL + 3, i), V(F_H, j));
                    } else {
                        if (V(F_NN, i) > 9.99999993922529e-09) {
                            V(F_LOCAL + 3, i) = D(M(1.4142135381698608, SQRT(V(F_TKE, i))), SQRT(V(F_NN, i)));
                        } else {
                            V(F_LOCAL + 3, i) = V(F_H, i);
                        }
                    }
                    break;
                }
            }
            V(F_LOCAL + 3, i) = A(V(F_LOCAL + 3, i), V(F_H, j));
        }
    }
    for (i = nlev - 1; i >= 1; --i) {
        V(F_LOCAL + 4, i) = SQRT(M(V(F_LOCAL + 2, i), V(F_LOCAL + 3, i)));
        V(F_LOCAL + 5, i) = SQRT(M(V(F_LOCAL + 2, i), V(F_LOCAL + 3, i)));
    }
    ceps = 0.699999988079071;
    for (i = 1; i <= nlev - 1; ++i) {
        V(F_L, i) = V(F_LOCAL + 4, i);
    }
    V(F_L, 0) = M(kappa, z0b);
    V(F_L, nlev) = M(kappa, z0s);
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
