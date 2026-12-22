// WOOF-OPTIN: gotm
// Copyright by the GOTM-team under the GNU Public License - www.gnu.org
// Original author(s): Lars Umlauf
// Translated in 2026 to CUDA C++ from GOTM's src/turbulence/cmue_d.F90 by optional/gotm/tools/translate.py;
// do not edit. GNU General Public License: see ../../LICENSE and ../../NOTICE.md.

__device__ void cmue_d(COLUMN_ARGS, int nlev)
{
    const rk cc1 = g[G_CC1];
    const rk ct1 = g[G_CT1];
    const rk a5 = g[G_A5];
    const rk at3 = g[G_AT3];
    const rk at5 = g[G_AT5];
    const rk at2 = g[G_AT2];
    const rk at1 = g[G_AT1];
    const rk a2 = g[G_A2];
    const rk a3 = g[G_A3];
    const rk a1 = g[G_A1];
    const rk cm0 = g[G_CM0];
    int i = 0;
    rk n = 0.0;
    rk nt = 0.0;
    rk d0 = 0.0;
    rk d1 = 0.0;
    rk d2 = 0.0;
    rk d3 = 0.0;
    rk d4 = 0.0;
    rk d5 = 0.0;
    rk n0 = 0.0;
    rk n1 = 0.0;
    rk n2 = 0.0;
    rk nt0 = 0.0;
    rk nt1 = 0.0;
    rk nt2 = 0.0;
    rk dcm = 0.0;
    rk ncm = 0.0;
    rk ncmp = 0.0;
    rk cm3_inv = 0.0;
    rk tmp0 = 0.0;
    rk tmp1 = 0.0;
    rk tmp2 = 0.0;
    rk anmin = 0.0;
    rk anminnum = 0.0;
    rk anminden = 0.0;
    n = M(0.5, cc1);
    nt = ct1;
    d0 = M(M(36.0, glibc_pow(n, 3.0)), glibc_pow(nt, 2.0));
    d1 = A(M(M(M(M(84.0, a5), at3), glibc_pow(n, 2.0)), nt), M(M(M(36.0, at5), glibc_pow(n, 3.0)), nt));
    d2 = S(M(M(9.0, S(glibc_pow(at2, 2.0), glibc_pow(at1, 2.0))), glibc_pow(n, 3.0)), M(M(M(12.0, S(glibc_pow(a2, 2.0), M(3.0, glibc_pow(a3, 2.0)))), n), glibc_pow(nt, 2.0)));
    d3 = A(A(M(M(M(M(12.0, a5), at3), S(M(a2, at1), M(M(3.0, a3), at2))), n), M(M(M(M(12.0, a5), at3), S(glibc_pow(a3, 2.0), glibc_pow(a2, 2.0))), nt)), M(M(M(M(12.0, at5), S(M(3.0, glibc_pow(a3, 2.0)), glibc_pow(a2, 2.0))), n), nt));
    d4 = A(M(M(M(48.0, glibc_pow(a5, 2.0)), glibc_pow(at3, 2.0)), n), M(M(M(M(36.0, a5), at3), at5), glibc_pow(n, 2.0)));
    d5 = M(M(M(3.0, S(glibc_pow(a2, 2.0), M(3.0, glibc_pow(a3, 2.0)))), S(glibc_pow(at1, 2.0), glibc_pow(at2, 2.0))), n);
    n0 = M(M(M(36.0, a1), glibc_pow(n, 2.0)), glibc_pow(nt, 2.0));
    n1 = A(A(-M(M(M(M(12.0, a5), at3), A(at1, at2)), glibc_pow(n, 2.0)), M(M(M(M(M(8.0, a5), at3), S(S(M(6.0, a1), a2), M(3.0, a3))), n), nt)), M(M(M(M(36.0, a1), at5), glibc_pow(n, 2.0)), nt));
    n2 = M(M(M(9.0, a1), S(glibc_pow(at2, 2.0), glibc_pow(at1, 2.0))), glibc_pow(n, 2.0));
    nt0 = M(M(M(12.0, at3), glibc_pow(n, 3.0)), nt);
    nt1 = M(M(M(12.0, a5), glibc_pow(at3, 2.0)), glibc_pow(n, 2.0));
    nt2 = A(M(M(M(M(9.0, a1), at3), S(at1, at2)), glibc_pow(n, 2.0)), M(M(M(S(M(M(6.0, a1), S(a2, M(3.0, a3))), M(4.0, S(glibc_pow(a2, 2.0), M(3.0, glibc_pow(a3, 2.0))))), at3), n), nt));
    cm3_inv = D(1.0, gotm_powi(cm0, 3));
    anminnum = A(-A(d1, nt0), SQRT(S(glibc_pow(A(d1, nt0), 2.0), M(M(4.0, d0), A(d4, nt1)))));
    anminden = M(2.0, A(d4, nt1));
    anmin = D(anminnum, anminden);
    if (fabs(S(n2, d5)) < 1e-10) {
        for (i = 1; i <= nlev - 1; ++i) {
            V(F_AN, i) = gotm_max(V(F_AN, i), M(0.5, anmin));
            tmp0 = S(S(-d0, M(A(d1, nt0), V(F_AN, i))), M(M(A(d4, nt1), V(F_AN, i)), V(F_AN, i)));
            tmp1 = A(A(-d2, n0), M(S(S(n1, d3), nt2), V(F_AN, i)));
            V(F_AS, i) = -D(tmp0, tmp1);
            dcm = A(A(A(A(A(d0, M(d1, V(F_AN, i))), M(d2, V(F_AS, i))), M(M(d3, V(F_AN, i)), V(F_AS, i))), M(M(d4, V(F_AN, i)), V(F_AN, i))), M(M(d5, V(F_AS, i)), V(F_AS, i)));
            ncm = A(A(n0, M(n1, V(F_AN, i))), M(n2, V(F_AS, i)));
            ncmp = A(A(nt0, M(nt1, V(F_AN, i))), M(nt2, V(F_AS, i)));
            V(F_CMUE1, i) = D(M(cm3_inv, ncm), dcm);
            V(F_CMUE2, i) = D(M(cm3_inv, ncmp), dcm);
        }
    } else {
        for (i = 1; i <= nlev - 1; ++i) {
            V(F_AN, i) = gotm_max(V(F_AN, i), M(0.5, anmin));
            tmp0 = S(S(-d0, M(A(d1, nt0), V(F_AN, i))), M(M(A(d4, nt1), V(F_AN, i)), V(F_AN, i)));
            tmp1 = A(A(-d2, n0), M(S(S(n1, d3), nt2), V(F_AN, i)));
            tmp2 = S(n2, d5);
            V(F_AS, i) = D(A(-tmp1, SQRT(S(M(tmp1, tmp1), M(M(4.0, tmp0), tmp2)))), M(2.0, tmp2));
            dcm = A(A(A(A(A(d0, M(d1, V(F_AN, i))), M(d2, V(F_AS, i))), M(M(d3, V(F_AN, i)), V(F_AS, i))), M(M(d4, V(F_AN, i)), V(F_AN, i))), M(M(d5, V(F_AS, i)), V(F_AS, i)));
            ncm = A(A(n0, M(n1, V(F_AN, i))), M(n2, V(F_AS, i)));
            ncmp = A(A(nt0, M(nt1, V(F_AN, i))), M(nt2, V(F_AS, i)));
            V(F_CMUE1, i) = D(M(cm3_inv, ncm), dcm);
            V(F_CMUE2, i) = D(M(cm3_inv, ncmp), dcm);
        }
    }
}
