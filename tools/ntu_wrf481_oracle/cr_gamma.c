/* Binary64-rounded-once float32 gamma functions, interposed over the C
 * library's lgammaf and tgammaf for the PINNED-GAMMA arm of the WRF v4.8.1
 * NTU oracle (tools/ntu_wrf481_oracle/build.sh).
 *
 * WRF v4.8.1's module_mp_ntu.F calls the Fortran 2008 LOG_GAMMA (and GAMMA)
 * intrinsics, which gfortran binds to the C library's lgammaf (tgammaf).
 * glibc 2.39's are not correctly rounded.  WOOF's are by owner ruling
 * (docs/gf_gamma_known_delta.md; WRF-4.8.1 plan decision 2), so the port is
 * graded at 0 ULP against this arm, and the stock arm's difference is the
 * declared gamma divergence.  The pattern is
 * tools/bmj_wrf461_oracle/cr_tgammaf.c.  No C-library code is copied: this
 * file calls the binary64 lgamma/tgamma and rounds once; within 64 binary64
 * ULP of a float32 rounding midpoint the x87 extended lgammal/tgammal
 * decides, and the oracle aborts rather than guess if that is close too.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

/* Distance from v to the nearest float32 rounding midpoint around f. */
static long double gap(float f, long double v)
{
    float lo = nextafterf(f, -INFINITY), hi = nextafterf(f, INFINITY);
    long double m1 = 0.5L * ((long double)f + (long double)lo);
    long double m2 = 0.5L * ((long double)f + (long double)hi);
    return fminl(fabsl(v - m1), fabsl(v - m2));
}

/* The binary64 value rounded once; within 64 binary64 ULP of a midpoint
 * the x87 extended value decides, and within 64 of ITS ULP the oracle
 * refuses rather than guess. */
static float round_once(const char *name, float x, double d, long double e)
{
    float f = (float)d;
    if (!isfinite(d) || d == 0.0 || gap(f, d) >= 64.0 * fabs(nextafter(d, INFINITY) - d))
        return f;
    f = (float)e;
    if (gap(f, e) < 64.0L * fabsl(nextafterl(e, INFINITY) - e)) {
        fprintf(stderr, "cr_gamma: %s(%a) is too close to a float32 midpoint; refusing\n", name, x);
        abort();
    }
    return f;
}

float lgammaf(float x)
{
    return round_once("lgammaf", x, lgamma((double)x), lgammal((long double)x));
}

float tgammaf(float x)
{
    return round_once("tgammaf", x, tgamma((double)x), tgammal((long double)x));
}
