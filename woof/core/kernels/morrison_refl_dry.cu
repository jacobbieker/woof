// Morrison refl10cm_hm (module_mp_morr_two_moment.F:4536-4620, :4670)
// without the melting-particle term: rain, dry snow and dry graupel Rayleigh
// sums with the wrapper's -35 floor (:916), one point per thread, binary64.
//
// The words are those of woof.core.refl._refl10cm_morrison_dry_arrays, the
// same sum as array arithmetic: its operations in its order, uncontracted
// (woof.core.kernels._NO_FMAD_MODULES), with the thresholds it compares in
// binary32 kept in binary32.  An active mass with a zero, negative or
// non-finite number is NaN.

// numpy.maximum: a NaN operand wins.
__device__ static inline double mrd_maximum(double a, double b)
{
    return isnan(a) ? a : (isnan(b) ? b : (a > b ? a : b));
}

// One species' add to the sum; am4 = am * Gamma(4).
__device__ static inline void mrd_species(
    float q, float n, double rho, double am4, double gamma7,
    double dielectric, double* ze, bool* bad)
{
    if (!(q > 1.0e-9f)) return;
    const double number = (double)n * rho;
    if (!(number > 0.0 && isfinite(number))) { *bad = true; return; }
    const double mass = (double)q * rho;
    const double lam = cbrt(am4 * number / mass);
    *ze += dielectric * number * lam * gamma7 * pow(lam, -7.0) - 1.0e-22;
}

extern "C" __global__ void morrison_refl_dry(
    const float* __restrict__ qv, const float* __restrict__ qr,
    const float* __restrict__ nr, const float* __restrict__ qs,
    const float* __restrict__ ns, const float* __restrict__ qg,
    const float* __restrict__ ng, const float* __restrict__ t,
    const float* __restrict__ p,
    const double r_d, const double gamma7,
    const double am4_r, const double am4_s, const double am4_g,
    const double dielectric_s, const double dielectric_g,
    float* __restrict__ refl, const long long points)
{
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= points) return;
    const double qvk = mrd_maximum((double)qv[i], 1.0e-10);
    const double rho = 0.622 * (double)p[i] / (r_d * (double)t[i] * (qvk + 0.622));
    double ze = 3.0e-22;                      // the three 1e-22 floors
    bool bad = false;
    mrd_species(qr[i], nr[i], rho, am4_r, gamma7, 1.0, &ze, &bad);
    mrd_species(qs[i], ns[i], rho, am4_s, gamma7, dielectric_s, &ze, &bad);
    mrd_species(qg[i], ng[i], rho, am4_g, gamma7, dielectric_g, &ze, &bad);
    const double dbz = mrd_maximum(10.0 * log10(ze * 1.0e18), -35.0);
    refl[i] = bad ? nanf("") : (float)dbz;
}
