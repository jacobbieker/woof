// Blowing-snow sublimation (opt-in, blowing_snow = "dery-yau"): woof's own
// code, written from the papers; not WRF and not bitwise to any upstream.
//
// One thread per surface column, after the Noah-MP land call (operator
// split, woof/core/blowing_snow.py).
//
// * Column sublimation rate: Dery & Yau (2001, Boundary-Layer Meteorol. 99,
//   eqs 10-14, Table II), equal to Dery & Yau (2002, JGR 107 D23 4679, eq 7,
//   Table 1): a cubic in x = -xi / 1e-12 m2 s-1 and U = U10, mm day-1 SWE,
//   clamped at zero outside its fitted range.  xi = (RHi - 1) /
//   (2 rho_ice (Fk + Fd)) with Fk, Fd of Rogers & Yau (1989).  Q0s is used
//   as is (the reference-threshold fit, Ut = 6.975 m s-1): the 2002 paper's
//   saltation normaliser U' has no published value (see the module).
// * Occurrence, yes/no as in Dery & Yau (2002): snow on the column, T2 below
//   0 C, RHi < 1 and U10 above the Li & Pomeroy (1997) threshold (dry snow
//   9.43 + 0.18 T + 0.0033 T^2, T in C; 9.9 m s-1 when the top layer holds
//   liquid).
// * Coupling: dm = Qs dt / 86400 kg m-2, capped so the top layer keeps
//   0.1 kg m-2 of ice (SNEQV with no layers), comes off the top layer's ice
//   and thickness at its ice density (or SNEQV and SNOWH pro rata with no
//   layers), and leaves as a surface vapour flux: qfx += dm/dt,
//   lh += Ls dm/dt, hfx -= Ls dm/dt, read by the PBL that follows.
#define BS_NSNOW 3
#define BS_NSNSO 7

extern "C" __global__ void blowing_snow_dery_yau(
    float* snow, float* snowh, const int* isnow, float* snice,
    const float* snliq, float* zsnso, const float* t2, const float* q2,
    const float* psfc, const float* u10, const float* v10,
    const float* xland, const float* xice, float* qfx, float* hfx,
    float* lh, float* acbssub, const float dt,
    const float xice_threshold, const long long n)
{
    const long long c = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n) return;
    const float BS_LS = 2.838e6f;      // latent heat of sublimation, J kg-1
    const float BS_RV = 461.5f;        // water vapour gas constant
    const float BS_KAIR = 0.024f;      // thermal conductivity of air, W m-1 K-1
    const float BS_RHO_ICE = 900.0f;   // ice density in xi (Dery & Yau)
    const float BS_EPS = 0.622f;
    const float BS_KEEP = 0.1f;        // kg m-2 of ice left in the top layer
    if (xland[c] >= 1.5f || xice[c] >= xice_threshold) return;
    const float sneqv = snow[c];
    if (!(sneqv > BS_KEEP)) return;
    const float t = t2[c];
    if (!(t < 273.15f)) return;
    const float p = psfc[c];
    // qsi = (3.8 / p_hPa) exp(21.87 (T - 273.16) / (T - 7.66)), Dery & Yau (2002)
    const float qsi = (3.8f / (0.01f * p)) * expf(21.87f * (t - 273.16f) / (t - 7.66f));
    const float rhi = q2[c] / qsi;
    if (!(rhi < 1.0f)) return;
    const int ns = isnow[c];
    const int top = ns + BS_NSNOW;           // slot of the top snow layer
    const bool layered = ns < 0 && ns >= -BS_NSNOW;
    const float liq_top = layered ? snliq[(long long)top * n + c] : 0.0f;
    const float tc = t - 273.15f;
    const float ut = liq_top > 0.0f ? 9.9f : 9.43f + 0.18f * tc + 0.0033f * tc * tc;
    const float uu = u10[c], vv = v10[c];
    const float u = sqrtf(uu * uu + vv * vv);
    if (!(u > ut)) return;
    // xi (Rogers & Yau 1989): Fk heat conduction, Fd vapour diffusion
    const float esi = __fdiv_rn(qsi * p, BS_EPS);
    const float diff = 2.21e-5f * powf(__fdiv_rn(t, 273.15f), 1.94f) * (101325.0f / p);
    const float fk = (BS_LS / (BS_RV * t) - 1.0f) * BS_LS / (BS_KAIR * t);
    const float fd = BS_RV * t / (diff * esi);
    const float xi = (rhi - 1.0f) / (2.0f * BS_RHO_ICE * (fk + fd));
    const float x = -xi * 1.0e12f;
    const float qs = 3.78407e-1f + x * (-8.64089e-2f + x * (-1.60570e-2f + x * 7.25516e-4f))
        + u * (-1.25650e-1f + x * (2.48430e-2f + x * -9.56871e-4f))
        + u * u * (1.24600e-2f + x * 1.56862e-3f)
        + u * u * u * -2.93002e-4f;
    if (!(qs > 0.0f)) return;                 // mm day-1 SWE
    float dm = __fdiv_rn(qs * dt, 86400.0f);            // kg m-2 this step
    if (layered) {
        const long long it = (long long)top * n + c;
        const float ice = snice[it];
        const float cap = ice - BS_KEEP;
        if (!(cap > 0.0f)) return;
        dm = fminf(dm, cap);
        // the top layer's thickness: ZSNSO is depth below the snow surface,
        // DZSNSO(top) = -ZSNSO(top)
        const float dz = -zsnso[it];
        const float ddz = dz > 0.0f ? dz * (dm / ice) : 0.0f;
        snice[it] = ice - dm;
        // the snow surface drops by ddz: every interface below it rises
        for (int s = top; s < BS_NSNSO; ++s)
            zsnso[(long long)s * n + c] += ddz;
        snowh[c] = fmaxf(snowh[c] - ddz, 0.0f);
    } else {
        dm = fminf(dm, sneqv - BS_KEEP);
        snowh[c] = snowh[c] * ((sneqv - dm) / sneqv);
    }
    snow[c] = sneqv - dm;
    const float flux = dm / dt;               // kg m-2 s-1
    qfx[c] += flux;
    lh[c] += BS_LS * flux;
    hfx[c] -= BS_LS * flux;
    acbssub[c] += dm;
}
