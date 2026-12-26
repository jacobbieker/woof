// E3SM v3.2.0's ocean albedos and net shortwave on the coupler's flux grid:
// seq_flux_ocnalb_mct (driver-mct/main/seq_flux_mct.F90:795-973). real(r8);
// every operation an explicit round-to-nearest intrinsic in the Fortran's
// order (gfortran -O0 -ffp-contract=off). The orbital branch (shr_orb_decl,
// share/util/shr_orb_mod.F90:715-793, and shr_orb_cosz, :89-137, default path)
// follows the first kernel, behind WOOF_GLIBC239_TRIG64: its sin, cos and asin
// are glibc's (g239::g239_*: the opt-in transcription, word-exact, or in
// corrected mode correctly rounded stand-ins) and cosz**1.7 is glibc's pow
// (glibc_pow).
//
// A modified derivative of E3SM v3.2.0 (E3SM-Project/E3SM, tag v3.2.0,
// 648b167b7f95267a159a9fdee25faf604c2bfc4f). driver-mct (cpl7): University
// Corporation for Atmospheric Research and UChicago Argonne, LLC; E3SM:
// Copyright 2024, UChicago Argonne, LLC. BSD-3-Clause, the terms in
// licenses/LICENSE-E3SM-BSD-3-Clause.txt. This is not the version available
// from the E3SM project.
//
// Attribute vectors are MCT's rAttr(nflds, lsize): field k of point n at
// av[n * nflds + k]. One thread per point; no point reads another.

typedef double r8;
#define A(a,b) __dadd_rn((a),(b))
#define S(a,b) __dsub_rn((a),(b))
#define M(a,b) __dmul_rn((a),(b))
#define D(a,b) __ddiv_rn((a),(b))

enum { X_AVSDR, X_ANIDR, X_AVSDF, X_ANIDF, X_SWDN, X_SWUP, NX };
enum { A_SWNDR, A_SWNDF, A_SWVDR, A_SWVDF, NA };
enum { F_IFRAC, F_IFRAD, F_OFRAC, F_OFRAD, NF };

// flux_albav: the namelist's albedos everywhere, then ifrad = ifrac and
// ofrad = ofrac. Otherwise the net shortwave from the albedos xao holds
// (0 where anidr is 1, the dark side), and nothing else.
extern "C" __global__ void ocnalb(
    r8* __restrict__ xao, int nx, const int* __restrict__ kx, const r8* __restrict__ a2x, int na,
    const int* __restrict__ ka, r8* __restrict__ fr, int nf, const int* __restrict__ kf, int albav,
    r8 albdif, r8 albdir, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    r8* x = xao + (size_t)i * nx;
    if (albav) {
        const r8 anidr = albdir, avsdr = albdir, anidf = albdif, avsdf = albdif;
        x[kx[X_AVSDR]] = avsdr;
        x[kx[X_ANIDR]] = anidr;
        x[kx[X_AVSDF]] = avsdf;
        x[kx[X_ANIDF]] = anidf;
        r8* f = fr + (size_t)i * nf;
        f[kf[F_IFRAD]] = f[kf[F_IFRAC]];
        f[kf[F_OFRAD]] = f[kf[F_OFRAC]];
        return;
    }
    const r8 avsdr = x[kx[X_AVSDR]], anidr = x[kx[X_ANIDR]], avsdf = x[kx[X_AVSDF]], anidf = x[kx[X_ANIDF]];
    const r8* a = a2x + (size_t)i * na;
    r8 swupc = A(A(A(M(a[ka[A_SWNDR]], -anidr), M(a[ka[A_SWNDF]], -anidf)), M(a[ka[A_SWVDR]], -avsdr)),
                 M(a[ka[A_SWVDF]], -avsdf));
    r8 swdnc = A(A(A(a[ka[A_SWNDR]], a[ka[A_SWNDF]]), a[ka[A_SWVDR]]), a[ka[A_SWVDF]]);
    if (anidr == 1.0) {
        swupc = 0.0;
        swdnc = 0.0;
    }
    x[kx[X_SWDN]] = swdnc;
    x[kx[X_SWUP]] = swupc;
}

#ifdef WOOF_GLIBC239_TRIG64

// shr_orb_decl's delta (eccf is not used by the albedo). The sums are in the
// Fortran's order: lambm = lambm0 + (((calday - ve) * 2) * pi) / dayspy; the
// declination series' inner terms first (13/12 is folded by gfortran, passed
// as r1312).
__device__ __forceinline__ r8 orb_decl(r8 calday, r8 eccen, r8 mvelpp, r8 lambm0, r8 obliqr, r8 pi, r8 r1312)
{
    const r8 lambm = A(lambm0, D(M(M(S(calday, 80.5), 2.0), pi), 365.0));
    const r8 lmm = S(lambm, mvelpp);
    const r8 sinl = g239::g239_sin(lmm);
    const r8 lamb = A(lambm, M(eccen, A(M(2.0, sinl),
        M(eccen, A(M(1.25, g239::g239_sin(M(2.0, lmm))),
        M(eccen, S(M(r1312, g239::g239_sin(M(3.0, lmm))), M(0.25, sinl))))))));
    return g239::g239_asin(M(g239::g239_sin(obliqr), g239::g239_sin(lamb)));
}

// The branch's second loop for each point, after ocnalb's first: shr_orb_cosz
// (constant_zenith_angle_deg < 0, no dt_avg, no uniform_angle), the albedos,
// then update_alb: ifrad = ifrac and ofrad = ofrac. floor(jday) is a default
// integer in the Fortran (jday - floor(jday) is exact below 2^31).
// lat and lon are the domain's, degrees, per point.
extern "C" __global__ void ocnalb_orbital(
    r8* __restrict__ xao, int nx, const int* __restrict__ kx, r8* __restrict__ fr, int nf,
    const int* __restrict__ kf, const r8* __restrict__ lat, const r8* __restrict__ lon, r8 calday, r8 eccen,
    r8 mvelpp, r8 lambm0, r8 obliqr, r8 albdif, r8 pi, r8 deg2rad, r8 r1312, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const r8 delta = orb_decl(calday, eccen, mvelpp, lambm0, obliqr, pi, r1312);
    const r8 rlat = M(deg2rad, lat[i]);
    const r8 rlon = M(deg2rad, lon[i]);
    const r8 cosz = S(M(g239::g239_sin(rlat), g239::g239_sin(delta)),
                      M(M(g239::g239_cos(rlat), g239::g239_cos(delta)),
                        g239::g239_cos(A(M(M(S(calday, (r8)(int)floor(calday)), 2.0), pi), rlon))));
    r8 anidr, avsdr, anidf, avsdf;
    if (cosz > 0.0) {
        anidr = A(D(0.026, A(glibc_pow(cosz, 1.7), 0.065)),
                  M(M(M(0.150, S(cosz, 0.100)), S(cosz, 0.500)), S(cosz, 1.000)));
        avsdr = anidr;
        anidf = albdif;
        avsdf = albdif;
    } else {
        anidr = 1.0;
        avsdr = 1.0;
        anidf = 1.0;
        avsdf = 1.0;
    }
    r8* x = xao + (size_t)i * nx;
    x[kx[X_AVSDR]] = avsdr;
    x[kx[X_ANIDR]] = anidr;
    x[kx[X_AVSDF]] = avsdf;
    x[kx[X_ANIDF]] = anidf;
    r8* f = fr + (size_t)i * nf;
    f[kf[F_IFRAD]] = f[kf[F_IFRAC]];
    f[kf[F_OFRAD]] = f[kf[F_OFRAC]];
}

#endif  // WOOF_GLIBC239_TRIG64
