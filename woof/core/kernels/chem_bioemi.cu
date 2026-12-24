// WRF-Chem's simple Guenther biogenic emissions for RADM2/RADM2SORG
// (bio_emiss_opt = 1, GUNTHER1), WRF 4.8.1 (byte-identical in 4.7.1).
//
// SOURCE.
// * chem/module_bioemi_simple.F:16-148 bio_emissions.  biogen (:953-1151)
//   and biosplit (:1155-1374, the RADM2/RACM "else" branch, vegflag false)
//   run per column on the lowest level.  The emission-factor tables (bioemiin
//   :152-949, USGS with the season already applied) and ixxxlu arrive from
//   the host (woof/core/chem_bioemi.py).
// * chem/module_emissions_anthropogenics.F:317-384 add_biogenics, case
//   GUNTHER1:
//     conv_rho = dtstep/(dz8w(kts)*60.)
//     chem(kts, p_x) = chem(kts, p_x) + e_bio(p_x-1)*conv_rho
//   for iso, oli, xyl, olt, ket, ald, hcho, ora2, no, hc3 (eth, co and ol2
//   read e_bio slots biosplit never sets, so they add zero).  ket is added a
//   second time from e_bio(lket) by the CRIMECH block (:351-353), because
//   RADM2 has ket too.  That is this unit's program; compiled with
//   BIOEMI_KET_ONCE (correct-mode finding FQ23, RunConfig
//   bioemi_ket_added_once) ket is added once.
//
// e_bio slot order (and the chem row table's): iso oli xyl olt ket ald hcho
// ora2 no hc3.
//
// Evaluation order is gfortran -O0's: left to right inside parentheses, each
// operation rounded to binary32 by an explicit round-to-nearest intrinsic
// (FADD/FSUB/FMUL/FDIV/FSQRT), so NVRTC cannot contract to an FMA.  exp is
// glibc 2.39's expf (gfk_exp).  glibc_flt32.cuh is prepended by the shared
// kernel loader.  One thread per column.

#define NSLOT 10
#define S_ISO 0
#define S_OLI 1
#define S_XYL 2
#define S_OLT 3
#define S_KET 4
#define S_ALD 5
#define S_HCHO 6
#define S_ORA2 7
#define S_NO 8
#define S_HC3 9

extern "C" __global__ void chem_bioemi(
    const unsigned long long* __restrict__ rows,   // float* (nz, ny, nx), NSLOT
    float* __restrict__ e_bio,                     // (NSLOT, ny, nx) ppm m min-1
    const float* __restrict__ t1,                  // t_phy(kts), K
    const float* __restrict__ p1,                  // p_phy(kts), Pa
    const float* __restrict__ gsw,                 // W m-2
    const int* __restrict__ ivgtyp,                // USGS class, 1..25
    const float* __restrict__ dz1,                 // dz8w(kts), m
    const float* __restrict__ factors,             // (4, 25): aefiso aefmter aefovoc aef_n
    const int* __restrict__ ixxxlu,                // (25)
    const int compute,
    const float dtstep,
    const long long ncol)
{
    const long long c = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ncol) return;
    if (compute) {
        // bio_emissions (:96-142)
        const int iland = ivgtyp[c];
        const int lu = ixxxlu[iland - 1];
        const float ta = t1[c];
        const float rad = gsw[c];
        const float pa = FMUL(0.01f, p1[c]);
        // biogen (:1004-1013): the empirical constants, REAL variables.
        const float alpha = 0.0027f, cl1 = 1.066f, r = 8.314f;
        const float ct1 = 95000.0f, ct2 = 230000.0f, tm = 314.0f, ts = 303.0f;
        const float beta = 0.09f;
        float ecf_iso = 0.0f, ecf_mter = 0.0f, ecf_ovoc = 0.0f, ecf_n = 0.0f;
        float tsoil;
        if (lu == 4 || lu == 5) {
            // forest (:1028-1050)
            const float par = FMUL(2.0f, rad);
            const float cl = FDIV(FMUL(FMUL(alpha, cl1), par),
                                  FSQRT(FADD(1.0f, FMUL(FMUL(FMUL(alpha, alpha), par), par))));
            const float rtt = FMUL(FMUL(r, ts), ta);
            const float ct = FDIV(gfk_exp(FDIV(FMUL(ct1, FSUB(ta, ts)), rtt)),
                                  FADD(1.0f, gfk_exp(FDIV(FMUL(ct2, FSUB(ta, tm)), rtt))));
            ecf_iso = FMUL(cl, ct);
            ecf_mter = gfk_exp(FMUL(beta, FSUB(ta, ts)));
            ecf_ovoc = ecf_mter;
            tsoil = FADD(FMUL(0.84f, FSUB(ta, 273.15f)), 3.6f);
            ecf_n = gfk_exp(FMUL(0.071f, tsoil));
        }
        if (lu == 2) {
            // agricultural (:1055-1062)
            ecf_iso = gfk_exp(FMUL(0.1f, FSUB(FSUB(ta, 30.0f), 273.15f)));
            ecf_mter = ecf_iso;
            ecf_ovoc = ecf_iso;
            tsoil = FADD(FMUL(0.72f, FSUB(ta, 273.15f)), 5.8f);
            ecf_n = gfk_exp(FMUL(0.071f, tsoil));
        }
        if (lu == 3 || lu == 6) {
            // grassland and other natural (:1067-1074)
            ecf_iso = gfk_exp(FMUL(0.1f, FSUB(FSUB(ta, 30.0f), 273.15f)));
            ecf_mter = ecf_iso;
            ecf_ovoc = ecf_iso;
            tsoil = FADD(FMUL(0.66f, FSUB(ta, 273.15f)), 8.8f);
            ecf_n = gfk_exp(FMUL(0.071f, tsoil));
        }
        if (lu == 1 || iland == 16 || iland == 24) {
            // non-emitting (:1079-1084); iswater_temp = 16, isice_temp = 24
            ecf_iso = 0.0f; ecf_mter = 0.0f; ecf_ovoc = 0.0f; ecf_n = 0.0f;
        }
        // emissions (:1097-1147)
        const float rat = FDIV(ta, pa);
        const float eiso = FMUL(FMUL(rat, 2.3095E-5f), FMUL(factors[iland - 1], ecf_iso));
        const float emter = FMUL(FMUL(rat, 1.1548E-5f), FMUL(factors[25 + iland - 1], ecf_mter));
        const float eovoc = FMUL(FMUL(rat, 1.4435E-5f), FMUL(factors[50 + iland - 1], ecf_ovoc));
        const float e_n = FMUL(FMUL(rat, 3.5633E-4f), FMUL(factors[75 + iland - 1], ecf_n));
        // biosplit (:1232-1371), emiss_bio zeroed per column (:118)
        float s[NSLOT];
        for (int n = 0; n < NSLOT; ++n) s[n] = 0.0f;
        s[S_ISO] = eiso;
        s[S_NO] = FADD(s[S_NO], e_n);
        if (lu == 2) {
            s[S_OLI] = FADD(s[S_OLI], FMUL(0.80f, emter));
            s[S_ISO] = FADD(s[S_ISO], FMUL(0.20f, emter));
            s[S_OLT] = FADD(s[S_OLT], FMUL(0.05f, eovoc));
            s[S_OLI] = FADD(s[S_OLI], FMUL(0.37f, eovoc));
            s[S_KET] = FADD(s[S_KET], FMUL(0.03f, eovoc));
            s[S_ALD] = FADD(s[S_ALD], FMUL(0.12f, eovoc));
        }
        if (lu == 3) {
            s[S_OLI] = FADD(s[S_OLI], FMUL(0.98f, emter));
            s[S_ISO] = FADD(s[S_ISO], FMUL(0.02f, emter));
            s[S_OLT] = FADD(s[S_OLT], FMUL(0.07f, eovoc));
            s[S_OLI] = FADD(s[S_OLI], FMUL(0.51f, eovoc));
            s[S_KET] = FADD(s[S_KET], FMUL(0.15f, eovoc));
            s[S_ALD] = FADD(s[S_ALD], FMUL(0.18f, eovoc));
        }
        if (lu == 4) {
            s[S_OLI] = FADD(s[S_OLI], FMUL(0.94f, emter));
            s[S_ISO] = FADD(s[S_ISO], FMUL(0.02f, emter));
            s[S_HCHO] = FADD(s[S_HCHO], FMUL(0.19f, eovoc));
            s[S_ALD] = FADD(s[S_ALD], FMUL(0.13f, eovoc));
            s[S_XYL] = FADD(s[S_XYL], FMUL(0.04f, emter));
            s[S_OLI] = FADD(s[S_OLI], FMUL(0.07f, eovoc));
            s[S_ORA2] = FADD(s[S_ORA2], FMUL(0.35f, eovoc));
        }
        if (lu == 5) {
            s[S_OLI] = FADD(s[S_OLI], FMUL(0.85f, emter));
            s[S_ISO] = FADD(s[S_ISO], FMUL(0.15f, emter));
            s[S_HCHO] = FADD(s[S_HCHO], FMUL(0.04f, eovoc));
            s[S_ALD] = FADD(s[S_ALD], FMUL(0.14f, eovoc));
            s[S_HC3] = FADD(s[S_HC3], FMUL(0.07f, eovoc));
            s[S_OLT] = FADD(s[S_OLT], FMUL(0.07f, eovoc));
            s[S_OLI] = FADD(s[S_OLI], FMUL(0.50f, eovoc));
            s[S_KET] = FADD(s[S_KET], FMUL(0.03f, eovoc));
            s[S_ORA2] = FADD(s[S_ORA2], FMUL(0.05f, eovoc));
        }
        // hc5, hc8 and ora1 slots are set by biosplit too but no
        // add_biogenics line reads them for RADM2; they are not carried.
        for (int n = 0; n < NSLOT; ++n) e_bio[(long long)n * ncol + c] = s[n];
    }
    // add_biogenics (:320-353)
    const float conv_rho = FDIV(dtstep, FMUL(dz1[c], 60.0f));
    for (int n = 0; n < NSLOT; ++n) {
        float* q = reinterpret_cast<float*>(rows[n]);
        q[c] = FADD(q[c], FMUL(e_bio[(long long)n * ncol + c], conv_rho));
    }
#ifndef BIOEMI_KET_ONCE
    {
        float* q = reinterpret_cast<float*>(rows[S_KET]);
        q[c] = FADD(q[c], FMUL(e_bio[(long long)S_KET * ncol + c], conv_rho));
    }
#endif
}
