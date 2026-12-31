// WRF-Chem's MEGAN v2.04 biogenic emissions for RADM2/RADM2SORG
// (bio_emiss_opt = 3, MEGAN2), WRF 4.8.1.
//
// SOURCE.
// * chem/module_bioemi_megan2.F bio_emissions_megan2 (:27-1846), the column
//   loop (:577-1843) with the RADM2 conversion (:1080-1147), and its
//   CONTAINed GAMMA_TISOP, GAMMA_TNISP, GAMMA_LAI, GAMMA_P, GAMMA_A and
//   SOLARANGLE (:1854-2357).  The class and species tables
//   (chem/module_data_megan2.F) and the RADM2 conversion table
//   (chem/module_data_mgn2mech.F get_megan2radm2_table) arrive from the host
//   (woof/core/chem_megan.py), restricted to the entries whose RADM2 target
//   the column loop's IF chain adds to.
// * chem/module_emissions_anthropogenics.F add_biogenics, case MEGAN2
//   (:429-440):
//     con2ppm = dtstep/(dz8w(kts)*60.)
//     chem(kts, n+1) = chem(kts, n+1) + con2ppm*e_bio(n)
//
// Slot order (e_bio and the chem row table's): iso oli hc3 olt ket ald hcho
// eth ora2 co no ol2 hc5 hc8 ora1, the IF chain's order.
//
// Evaluation order is gfortran -O0's: left to right inside parentheses, each
// operation rounded to binary32 by an explicit round-to-nearest intrinsic,
// so NVRTC cannot contract to an FMA.  EXP, SIN, COS and the real power
// sindelta**2. are glibc 2.39's expf, sinf, cosf and powf (gfk_exp,
// glibc_sinf, glibc_cosf, gfk_pow); SQRT is the correctly rounded square
// root; LAI**2 and PHI**2 are products.  Constant
// expressions gfortran folds at compile time (2.*PI, D2RAD = PI/180., 4.766*
// 0.5, -SIN(0.40907)) arrive folded from the host.  One thread per column.

#define NSLOT 15
#define NCLASS 20
#define NPFT 4

// The float table, offsets in floats (woof/core/chem_megan.py packs it):
#define T_EF 0                         // EF(class, pft), class-major, 20*4
#define T_TDF (T_EF + NCLASS * NPFT)   // tdf_prm(class)
#define T_LDF (T_TDF + NCLASS)         // ldf_fct(class)
#define T_RHO (T_LDF + NCLASS)         // rho_fct(class)
#define T_A (T_RHO + NCLASS)           // anew agro amat aold (5 each)
#define T_CONST (T_A + 20)             // folded constants, see C_*
#define C_D2RAD 0
#define C_TWOPI 1                      // 2.*PI
#define C_TWO314 2                     // 2.*3.14
#define C_PARF 3                       // 4.766*0.5
#define C_MSIN 4                       // -SIN(0.40907)

__device__ __forceinline__ float megan_sq(float x) { return FMUL(x, x); }

extern "C" __global__ void chem_megan(
    const unsigned long long* __restrict__ rows,   // float* (nz, ny, nx), NSLOT
    float* __restrict__ e_bio,                     // (NSLOT, ny, nx) ppm m min-1
    const float* __restrict__ t2,                  // K
    const float* __restrict__ swdown,              // W m-2
    const float* __restrict__ rho1,                // rho_phy(kts), kg m-3
    const float* __restrict__ dz1,                 // dz8w(kts), m
    const float* __restrict__ xlat,
    const float* __restrict__ xlong,
    const float* __restrict__ isop,                // msebio_isop
    const float* __restrict__ pftp,                // (4, ny, nx) bt nt sb hb, %
    const float* __restrict__ laic,                // mlai(current_month)
    const float* __restrict__ laip,                // mlai(previous_month)
    const float* __restrict__ tsa24,               // mtsa(previous_month)
    const float* __restrict__ swd24,               // mswdown(previous_month)
    const float* __restrict__ tab,                 // see T_*
    const int* __restrict__ aindx,                 // GAMMA_A category of each class, 1..5
    const int nmap,
    const int* __restrict__ map_slot,              // slot of each conversion entry
    const int* __restrict__ map_class,             // mg20_map of its MEGAN species (1-based)
    const float* __restrict__ map_sp,              // (nmap, 6): factor, mwt, EF_frac(1:4)
    const int* __restrict__ map_isop,              // 1 where the species is is_isoprene
    const int compute,
    const int julday,
    const float tmidh,
    const int tstlen,                              // INTEGER t = DaysInMonth(previous_month)
    const float dtstep,
    const long long ncol)
{
    const long long c = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ncol) return;
    if (compute) {
        const float* K = tab + T_CONST;
        float tsa = t2[c];
        const float lat = xlat[c];
        const float lon = xlong[c];
        const float swd = swdown[c];
        const float lc = laic[c];
        const float lp = laip[c];
        const float d_temp = tsa24[c];
        const float s24 = swd24[c];
        if (tsa > 315.0f) tsa = 315.0f;
        const float par = FMUL(K[C_PARF], swd);
        const float par24 = FMUL(FMUL(s24, 4.766f), 0.5f);

        // GAMMA_LAI(LAIc)
        const float gam_lht = FDIV(FMUL(0.49f, lc),
                                   FSQRT(FADD(1.0f, FMUL(0.2f, megan_sq(lc)))));

        // GAMMA_P(julday, tmidh, lat, lon, par, par24)
        float gam_pho;
        {
            int doy = julday;
            float hour = FADD(tmidh, FDIV(lon, 15.0f));
            if (hour < 0.0f) {
                hour = FADD(hour, 24.0f);
                doy = doy - 1;
            }
            // SOLARANGLE(doy, hour, lat)
            const float sindelta = FMUL(K[C_MSIN],
                glibc_cosf(FDIV(FMUL(6.28f, FADD((float)doy, 10.0f)), 365.0f)));
            const float cosdelta = FSQRT(FSUB(1.0f, gfk_pow(sindelta, 2.0f)));  // sindelta**2. is powf
            const float a = FMUL(glibc_sinf(FMUL(lat, K[C_D2RAD])), sindelta);
            const float b = FMUL(glibc_cosf(FMUL(lat, K[C_D2RAD])), cosdelta);
            const float sin_sa = FADD(a, FMUL(b,
                glibc_cosf(FDIV(FMUL(K[C_TWOPI], FSUB(hour, 12.0f)), 24.0f))));
            if (sin_sa <= 0.0f) {
                gam_pho = 0.0f;
            } else {
                const float ptoa = FADD(3000.0f, FMUL(99.0f,
                    glibc_cosf(FDIV(FMUL(K[C_TWO314], FSUB((float)doy, 10.0f)), 365.0f))));
                const float phi = FDIV(par, FMUL(sin_sa, ptoa));
                const float bbb = FADD(1.0f, FMUL(0.0005f, FSUB(par24, 400.0f)));
                const float aaa = FSUB(FMUL(FMUL(2.46f, bbb), phi), FMUL(0.9f, megan_sq(phi)));
                gam_pho = FMUL(sin_sa, aaa);
            }
            if (sin_sa <= 0.0175f && gam_pho > 0.1f) gam_pho = 0.1f;
        }

        // GAMMA_A's leaf-age fractions depend on the class only through
        // AINDX; the fractions themselves are the column's.
        float fnew, fgro, fmat, fold;
        if (lp == lc) {
            fnew = 0.0f; fgro = 0.1f; fmat = 0.8f; fold = 0.1f;
        } else if (lp > lc) {
            fnew = 0.0f; fgro = 0.0f;
            fold = FDIV(FSUB(lp, lc), lp);
            fmat = FSUB(1.0f, fold);
        } else {
            const float t = (float)tstlen;
            float ti;
            if (d_temp <= 303.0f) ti = FADD(5.0f, FMUL(0.7f, FSUB(300.0f, d_temp)));
            else ti = 2.9f;
            const float tm = FMUL(2.3f, ti);
            const float ratio = FDIV(lp, lc);
            if (t <= ti) fnew = FSUB(1.0f, ratio);
            else fnew = FMUL(FDIV(ti, t), FSUB(1.0f, ratio));
            if (t <= tm) fmat = ratio;
            else fmat = FADD(ratio, FMUL(FDIV(FSUB(t, tm), t), FSUB(1.0f, ratio)));
            fgro = FSUB(FSUB(1.0f, fnew), fmat);
            fold = 0.0f;
        }

        // GAMMA_TISOP's terms (class 1 only)
        float adjust[NCLASS];
        for (int k = 0; k < NCLASS; ++k) {
            float gam_tmp;
            if (k == 0) {
                const float eopt = FMUL(1.75f, gfk_exp(FMUL(0.08f, FSUB(d_temp, 297.0f))));
                const float topt = FADD(313.0f, FMUL(0.6f, FSUB(d_temp, 297.0f)));
                const float x = FDIV(FSUB(FDIV(1.0f, topt), FDIV(1.0f, tsa)), 0.00831f);
                const float aaa = FMUL(FMUL(eopt, 200.0f), gfk_exp(FMUL(80.0f, x)));
                const float bbb = FSUB(200.0f, FMUL(80.0f, FSUB(1.0f, gfk_exp(FMUL(200.0f, x)))));
                gam_tmp = FDIV(aaa, bbb);
            } else {
                gam_tmp = gfk_exp(FMUL(tab[T_TDF + k], FSUB(tsa, 303.0f)));
            }
            const int ai = aindx[k] - 1;
            const float gam_age = FADD(FADD(FADD(FMUL(fnew, tab[T_A + ai]),
                                                 FMUL(fgro, tab[T_A + 5 + ai])),
                                            FMUL(fmat, tab[T_A + 10 + ai])),
                                       FMUL(fold, tab[T_A + 15 + ai]));
            const float ldf = tab[T_LDF + k];
            adjust[k] = FMUL(FMUL(FMUL(FMUL(FMUL(gam_tmp, gam_age), gam_lht), 1.0f),
                                  tab[T_RHO + k]),
                             FADD(FSUB(1.0f, ldf), FMUL(gam_pho, ldf)));
        }

        // E_megan2 of each converted species, then the RADM2 conversion in
        // the table's order (gas_emis = radm2_per_megan * E; e_bio +=
        // gas_emis * convert2).
        float pft[NPFT];
        for (int k = 0; k < NPFT; ++k) pft[k] = FMUL(0.01f, pftp[(long long)k * ncol + c]);
        const float convert2 = FDIV(0.02897f, FMUL(rho1[c], 60.0f));
        float s[NSLOT];
        for (int n = 0; n < NSLOT; ++n) s[n] = 0.0f;
        for (int m = 0; m < nmap; ++m) {
            const float* sp = map_sp + (long long)m * 6;
            const int cls = map_class[m] - 1;
            float e;
            if (map_isop[m]) {
                e = FMUL(adjust[0], isop[c]);
            } else {
                float eps = 0.0f;
                for (int k = 0; k < NPFT; ++k)
                    eps = FADD(eps, FMUL(FMUL(pft[k], tab[T_EF + cls * NPFT + k]), sp[2 + k]));
                e = FDIV(FMUL(eps, adjust[cls]), sp[1]);
            }
            if (e < 0.001f) e = 0.0f;
            const float gas = FMUL(sp[0], e);
            const int n = map_slot[m];
            s[n] = FADD(s[n], FMUL(gas, convert2));
        }
        for (int n = 0; n < NSLOT; ++n) e_bio[(long long)n * ncol + c] = s[n];
    }
    // add_biogenics, case MEGAN2
    const float con2ppm = FDIV(dtstep, FMUL(dz1[c], 60.0f));
    for (int n = 0; n < NSLOT; ++n) {
        float* q = reinterpret_cast<float*>(rows[n]);
        q[c] = FADD(q[c], FMUL(con2ppm, e_bio[(long long)n * ncol + c]));
    }
}
