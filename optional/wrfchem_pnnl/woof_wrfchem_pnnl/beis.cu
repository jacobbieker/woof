// WOOF-OPTIN: wrfchem_pnnl
// WRF-Chem's BEIS 3.1.4 biogenic emissions for RADM2/RADM2SORG (bio_emiss_opt
// = 2, BEIS314), WRF 4.8.1: chem/module_bioemi_beis314.F bio_emissions_beis314
// (with its clnew, cguen, calc_zenithb, getpar, hrno, fertilizer_adj, veg_adj
// and growseason) and chem/module_emissions_anthropogenics.F add_biogenics,
// case BEIS314.  getpar is SMOKE's (COPYRIGHT (C) 2001 MCNC, "see file
// COPYRIGHT for conditions of use"); that is why this unit lives in the
// optional package (../NOTICE.md).
//
// Evaluation order is gfortran -O0's (the oracle build's -fdump-tree-original):
// left to right inside parentheses, each operation rounded to binary32 by an
// explicit round-to-nearest intrinsic.  EXP, SIN, COS, TAN, ATAN, ACOS and
// the real powers **0.3 and **0.666667 are glibc 2.39's expf, sinf, cosf,
// tanf, atanf, acosf and powf; SQRT is correctly rounded; integer powers are
// products.  Folded constants are written as gfortran folds them.
//
// Slots (ebio and the chem row table's): iso oli xyl hc3 olt ket ald hcho eth
// ora2 co no ete; add_biogenics adds ebio_ete to ol2 (the "RADM only" line).

#define NSLOT 13
#define B_ISO 0
#define B_NO 11

__device__ __forceinline__ float beis_cguen(float p) {
    if (p <= 0.01f) return 0.0f;
    return FDIV(FMUL(p, 1.41999998596e-3f),
                FSQRT(FADD(FMUL(FMUL(p, 1.00000011116e-6f), p), 1.0f)));
}

__device__ __forceinline__ int beis_growseason(int julday) {
    if (julday >= 91 && julday <= 304) return julday - 91 + 1;
    return 0;  // 1..366; the host refuses anything else (WRF stops)
}

extern "C" __global__ void beis_column(
    const unsigned long long* __restrict__ rows,   // float* (nz, ny, nx), NSLOT
    float* __restrict__ ebio,                      // (NSLOT, ny, nx) mol km-2 hr-1
    const float* __restrict__ t1,                  // t_phy(kts), K
    const float* __restrict__ p1,                  // p_phy(kts), Pa
    const float* __restrict__ gsw,                 // W m-2
    const float* __restrict__ xlat,
    const float* __restrict__ xlong,
    const float* __restrict__ slai,
    const float* __restrict__ sebio,               // (12, ny, nx): iso oli xyl hc3 olt ket ald hcho eth ora2 co ete
    const float* __restrict__ noag,                // (3, ny, nx): noag_grow noag_nongrow nononag
    const float* __restrict__ rho1,                // rho_phy(kts)
    const float* __restrict__ dz1,                 // dz8w(kts)
    const int compute,
    const int julday,
    const float gmtp,
    const float dr,                                // pi/180., pi = 3.1415926535590
    const float dtstep,
    const long long ncol)
{
    const long long c = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ncol) return;
    if (compute) {
        float tair = t1[c];
        const float pres = FMUL(0.01f, p1[c]);
        const float tsolar = gsw[c];
        const float tlai = slai[c];
        if (tair > 315.0f) tair = 315.0f;
        const float dt = FDIV(28668.513671875f, tair);
        const float ct = FDIV(gfk_exp(FSUB(37.711f, FMUL(dt, 0.39857080578f))),
                              FADD(gfk_exp(FSUB(91.301f, dt)), 1.0f));

        // calc_zenithb(ylat, -ylong, julday, gmtp)
        float zen;
        {
            const float lon = -xlong[c];
            const float rlt = FMUL(xlat[c], dr);
            const float d = FADD((float)julday, FDIV(gmtp, 24.0f));
            const float ml = FADD(FADD(FMUL(d, 0.9856473354f), 279.2801988f), FMUL(FMUL(d, 2.267E-13f), d));
            const float rml = FMUL(ml, dr);
            const float w = FADD(FADD(FMUL(d, 4.70684E-5f), 282.4932328f), FMUL(FMUL(d, 3.39E-13f), d));
            const float wr = FMUL(w, dr);
            const float ec = FSUB(FSUB(1.6720041E-2f, FMUL(d, 1.1444E-9f)), FMUL(FMUL(d, 9.4E-17f), d));
            const float epsi = FSUB(FSUB(23.44266511f, FMUL(d, 3.5626E-7f)), FMUL(FMUL(d, 1.23E-15f), d));
            const float pepsi = FMUL(epsi, dr);
            const float tq = glibc_tanf(FDIV(pepsi, 2.0f));
            const float yt = FMUL(tq, tq);
            const float cw = glibc_cosf(wr);
            const float sw = glibc_sinf(wr);
            const float ssw = glibc_sinf(FMUL(wr, 2.0f));
            const float ec2 = FMUL(ec, 2.0f);
            const float eyt = FMUL(ec2, yt);
            const float ecsq5 = FMUL(FMUL(ec, ec), 5.0f);
            const float feqt1 = FMUL(glibc_sinf(rml), FSUB(-FMUL(eyt, cw), FMUL(ec2, cw)));
            const float feqt2 = FMUL(glibc_cosf(rml), FSUB(FMUL(ec2, sw), FMUL(eyt, sw)));
            const float feqt3 = FMUL(glibc_sinf(FMUL(rml, 2.0f)),
                                     FSUB(yt, FMUL(FDIV(ecsq5, 4.0f), FSUB(FMUL(cw, cw), FMUL(sw, sw)))));
            const float feqt4 = FMUL(glibc_cosf(FMUL(rml, 2.0f)), FDIV(FMUL(ecsq5, ssw), 4.0f));
            const float feqt5 = FMUL(glibc_sinf(FMUL(rml, 3.0f)), FMUL(eyt, cw));
            const float feqt6 = FMUL(glibc_cosf(FMUL(rml, 3.0f)), -FMUL(eyt, sw));
            const float feqt7 = -FMUL(glibc_sinf(FMUL(rml, 4.0f)), FMUL(FMUL(yt, yt), 0.5f));
            const float feqt = FADD(FADD(FADD(FADD(FADD(FADD(feqt1, feqt2), feqt3), feqt4), feqt5), feqt6), feqt7);
            const float eqt = FMUL(feqt, 13751.0f);
            const float reqt = FDIV(eqt, 240.0f);
            const float rra = FMUL(FSUB(ml, reqt), dr);
            const float rdecl = glibc_atanf(FMUL(glibc_sinf(rra), 0.43360f));
            const float lbgmt = FADD(FSUB(12.0f, FDIV(eqt, 3600.0f)), FDIV(FMUL(lon, 24.0f), 360.0f));
            const float zpt = FMUL(FMUL(FSUB(gmtp, lbgmt), 15.0f), dr);
            float csz = FADD(FMUL(glibc_sinf(rlt), glibc_sinf(rdecl)),
                             FMUL(FMUL(glibc_cosf(rlt), glibc_cosf(rdecl)), glibc_cosf(zpt)));
            if (!(csz <= 1.0f) && !(csz != csz)) csz = 1.0f;  // MIN(1., csz)
            zen = glibc_acosf(csz);
        }
        const float coszen = glibc_cosf(zen);

        // getpar(tsolar, pres, zen)
        float pardb = 0.0f, pardif = 0.0f;
        if (!(zen >= 1.51844f || tsolar <= 0.0f)) {
            const float cz = glibc_cosf(zen);
            const float ot = FDIV(FDIV(pres, 1013.25f), cz);
            const float rdvis = FMUL(FMUL(gfk_exp(-FMUL(ot, 0.185f)), 600.0f), cz);
            const float rfvis = FMUL(FMUL(FSUB(600.0f, rdvis), 0.42f), cz);
            const float wa = FMUL(gfk_pow(FMUL(ot, 2.0f), 0.3f), 101.64f);
            const float rdir = FMUL(FSUB(FMUL(gfk_exp(-FMUL(ot, 0.06f)), 720.0f), wa), cz);
            const float rfir = FMUL(FMUL(FSUB(FSUB(720.0f, wa), rdir), 0.65f), cz);
            const float rvt = FADD(rdvis, rfvis);
            const float rirt = FADD(rdir, rfir);
            const float fvis = FDIV(rvt, FADD(rirt, rvt));
            const float ratio = FDIV(tsolar, FADD(rirt, rvt));
            float fvb;
            if (ratio >= 0.89f) fvb = FMUL(FDIV(rdvis, rvt), 0.941124f);
            else if (ratio <= 0.21f) fvb = FMUL(FDIV(rdvis, rvt), 9.55E-3f);
            else fvb = FMUL(FDIV(rdvis, rvt),
                            FSUB(1.0f, gfk_pow(FDIV(FSUB(0.9f, ratio), 0.7f), 0.666667f)));
            const float fvd = FSUB(1.0f, fvb);
            pardb = FMUL(FMUL(FMUL(tsolar, fvis), fvb), 4.6f);
            pardif = FMUL(FMUL(FMUL(tsolar, fvis), fvd), 4.6f);
        }
        const float par = FADD(pardb, pardif);

        float e_iso;
        if (par <= 0.01f || coszen <= 0.0207948293537f) {
            e_iso = 0.0f;
        } else {
            float csubl;
            if (tlai > 0.1f) {
                // clnew(zen, pardb, pardif, tlai)
                const float sqalpha = 0.894427180290222f, kd = 0.68f;
                const float tz = glibc_tanf(zen);
                const float kbe = FMUL(FSQRT(FADD(FMUL(tz, tz), 1.0f)), 0.5f);
                const float canparscat = FMUL(FMUL(pardb, 0.5f),
                    FSUB(gfk_exp(-FMUL(FMUL(sqalpha, kbe), tlai)), gfk_exp(-FMUL(tlai, kbe))));
                const float sk = FMUL(FMUL(sqalpha, kd), tlai);
                const float canpardif = FDIV(FMUL(pardif, FSUB(1.0f, gfk_exp(-sk))), sk);
                const float parshade = FADD(canpardif, canparscat);
                const float parsun = FADD(FMUL(pardb, kbe), parshade);
                const float laisun = FDIV(FSUB(1.0f, gfk_exp(-FMUL(tlai, kbe))), kbe);
                const float fracsun = FDIV(laisun, tlai);
                const float fracshade = FSUB(1.0f, fracsun);
                csubl = FADD(FMUL(beis_cguen(parsun), fracsun), FMUL(beis_cguen(parshade), fracshade));
            } else {
                csubl = beis_cguen(par);
            }
            e_iso = FMUL(FMUL(sebio[(long long)B_ISO * ncol + c], ct), csubl);
        }
        const float cfovoc = gfk_exp(FMUL(FSUB(tair, 303.0f), 0.09f));

        // hrno(julday, growagno, ngrowagno, nonagno, tair)
        float e_no;
        {
            const float growagno = noag[c];
            const float ngrowagno = noag[(long long)ncol + c];
            const float nonagno = noag[2LL * ncol + c];
            float t = tair;
            const int gday = beis_growseason(julday);
            if (gday == 0) {
                if (t > 303.0f) t = 303.0f;
                const float cfno = t > 268.8690f ? gfk_exp(FSUB(FMUL(t, 0.04686f), 14.30579f)) : 0.0f;
                e_no = FADD(FMUL(ngrowagno, cfno), FMUL(nonagno, cfno));
            } else {
                float tsoi = FADD(FMUL(t, 0.72f), 82.28f);
                if (tsoi <= 273.16f) tsoi = 273.16f;
                if (tsoi >= 303.16f) tsoi = 303.16f;
                const float cfnodry = FMUL(FSUB(tsoi, 273.16f), 1.11111123115e-2f);
                float cfnowet;
                if (tsoi <= 283.16f) cfnowet = FMUL(FMUL(FSUB(tsoi, 273.16f), 4.55019585788e-2f), 0.28f);
                else cfnowet = FMUL(gfk_exp(FMUL(FSUB(tsoi, 273.16f), 0.103f)), 4.55019585788e-2f);
                const float cfno = FADD(FMUL(cfnowet, 0.5f), FMUL(cfnodry, 0.5f));
                if (t > 303.0f) t = 303.0f;
                const float cfnograss = t > 268.8690f ? gfk_exp(FSUB(FMUL(t, 0.04686f), 14.30579f)) : 0.0f;
                float fert;
                if (gday <= 29) fert = 1.0f;
                else fert = FSUB(1.16304349899f, FDIV((float)gday, 184.0f));
                float veg;
                if (gday <= 30) veg = 1.0f;
                else if (gday <= 59) veg = FSUB(1.5f, FDIV((float)gday, 60.0f));
                else veg = 0.5f;
                e_no = FADD(FMUL(FMUL(FMUL(growagno, cfno), fert), veg), FMUL(nonagno, cfnograss));
            }
        }
        // slots 1..10 and 12 (ete) scale their reference emission by cfovoc
        for (int n = 0; n < NSLOT; ++n) {
            float v;
            if (n == B_ISO) v = e_iso;
            else if (n == B_NO) v = e_no;
            else v = FMUL(sebio[(long long)(n < B_NO ? n : n - 1) * ncol + c], cfovoc);
            ebio[(long long)n * ncol + c] = v;
        }
    }
    // add_biogenics, case BEIS314
    const float conv_rho = FDIV(FMUL(FDIV(4.828e-4f, rho1[c]), dtstep), FMUL(dz1[c], 60.0f));
    for (int n = 0; n < NSLOT; ++n) {
        float* q = reinterpret_cast<float*>(rows[n]);
        q[c] = FADD(q[c], FMUL(ebio[(long long)n * ncol + c], conv_rho));
    }
}
