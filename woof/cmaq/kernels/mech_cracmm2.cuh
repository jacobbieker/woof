// CMAQ gas mechanism CRACMM2: rate constants and EBI solver routines (US EPA, MIT licence,
// licenses/LICENSE-CMAQ-MIT.txt).  Written whole by tools/chem_cmaq/transcribe_ebi.py; do not edit.
#define CMAQ_NS 189
#define CMAQ_NR 531
#define CMAQ_NJ 32
#define CMAQ_NH 9
#define CMAQ_NE 176
#define YC(i) CMAQ_AT(0, i)
#define YC0(i) CMAQ_AT(CMAQ_NS, i)
#define YCP(i) CMAQ_AT(CMAQ_NS + CMAQ_NS, i)
#define PROD(i) CMAQ_AT(CMAQ_NS + CMAQ_NS + CMAQ_NS, i)
#define LOSS(i) CMAQ_AT(CMAQ_NS + CMAQ_NS + CMAQ_NS + CMAQ_NS, i)
#define RKI(i) CMAQ_AT(CMAQ_NS + CMAQ_NS + CMAQ_NS + CMAQ_NS + CMAQ_NS, i)
#define RXRAT(i) CMAQ_AT(CMAQ_NS + CMAQ_NS + CMAQ_NS + CMAQ_NS + CMAQ_NS + CMAQ_NR, i)
#define CMAQ_STATE (CMAQ_NS + CMAQ_NS + CMAQ_NS + CMAQ_NS + CMAQ_NS + CMAQ_NR + CMAQ_NR)
__constant__ double CMAQ_RTOL[189] = {
    0.0005, 1.0, 1.0, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005,
    0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005,
    0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005,
    0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005,
    1.0, 1.0, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005,
    0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005,
    0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005,
    0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005,
    0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005,
    0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005,
    0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005,
    0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005,
    0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005,
    0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005,
    0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005,
    0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005,
};
__constant__ int CMAQ_EBISP[176] = {
    3, 9, 12, 13, 14, 15, 16, 17, 18, 20, 21, 22,
    23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34,
    35, 36, 37, 38, 39, 40, 41, 42, 44, 45, 47, 48,
    49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60,
    61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72,
    73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84,
    85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96,
    97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108,
    109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120,
    121, 122, 123, 124, 125, 126, 127, 128, 129, 130, 131, 132,
    133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143, 144,
    145, 146, 147, 148, 149, 150, 151, 152, 153, 154, 155, 156,
    157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167, 168,
    169, 170, 171, 172, 173, 174, 175, 176, 177, 178, 179, 180,
    181, 182, 183, 184, 185, 186, 187, 188,
};
__constant__ int cmaq_m_nrxwm[1] = {45};
__constant__ int cmaq_m_nrxwo2[3] = {45, 47, 59};
__constant__ int cmaq_m_nrxwn2[1] = {48};
__constant__ int cmaq_m_nrxww[3] = {49, 53, 72};
__constant__ int cmaq_m_nrxwh2[1] = {50};
__constant__ int cmaq_m_nrxwch4[1] = {78};
__device__ double cmaq_power_t02(CMAQ_WS, double tempot300, double a0, double b0);
__device__ double cmaq_arrhenuis_t03(CMAQ_WS, double inv_temp, double a0, double b0);
__device__ double cmaq_arrhenuis_t04(CMAQ_WS, double inv_temp, double tempot300, double a0, double b0, double c0);
__device__ double cmaq_falloff_t08(CMAQ_WS, double inv_temp, double cair, double a0, double c0, double a2, double c2, double a3, double c3);
__device__ double cmaq_falloff_t09(CMAQ_WS, double inv_temp, double cair, double a1, double c1, double a2, double c2);
__device__ double cmaq_falloff_t10(CMAQ_WS, double inv_temp, double tempot300, double cair, double a0, double b0, double c0, double a1, double b1, double c1, double ce, double cf);
__device__ double cmaq_falloff_t11(CMAQ_WS, double inv_temp, double tempot300, double cair, double a1, double b1, double c1, double a2, double b2, double c2, double d1, double d2);
__device__ double cmaq_halogen_falloff(CMAQ_WS, double press, double a1, double b1, double a2, double b2, double a3);
__device__ void cmaq_calc_rconst(CMAQ_WS, double blktemp, double blkpres, double blkh2o, const double *rjblk, const double *blkhet, bool lsunlight, double seawater, int numcells);
__device__ void cmaq_hrrates(CMAQ_WS);
__device__ void cmaq_hrg1(CMAQ_WS, double dtc);
__device__ void cmaq_hrg2(CMAQ_WS, double dtc);
__device__ void cmaq_hrg3(CMAQ_WS, double dtc);
__device__ void cmaq_hrg4(CMAQ_WS, double dtc);
__device__ void cmaq_hrprodloss(CMAQ_WS);
__device__ double cmaq_power_t02(CMAQ_WS, double tempot300, double a0, double b0) {
    double f2cu_result;
    f2cu_result = DMUL(a0,glibc_pow(tempot300,b0)); // 23
    return f2cu_result; // 24
    return f2cu_result;
}
__device__ double cmaq_arrhenuis_t03(CMAQ_WS, double inv_temp, double a0, double b0) {
    double f2cu_result;
    f2cu_result = DMUL(a0,glibc_exp(DMUL(b0,inv_temp))); // 49
    return f2cu_result; // 50
    return f2cu_result;
}
__device__ double cmaq_arrhenuis_t04(CMAQ_WS, double inv_temp, double tempot300, double a0, double b0, double c0) {
    double f2cu_result;
    f2cu_result = DMUL(DMUL(a0,glibc_exp(DMUL(b0,inv_temp))),glibc_pow(tempot300,c0)); // 37
    return f2cu_result; // 38
    return f2cu_result;
}
__device__ double cmaq_falloff_t08(CMAQ_WS, double inv_temp, double cair, double a0, double c0, double a2, double c2, double a3, double c3) {
    double f2cu_result;
    double k0;
    double k2;
    double k3;
    k0 = DMUL(a0,glibc_exp(DMUL(c0,inv_temp))); // 69
    k2 = DMUL(a2,glibc_exp(DMUL(c2,inv_temp))); // 70
    k3 = DMUL(a3,glibc_exp(DMUL(c3,inv_temp))); // 71
    k3 = DMUL(k3,cair); // 72
    f2cu_result = DADD(k0,DDIV(k3,DADD(1.0,DDIV(k3,k2)))); // 73
    return f2cu_result; // 74
    return f2cu_result;
}
__device__ double cmaq_falloff_t09(CMAQ_WS, double inv_temp, double cair, double a1, double c1, double a2, double c2) {
    double f2cu_result;
    double k1;
    double k2;
    k1 = DMUL(a1,glibc_exp(DMUL(c1,inv_temp))); // 90
    k2 = DMUL(a2,glibc_exp(DMUL(c2,inv_temp))); // 91
    f2cu_result = DADD(k1,DMUL(k2,cair)); // 92
    return f2cu_result; // 93
    return f2cu_result;
}
__device__ double cmaq_falloff_t10(CMAQ_WS, double inv_temp, double tempot300, double cair, double a0, double b0, double c0, double a1, double b1, double c1, double ce, double cf) {
    double f2cu_result;
    double k0;
    double k1;
    double kend;
    k0 = DMUL(DMUL(DMUL(a0,cair),glibc_exp(DMUL(b0,inv_temp))),glibc_pow(tempot300,c0)); // 114
    k1 = DMUL(DMUL(a1,glibc_exp(DMUL(b1,inv_temp))),glibc_pow(tempot300,c1)); // 115
    kend = DADD(1.0,glibc_pow(DMUL(DDIV(1.0,ce),cmaq_log10(DDIV(k0,k1))),2.0)); // 116
    kend = DDIV(1.0,kend); // 117
    f2cu_result = DMUL(DDIV(k0,DADD(1.0,DDIV(k0,k1))),glibc_pow(cf,kend)); // 118
    return f2cu_result; // 119
    return f2cu_result;
}
__device__ double cmaq_falloff_t11(CMAQ_WS, double inv_temp, double tempot300, double cair, double a1, double b1, double c1, double a2, double b2, double c2, double d1, double d2) {
    double f2cu_result;
    double k1;
    double k2;
    double k3;
    k1 = DMUL(DMUL(a1,glibc_exp(DMUL(c1,inv_temp))),glibc_pow(tempot300,b1)); // 142
    k2 = DMUL(DMUL(a2,glibc_exp(DMUL(c2,inv_temp))),glibc_pow(tempot300,b2)); // 143
    k3 = DMUL(d1,glibc_exp(DMUL(d2,inv_temp))); // 144
    f2cu_result = DADD(DADD(k1,DMUL(k2,cair)),k3); // 145
    return f2cu_result; // 146
    return f2cu_result;
}
__device__ double cmaq_halogen_falloff(CMAQ_WS, double press, double a1, double b1, double a2, double b2, double a3) {
    double f2cu_result;
    f2cu_result = DADD(DMUL(a1,glibc_exp(DMUL(b1,press))),DMUL(a2,glibc_exp(DMUL(b2,press)))); // 157
    f2cu_result = f2cu_mind(a3,f2cu_result); // 158
    return f2cu_result; // 159
    return f2cu_result;
}
__device__ void cmaq_calc_rconst(CMAQ_WS, double blktemp, double blkpres, double blkh2o, const double *rjblk, const double *blkhet, bool lsunlight, double seawater, int numcells) {
    int nrt;
    int irxn;
    int jnum;
    int knum;
    int n;
    int ncell;
    double cair;
    double cfact;
    double cfact_squ;
    double inv_cfact;
    double tempot300;
    double inv_temp;
    double inv_cair;
    double temp;
    double press;
    double inv_rfact;
    double rfact_squ;
    double rfact;
    double h2o;
    for (int f2cu_q = 0; f2cu_q < 531; ++f2cu_q) RKI(f2cu_q) = 0.0; // 266
    if (lsunlight) { // 271
        { int f2cu_e2 = 1; for (ncell = 1; ncell <= f2cu_e2; ncell += 1) { // 272
            RKI(0) = rjblk[0]; // 275
            RKI(1) = rjblk[1]; // 277
            RKI(2) = rjblk[2]; // 279
            RKI(3) = rjblk[3]; // 281
            RKI(4) = rjblk[4]; // 283
            RKI(5) = rjblk[5]; // 285
            RKI(6) = rjblk[6]; // 287
            RKI(7) = rjblk[7]; // 289
            RKI(8) = rjblk[8]; // 291
            RKI(9) = rjblk[9]; // 293
            RKI(10) = rjblk[10]; // 295
            RKI(11) = rjblk[11]; // 297
            RKI(12) = rjblk[12]; // 299
            RKI(13) = rjblk[13]; // 301
            RKI(14) = rjblk[14]; // 303
            RKI(15) = rjblk[15]; // 305
            RKI(16) = rjblk[12]; // 307
            RKI(17) = rjblk[12]; // 309
            RKI(18) = rjblk[16]; // 311
            RKI(19) = rjblk[17]; // 313
            RKI(20) = rjblk[18]; // 315
            RKI(21) = rjblk[19]; // 317
            RKI(22) = rjblk[20]; // 319
            RKI(23) = rjblk[21]; // 321
            RKI(24) = rjblk[22]; // 323
            RKI(25) = rjblk[23]; // 325
            RKI(26) = rjblk[24]; // 327
            RKI(27) = rjblk[24]; // 329
            RKI(28) = rjblk[24]; // 331
            RKI(29) = rjblk[25]; // 333
            RKI(30) = rjblk[26]; // 335
            RKI(31) = rjblk[26]; // 337
            RKI(32) = rjblk[26]; // 339
            RKI(33) = rjblk[26]; // 341
            RKI(34) = rjblk[27]; // 343
            RKI(35) = rjblk[28]; // 345
            RKI(36) = rjblk[29]; // 347
            RKI(37) = rjblk[30]; // 349
            RKI(38) = rjblk[28]; // 351
            RKI(39) = rjblk[28]; // 353
            RKI(395) = rjblk[31]; // 355
            if ((seawater > 0.001)) { // 357
                RKI(426) = DMUL(DMUL(seawater,60.0),cmaq_halogen_falloff(CMAQ_WS_PASS, blkpres, 6.7006e-11, 10.743, 3.4153e-08, -0.6713, 2e-06)); // 359
            } else {
                RKI(426) = 0.0; // 362
            }
        } }
    }
    { int f2cu_e1 = 1; for (ncell = 1; ncell <= f2cu_e1; ncell += 1) { // 368
        inv_temp = DDIV(1.0,blktemp); // 370
        cair = DMUL(DMUL(7.33981e+21,blkpres),inv_temp); // 371
        cfact = DMUL(6e-05,cair); // 372
        cfact_squ = DMUL(DMUL(6e-11,cair),cair); // 373
        inv_cair = DDIV(1.0,cair); // 374
        inv_cfact = DMUL(60000000.0,inv_cair); // 375
        temp = blktemp; // 376
        tempot300 = DMUL(blktemp,0.0033333333333333335); // 377
        rfact = DMUL(1000000.0,inv_cair); // 378
        rfact_squ = DMUL(DMUL(1000000000000.0,inv_cair),inv_cair); // 379
        RKI(40) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 1.7e-12, -940.0)); // 382
        RKI(41) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 1e-14, -490.0)); // 384
        RKI(42) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 3e-12, -1500.0)); // 386
        RKI(43) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 1.2e-13, -2450.0)); // 388
        RKI(44) = DMUL(cfact_squ,cmaq_power_t02(CMAQ_WS_PASS, tempot300, 6.1e-34, -2.4)); // 390
        RKI(45) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 8e-12, -2060.0)); // 392
        RKI(46) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 3.3e-11, 55.0)); // 394
        RKI(47) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 2.15e-11, 110.0)); // 396
        RKI(48) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 1.63e-10, 60.0)); // 398
        RKI(49) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 2.8e-12, -1800.0)); // 400
        RKI(50) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 4.8e-11, 250.0)); // 402
        RKI(51) = DMUL(cfact,cmaq_falloff_t09(CMAQ_WS_PASS, inv_temp, cair, 3e-13, 460.0, 2.1e-33, 920.0)); // 404
        RKI(52) = DMUL(cfact_squ,cmaq_falloff_t09(CMAQ_WS_PASS, inv_temp, cair, 4.2e-34, 2660.0, 2.94e-54, 3120.0)); // 408
        RKI(53) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 1.8e-12, 0.0)); // 412
        RKI(54) = DMUL(cfact,cmaq_falloff_t10(CMAQ_WS_PASS, inv_temp, tempot300, cair, 9.1e-32, 0.0, -1.5, 3e-11, 0.0, 0.0, 1.0, 0.6)); // 414
        RKI(55) = DMUL(cfact,cmaq_falloff_t10(CMAQ_WS_PASS, inv_temp, tempot300, cair, 7.1e-31, 0.0, -2.6, 3.6e-11, 0.0, -0.1, 1.0, 0.6)); // 419
        RKI(56) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 3.44e-12, 260.0)); // 424
        RKI(57) = DMUL(cfact,cmaq_falloff_t11(CMAQ_WS_PASS, inv_temp, tempot300, cair, 6.095e-14, -1.0, 270.0, 6.857e-34, 1.0, 270.0, -5.968e-14, 270.0)); // 426
        RKI(58) = DMUL(cfact_squ,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 4.25e-39, 663.5)); // 431
        RKI(59) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 3e-12, 250.0)); // 433
        RKI(60) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 5.3e-12, 200.0)); // 435
        RKI(61) = DMUL(cfact,cmaq_falloff_t10(CMAQ_WS_PASS, inv_temp, tempot300, cair, 3.4e-31, 0.0, -1.6, 2.3e-11, 0.0, -0.2, 1.0, 0.6)); // 437
        RKI(62) = DMUL(cfact,cmaq_falloff_t10(CMAQ_WS_PASS, inv_temp, tempot300, cair, 1.8e-30, 0.0, -3.0, 2.8e-11, 0.0, 0.0, 1.0, 0.6)); // 442
        RKI(63) = DMUL(cfact,cmaq_falloff_t08(CMAQ_WS_PASS, inv_temp, cair, 2.4e-14, 460.0, 2.7e-17, 2199.0, 6.5e-34, 1335.0)); // 447
        RKI(64) = DMUL(2e-11,cfact); // 451
        RKI(65) = DMUL(3.5e-12,cfact); // 453
        RKI(66) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 1.7e-11, 125.0)); // 455
        RKI(67) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 4.35e-14, -1335.0)); // 457
        RKI(68) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 8.5e-13, -2450.0)); // 459
        RKI(69) = DMUL(cfact,cmaq_falloff_t10(CMAQ_WS_PASS, inv_temp, tempot300, cair, 2.4e-30, 0.0, -3.0, 1.6e-12, 0.0, 0.1, 1.0, 0.6)); // 461
        RKI(70) = DMUL(DMUL(rfact,RKI(69)),DMUL(1.7241e+26,glibc_exp((-DMUL(10840.0,inv_temp))))); // 466
        RKI(71) = DMUL(1e-22,cfact); // 469
        RKI(72) = DMUL(cfact,cmaq_falloff_t10(CMAQ_WS_PASS, inv_temp, tempot300, cair, 1.9e-31, 0.0, -3.4, 4e-12, 0.0, -0.3, 1.0, 0.6)); // 471
        RKI(73) = DMUL(DMUL(rfact,RKI(72)),DMUL(4.7619e+26,glibc_exp((-DMUL(10900.0,inv_temp))))); // 476
        RKI(74) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 4.5e-13, 610.0)); // 479
        RKI(75) = DMUL(cfact,cmaq_falloff_t10(CMAQ_WS_PASS, inv_temp, tempot300, cair, 2.9e-31, 0.0, -4.1, 1.7e-12, 0.0, 0.2, 1.0, 0.6)); // 481
        RKI(76) = DMUL(cfact,cmaq_falloff_t09(CMAQ_WS_PASS, inv_temp, cair, 1.44e-13, 0.0, 2.74e-33, 0.0)); // 486
        RKI(77) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 2.45e-12, -1775.0)); // 490
        RKI(78) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 7.66e-12, -1020.0)); // 492
        RKI(79) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 7.68e-12, -370.0)); // 494
        RKI(80) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 1.01e-11, -245.0)); // 496
        RKI(81) = DMUL(cfact,cmaq_falloff_t10(CMAQ_WS_PASS, inv_temp, tempot300, cair, 1e-28, 0.0, -4.5, 8.8e-12, 0.0, -0.85, 1.0, 0.6)); // 498
        RKI(82) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 5.72e-12, 500.0)); // 503
        RKI(83) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 1.33e-11, 500.0)); // 505
        RKI(84) = DMUL(cfact,cmaq_falloff_t10(CMAQ_WS_PASS, inv_temp, tempot300, cair, 5.5e-30, 0.0, 0.0, 8.3e-13, 0.0, 2.0, 1.0, 0.6)); // 507
        RKI(85) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 2.33e-12, -193.0)); // 512
        RKI(86) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 1.81e-12, 354.0)); // 514
        RKI(87) = DMUL(2.33e-11,cfact); // 516
        RKI(88) = DMUL(7.16e-12,cfact); // 518
        RKI(89) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 1.58e-14, -2000.0)); // 520
        RKI(90) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 2.95e-12, -450.0)); // 522
        RKI(91) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 2.69e-11, 390.0)); // 524
        RKI(92) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 4.5e-13, 1300.0)); // 526
        RKI(93) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 6e-12, 350.0)); // 528
        RKI(94) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 4.6e-12, 200.0)); // 530
        RKI(95) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 2.97e-11, 390.0)); // 532
        RKI(96) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 3.14e-11, 580.0)); // 534
        RKI(97) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 9.42e-12, 580.0)); // 536
        RKI(98) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 2.4e-11, 390.0)); // 538
        RKI(99) = DMUL(1.5e-11,cfact); // 540
        RKI(100) = 0.0024000000000000002; // 542
        RKI(101) = DMUL(3e-12,cfact); // 544
        RKI(102) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 1.21e-11, 440.0)); // 546
        RKI(103) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 4.2e-11, 401.0)); // 548
        RKI(104) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 5.2e-12, 600.0)); // 550
        RKI(105) = DMUL(1.1e-10,cfact); // 552
        RKI(106) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 5.5e-12, 125.0)); // 554
        RKI(107) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 4.7e-12, 345.0)); // 556
        RKI(108) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 4.9e-12, 405.0)); // 558
        RKI(109) = DMUL(cfact,cmaq_arrhenuis_t04(CMAQ_WS_PASS, inv_temp, tempot300, 4.56e-14, -427.0, 3.65)); // 560
        RKI(110) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 1.5e-12, -90.0)); // 563
        RKI(111) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 2.8e-12, 10.0)); // 565
        RKI(112) = DMUL(3e-12,cfact); // 567
        RKI(113) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 8e-12, 380.0)); // 569
        RKI(114) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 2.6e-12, 610.0)); // 571
        RKI(115) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 5.77e-12, 533.0)); // 573
        RKI(116) = DMUL(1.1e-11,cfact); // 575
        RKI(117) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 9.26e-13, 830.0)); // 577
        RKI(118) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 2.8e-11, 175.0)); // 579
        RKI(119) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 2.8e-11, 175.0)); // 581
        RKI(120) = DMUL(1e-11,cfact); // 583
        RKI(121) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 5.32e-12, 243.0)); // 585
        RKI(122) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 6.75e-12, 405.0)); // 587
        RKI(123) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 4.65e-11, 0.0)); // 589
        RKI(124) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 2.05e-10, 0.0)); // 591
        RKI(125) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 2.85e-12, -345.0)); // 593
        RKI(126) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 3e-12, 20.0)); // 595
        RKI(127) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 2.6e-12, 200.0)); // 597
        RKI(128) = DMUL(1.47e-11,cfact); // 599
        RKI(129) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 2.9e-12, 190.0)); // 601
        RKI(130) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 3.4e-12, 190.0)); // 603
        RKI(131) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 3.4e-12, 190.0)); // 605
        RKI(132) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 3.4e-12, 190.0)); // 607
        RKI(133) = DMUL(3e-11,cfact); // 609
        RKI(134) = DMUL(4.5e-13,cfact); // 611
        RKI(135) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 4e-14, 850.0)); // 613
        RKI(136) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 2.93e-12, 190.0)); // 615
        RKI(137) = DMUL(4e-14,cfact); // 617
        RKI(138) = DMUL(4e-14,cfact); // 619
        RKI(139) = DMUL(3.2e-11,cfact); // 621
        RKI(140) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 5.31e-12, -260.0)); // 623
        RKI(141) = DMUL(4.8e-12,cfact); // 625
        RKI(142) = DMUL(cfact,cmaq_falloff_t08(CMAQ_WS_PASS, inv_temp, cair, 2.4e-14, 460.0, 2.7e-17, 2199.0, 6.5e-34, 1335.0)); // 627
        RKI(143) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 9.14e-15, -2580.0)); // 631
        RKI(144) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 4.33e-15, -1800.0)); // 633
        RKI(145) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 4.4e-15, -845.0)); // 635
        RKI(146) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 8.05e-16, -640.0)); // 637
        RKI(147) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 2.8e-15, -770.0)); // 639
        RKI(148) = DMUL(8.3e-18,cfact); // 641
        RKI(149) = DMUL(1.67e-16,cfact); // 643
        RKI(150) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 1.36e-15, -2112.0)); // 645
        RKI(151) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 8.5e-16, -1520.0)); // 647
        RKI(152) = DMUL(1.66e-18,cfact); // 649
        RKI(153) = DMUL(2e-16,cfact); // 651
        RKI(154) = DMUL(2e-16,cfact); // 653
        RKI(155) = DMUL(9e-17,cfact); // 655
        RKI(156) = DMUL(2.86e-13,cfact); // 657
        RKI(157) = DMUL(cfact,cmaq_arrhenuis_t04(CMAQ_WS_PASS, inv_temp, tempot300, 4.392e-13, -2282.0, 2.0)); // 659
        RKI(158) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 1.79e-13, -450.0)); // 662
        RKI(159) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 8.64e-13, 450.0)); // 664
        RKI(160) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 1.19e-12, 490.0)); // 666
        RKI(161) = DMUL(1.22e-11,cfact); // 668
        RKI(162) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 3.15e-13, -448.0)); // 670
        RKI(163) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 2e-12, -2440.0)); // 672
        RKI(164) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 1.4e-12, -1900.0)); // 674
        RKI(165) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 3.76e-12, -1900.0)); // 676
        RKI(166) = DMUL(3.4e-15,cfact); // 678
        RKI(167) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 5.02e-13, -1076.0)); // 680
        RKI(168) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 2.9e-12, -1900.0)); // 682
        RKI(169) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 3.76e-12, -1900.0)); // 684
        RKI(170) = DMUL(3.78e-12,cfact); // 686
        RKI(171) = DMUL(1.06e-12,cfact); // 688
        RKI(172) = DMUL(2.01e-10,cfact); // 690
        RKI(173) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 2.2e-14, -500.0)); // 692
        RKI(174) = 1.74; // 694
        RKI(175) = 1.44; // 696
        RKI(176) = DMUL(cfact,cmaq_falloff_t10(CMAQ_WS_PASS, inv_temp, tempot300, cair, 9.7e-29, 0.0, -5.6, 9.3e-12, 0.0, -1.5, 1.0, 0.6)); // 698
        RKI(177) = DMUL(DMUL(rfact,RKI(176)),DMUL(1.1111e+28,glibc_exp((-DMUL(14000.0,inv_temp))))); // 703
        RKI(178) = DMUL(cfact,cmaq_falloff_t10(CMAQ_WS_PASS, inv_temp, tempot300, cair, 9.7e-29, 0.0, -5.6, 9.3e-12, 0.0, -1.5, 1.0, 0.6)); // 706
        RKI(179) = DMUL(DMUL(rfact,RKI(178)),DMUL(1.1111e+28,glibc_exp((-DMUL(14000.0,inv_temp))))); // 711
        RKI(180) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 2.8e-12, 181.0)); // 714
        RKI(181) = DMUL(60.0,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 1.6e+16, -13486.0)); // 716
        RKI(182) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 2.8e-12, 300.0)); // 718
        RKI(183) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 2.6e-12, 365.0)); // 720
        RKI(184) = DMUL(4e-12,cfact); // 722
        RKI(185) = DMUL(4e-12,cfact); // 724
        RKI(186) = DMUL(9e-12,cfact); // 726
        RKI(187) = DMUL(4e-12,cfact); // 728
        RKI(188) = DMUL(4e-12,cfact); // 730
        RKI(189) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 2.7e-12, 360.0)); // 732
        RKI(190) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 2.7e-12, 360.0)); // 734
        RKI(191) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 2.7e-12, 360.0)); // 736
        RKI(192) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 2.7e-12, 360.0)); // 738
        RKI(193) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 2.7e-12, 360.0)); // 740
        RKI(194) = DMUL(4e-12,cfact); // 742
        RKI(195) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 2.7e-12, 360.0)); // 744
        RKI(196) = DMUL(4e-12,cfact); // 746
        RKI(197) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 2.7e-12, 360.0)); // 748
        RKI(198) = DMUL(4e-12,cfact); // 750
        RKI(199) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 2.7e-12, 360.0)); // 752
        RKI(200) = DMUL(4e-12,cfact); // 754
        RKI(201) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 2.7e-12, 360.0)); // 756
        RKI(202) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 2.7e-12, 360.0)); // 758
        RKI(203) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 8.1e-12, 270.0)); // 760
        RKI(204) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 8.1e-12, 270.0)); // 762
        RKI(205) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 2.9e-12, 300.0)); // 764
        RKI(206) = DMUL(4e-12,cfact); // 766
        RKI(207) = DMUL(4e-12,cfact); // 768
        RKI(208) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 2.54e-12, 360.0)); // 770
        RKI(209) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 2.54e-12, 360.0)); // 772
        RKI(210) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 2.54e-12, 360.0)); // 774
        RKI(211) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 2.54e-12, 360.0)); // 776
        RKI(212) = DMUL(4e-12,cfact); // 778
        RKI(213) = DMUL(4e-12,cfact); // 780
        RKI(214) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 2.7e-12, 360.0)); // 782
        RKI(215) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 2.7e-12, 360.0)); // 784
        RKI(216) = DMUL(4e-12,cfact); // 786
        RKI(217) = DMUL(4e-12,cfact); // 788
        RKI(218) = DMUL(4e-12,cfact); // 790
        RKI(219) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 2.7e-12, 360.0)); // 792
        RKI(220) = DMUL(4e-12,cfact); // 794
        RKI(221) = DMUL(2e-11,cfact); // 796
        RKI(222) = DMUL(2e-11,cfact); // 798
        RKI(223) = DMUL(2.08e-12,cfact); // 800
        RKI(224) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 4.1e-13, 750.0)); // 802
        RKI(225) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 7.5e-13, 700.0)); // 804
        RKI(226) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 1.66e-13, 1300.0)); // 806
        RKI(227) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 1.66e-13, 1300.0)); // 808
        RKI(228) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 1.9e-13, 1300.0)); // 810
        RKI(229) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 1.66e-13, 1300.0)); // 812
        RKI(230) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 1.66e-13, 1300.0)); // 814
        RKI(231) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 2.91e-13, 1300.0)); // 816
        RKI(232) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 2.91e-13, 1300.0)); // 818
        RKI(233) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 2.91e-13, 1300.0)); // 820
        RKI(234) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 2.91e-13, 1300.0)); // 822
        RKI(235) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 2.6e-13, 1300.0)); // 824
        RKI(236) = DMUL(1.5e-11,cfact); // 826
        RKI(237) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 2.71e-13, 1300.0)); // 828
        RKI(238) = DMUL(1.5e-11,cfact); // 830
        RKI(239) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 2.6e-13, 1300.0)); // 832
        RKI(240) = DMUL(1.5e-11,cfact); // 834
        RKI(241) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 2.71e-13, 1300.0)); // 836
        RKI(242) = DMUL(1.5e-11,cfact); // 838
        RKI(243) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 2.71e-13, 1300.0)); // 840
        RKI(244) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 2.73e-13, 1300.0)); // 842
        RKI(245) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 4.3e-13, 1040.0)); // 844
        RKI(246) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 4.3e-13, 1040.0)); // 846
        RKI(247) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 1.15e-13, 1300.0)); // 848
        RKI(248) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 1.15e-13, 1300.0)); // 850
        RKI(249) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 1.15e-13, 1300.0)); // 852
        RKI(250) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 1.82e-13, 1300.0)); // 854
        RKI(251) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 1.82e-13, 1300.0)); // 856
        RKI(252) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 2.91e-13, 1300.0)); // 858
        RKI(253) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 2.91e-13, 1300.0)); // 860
        RKI(254) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 3.75e-13, 980.0)); // 862
        RKI(255) = DMUL(1e-11,cfact); // 864
        RKI(256) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 3.75e-13, 980.0)); // 866
        RKI(257) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 1.15e-13, 1300.0)); // 868
        RKI(258) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 1.66e-13, 1300.0)); // 870
        RKI(259) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 1.66e-13, 1300.0)); // 872
        RKI(260) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 3.75e-13, 980.0)); // 874
        RKI(261) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 1.66e-13, 1300.0)); // 876
        RKI(262) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 9.5e-14, 390.0)); // 878
        RKI(263) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 1.18e-13, 158.0)); // 880
        RKI(264) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 9.46e-14, 431.0)); // 882
        RKI(265) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 1e-13, 467.0)); // 884
        RKI(266) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 1.71e-13, 708.0)); // 886
        RKI(267) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 1.46e-13, 708.0)); // 888
        RKI(268) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 9.18e-14, 708.0)); // 890
        RKI(269) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 3.56e-14, 708.0)); // 892
        RKI(270) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 3.56e-14, 708.0)); // 894
        RKI(271) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 3.56e-14, 708.0)); // 896
        RKI(272) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 3.56e-14, 708.0)); // 898
        RKI(273) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 3.4e-14, 221.0)); // 900
        RKI(274) = DMUL(2e-12,cfact); // 902
        RKI(275) = DMUL(1e-10,cfact); // 904
        RKI(276) = DMUL(2e-12,cfact); // 906
        RKI(277) = DMUL(1e-10,cfact); // 908
        RKI(278) = DMUL(2e-12,cfact); // 910
        RKI(279) = DMUL(1e-10,cfact); // 912
        RKI(280) = DMUL(2e-12,cfact); // 914
        RKI(281) = DMUL(1e-10,cfact); // 916
        RKI(282) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 2e-11, 500.0)); // 918
        RKI(283) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 2e-11, 500.0)); // 920
        RKI(284) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 7.5e-13, 500.0)); // 922
        RKI(285) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 6.91e-13, 508.0)); // 924
        RKI(286) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 6.91e-13, 508.0)); // 926
        RKI(287) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 3.4e-14, 221.0)); // 928
        RKI(288) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 3.4e-14, 221.0)); // 930
        RKI(289) = DMUL(8.37e-14,cfact); // 932
        RKI(290) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 3.4e-14, 221.0)); // 934
        RKI(291) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 3.56e-14, 708.0)); // 936
        RKI(292) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 3.56e-14, 708.0)); // 938
        RKI(293) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 3.56e-14, 708.0)); // 940
        RKI(294) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 3.56e-14, 708.0)); // 942
        RKI(295) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 7.5e-13, 500.0)); // 944
        RKI(296) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 1.6e-13, 708.0)); // 946
        RKI(297) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 9.68e-14, 708.0)); // 948
        RKI(298) = DMUL(3.56e-14,cfact); // 950
        RKI(299) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 5.99e-15, 1510.0)); // 952
        RKI(300) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 1.03e-12, 211.0)); // 954
        RKI(301) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 6.9e-13, 460.0)); // 956
        RKI(302) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 5.59e-13, 522.0)); // 958
        RKI(303) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 9.48e-13, 765.0)); // 960
        RKI(304) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 8.11e-13, 765.0)); // 962
        RKI(305) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 5.09e-13, 765.0)); // 964
        RKI(306) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 7.4e-13, 765.0)); // 966
        RKI(307) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 7.4e-13, 765.0)); // 968
        RKI(308) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 7.4e-13, 765.0)); // 970
        RKI(309) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 7.4e-13, 765.0)); // 972
        RKI(310) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 8.4e-14, 221.0)); // 974
        RKI(311) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 2e-12, 500.0)); // 976
        RKI(312) = DMUL(1e-10,cfact); // 978
        RKI(313) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 2e-12, 500.0)); // 980
        RKI(314) = DMUL(1e-10,cfact); // 982
        RKI(315) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 2e-12, 500.0)); // 984
        RKI(316) = DMUL(1e-10,cfact); // 986
        RKI(317) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 2e-12, 500.0)); // 988
        RKI(318) = DMUL(1e-10,cfact); // 990
        RKI(319) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 2.5e-12, 500.0)); // 992
        RKI(320) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 2.5e-12, 500.0)); // 994
        RKI(321) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 7.51e-13, 565.0)); // 996
        RKI(322) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 7.51e-13, 565.0)); // 998
        RKI(323) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 7.51e-13, 565.0)); // 1000
        RKI(324) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 8.4e-14, 221.0)); // 1002
        RKI(325) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 8.4e-14, 221.0)); // 1004
        RKI(326) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 1.68e-12, 500.0)); // 1006
        RKI(327) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 1.68e-12, 500.0)); // 1008
        RKI(328) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 7.4e-13, 765.0)); // 1010
        RKI(329) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 7.4e-13, 765.0)); // 1012
        RKI(330) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 7.4e-13, 708.0)); // 1014
        RKI(331) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 7.4e-13, 708.0)); // 1016
        RKI(332) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 7.51e-13, 565.0)); // 1018
        RKI(333) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 8.85e-13, 765.0)); // 1020
        RKI(334) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 5.37e-13, 765.0)); // 1022
        RKI(335) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 7.4e-13, 708.0)); // 1024
        RKI(336) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 3.4e-14, 1560.0)); // 1026
        RKI(337) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 2.5e-12, 500.0)); // 1028
        RKI(338) = DMUL(1.2e-12,cfact); // 1030
        RKI(339) = DMUL(1.2e-12,cfact); // 1032
        RKI(340) = DMUL(1.2e-12,cfact); // 1034
        RKI(341) = DMUL(1.2e-12,cfact); // 1036
        RKI(342) = DMUL(1.2e-12,cfact); // 1038
        RKI(343) = DMUL(1.2e-12,cfact); // 1040
        RKI(344) = DMUL(1.2e-12,cfact); // 1042
        RKI(345) = DMUL(2.3e-12,cfact); // 1044
        RKI(346) = DMUL(2.3e-12,cfact); // 1046
        RKI(347) = DMUL(2.3e-12,cfact); // 1048
        RKI(348) = DMUL(2.3e-12,cfact); // 1050
        RKI(349) = DMUL(1.2e-12,cfact); // 1052
        RKI(350) = DMUL(2.3e-12,cfact); // 1054
        RKI(351) = DMUL(2.3e-12,cfact); // 1056
        RKI(352) = DMUL(2.3e-12,cfact); // 1058
        RKI(353) = DMUL(2.3e-12,cfact); // 1060
        RKI(354) = DMUL(4e-12,cfact); // 1062
        RKI(355) = DMUL(4e-12,cfact); // 1064
        RKI(356) = DMUL(1.2e-12,cfact); // 1066
        RKI(357) = DMUL(1.2e-12,cfact); // 1068
        RKI(358) = DMUL(1.2e-12,cfact); // 1070
        RKI(359) = DMUL(1.2e-12,cfact); // 1072
        RKI(360) = DMUL(1.2e-12,cfact); // 1074
        RKI(361) = DMUL(2.5e-12,cfact); // 1076
        RKI(362) = DMUL(2.5e-12,cfact); // 1078
        RKI(363) = DMUL(2.5e-12,cfact); // 1080
        RKI(364) = DMUL(2.5e-12,cfact); // 1082
        RKI(365) = DMUL(1.2e-12,cfact); // 1084
        RKI(366) = DMUL(1.2e-12,cfact); // 1086
        RKI(367) = DMUL(1.2e-12,cfact); // 1088
        RKI(368) = DMUL(1.2e-12,cfact); // 1090
        RKI(369) = DMUL(1.2e-12,cfact); // 1092
        RKI(370) = DMUL(1.2e-12,cfact); // 1094
        RKI(371) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 7e-14, 1000.0)); // 1096
        RKI(372) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 4.25e-14, 1000.0)); // 1098
        RKI(373) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 2.96e-14, 1000.0)); // 1100
        RKI(374) = DMUL(1.2e-12,cfact); // 1102
        RKI(375) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 2.5e-12, 500.0)); // 1104
        RKI(376) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 7.13e-17, 2950.0)); // 1106
        RKI(377) = DMUL(1e-10,cfact); // 1108
        RKI(378) = DMUL(1e-10,cfact); // 1110
        RKI(379) = DMUL(1e-10,cfact); // 1112
        RKI(380) = DMUL(1e-10,cfact); // 1114
        RKI(381) = DMUL(1e-10,cfact); // 1116
        RKI(382) = DMUL(1e-10,cfact); // 1118
        RKI(383) = DMUL(1e-10,cfact); // 1120
        RKI(384) = DMUL(1e-10,cfact); // 1122
        RKI(385) = DMUL(1e-10,cfact); // 1124
        RKI(386) = DMUL(1e-10,cfact); // 1126
        RKI(387) = DMUL(1e-10,cfact); // 1128
        RKI(388) = DMUL(1e-10,cfact); // 1130
        RKI(389) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 5.78e-11, -400.0)); // 1132
        RKI(390) = DMUL(6.89e-12,cfact); // 1134
        RKI(391) = DMUL(6.55e-14,cfact); // 1136
        RKI(392) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 8e-12, 380.0)); // 1138
        RKI(393) = DMUL(2.9e-19,cfact); // 1140
        RKI(394) = DMUL(3.4e-15,cfact); // 1142
        RKI(396) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 1.48e-11, 448.0)); // 1144
        RKI(397) = DMUL(9.05e-12,cfact); // 1146
        RKI(398) = DMUL(2.3e-12,cfact); // 1148
        RKI(399) = DMUL(1.61e-11,cfact); // 1150
        RKI(400) = DMUL(2.39e-12,cfact); // 1152
        RKI(401) = DMUL(1.37e-11,cfact); // 1154
        RKI(402) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 1.34e-14, -2283.0)); // 1156
        RKI(403) = DMUL(1e-13,cfact); // 1158
        RKI(404) = DMUL(5.01e-11,cfact); // 1160
        RKI(405) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 2.7e-12, 360.0)); // 1162
        RKI(406) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 3.75e-13, 980.0)); // 1164
        RKI(407) = DMUL(4.4e-11,cfact); // 1166
        RKI(408) = DMUL(3.43e-17,cfact); // 1168
        RKI(409) = DMUL(8.99e-12,cfact); // 1170
        RKI(410) = DMUL(1.2e-11,cfact); // 1172
        RKI(411) = DMUL(1.9e-11,cfact); // 1174
        RKI(412) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 2.84e-13, 1300.0)); // 1176
        RKI(413) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 2.7e-12, 360.0)); // 1178
        RKI(414) = DMUL(2.3e-12,cfact); // 1180
        RKI(415) = DMUL(1.2e-14,cfact); // 1182
        RKI(416) = DMUL(1.97e-10,cfact); // 1184
        RKI(417) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 2.84e-13, 1300.0)); // 1186
        RKI(418) = DMUL(2.3e-12,cfact); // 1188
        RKI(419) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 2.7e-12, 360.0)); // 1190
        RKI(420) = blkhet[0]; // 1192
        RKI(421) = blkhet[1]; // 1194
        RKI(422) = blkhet[2]; // 1196
        RKI(423) = blkhet[3]; // 1198
        RKI(424) = blkhet[4]; // 1200
        RKI(425) = blkhet[5]; // 1202
        RKI(427) = blkhet[6]; // 1204
        RKI(428) = blkhet[7]; // 1206
        RKI(429) = blkhet[8]; // 1208
        RKI(430) = DMUL(2.0,blkhet[6]); // 1210
        RKI(431) = DMUL(0.5,blkhet[6]); // 1212
        RKI(432) = DMUL(1.53e-11,cfact); // 1214
        RKI(433) = DMUL(1.68e-11,cfact); // 1216
        RKI(434) = DMUL(2.24e-11,cfact); // 1218
        RKI(435) = DMUL(2.67e-11,cfact); // 1220
        RKI(436) = DMUL(3.09e-11,cfact); // 1222
        RKI(437) = DMUL(3.38e-11,cfact); // 1224
        RKI(438) = DMUL(1.1e-11,cfact); // 1226
        RKI(439) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 2.7e-12, 360.0)); // 1228
        RKI(440) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 2.7e-12, 360.0)); // 1230
        RKI(441) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 2.7e-12, 360.0)); // 1232
        RKI(442) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 2.7e-12, 360.0)); // 1234
        RKI(443) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 2.7e-12, 360.0)); // 1236
        RKI(444) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 2.7e-12, 360.0)); // 1238
        RKI(445) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 2.7e-12, 360.0)); // 1240
        RKI(446) = DMUL(2.3e-12,cfact); // 1242
        RKI(447) = DMUL(2.3e-12,cfact); // 1244
        RKI(448) = DMUL(2.3e-12,cfact); // 1246
        RKI(449) = DMUL(2.3e-12,cfact); // 1248
        RKI(450) = DMUL(2.3e-12,cfact); // 1250
        RKI(451) = DMUL(2.3e-12,cfact); // 1252
        RKI(452) = DMUL(2.3e-12,cfact); // 1254
        RKI(453) = DMUL(2.17e-11,cfact); // 1256
        RKI(454) = DMUL(2.2e-11,cfact); // 1258
        RKI(455) = DMUL(2.25e-11,cfact); // 1260
        RKI(456) = DMUL(2.26e-11,cfact); // 1262
        RKI(457) = DMUL(2.27e-11,cfact); // 1264
        RKI(458) = DMUL(2.27e-11,cfact); // 1266
        RKI(459) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 2.66e-13, 1300.0)); // 1268
        RKI(460) = 11.28; // 1270
        RKI(461) = 11.28; // 1272
        RKI(462) = 11.28; // 1274
        RKI(463) = 11.28; // 1276
        RKI(464) = 11.28; // 1278
        RKI(465) = 11.28; // 1280
        RKI(466) = 11.28; // 1282
        RKI(467) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 2.7e-12, 360.0)); // 1284
        RKI(468) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 2.7e-12, 360.0)); // 1286
        RKI(469) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 2.7e-12, 360.0)); // 1288
        RKI(470) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 2.7e-12, 360.0)); // 1290
        RKI(471) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 2.7e-12, 360.0)); // 1292
        RKI(472) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 2.7e-12, 360.0)); // 1294
        RKI(473) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 2.7e-12, 360.0)); // 1296
        RKI(474) = DMUL(2.3e-12,cfact); // 1298
        RKI(475) = DMUL(2.3e-12,cfact); // 1300
        RKI(476) = DMUL(2.3e-12,cfact); // 1302
        RKI(477) = DMUL(2.3e-12,cfact); // 1304
        RKI(478) = DMUL(2.3e-12,cfact); // 1306
        RKI(479) = DMUL(2.3e-12,cfact); // 1308
        RKI(480) = DMUL(2.3e-12,cfact); // 1310
        RKI(481) = DMUL(2.17e-11,cfact); // 1312
        RKI(482) = DMUL(2.2e-11,cfact); // 1314
        RKI(483) = DMUL(2.25e-11,cfact); // 1316
        RKI(484) = DMUL(2.26e-11,cfact); // 1318
        RKI(485) = DMUL(2.27e-11,cfact); // 1320
        RKI(486) = DMUL(2.27e-11,cfact); // 1322
        RKI(487) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 2.66e-13, 1300.0)); // 1324
        RKI(488) = DMUL(1.81e-11,cfact); // 1326
        RKI(489) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 2.91e-13, 1300.0)); // 1328
        RKI(490) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 2.7e-12, 360.0)); // 1330
        RKI(491) = DMUL(2.3e-12,cfact); // 1332
        RKI(492) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 3.56e-14, 708.0)); // 1334
        RKI(493) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 7.4e-13, 765.0)); // 1336
        RKI(494) = DMUL(1.81e-11,cfact); // 1338
        RKI(495) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 2.91e-13, 1300.0)); // 1340
        RKI(496) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 2.7e-12, 360.0)); // 1342
        RKI(497) = DMUL(2.3e-12,cfact); // 1344
        RKI(498) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 3.56e-14, 708.0)); // 1346
        RKI(499) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 7.4e-13, 765.0)); // 1348
        RKI(500) = DMUL(2.31e-11,cfact); // 1350
        RKI(501) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 2.91e-13, 1300.0)); // 1352
        RKI(502) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 2.7e-12, 360.0)); // 1354
        RKI(503) = DMUL(2.3e-12,cfact); // 1356
        RKI(504) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 3.56e-14, 708.0)); // 1358
        RKI(505) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 7.4e-13, 765.0)); // 1360
        RKI(506) = DMUL(5.9e-11,cfact); // 1362
        RKI(507) = DMUL(6.07e-11,cfact); // 1364
        RKI(508) = DMUL(5.54e-11,cfact); // 1366
        RKI(509) = DMUL(5.63e-11,cfact); // 1368
        RKI(510) = DMUL(5.46e-11,cfact); // 1370
        RKI(511) = DMUL(4.5e-11,cfact); // 1372
        RKI(512) = DMUL(5.17e-11,cfact); // 1374
        RKI(513) = DMUL(4.73e-11,cfact); // 1376
        RKI(514) = DMUL(4.6e-11,cfact); // 1378
        RKI(515) = DMUL(3.8e-11,cfact); // 1380
        RKI(516) = DMUL(3.93e-11,cfact); // 1382
        RKI(517) = DMUL(3.52e-11,cfact); // 1384
        RKI(518) = DMUL(3.12e-11,cfact); // 1386
        RKI(519) = DMUL(2.4e-11,cfact); // 1388
        RKI(520) = DMUL(2.05e-11,cfact); // 1390
        RKI(521) = DMUL(4.69e-11,cfact); // 1392
        RKI(522) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 2.45e-12, -1775.0)); // 1394
        RKI(523) = 0.005556; // 1396
        RKI(524) = 0.005556; // 1398
        RKI(525) = DMUL(5.8e-11,cfact); // 1400
        RKI(526) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 2.91e-12, 1300.0)); // 1402
        RKI(527) = DMUL(cfact,cmaq_arrhenuis_t03(CMAQ_WS_PASS, inv_temp, 2.7e-12, 360.0)); // 1404
        RKI(528) = DMUL(2.3e-12,cfact); // 1406
        RKI(529) = DMUL(2.5e-13,cfact); // 1408
        RKI(530) = DMUL(2.5e-13,cfact); // 1410
    } }
    if ((1 > 0)) { // 1415
        { int f2cu_e2 = 1; for (nrt = 1; nrt <= f2cu_e2; nrt += 1) { // 1416
            irxn = cmaq_m_nrxwm[(nrt-1)]; // 1417
            { int f2cu_e3 = 1; for (ncell = 1; ncell <= f2cu_e3; ncell += 1) { // 1418
                RKI((irxn-1)) = DMUL(RKI((irxn-1)),1000000.0); // 1419
            } }
        } }
    }
    if ((3 > 0)) { // 1423
        { int f2cu_e2 = 3; for (nrt = 1; nrt <= f2cu_e2; nrt += 1) { // 1424
            irxn = cmaq_m_nrxwo2[(nrt-1)]; // 1425
            { int f2cu_e3 = 1; for (ncell = 1; ncell <= f2cu_e3; ncell += 1) { // 1426
                RKI((irxn-1)) = DMUL(RKI((irxn-1)),209500.0); // 1427
            } }
        } }
    }
    if ((1 > 0)) { // 1431
        { int f2cu_e2 = 1; for (nrt = 1; nrt <= f2cu_e2; nrt += 1) { // 1432
            irxn = cmaq_m_nrxwn2[(nrt-1)]; // 1433
            { int f2cu_e3 = 1; for (ncell = 1; ncell <= f2cu_e3; ncell += 1) { // 1434
                RKI((irxn-1)) = DMUL(RKI((irxn-1)),780800.0); // 1435
            } }
        } }
    }
    if ((3 > 0)) { // 1439
        { int f2cu_e2 = 3; for (nrt = 1; nrt <= f2cu_e2; nrt += 1) { // 1440
            irxn = cmaq_m_nrxww[(nrt-1)]; // 1441
            { int f2cu_e3 = 1; for (ncell = 1; ncell <= f2cu_e3; ncell += 1) { // 1442
                RKI((irxn-1)) = DMUL(RKI((irxn-1)),blkh2o); // 1443
            } }
        } }
    }
    if ((1 > 0)) { // 1447
        { int f2cu_e2 = 1; for (nrt = 1; nrt <= f2cu_e2; nrt += 1) { // 1448
            irxn = cmaq_m_nrxwh2[(nrt-1)]; // 1449
            { int f2cu_e3 = 1; for (ncell = 1; ncell <= f2cu_e3; ncell += 1) { // 1450
                RKI((irxn-1)) = DMUL(RKI((irxn-1)),0.56); // 1451
            } }
        } }
    }
    if ((1 > 0)) { // 1455
        { int f2cu_e2 = 1; for (nrt = 1; nrt <= f2cu_e2; nrt += 1) { // 1456
            irxn = cmaq_m_nrxwch4[(nrt-1)]; // 1457
            { int f2cu_e3 = 1; for (ncell = 1; ncell <= f2cu_e3; ncell += 1) { // 1458
                RKI((irxn-1)) = DMUL(RKI((irxn-1)),1.85); // 1459
            } }
        } }
    }
    return; // 1463
}
__device__ void cmaq_hrrates(CMAQ_WS) {
    RXRAT(0) = DMUL(RKI(0),YC(0)); // 57
    RXRAT(1) = DMUL(RKI(1),YC(0)); // 58
    RXRAT(2) = DMUL(RKI(2),YC(3)); // 59
    RXRAT(4) = DMUL(RKI(4),YC(7)); // 61
    RXRAT(5) = DMUL(RKI(5),YC(7)); // 62
    RXRAT(6) = DMUL(RKI(6),YC(8)); // 63
    RXRAT(7) = DMUL(RKI(7),YC(9)); // 64
    RXRAT(8) = DMUL(RKI(8),YC(10)); // 65
    RXRAT(9) = DMUL(RKI(9),YC(12)); // 66
    RXRAT(10) = DMUL(RKI(10),YC(12)); // 67
    RXRAT(11) = DMUL(RKI(11),YC(14)); // 68
    RXRAT(12) = DMUL(RKI(12),YC(16)); // 69
    RXRAT(13) = DMUL(RKI(13),YC(18)); // 70
    RXRAT(14) = DMUL(RKI(14),YC(18)); // 71
    RXRAT(15) = DMUL(RKI(15),YC(20)); // 72
    RXRAT(16) = DMUL(RKI(16),YC(22)); // 73
    RXRAT(17) = DMUL(RKI(17),YC(24)); // 74
    RXRAT(18) = DMUL(RKI(18),YC(25)); // 75
    RXRAT(19) = DMUL(RKI(19),YC(21)); // 76
    RXRAT(20) = DMUL(RKI(20),YC(26)); // 77
    RXRAT(21) = DMUL(RKI(21),YC(27)); // 78
    RXRAT(22) = DMUL(RKI(22),YC(30)); // 79
    RXRAT(23) = DMUL(RKI(23),YC(31)); // 80
    RXRAT(24) = DMUL(RKI(24),YC(31)); // 81
    RXRAT(25) = DMUL(RKI(25),YC(31)); // 82
    RXRAT(26) = DMUL(RKI(26),YC(32)); // 83
    RXRAT(27) = DMUL(RKI(27),YC(33)); // 84
    RXRAT(28) = DMUL(RKI(28),YC(34)); // 85
    RXRAT(29) = DMUL(RKI(29),YC(35)); // 86
    RXRAT(30) = DMUL(RKI(30),YC(37)); // 87
    RXRAT(31) = DMUL(RKI(31),YC(38)); // 88
    RXRAT(32) = DMUL(RKI(32),YC(39)); // 89
    RXRAT(33) = DMUL(RKI(33),YC(40)); // 90
    RXRAT(34) = DMUL(RKI(34),YC(41)); // 91
    RXRAT(35) = DMUL(RKI(35),YC(42)); // 92
    RXRAT(36) = DMUL(RKI(36),YC(43)); // 93
    RXRAT(37) = DMUL(RKI(37),YC(43)); // 94
    RXRAT(38) = DMUL(RKI(38),YC(44)); // 95
    RXRAT(39) = DMUL(RKI(39),YC(45)); // 96
    RXRAT(43) = DMUL(DMUL(RKI(43),YC(0)),YC(5)); // 100
    RXRAT(51) = DMUL(DMUL(RKI(51),YC(11)),YC(11)); // 108
    RXRAT(52) = DMUL(DMUL(RKI(52),YC(11)),YC(11)); // 109
    RXRAT(53) = DMUL(DMUL(RKI(53),YC(3)),YC(4)); // 110
    RXRAT(57) = DMUL(DMUL(RKI(57),YC(6)),YC(11)); // 114
    RXRAT(59) = DMUL(DMUL(RKI(59),YC(8)),YC(4)); // 116
    RXRAT(61) = DMUL(DMUL(RKI(61),YC(5)),YC(1)); // 118
    RXRAT(62) = DMUL(DMUL(RKI(62),YC(5)),YC(4)); // 119
    RXRAT(63) = DMUL(DMUL(RKI(63),YC(9)),YC(4)); // 120
    RXRAT(64) = DMUL(DMUL(RKI(64),YC(7)),YC(4)); // 121
    RXRAT(65) = DMUL(DMUL(RKI(65),YC(7)),YC(11)); // 122
    RXRAT(66) = DMUL(DMUL(RKI(66),YC(7)),YC(6)); // 123
    RXRAT(67) = DMUL(DMUL(RKI(67),YC(7)),YC(5)); // 124
    RXRAT(68) = DMUL(DMUL(RKI(68),YC(7)),YC(7)); // 125
    RXRAT(70) = DMUL(RKI(70),YC(46)); // 127
    RXRAT(71) = DMUL(RKI(71),YC(46)); // 128
    RXRAT(73) = DMUL(RKI(73),YC(10)); // 130
    RXRAT(74) = DMUL(DMUL(RKI(74),YC(10)),YC(4)); // 131
    RXRAT(75) = DMUL(DMUL(RKI(75),YC(47)),YC(4)); // 132
    RXRAT(76) = DMUL(DMUL(RKI(76),YC(13)),YC(4)); // 133
    RXRAT(77) = DMUL(RKI(77),YC(4)); // 134
    RXRAT(78) = DMUL(DMUL(RKI(78),YC(50)),YC(4)); // 135
    RXRAT(79) = DMUL(DMUL(RKI(79),YC(51)),YC(4)); // 136
    RXRAT(80) = DMUL(DMUL(RKI(80),YC(54)),YC(4)); // 137
    RXRAT(81) = DMUL(DMUL(RKI(81),YC(56)),YC(4)); // 138
    RXRAT(82) = DMUL(DMUL(RKI(82),YC(58)),YC(4)); // 139
    RXRAT(83) = DMUL(DMUL(RKI(83),YC(60)),YC(4)); // 140
    RXRAT(84) = DMUL(DMUL(RKI(84),YC(62)),YC(4)); // 141
    RXRAT(85) = DMUL(DMUL(RKI(85),YC(64)),YC(4)); // 142
    RXRAT(86) = DMUL(DMUL(RKI(86),YC(67)),YC(4)); // 143
    RXRAT(87) = DMUL(DMUL(RKI(87),YC(70)),YC(4)); // 144
    RXRAT(88) = DMUL(DMUL(RKI(88),YC(72)),YC(4)); // 145
    RXRAT(89) = DMUL(DMUL(RKI(89),YC(74)),YC(0)); // 146
    RXRAT(90) = DMUL(DMUL(RKI(90),YC(74)),YC(7)); // 147
    RXRAT(91) = DMUL(DMUL(RKI(91),YC(74)),YC(4)); // 148
    RXRAT(92) = DMUL(DMUL(RKI(92),YC(77)),YC(11)); // 149
    RXRAT(93) = DMUL(DMUL(RKI(93),YC(77)),YC(6)); // 150
    RXRAT(94) = DMUL(DMUL(RKI(94),YC(78)),YC(4)); // 151
    RXRAT(95) = DMUL(DMUL(RKI(95),YC(78)),YC(4)); // 152
    RXRAT(96) = DMUL(DMUL(RKI(96),YC(76)),YC(11)); // 153
    RXRAT(97) = DMUL(DMUL(RKI(97),YC(76)),YC(6)); // 154
    RXRAT(98) = DMUL(DMUL(RKI(98),YC(75)),YC(4)); // 155
    RXRAT(99) = DMUL(DMUL(RKI(99),YC(4)),YC(81)); // 156
    RXRAT(100) = DMUL(RKI(100),YC(75)); // 157
    RXRAT(101) = DMUL(DMUL(RKI(101),YC(80)),YC(4)); // 158
    RXRAT(102) = DMUL(DMUL(RKI(102),YC(83)),YC(4)); // 159
    RXRAT(103) = DMUL(DMUL(RKI(103),YC(86)),YC(4)); // 160
    RXRAT(104) = DMUL(DMUL(RKI(104),YC(22)),YC(4)); // 161
    RXRAT(105) = DMUL(DMUL(RKI(105),YC(24)),YC(4)); // 162
    RXRAT(106) = DMUL(DMUL(RKI(106),YC(12)),YC(4)); // 163
    RXRAT(107) = DMUL(DMUL(RKI(107),YC(14)),YC(4)); // 164
    RXRAT(108) = DMUL(DMUL(RKI(108),YC(16)),YC(4)); // 165
    RXRAT(109) = DMUL(DMUL(RKI(109),YC(18)),YC(4)); // 166
    RXRAT(110) = DMUL(DMUL(RKI(110),YC(25)),YC(4)); // 167
    RXRAT(111) = DMUL(DMUL(RKI(111),YC(21)),YC(4)); // 168
    RXRAT(112) = DMUL(DMUL(RKI(112),YC(26)),YC(4)); // 169
    RXRAT(113) = DMUL(DMUL(RKI(113),YC(27)),YC(4)); // 170
    RXRAT(114) = DMUL(DMUL(RKI(114),YC(30)),YC(4)); // 171
    RXRAT(115) = DMUL(DMUL(RKI(115),YC(20)),YC(4)); // 172
    RXRAT(116) = DMUL(DMUL(RKI(116),YC(31)),YC(4)); // 173
    RXRAT(117) = DMUL(DMUL(RKI(117),YC(32)),YC(4)); // 174
    RXRAT(118) = DMUL(DMUL(RKI(118),YC(33)),YC(4)); // 175
    RXRAT(119) = DMUL(DMUL(RKI(119),YC(34)),YC(4)); // 176
    RXRAT(120) = DMUL(DMUL(RKI(120),YC(98)),YC(4)); // 177
    RXRAT(121) = DMUL(DMUL(RKI(121),YC(35)),YC(4)); // 178
    RXRAT(122) = DMUL(DMUL(RKI(122),YC(66)),YC(4)); // 179
    RXRAT(123) = DMUL(DMUL(RKI(123),YC(69)),YC(4)); // 180
    RXRAT(124) = DMUL(DMUL(RKI(124),YC(101)),YC(4)); // 181
    RXRAT(125) = DMUL(DMUL(RKI(125),YC(103)),YC(4)); // 182
    RXRAT(126) = DMUL(DMUL(RKI(126),YC(104)),YC(4)); // 183
    RXRAT(127) = DMUL(DMUL(RKI(127),YC(82)),YC(4)); // 184
    RXRAT(128) = DMUL(DMUL(RKI(128),YC(105)),YC(4)); // 185
    RXRAT(129) = DMUL(DMUL(RKI(129),YC(37)),YC(4)); // 186
    RXRAT(130) = DMUL(DMUL(RKI(130),YC(38)),YC(4)); // 187
    RXRAT(131) = DMUL(DMUL(RKI(131),YC(39)),YC(4)); // 188
    RXRAT(132) = DMUL(DMUL(RKI(132),YC(40)),YC(4)); // 189
    RXRAT(133) = DMUL(DMUL(RKI(133),YC(106)),YC(4)); // 190
    RXRAT(134) = DMUL(DMUL(RKI(134),YC(63)),YC(4)); // 191
    RXRAT(135) = DMUL(DMUL(RKI(135),YC(107)),YC(4)); // 192
    RXRAT(136) = DMUL(DMUL(RKI(136),YC(41)),YC(4)); // 193
    RXRAT(137) = DMUL(DMUL(RKI(137),YC(43)),YC(4)); // 194
    RXRAT(138) = DMUL(DMUL(RKI(138),YC(109)),YC(4)); // 195
    RXRAT(139) = DMUL(DMUL(RKI(139),YC(110)),YC(4)); // 196
    RXRAT(140) = DMUL(DMUL(RKI(140),YC(42)),YC(4)); // 197
    RXRAT(141) = DMUL(DMUL(RKI(141),YC(44)),YC(4)); // 198
    RXRAT(142) = DMUL(DMUL(RKI(142),YC(45)),YC(4)); // 199
    RXRAT(143) = DMUL(DMUL(RKI(143),YC(56)),YC(0)); // 200
    RXRAT(144) = DMUL(DMUL(RKI(144),YC(58)),YC(0)); // 201
    RXRAT(145) = DMUL(DMUL(RKI(145),YC(60)),YC(0)); // 202
    RXRAT(146) = DMUL(DMUL(RKI(146),YC(83)),YC(0)); // 203
    RXRAT(147) = DMUL(DMUL(RKI(147),YC(86)),YC(0)); // 204
    RXRAT(148) = DMUL(DMUL(RKI(148),YC(24)),YC(0)); // 205
    RXRAT(149) = DMUL(DMUL(RKI(149),YC(44)),YC(0)); // 206
    RXRAT(150) = DMUL(DMUL(RKI(150),YC(27)),YC(0)); // 207
    RXRAT(151) = DMUL(DMUL(RKI(151),YC(30)),YC(0)); // 208
    RXRAT(152) = DMUL(DMUL(RKI(152),YC(20)),YC(0)); // 209
    RXRAT(153) = DMUL(DMUL(RKI(153),YC(33)),YC(0)); // 210
    RXRAT(154) = DMUL(DMUL(RKI(154),YC(34)),YC(0)); // 211
    RXRAT(155) = DMUL(DMUL(RKI(155),YC(98)),YC(0)); // 212
    RXRAT(156) = DMUL(DMUL(RKI(156),YC(102)),YC(0)); // 213
    RXRAT(157) = DMUL(DMUL(RKI(157),YC(56)),YC(7)); // 214
    RXRAT(158) = DMUL(DMUL(RKI(158),YC(58)),YC(7)); // 215
    RXRAT(159) = DMUL(DMUL(RKI(159),YC(60)),YC(7)); // 216
    RXRAT(160) = DMUL(DMUL(RKI(160),YC(83)),YC(7)); // 217
    RXRAT(161) = DMUL(DMUL(RKI(161),YC(86)),YC(7)); // 218
    RXRAT(162) = DMUL(DMUL(RKI(162),YC(44)),YC(7)); // 219
    RXRAT(163) = DMUL(DMUL(RKI(163),YC(12)),YC(7)); // 220
    RXRAT(164) = DMUL(DMUL(RKI(164),YC(14)),YC(7)); // 221
    RXRAT(165) = DMUL(DMUL(RKI(165),YC(16)),YC(7)); // 222
    RXRAT(166) = DMUL(DMUL(RKI(166),YC(27)),YC(7)); // 223
    RXRAT(167) = DMUL(DMUL(RKI(167),YC(20)),YC(7)); // 224
    RXRAT(168) = DMUL(DMUL(RKI(168),YC(31)),YC(7)); // 225
    RXRAT(169) = DMUL(DMUL(RKI(169),YC(32)),YC(7)); // 226
    RXRAT(170) = DMUL(DMUL(RKI(170),YC(66)),YC(7)); // 227
    RXRAT(171) = DMUL(DMUL(RKI(171),YC(69)),YC(7)); // 228
    RXRAT(172) = DMUL(DMUL(RKI(172),YC(101)),YC(7)); // 229
    RXRAT(173) = DMUL(DMUL(RKI(173),YC(110)),YC(7)); // 230
    RXRAT(174) = DMUL(RKI(174),YC(89)); // 231
    RXRAT(175) = DMUL(RKI(175),YC(91)); // 232
    RXRAT(177) = DMUL(RKI(177),YC(43)); // 234
    RXRAT(178) = DMUL(DMUL(RKI(178),YC(90)),YC(5)); // 235
    RXRAT(179) = DMUL(RKI(179),YC(109)); // 236
    RXRAT(180) = DMUL(DMUL(RKI(180),YC(28)),YC(5)); // 237
    RXRAT(181) = DMUL(RKI(181),YC(110)); // 238
    RXRAT(182) = DMUL(DMUL(RKI(182),YC(15)),YC(6)); // 239
    RXRAT(183) = DMUL(DMUL(RKI(183),YC(17)),YC(6)); // 240
    RXRAT(184) = DMUL(DMUL(RKI(184),YC(52)),YC(6)); // 241
    RXRAT(185) = DMUL(DMUL(RKI(185),YC(55)),YC(6)); // 242
    RXRAT(186) = DMUL(DMUL(RKI(186),YC(57)),YC(6)); // 243
    RXRAT(187) = DMUL(DMUL(RKI(187),YC(59)),YC(6)); // 244
    RXRAT(188) = DMUL(DMUL(RKI(188),YC(61)),YC(6)); // 245
    RXRAT(189) = DMUL(DMUL(RKI(189),YC(65)),YC(6)); // 246
    RXRAT(190) = DMUL(DMUL(RKI(190),YC(68)),YC(6)); // 247
    RXRAT(191) = DMUL(DMUL(RKI(191),YC(71)),YC(6)); // 248
    RXRAT(192) = DMUL(DMUL(RKI(192),YC(73)),YC(6)); // 249
    RXRAT(193) = DMUL(DMUL(RKI(193),YC(84)),YC(6)); // 250
    RXRAT(194) = DMUL(DMUL(RKI(194),YC(85)),YC(6)); // 251
    RXRAT(195) = DMUL(DMUL(RKI(195),YC(114)),YC(6)); // 252
    RXRAT(196) = DMUL(DMUL(RKI(196),YC(115)),YC(6)); // 253
    RXRAT(197) = DMUL(DMUL(RKI(197),YC(87)),YC(6)); // 254
    RXRAT(198) = DMUL(DMUL(RKI(198),YC(88)),YC(6)); // 255
    RXRAT(199) = DMUL(DMUL(RKI(199),YC(116)),YC(6)); // 256
    RXRAT(200) = DMUL(DMUL(RKI(200),YC(117)),YC(6)); // 257
    RXRAT(201) = DMUL(DMUL(RKI(201),YC(89)),YC(6)); // 258
    RXRAT(202) = DMUL(DMUL(RKI(202),YC(91)),YC(6)); // 259
    RXRAT(203) = DMUL(DMUL(RKI(203),YC(19)),YC(6)); // 260
    RXRAT(204) = DMUL(DMUL(RKI(204),YC(90)),YC(6)); // 261
    RXRAT(205) = DMUL(DMUL(RKI(205),YC(92)),YC(6)); // 262
    RXRAT(206) = DMUL(DMUL(RKI(206),YC(93)),YC(6)); // 263
    RXRAT(207) = DMUL(DMUL(RKI(207),YC(94)),YC(6)); // 264
    RXRAT(208) = DMUL(DMUL(RKI(208),YC(28)),YC(6)); // 265
    RXRAT(209) = DMUL(DMUL(RKI(209),YC(95)),YC(6)); // 266
    RXRAT(210) = DMUL(DMUL(RKI(210),YC(96)),YC(6)); // 267
    RXRAT(211) = DMUL(DMUL(RKI(211),YC(97)),YC(6)); // 268
    RXRAT(212) = DMUL(DMUL(RKI(212),YC(99)),YC(6)); // 269
    RXRAT(213) = DMUL(DMUL(RKI(213),YC(125)),YC(6)); // 270
    RXRAT(214) = DMUL(DMUL(RKI(214),YC(100)),YC(6)); // 271
    RXRAT(215) = DMUL(DMUL(RKI(215),YC(111)),YC(6)); // 272
    RXRAT(216) = DMUL(DMUL(RKI(216),YC(108)),YC(6)); // 273
    RXRAT(217) = DMUL(DMUL(RKI(217),YC(112)),YC(6)); // 274
    RXRAT(218) = DMUL(DMUL(RKI(218),YC(113)),YC(6)); // 275
    RXRAT(219) = DMUL(DMUL(RKI(219),YC(118)),YC(6)); // 276
    RXRAT(220) = DMUL(DMUL(RKI(220),YC(29)),YC(6)); // 277
    RXRAT(221) = DMUL(DMUL(RKI(221),YC(126)),YC(5)); // 278
    RXRAT(222) = DMUL(DMUL(RKI(222),YC(36)),YC(5)); // 279
    RXRAT(223) = DMUL(DMUL(RKI(223),YC(102)),YC(5)); // 280
    RXRAT(224) = DMUL(DMUL(RKI(224),YC(15)),YC(11)); // 281
    RXRAT(225) = DMUL(DMUL(RKI(225),YC(17)),YC(11)); // 282
    RXRAT(226) = DMUL(DMUL(RKI(226),YC(52)),YC(11)); // 283
    RXRAT(227) = DMUL(DMUL(RKI(227),YC(55)),YC(11)); // 284
    RXRAT(228) = DMUL(DMUL(RKI(228),YC(57)),YC(11)); // 285
    RXRAT(229) = DMUL(DMUL(RKI(229),YC(59)),YC(11)); // 286
    RXRAT(230) = DMUL(DMUL(RKI(230),YC(61)),YC(11)); // 287
    RXRAT(231) = DMUL(DMUL(RKI(231),YC(65)),YC(11)); // 288
    RXRAT(232) = DMUL(DMUL(RKI(232),YC(68)),YC(11)); // 289
    RXRAT(233) = DMUL(DMUL(RKI(233),YC(71)),YC(11)); // 290
    RXRAT(234) = DMUL(DMUL(RKI(234),YC(73)),YC(11)); // 291
    RXRAT(235) = DMUL(DMUL(RKI(235),YC(84)),YC(11)); // 292
    RXRAT(236) = DMUL(DMUL(RKI(236),YC(85)),YC(11)); // 293
    RXRAT(237) = DMUL(DMUL(RKI(237),YC(114)),YC(11)); // 294
    RXRAT(238) = DMUL(DMUL(RKI(238),YC(115)),YC(11)); // 295
    RXRAT(239) = DMUL(DMUL(RKI(239),YC(87)),YC(11)); // 296
    RXRAT(240) = DMUL(DMUL(RKI(240),YC(88)),YC(11)); // 297
    RXRAT(241) = DMUL(DMUL(RKI(241),YC(116)),YC(11)); // 298
    RXRAT(242) = DMUL(DMUL(RKI(242),YC(117)),YC(11)); // 299
    RXRAT(243) = DMUL(DMUL(RKI(243),YC(89)),YC(11)); // 300
    RXRAT(244) = DMUL(DMUL(RKI(244),YC(91)),YC(11)); // 301
    RXRAT(245) = DMUL(DMUL(RKI(245),YC(19)),YC(11)); // 302
    RXRAT(246) = DMUL(DMUL(RKI(246),YC(90)),YC(11)); // 303
    RXRAT(247) = DMUL(DMUL(RKI(247),YC(92)),YC(11)); // 304
    RXRAT(248) = DMUL(DMUL(RKI(248),YC(93)),YC(11)); // 305
    RXRAT(249) = DMUL(DMUL(RKI(249),YC(94)),YC(11)); // 306
    RXRAT(250) = DMUL(DMUL(RKI(250),YC(28)),YC(11)); // 307
    RXRAT(251) = DMUL(DMUL(RKI(251),YC(95)),YC(11)); // 308
    RXRAT(252) = DMUL(DMUL(RKI(252),YC(96)),YC(11)); // 309
    RXRAT(253) = DMUL(DMUL(RKI(253),YC(97)),YC(11)); // 310
    RXRAT(254) = DMUL(DMUL(RKI(254),YC(100)),YC(11)); // 311
    RXRAT(255) = DMUL(DMUL(RKI(255),YC(36)),YC(11)); // 312
    RXRAT(256) = DMUL(DMUL(RKI(256),YC(111)),YC(11)); // 313
    RXRAT(257) = DMUL(DMUL(RKI(257),YC(108)),YC(11)); // 314
    RXRAT(258) = DMUL(DMUL(RKI(258),YC(112)),YC(11)); // 315
    RXRAT(259) = DMUL(DMUL(RKI(259),YC(113)),YC(11)); // 316
    RXRAT(260) = DMUL(DMUL(RKI(260),YC(118)),YC(11)); // 317
    RXRAT(261) = DMUL(DMUL(RKI(261),YC(29)),YC(11)); // 318
    RXRAT(262) = DMUL(DMUL(RKI(262),YC(15)),YC(15)); // 319
    RXRAT(263) = DMUL(DMUL(RKI(263),YC(17)),YC(15)); // 320
    RXRAT(264) = DMUL(DMUL(RKI(264),YC(52)),YC(15)); // 321
    RXRAT(265) = DMUL(DMUL(RKI(265),YC(55)),YC(15)); // 322
    RXRAT(266) = DMUL(DMUL(RKI(266),YC(57)),YC(15)); // 323
    RXRAT(267) = DMUL(DMUL(RKI(267),YC(59)),YC(15)); // 324
    RXRAT(268) = DMUL(DMUL(RKI(268),YC(61)),YC(15)); // 325
    RXRAT(269) = DMUL(DMUL(RKI(269),YC(65)),YC(15)); // 326
    RXRAT(270) = DMUL(DMUL(RKI(270),YC(68)),YC(15)); // 327
    RXRAT(271) = DMUL(DMUL(RKI(271),YC(71)),YC(15)); // 328
    RXRAT(272) = DMUL(DMUL(RKI(272),YC(73)),YC(15)); // 329
    RXRAT(273) = DMUL(DMUL(RKI(273),YC(77)),YC(15)); // 330
    RXRAT(274) = DMUL(DMUL(RKI(274),YC(84)),YC(15)); // 331
    RXRAT(275) = DMUL(DMUL(RKI(275),YC(85)),YC(15)); // 332
    RXRAT(276) = DMUL(DMUL(RKI(276),YC(114)),YC(15)); // 333
    RXRAT(277) = DMUL(DMUL(RKI(277),YC(115)),YC(15)); // 334
    RXRAT(278) = DMUL(DMUL(RKI(278),YC(87)),YC(15)); // 335
    RXRAT(279) = DMUL(DMUL(RKI(279),YC(88)),YC(15)); // 336
    RXRAT(280) = DMUL(DMUL(RKI(280),YC(116)),YC(15)); // 337
    RXRAT(281) = DMUL(DMUL(RKI(281),YC(117)),YC(15)); // 338
    RXRAT(282) = DMUL(DMUL(RKI(282),YC(19)),YC(15)); // 339
    RXRAT(283) = DMUL(DMUL(RKI(283),YC(90)),YC(15)); // 340
    RXRAT(284) = DMUL(DMUL(RKI(284),YC(92)),YC(15)); // 341
    RXRAT(285) = DMUL(DMUL(RKI(285),YC(93)),YC(15)); // 342
    RXRAT(286) = DMUL(DMUL(RKI(286),YC(94)),YC(15)); // 343
    RXRAT(287) = DMUL(DMUL(RKI(287),YC(28)),YC(15)); // 344
    RXRAT(288) = DMUL(DMUL(RKI(288),YC(95)),YC(15)); // 345
    RXRAT(289) = DMUL(DMUL(RKI(289),YC(96)),YC(15)); // 346
    RXRAT(290) = DMUL(DMUL(RKI(290),YC(97)),YC(15)); // 347
    RXRAT(291) = DMUL(DMUL(RKI(291),YC(99)),YC(15)); // 348
    RXRAT(292) = DMUL(DMUL(RKI(292),YC(125)),YC(15)); // 349
    RXRAT(293) = DMUL(DMUL(RKI(293),YC(100)),YC(15)); // 350
    RXRAT(294) = DMUL(DMUL(RKI(294),YC(111)),YC(15)); // 351
    RXRAT(295) = DMUL(DMUL(RKI(295),YC(108)),YC(15)); // 352
    RXRAT(296) = DMUL(DMUL(RKI(296),YC(112)),YC(15)); // 353
    RXRAT(297) = DMUL(DMUL(RKI(297),YC(113)),YC(15)); // 354
    RXRAT(298) = DMUL(DMUL(RKI(298),YC(118)),YC(15)); // 355
    RXRAT(299) = DMUL(DMUL(RKI(299),YC(29)),YC(15)); // 356
    RXRAT(300) = DMUL(DMUL(RKI(300),YC(17)),YC(19)); // 357
    RXRAT(301) = DMUL(DMUL(RKI(301),YC(52)),YC(19)); // 358
    RXRAT(302) = DMUL(DMUL(RKI(302),YC(55)),YC(19)); // 359
    RXRAT(303) = DMUL(DMUL(RKI(303),YC(57)),YC(19)); // 360
    RXRAT(304) = DMUL(DMUL(RKI(304),YC(59)),YC(19)); // 361
    RXRAT(305) = DMUL(DMUL(RKI(305),YC(61)),YC(19)); // 362
    RXRAT(306) = DMUL(DMUL(RKI(306),YC(65)),YC(19)); // 363
    RXRAT(307) = DMUL(DMUL(RKI(307),YC(68)),YC(19)); // 364
    RXRAT(308) = DMUL(DMUL(RKI(308),YC(71)),YC(19)); // 365
    RXRAT(309) = DMUL(DMUL(RKI(309),YC(73)),YC(19)); // 366
    RXRAT(310) = DMUL(DMUL(RKI(310),YC(77)),YC(19)); // 367
    RXRAT(311) = DMUL(DMUL(RKI(311),YC(84)),YC(19)); // 368
    RXRAT(312) = DMUL(DMUL(RKI(312),YC(85)),YC(19)); // 369
    RXRAT(313) = DMUL(DMUL(RKI(313),YC(114)),YC(19)); // 370
    RXRAT(314) = DMUL(DMUL(RKI(314),YC(115)),YC(19)); // 371
    RXRAT(315) = DMUL(DMUL(RKI(315),YC(87)),YC(19)); // 372
    RXRAT(316) = DMUL(DMUL(RKI(316),YC(88)),YC(19)); // 373
    RXRAT(317) = DMUL(DMUL(RKI(317),YC(116)),YC(19)); // 374
    RXRAT(318) = DMUL(DMUL(RKI(318),YC(117)),YC(19)); // 375
    RXRAT(319) = DMUL(DMUL(RKI(319),YC(19)),YC(19)); // 376
    RXRAT(320) = DMUL(DMUL(RKI(320),YC(90)),YC(19)); // 377
    RXRAT(321) = DMUL(DMUL(RKI(321),YC(92)),YC(19)); // 378
    RXRAT(322) = DMUL(DMUL(RKI(322),YC(93)),YC(19)); // 379
    RXRAT(323) = DMUL(DMUL(RKI(323),YC(94)),YC(19)); // 380
    RXRAT(324) = DMUL(DMUL(RKI(324),YC(28)),YC(19)); // 381
    RXRAT(325) = DMUL(DMUL(RKI(325),YC(95)),YC(19)); // 382
    RXRAT(326) = DMUL(DMUL(RKI(326),YC(96)),YC(19)); // 383
    RXRAT(327) = DMUL(DMUL(RKI(327),YC(97)),YC(19)); // 384
    RXRAT(328) = DMUL(DMUL(RKI(328),YC(99)),YC(19)); // 385
    RXRAT(329) = DMUL(DMUL(RKI(329),YC(125)),YC(19)); // 386
    RXRAT(330) = DMUL(DMUL(RKI(330),YC(100)),YC(19)); // 387
    RXRAT(331) = DMUL(DMUL(RKI(331),YC(111)),YC(19)); // 388
    RXRAT(332) = DMUL(DMUL(RKI(332),YC(108)),YC(19)); // 389
    RXRAT(333) = DMUL(DMUL(RKI(333),YC(112)),YC(19)); // 390
    RXRAT(334) = DMUL(DMUL(RKI(334),YC(113)),YC(19)); // 391
    RXRAT(335) = DMUL(DMUL(RKI(335),YC(118)),YC(19)); // 392
    RXRAT(336) = DMUL(DMUL(RKI(336),YC(29)),YC(19)); // 393
    RXRAT(337) = DMUL(DMUL(RKI(337),YC(90)),YC(90)); // 394
    RXRAT(338) = DMUL(DMUL(RKI(338),YC(15)),YC(7)); // 395
    RXRAT(339) = DMUL(DMUL(RKI(339),YC(17)),YC(7)); // 396
    RXRAT(340) = DMUL(DMUL(RKI(340),YC(52)),YC(7)); // 397
    RXRAT(341) = DMUL(DMUL(RKI(341),YC(55)),YC(7)); // 398
    RXRAT(342) = DMUL(DMUL(RKI(342),YC(57)),YC(7)); // 399
    RXRAT(343) = DMUL(DMUL(RKI(343),YC(59)),YC(7)); // 400
    RXRAT(344) = DMUL(DMUL(RKI(344),YC(61)),YC(7)); // 401
    RXRAT(345) = DMUL(DMUL(RKI(345),YC(65)),YC(7)); // 402
    RXRAT(346) = DMUL(DMUL(RKI(346),YC(68)),YC(7)); // 403
    RXRAT(347) = DMUL(DMUL(RKI(347),YC(71)),YC(7)); // 404
    RXRAT(348) = DMUL(DMUL(RKI(348),YC(73)),YC(7)); // 405
    RXRAT(349) = DMUL(DMUL(RKI(349),YC(77)),YC(7)); // 406
    RXRAT(350) = DMUL(DMUL(RKI(350),YC(84)),YC(7)); // 407
    RXRAT(351) = DMUL(DMUL(RKI(351),YC(87)),YC(7)); // 408
    RXRAT(352) = DMUL(DMUL(RKI(352),YC(114)),YC(7)); // 409
    RXRAT(353) = DMUL(DMUL(RKI(353),YC(116)),YC(7)); // 410
    RXRAT(354) = DMUL(DMUL(RKI(354),YC(19)),YC(7)); // 411
    RXRAT(355) = DMUL(DMUL(RKI(355),YC(90)),YC(7)); // 412
    RXRAT(356) = DMUL(DMUL(RKI(356),YC(92)),YC(7)); // 413
    RXRAT(357) = DMUL(DMUL(RKI(357),YC(93)),YC(7)); // 414
    RXRAT(358) = DMUL(DMUL(RKI(358),YC(94)),YC(7)); // 415
    RXRAT(359) = DMUL(DMUL(RKI(359),YC(28)),YC(7)); // 416
    RXRAT(360) = DMUL(DMUL(RKI(360),YC(95)),YC(7)); // 417
    RXRAT(361) = DMUL(DMUL(RKI(361),YC(96)),YC(7)); // 418
    RXRAT(362) = DMUL(DMUL(RKI(362),YC(97)),YC(7)); // 419
    RXRAT(363) = DMUL(DMUL(RKI(363),YC(99)),YC(7)); // 420
    RXRAT(364) = DMUL(DMUL(RKI(364),YC(125)),YC(7)); // 421
    RXRAT(365) = DMUL(DMUL(RKI(365),YC(100)),YC(7)); // 422
    RXRAT(366) = DMUL(DMUL(RKI(366),YC(111)),YC(7)); // 423
    RXRAT(367) = DMUL(DMUL(RKI(367),YC(108)),YC(7)); // 424
    RXRAT(368) = DMUL(DMUL(RKI(368),YC(112)),YC(7)); // 425
    RXRAT(369) = DMUL(DMUL(RKI(369),YC(113)),YC(7)); // 426
    RXRAT(370) = DMUL(DMUL(RKI(370),YC(118)),YC(7)); // 427
    RXRAT(371) = DMUL(DMUL(RKI(371),YC(112)),YC(112)); // 428
    RXRAT(372) = DMUL(DMUL(RKI(372),YC(112)),YC(113)); // 429
    RXRAT(373) = DMUL(DMUL(RKI(373),YC(113)),YC(113)); // 430
    RXRAT(374) = DMUL(DMUL(RKI(374),YC(29)),YC(7)); // 431
    RXRAT(375) = DMUL(DMUL(RKI(375),YC(29)),YC(90)); // 432
    RXRAT(376) = DMUL(DMUL(RKI(376),YC(29)),YC(29)); // 433
    RXRAT(377) = DMUL(DMUL(RKI(377),YC(85)),YC(84)); // 434
    RXRAT(378) = DMUL(DMUL(RKI(378),YC(85)),YC(87)); // 435
    RXRAT(379) = DMUL(DMUL(RKI(379),YC(85)),YC(77)); // 436
    RXRAT(380) = DMUL(DMUL(RKI(380),YC(88)),YC(84)); // 437
    RXRAT(381) = DMUL(DMUL(RKI(381),YC(88)),YC(87)); // 438
    RXRAT(382) = DMUL(DMUL(RKI(382),YC(88)),YC(77)); // 439
    RXRAT(383) = DMUL(DMUL(RKI(383),YC(115)),YC(84)); // 440
    RXRAT(384) = DMUL(DMUL(RKI(384),YC(115)),YC(87)); // 441
    RXRAT(385) = DMUL(DMUL(RKI(385),YC(115)),YC(77)); // 442
    RXRAT(386) = DMUL(DMUL(RKI(386),YC(117)),YC(84)); // 443
    RXRAT(387) = DMUL(DMUL(RKI(387),YC(117)),YC(87)); // 444
    RXRAT(388) = DMUL(DMUL(RKI(388),YC(117)),YC(77)); // 445
    RXRAT(389) = DMUL(DMUL(RKI(389),YC(79)),YC(4)); // 446
    RXRAT(390) = DMUL(DMUL(RKI(390),YC(128)),YC(4)); // 447
    RXRAT(391) = DMUL(DMUL(RKI(391),YC(129)),YC(4)); // 448
    RXRAT(392) = DMUL(DMUL(RKI(392),YC(130)),YC(4)); // 449
    RXRAT(393) = DMUL(DMUL(RKI(393),YC(130)),YC(0)); // 450
    RXRAT(394) = DMUL(DMUL(RKI(394),YC(130)),YC(7)); // 451
    RXRAT(395) = DMUL(RKI(395),YC(130)); // 452
    RXRAT(396) = DMUL(DMUL(RKI(396),YC(131)),YC(4)); // 453
    RXRAT(397) = DMUL(DMUL(RKI(397),YC(132)),YC(6)); // 454
    RXRAT(398) = DMUL(DMUL(RKI(398),YC(132)),YC(7)); // 455
    RXRAT(399) = DMUL(DMUL(RKI(399),YC(132)),YC(11)); // 456
    RXRAT(400) = DMUL(DMUL(RKI(400),YC(132)),YC(15)); // 457
    RXRAT(401) = DMUL(DMUL(RKI(401),YC(132)),YC(19)); // 458
    RXRAT(402) = DMUL(DMUL(RKI(402),YC(131)),YC(0)); // 459
    RXRAT(403) = DMUL(DMUL(RKI(403),YC(131)),YC(7)); // 460
    RXRAT(404) = DMUL(DMUL(RKI(404),YC(133)),YC(4)); // 461
    RXRAT(405) = DMUL(DMUL(RKI(405),YC(134)),YC(6)); // 462
    RXRAT(406) = DMUL(DMUL(RKI(406),YC(134)),YC(11)); // 463
    RXRAT(407) = DMUL(DMUL(RKI(407),YC(122)),YC(4)); // 464
    RXRAT(408) = DMUL(DMUL(RKI(408),YC(133)),YC(0)); // 465
    RXRAT(409) = DMUL(DMUL(RKI(409),YC(133)),YC(7)); // 466
    RXRAT(410) = DMUL(DMUL(RKI(410),YC(135)),YC(4)); // 467
    RXRAT(411) = DMUL(DMUL(RKI(411),YC(136)),YC(7)); // 468
    RXRAT(412) = DMUL(DMUL(RKI(412),YC(137)),YC(11)); // 469
    RXRAT(413) = DMUL(DMUL(RKI(413),YC(137)),YC(6)); // 470
    RXRAT(414) = DMUL(DMUL(RKI(414),YC(137)),YC(7)); // 471
    RXRAT(415) = DMUL(DMUL(RKI(415),YC(136)),YC(0)); // 472
    RXRAT(416) = DMUL(DMUL(RKI(416),YC(136)),YC(4)); // 473
    RXRAT(417) = DMUL(DMUL(RKI(417),YC(139)),YC(11)); // 474
    RXRAT(418) = DMUL(DMUL(RKI(418),YC(139)),YC(7)); // 475
    RXRAT(419) = DMUL(DMUL(RKI(419),YC(139)),YC(6)); // 476
    RXRAT(420) = DMUL(RKI(420),YC(31)); // 477
    RXRAT(421) = DMUL(RKI(421),YC(32)); // 478
    RXRAT(422) = DMUL(RKI(422),YC(46)); // 479
    RXRAT(423) = DMUL(RKI(423),YC(5)); // 480
    RXRAT(425) = DMUL(RKI(425),YC(7)); // 482
    RXRAT(427) = DMUL(RKI(427),YC(79)); // 484
    RXRAT(428) = DMUL(RKI(428),YC(143)); // 485
    RXRAT(429) = DMUL(DMUL(RKI(429),YC(143)),YC(145)); // 486
    RXRAT(430) = DMUL(RKI(430),YC(80)); // 487
    RXRAT(431) = DMUL(RKI(431),YC(81)); // 488
    RXRAT(432) = DMUL(DMUL(RKI(432),YC(149)),YC(4)); // 489
    RXRAT(433) = DMUL(DMUL(RKI(433),YC(151)),YC(4)); // 490
    RXRAT(434) = DMUL(DMUL(RKI(434),YC(153)),YC(4)); // 491
    RXRAT(435) = DMUL(DMUL(RKI(435),YC(155)),YC(4)); // 492
    RXRAT(436) = DMUL(DMUL(RKI(436),YC(157)),YC(4)); // 493
    RXRAT(437) = DMUL(DMUL(RKI(437),YC(159)),YC(4)); // 494
    RXRAT(438) = DMUL(DMUL(RKI(438),YC(161)),YC(4)); // 495
    RXRAT(439) = DMUL(DMUL(RKI(439),YC(150)),YC(6)); // 496
    RXRAT(440) = DMUL(DMUL(RKI(440),YC(152)),YC(6)); // 497
    RXRAT(441) = DMUL(DMUL(RKI(441),YC(154)),YC(6)); // 498
    RXRAT(442) = DMUL(DMUL(RKI(442),YC(156)),YC(6)); // 499
    RXRAT(443) = DMUL(DMUL(RKI(443),YC(158)),YC(6)); // 500
    RXRAT(444) = DMUL(DMUL(RKI(444),YC(160)),YC(6)); // 501
    RXRAT(445) = DMUL(DMUL(RKI(445),YC(23)),YC(6)); // 502
    RXRAT(446) = DMUL(DMUL(RKI(446),YC(150)),YC(7)); // 503
    RXRAT(447) = DMUL(DMUL(RKI(447),YC(152)),YC(7)); // 504
    RXRAT(448) = DMUL(DMUL(RKI(448),YC(154)),YC(7)); // 505
    RXRAT(449) = DMUL(DMUL(RKI(449),YC(156)),YC(7)); // 506
    RXRAT(450) = DMUL(DMUL(RKI(450),YC(158)),YC(7)); // 507
    RXRAT(451) = DMUL(DMUL(RKI(451),YC(160)),YC(7)); // 508
    RXRAT(452) = DMUL(DMUL(RKI(452),YC(23)),YC(7)); // 509
    RXRAT(453) = DMUL(DMUL(RKI(453),YC(150)),YC(11)); // 510
    RXRAT(454) = DMUL(DMUL(RKI(454),YC(152)),YC(11)); // 511
    RXRAT(455) = DMUL(DMUL(RKI(455),YC(154)),YC(11)); // 512
    RXRAT(456) = DMUL(DMUL(RKI(456),YC(156)),YC(11)); // 513
    RXRAT(457) = DMUL(DMUL(RKI(457),YC(158)),YC(11)); // 514
    RXRAT(458) = DMUL(DMUL(RKI(458),YC(160)),YC(11)); // 515
    RXRAT(459) = DMUL(DMUL(RKI(459),YC(23)),YC(11)); // 516
    RXRAT(460) = DMUL(RKI(460),YC(162)); // 517
    RXRAT(461) = DMUL(RKI(461),YC(163)); // 518
    RXRAT(462) = DMUL(RKI(462),YC(164)); // 519
    RXRAT(463) = DMUL(RKI(463),YC(166)); // 520
    RXRAT(464) = DMUL(RKI(464),YC(168)); // 521
    RXRAT(465) = DMUL(RKI(465),YC(169)); // 522
    RXRAT(466) = DMUL(RKI(466),YC(171)); // 523
    RXRAT(467) = DMUL(DMUL(RKI(467),YC(162)),YC(6)); // 524
    RXRAT(468) = DMUL(DMUL(RKI(468),YC(163)),YC(6)); // 525
    RXRAT(469) = DMUL(DMUL(RKI(469),YC(164)),YC(6)); // 526
    RXRAT(470) = DMUL(DMUL(RKI(470),YC(166)),YC(6)); // 527
    RXRAT(471) = DMUL(DMUL(RKI(471),YC(168)),YC(6)); // 528
    RXRAT(472) = DMUL(DMUL(RKI(472),YC(169)),YC(6)); // 529
    RXRAT(473) = DMUL(DMUL(RKI(473),YC(171)),YC(6)); // 530
    RXRAT(474) = DMUL(DMUL(RKI(474),YC(162)),YC(7)); // 531
    RXRAT(475) = DMUL(DMUL(RKI(475),YC(163)),YC(7)); // 532
    RXRAT(476) = DMUL(DMUL(RKI(476),YC(164)),YC(7)); // 533
    RXRAT(477) = DMUL(DMUL(RKI(477),YC(166)),YC(7)); // 534
    RXRAT(478) = DMUL(DMUL(RKI(478),YC(168)),YC(7)); // 535
    RXRAT(479) = DMUL(DMUL(RKI(479),YC(169)),YC(7)); // 536
    RXRAT(480) = DMUL(DMUL(RKI(480),YC(171)),YC(7)); // 537
    RXRAT(481) = DMUL(DMUL(RKI(481),YC(162)),YC(11)); // 538
    RXRAT(482) = DMUL(DMUL(RKI(482),YC(163)),YC(11)); // 539
    RXRAT(483) = DMUL(DMUL(RKI(483),YC(164)),YC(11)); // 540
    RXRAT(484) = DMUL(DMUL(RKI(484),YC(166)),YC(11)); // 541
    RXRAT(485) = DMUL(DMUL(RKI(485),YC(168)),YC(11)); // 542
    RXRAT(486) = DMUL(DMUL(RKI(486),YC(169)),YC(11)); // 543
    RXRAT(487) = DMUL(DMUL(RKI(487),YC(171)),YC(11)); // 544
    RXRAT(488) = DMUL(DMUL(RKI(488),YC(172)),YC(4)); // 545
    RXRAT(489) = DMUL(DMUL(RKI(489),YC(173)),YC(11)); // 546
    RXRAT(490) = DMUL(DMUL(RKI(490),YC(173)),YC(6)); // 547
    RXRAT(491) = DMUL(DMUL(RKI(491),YC(173)),YC(7)); // 548
    RXRAT(492) = DMUL(DMUL(RKI(492),YC(173)),YC(15)); // 549
    RXRAT(493) = DMUL(DMUL(RKI(493),YC(173)),YC(19)); // 550
    RXRAT(494) = DMUL(DMUL(RKI(494),YC(176)),YC(4)); // 551
    RXRAT(495) = DMUL(DMUL(RKI(495),YC(177)),YC(11)); // 552
    RXRAT(496) = DMUL(DMUL(RKI(496),YC(177)),YC(6)); // 553
    RXRAT(497) = DMUL(DMUL(RKI(497),YC(177)),YC(7)); // 554
    RXRAT(498) = DMUL(DMUL(RKI(498),YC(177)),YC(15)); // 555
    RXRAT(499) = DMUL(DMUL(RKI(499),YC(177)),YC(19)); // 556
    RXRAT(500) = DMUL(DMUL(RKI(500),YC(178)),YC(4)); // 557
    RXRAT(501) = DMUL(DMUL(RKI(501),YC(179)),YC(11)); // 558
    RXRAT(502) = DMUL(DMUL(RKI(502),YC(179)),YC(6)); // 559
    RXRAT(503) = DMUL(DMUL(RKI(503),YC(179)),YC(7)); // 560
    RXRAT(504) = DMUL(DMUL(RKI(504),YC(179)),YC(15)); // 561
    RXRAT(505) = DMUL(DMUL(RKI(505),YC(179)),YC(19)); // 562
    RXRAT(506) = DMUL(DMUL(RKI(506),YC(180)),YC(4)); // 563
    RXRAT(507) = DMUL(DMUL(RKI(507),YC(174)),YC(4)); // 564
    RXRAT(508) = DMUL(DMUL(RKI(508),YC(138)),YC(4)); // 565
    RXRAT(509) = DMUL(DMUL(RKI(509),YC(121)),YC(4)); // 566
    RXRAT(510) = DMUL(DMUL(RKI(510),YC(175)),YC(4)); // 567
    RXRAT(511) = DMUL(DMUL(RKI(511),YC(170)),YC(4)); // 568
    RXRAT(512) = DMUL(DMUL(RKI(512),YC(124)),YC(4)); // 569
    RXRAT(513) = DMUL(DMUL(RKI(513),YC(140)),YC(4)); // 570
    RXRAT(514) = DMUL(DMUL(RKI(514),YC(141)),YC(4)); // 571
    RXRAT(515) = DMUL(DMUL(RKI(515),YC(167)),YC(4)); // 572
    RXRAT(516) = DMUL(DMUL(RKI(516),YC(165)),YC(4)); // 573
    RXRAT(517) = DMUL(DMUL(RKI(517),YC(123)),YC(4)); // 574
    RXRAT(518) = DMUL(DMUL(RKI(518),YC(120)),YC(4)); // 575
    RXRAT(519) = DMUL(DMUL(RKI(519),YC(181)),YC(4)); // 576
    RXRAT(520) = DMUL(DMUL(RKI(520),YC(182)),YC(4)); // 577
    RXRAT(521) = DMUL(DMUL(RKI(521),YC(40)),YC(4)); // 578
    RXRAT(522) = DMUL(DMUL(RKI(522),YC(183)),YC(4)); // 579
    RXRAT(523) = DMUL(RKI(523),YC(184)); // 580
    RXRAT(524) = DMUL(RKI(524),YC(186)); // 581
    RXRAT(525) = DMUL(DMUL(RKI(525),YC(187)),YC(4)); // 582
    RXRAT(526) = DMUL(DMUL(RKI(526),YC(188)),YC(11)); // 583
    RXRAT(527) = DMUL(DMUL(RKI(527),YC(188)),YC(6)); // 584
    RXRAT(528) = DMUL(DMUL(RKI(528),YC(188)),YC(7)); // 585
    RXRAT(529) = DMUL(DMUL(RKI(529),YC(188)),YC(15)); // 586
    RXRAT(530) = DMUL(DMUL(RKI(530),YC(188)),YC(19)); // 587
    return; // 590
}
__device__ void cmaq_hrg1(CMAQ_WS, double dtc) {
    double o1d_s;
    double o3p_s;
    double r1_2;
    double r2_1;
    double p1;
    double p2;
    double p3;
    double p12;
    double l1;
    double l2;
    double l3;
    double l12;
    double l1_inv;
    double l2_inv;
    double l3_inv;
    double l12_inv;
    double t1;
    double t2;
    double t3;
    double t4;
    double t5;
    double f1;
    double f2;
    double f3;
    double a;
    double b;
    double c;
    double q;
    double xx;
    double s1;
    double s2;
    double rk1;
    double rk2;
    double rk3;
    double po3;
    o1d_s = DADD(DADD(RKI(46),RKI(47)),RKI(48)); // 91
    o3p_s = DADD(RKI(46),RKI(47)); // 95
    o3p_s = DDIV(o3p_s,o1d_s); // 98
    r1_2 = DADD(RKI(3),DMUL(RKI(60),YC(1))); // 108
    r1_2 = DMUL(r1_2,dtc); // 110
    p1 = DADD(DADD(RXRAT(4),RXRAT(6)),RXRAT(67)); // 113
    p1 = DADD(YC0(6),DMUL(p1,dtc)); // 116
    l1 = DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DMUL(RKI(55),YC(4)),DMUL(RKI(57),YC(11))),DMUL(DMUL(0.13,RKI(93)),YC(77))),DMUL(DMUL(0.065,RKI(184)),YC(52))),DMUL(DMUL(0.136,RKI(185)),YC(55))),DMUL(DMUL(0.03,RKI(187)),YC(59))),DMUL(DMUL(0.05,RKI(188)),YC(61))),DMUL(DMUL(0.002,RKI(189)),YC(65))),DMUL(DMUL(0.002,RKI(190)),YC(68))),DMUL(DMUL(0.002,RKI(191)),YC(71))),DMUL(DMUL(0.002,RKI(192)),YC(73))),DMUL(DMUL(0.237,RKI(193)),YC(84))),DMUL(DMUL(0.18,RKI(194)),YC(85))),DMUL(DMUL(0.18,RKI(196)),YC(115))),DMUL(DMUL(0.23,RKI(197)),YC(87))),DMUL(DMUL(0.23,RKI(198)),YC(88))),DMUL(DMUL(0.23,RKI(200)),YC(117))),DMUL(DMUL(0.36,RKI(201)),YC(89))),DMUL(DMUL(0.64,RKI(202)),YC(91))),DMUL(DMUL(0.032,RKI(397)),YC(132))),DMUL(DMUL(0.08,RKI(405)),YC(134))),DMUL(DMUL(0.247,RKI(419)),YC(139))),DMUL(DMUL(0.28,RKI(439)),YC(150))),DMUL(DMUL(0.28,RKI(440)),YC(152))),DMUL(DMUL(0.28,RKI(441)),YC(154))),DMUL(DMUL(0.28,RKI(442)),YC(156))),DMUL(DMUL(0.28,RKI(443)),YC(158))),DMUL(DMUL(0.28,RKI(444)),YC(160))),DMUL(DMUL(0.26,RKI(445)),YC(23))),DMUL(DMUL(0.14,RKI(467)),YC(162))),DMUL(DMUL(0.14,RKI(468)),YC(163))),DMUL(DMUL(0.14,RKI(469)),YC(164))),DMUL(DMUL(0.14,RKI(470)),YC(166))),DMUL(DMUL(0.14,RKI(471)),YC(168))),DMUL(DMUL(0.14,RKI(472)),YC(169))),DMUL(DMUL(0.12,RKI(473)),YC(171))),DMUL(DMUL(0.002,RKI(490)),YC(173))),DMUL(DMUL(0.002,RKI(496)),YC(177))),DMUL(DMUL(0.002,RKI(502)),YC(179))); // 119
    l1 = DADD(1.0,DMUL(l1,dtc)); // 158
    r2_1 = DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DMUL(RKI(54),YC(1)),DMUL(RKI(56),YC(11))),DMUL(DMUL(2.0,RKI(58)),YC(6))),DMUL(RKI(66),YC(7))),DMUL(DMUL(0.87,RKI(93)),YC(77))),DMUL(RKI(97),YC(76))),DMUL(RKI(182),YC(15))),DMUL(RKI(183),YC(17))),DMUL(DMUL(0.935,RKI(184)),YC(52))),DMUL(DMUL(0.864,RKI(185)),YC(55))),DMUL(RKI(186),YC(57))),DMUL(DMUL(0.97,RKI(187)),YC(59))),DMUL(DMUL(0.95,RKI(188)),YC(61))),DMUL(DMUL(0.998,RKI(189)),YC(65))),DMUL(DMUL(0.998,RKI(190)),YC(68))),DMUL(DMUL(0.998,RKI(191)),YC(71))),DMUL(DMUL(0.998,RKI(192)),YC(73))),DMUL(DMUL(0.763,RKI(193)),YC(84))),DMUL(DMUL(0.82,RKI(194)),YC(85))),DMUL(RKI(195),YC(114))),DMUL(DMUL(0.82,RKI(196)),YC(115))),DMUL(DMUL(0.77,RKI(197)),YC(87))),DMUL(DMUL(0.77,RKI(198)),YC(88))),DMUL(RKI(199),YC(116))),DMUL(DMUL(0.77,RKI(200)),YC(117))),DMUL(DMUL(0.64,RKI(201)),YC(89))),DMUL(DMUL(0.36,RKI(202)),YC(91))),DMUL(RKI(203),YC(19))),DMUL(RKI(204),YC(90))),DMUL(RKI(205),YC(92))),DMUL(RKI(206),YC(93))),DMUL(RKI(207),YC(94))),DMUL(RKI(208),YC(28))),DMUL(RKI(209),YC(95))),DMUL(RKI(210),YC(96))),DMUL(RKI(211),YC(97))),DMUL(RKI(212),YC(99))),DMUL(RKI(213),YC(125))),DMUL(RKI(214),YC(100))),DMUL(RKI(215),YC(111))),DMUL(RKI(216),YC(108))),DMUL(RKI(217),YC(112))),DMUL(RKI(218),YC(113))),DMUL(RKI(219),YC(118))),DMUL(RKI(220),YC(29))),DMUL(DMUL(0.968,RKI(397)),YC(132))),DMUL(DMUL(0.92,RKI(405)),YC(134))),DMUL(RKI(413),YC(137))),DMUL(DMUL(0.753,RKI(419)),YC(139))),DMUL(DMUL(0.72,RKI(439)),YC(150))),DMUL(DMUL(0.72,RKI(440)),YC(152))),DMUL(DMUL(0.72,RKI(441)),YC(154))),DMUL(DMUL(0.72,RKI(442)),YC(156))),DMUL(DMUL(0.72,RKI(443)),YC(158))),DMUL(DMUL(0.72,RKI(444)),YC(160))),DMUL(DMUL(0.74,RKI(445)),YC(23))),DMUL(DMUL(0.86,RKI(467)),YC(162))),DMUL(DMUL(0.86,RKI(468)),YC(163))),DMUL(DMUL(0.86,RKI(469)),YC(164))),DMUL(DMUL(0.86,RKI(470)),YC(166))),DMUL(DMUL(0.86,RKI(471)),YC(168))),DMUL(DMUL(0.86,RKI(472)),YC(169))),DMUL(DMUL(0.88,RKI(473)),YC(171))),DMUL(DMUL(0.998,RKI(490)),YC(173))),DMUL(DMUL(0.998,RKI(496)),YC(177))),DMUL(DMUL(0.998,RKI(502)),YC(179))),DMUL(RKI(527),YC(188))); // 172
    r2_1 = DMUL(r2_1,dtc); // 239
    p2 = DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(RXRAT(5),RXRAT(7)),DMUL(0.8,RXRAT(8))),RXRAT(35)),RXRAT(36)),RXRAT(38)),RXRAT(39)),RXRAT(59)),RXRAT(64)),DMUL(0.7,RXRAT(65))),RXRAT(66)),DMUL(2.0,RXRAT(68))),RXRAT(70)),RXRAT(73)),RXRAT(74)),DMUL(0.4,RXRAT(90))),DMUL(0.3,RXRAT(97))),DMUL(0.65,RXRAT(98))),RXRAT(99)),RXRAT(139)),RXRAT(140)),DMUL(0.67,RXRAT(141))),DMUL(0.67,RXRAT(149))),DMUL(0.67,RXRAT(162))),DMUL(0.68,RXRAT(166))),RXRAT(173)),RXRAT(177)),RXRAT(179)),RXRAT(181)),DMUL(0.6955,RXRAT(195))),DMUL(0.36,RXRAT(199))),RXRAT(218)),RXRAT(219)),DMUL(0.539,RXRAT(237))),DMUL(0.23,RXRAT(241))),DMUL(0.659,RXRAT(276))),DMUL(0.75,RXRAT(277))),DMUL(0.31,RXRAT(280))),DMUL(0.75,RXRAT(281))),RXRAT(288)),DMUL(0.5,RXRAT(297))),DMUL(0.7,RXRAT(298))),DMUL(0.825,RXRAT(313))),DMUL(0.5,RXRAT(314))),DMUL(0.46,RXRAT(317))),DMUL(0.5,RXRAT(318))),RXRAT(325)),RXRAT(334)),DMUL(0.7,RXRAT(335))),RXRAT(338)),RXRAT(339)),RXRAT(340)),RXRAT(341)),RXRAT(342)),RXRAT(343)),RXRAT(344)),RXRAT(345)),RXRAT(346)),RXRAT(347)),RXRAT(348)),RXRAT(349)),RXRAT(350)),RXRAT(351)),DMUL(1.825,RXRAT(352))),DMUL(1.46,RXRAT(353))),RXRAT(354)),RXRAT(355)),RXRAT(356)),RXRAT(357)),RXRAT(358)),RXRAT(359)),RXRAT(360)),RXRAT(361)),RXRAT(362)),RXRAT(363)),RXRAT(364)),RXRAT(365)),RXRAT(366)),RXRAT(367)),RXRAT(368)),DMUL(2.0,RXRAT(369))),DMUL(2.0,RXRAT(370))),DMUL(0.5,RXRAT(372))),RXRAT(373)),RXRAT(374)),DMUL(0.48,RXRAT(383))),DMUL(0.48,RXRAT(384))),DMUL(0.48,RXRAT(385))),DMUL(0.48,RXRAT(386))),DMUL(0.48,RXRAT(387))),DMUL(0.48,RXRAT(388))),DMUL(0.68,RXRAT(394))),RXRAT(398)),RXRAT(409)),RXRAT(413)),DMUL(2.0,RXRAT(414))),RXRAT(446)),RXRAT(447)),RXRAT(448)),RXRAT(449)),RXRAT(450)),RXRAT(451)),RXRAT(452)),RXRAT(474)),RXRAT(475)),RXRAT(476)),RXRAT(477)),RXRAT(478)),RXRAT(479)),RXRAT(480)),RXRAT(491)),RXRAT(497)),RXRAT(503)),RXRAT(528)); // 242
    p2 = DADD(YC0(5),DMUL(p2,dtc)); // 356
    l2 = DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DMUL(RKI(43),YC(0)),DMUL(RKI(61),YC(1))),DMUL(RKI(62),YC(4))),DMUL(RKI(69),YC(7))),DMUL(RKI(72),YC(11))),DMUL(RKI(176),YC(19))),DMUL(RKI(178),YC(90))),DMUL(RKI(180),YC(28))),DMUL(RKI(221),YC(126))),DMUL(RKI(222),YC(36))),DMUL(RKI(223),YC(102))),RKI(423)); // 359
    l2 = DADD(1.0,DMUL(l2,dtc)); // 371
    p3 = YC0(0); // 379
    l3 = DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(RKI(0),RKI(1)),DMUL(RKI(40),YC(4))),DMUL(RKI(41),YC(11))),DMUL(RKI(43),YC(5))),DMUL(RKI(45),YC(1))),DMUL(RKI(89),YC(74))),DMUL(RKI(143),YC(56))),DMUL(RKI(144),YC(58))),DMUL(RKI(145),YC(60))),DMUL(RKI(146),YC(83))),DMUL(RKI(147),YC(86))),DMUL(RKI(148),YC(24))),DMUL(RKI(149),YC(44))),DMUL(RKI(150),YC(27))),DMUL(RKI(151),YC(30))),DMUL(RKI(152),YC(20))),DMUL(RKI(153),YC(33))),DMUL(RKI(154),YC(34))),DMUL(RKI(155),YC(98))),DMUL(RKI(156),YC(102))),DMUL(RKI(393),YC(130))),DMUL(RKI(402),YC(131))),DMUL(RKI(408),YC(133))),DMUL(RKI(415),YC(136))),RKI(426)); // 382
    l3 = DADD(1.0,DMUL(l3,dtc)); // 408
    p12 = DADD(DADD(RXRAT(0),DMUL(o3p_s,RXRAT(1))),RXRAT(5)); // 416
    p12 = DADD(YC0(1),DMUL(p12,dtc)); // 419
    l12 = DADD(DADD(DADD(DADD(RKI(44),DMUL(RKI(45),YC(0))),DMUL(RKI(54),YC(6))),DMUL(RKI(60),YC(5))),DMUL(RKI(61),YC(5))); // 422
    l12 = DADD(1.0,DMUL(l12,dtc)); // 427
    l1_inv = DDIV(1.0,l1); // 434
    l2_inv = DDIV(1.0,l2); // 435
    l3_inv = DDIV(1.0,l3); // 436
    l12_inv = DDIV(1.0,l12); // 437
    rk1 = DMUL(RKI(3),dtc); // 440
    rk2 = DMUL(RKI(44),dtc); // 441
    rk3 = DMUL(RKI(42),dtc); // 442
    t1 = DMUL(rk1,l2_inv); // 445
    t2 = DMUL(r1_2,l2_inv); // 446
    t3 = DMUL(r2_1,l1_inv); // 447
    t4 = DMUL(rk2,l12_inv); // 448
    t5 = DSUB(DMUL(t3,p1),DMUL(t2,p2)); // 449
    f1 = DADD(DADD(1.0,t2),t3); // 451
    f2 = DMUL(t1,t4); // 452
    f3 = DADD(DMUL(l3,l1),DMUL(rk3,p1)); // 453
    po3 = DADD(p3,DMUL(p12,t4)); // 456
    a = DMUL(rk3,DSUB(f1,f2)); // 458
    b = DADD(DMUL(f1,f3),DMUL(rk3,DADD(DADD(DMUL(f2,DSUB(p2,p1)),po3),t5))); // 460
    c = DADD(DMUL(DMUL(rk3,p1),DADD(po3,DMUL(p2,f2))),DMUL(f3,t5)); // 462
    q = (-DMUL(0.5,DADD(b,DMUL(copysign(fabs(1.0),b),__dsqrt_rn(DSUB(DMUL(b,b),DMUL(DMUL(4.0,a),c))))))); // 464
    xx = f2cu_maxd(DDIV(q,a),DDIV(c,q)); // 466
    YCP(6) = f2cu_maxd(0.0,DMUL(DADD(p1,xx),l1_inv)); // 477
    YCP(5) = f2cu_maxd(0.0,DMUL(DSUB(p2,xx),l2_inv)); // 479
    s1 = DADD(p12,DMUL(rk1,YCP(5))); // 481
    s2 = DMUL(t4,s1); // 483
    YCP(0) = DDIV(DADD(p3,s2),DADD(l3,DMUL(rk3,YCP(6)))); // 485
    YCP(1) = DMUL(s1,l12_inv); // 487
    YCP(2) = DDIV(DADD(YC0(2),DMUL(DMUL(RKI(1),YCP(0)),dtc)),DADD(1.0,DMUL(o1d_s,dtc))); // 489
    return; // 492
}
__device__ void cmaq_hrg2(CMAQ_WS, double dtc) {
    double o1d_s;
    double oh_s;
    double ho2_s;
    double xoh_s;
    double r4_19;
    double r19_4;
    double r4_5;
    double r5_4;
    double r5_21;
    double r21_5;
    double p4;
    double p5;
    double p19;
    double p21;
    double l4;
    double l5;
    double l19;
    double l21;
    double a;
    double b;
    double c;
    double q;
    double t1;
    double t2;
    double t3;
    double l21_inv;
    o1d_s = DADD(DADD(RKI(46),RKI(47)),RKI(48)); // 81
    oh_s = DMUL(2.0,RKI(48)); // 85
    oh_s = DDIV(oh_s,o1d_s); // 87
    r4_5 = DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DMUL(RKI(41),YC(0)),DMUL(RKI(56),YC(6))),DMUL(DMUL(0.7,RKI(65)),YC(7))),DMUL(DMUL(0.5,RKI(92)),YC(77))),DMUL(DMUL(0.45,RKI(96)),YC(76))),DMUL(DMUL(0.238,RKI(235)),YC(84))),DMUL(DMUL(0.6195,RKI(237)),YC(114))),DMUL(DMUL(0.1,RKI(239)),YC(87))),DMUL(DMUL(0.5,RKI(241)),YC(116))),DMUL(DMUL(0.25,RKI(243)),YC(89))),DMUL(DMUL(0.1,RKI(244)),YC(91))),DMUL(DMUL(0.44,RKI(245)),YC(19))),DMUL(DMUL(0.44,RKI(246)),YC(90))),DMUL(DMUL(0.15,RKI(247)),YC(92))),DMUL(DMUL(0.4,RKI(406)),YC(134))); // 91
    r4_5 = DMUL(r4_5,dtc); // 107
    r4_19 = RKI(6); // 110
    r4_19 = DMUL(r4_19,dtc); // 112
    p4 = DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DMUL(2.0,RXRAT(2)),RXRAT(7)),DMUL(0.2,RXRAT(8))),DMUL(0.34,RXRAT(21))),RXRAT(30)),RXRAT(31)),RXRAT(32)),RXRAT(33)),RXRAT(34)),DMUL(oh_s,RXRAT(1))),DMUL(0.25,RXRAT(89))),RXRAT(95)),DMUL(0.08,RXRAT(143))),DMUL(0.22,RXRAT(144))),DMUL(0.46,RXRAT(145))),DMUL(0.6055,RXRAT(146))),DMUL(0.66,RXRAT(147))),DMUL(0.09,RXRAT(148))),DMUL(0.19,RXRAT(150))),DMUL(0.16,RXRAT(151))),DMUL(0.1,RXRAT(152))),DMUL(0.05,RXRAT(153))),DMUL(0.05,RXRAT(154))),DMUL(0.05,RXRAT(155))),DMUL(0.82,RXRAT(194))),DMUL(0.82,RXRAT(196))),DMUL(0.77,RXRAT(198))),DMUL(0.77,RXRAT(200))),DMUL(0.5,RXRAT(312))),DMUL(0.5,RXRAT(316))),DMUL(0.48,RXRAT(377))),DMUL(0.48,RXRAT(378))),DMUL(0.48,RXRAT(379))),DMUL(0.48,RXRAT(380))),DMUL(0.48,RXRAT(381))),DMUL(0.48,RXRAT(382))),DMUL(0.28,RXRAT(393))),DMUL(0.204,RXRAT(395))),DMUL(0.08,RXRAT(402))),DMUL(0.02,RXRAT(408))); // 115
    p4 = DADD(YC0(4),DMUL(p4,dtc)); // 156
    r5_4 = DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DMUL(RKI(40),YC(0)),RKI(49)),DMUL(RKI(53),YC(3))),DMUL(RKI(64),YC(7))),DMUL(RKI(75),YC(47))),DMUL(RKI(76),YC(13))),DMUL(DMUL(0.35,RKI(84)),YC(62))),DMUL(DMUL(0.53,RKI(85)),YC(64))),DMUL(DMUL(0.18,RKI(86)),YC(67))),DMUL(DMUL(0.17,RKI(87)),YC(70))),DMUL(DMUL(0.18,RKI(88)),YC(72))),DMUL(DMUL(0.3,RKI(99)),YC(81))),DMUL(RKI(106),YC(12))),DMUL(RKI(112),YC(26))),DMUL(RKI(116),YC(31))),DMUL(DMUL(0.52,RKI(118)),YC(33))),DMUL(DMUL(0.52,RKI(119)),YC(34))),DMUL(DMUL(0.56,RKI(120)),YC(98))),DMUL(DMUL(0.619,RKI(122)),YC(66))),DMUL(DMUL(0.584,RKI(123)),YC(69))),DMUL(RKI(125),YC(103))),DMUL(RKI(126),YC(104))),DMUL(RKI(127),YC(82))),DMUL(RKI(128),YC(105))),DMUL(RKI(134),YC(63))),DMUL(DMUL(0.333,RKI(396)),YC(131))),DMUL(DMUL(0.49,RKI(404)),YC(133))),DMUL(DMUL(0.66,RKI(407)),YC(122))),DMUL(RKI(410),YC(135))),DMUL(DMUL(0.16,RKI(488)),YC(172))),DMUL(DMUL(0.16,RKI(494)),YC(176))),DMUL(DMUL(0.16,RKI(500)),YC(178))); // 159
    r5_4 = DMUL(r5_4,dtc); // 192
    r5_21 = DADD(DMUL(0.8,RKI(8)),RKI(73)); // 195
    r5_21 = DMUL(r5_21,dtc); // 198
    p5 = DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DMUL(2.0,RXRAT(10)),RXRAT(11)),RXRAT(12)),DMUL(1.22,RXRAT(15))),RXRAT(16)),RXRAT(17)),RXRAT(20)),DMUL(0.66,RXRAT(21))),DMUL(2.0,RXRAT(25))),RXRAT(26)),DMUL(1.5,RXRAT(27))),DMUL(1.5,RXRAT(28))),RXRAT(29)),RXRAT(30)),RXRAT(31)),RXRAT(32)),RXRAT(33)),RXRAT(35)),DMUL(0.25,RXRAT(89))),DMUL(0.88,RXRAT(93))),DMUL(0.34,RXRAT(95))),DMUL(0.15,RXRAT(143))),DMUL(0.32,RXRAT(144))),DMUL(0.07,RXRAT(145))),DMUL(0.1105,RXRAT(146))),DMUL(0.14,RXRAT(150))),DMUL(0.11,RXRAT(151))),DMUL(0.072,RXRAT(152))),RXRAT(153)),RXRAT(154)),RXRAT(155)),RXRAT(163)),RXRAT(167)),RXRAT(168)),RXRAT(182)),RXRAT(183)),DMUL(0.66,RXRAT(184))),DMUL(0.2,RXRAT(185))),RXRAT(186)),DMUL(0.78,RXRAT(187))),DMUL(0.83,RXRAT(188))),DMUL(0.998,RXRAT(189))),DMUL(0.998,RXRAT(190))),DMUL(0.998,RXRAT(191))),DMUL(0.998,RXRAT(192))),DMUL(0.763,RXRAT(193))),DMUL(0.1645,RXRAT(195))),DMUL(0.77,RXRAT(197))),DMUL(0.5,RXRAT(199))),DMUL(0.36,RXRAT(202))),DMUL(0.67,RXRAT(206))),DMUL(0.77,RXRAT(207))),DMUL(0.5,RXRAT(209))),DMUL(0.3,RXRAT(210))),RXRAT(211)),RXRAT(214)),RXRAT(216)),RXRAT(217)),DMUL(0.74,RXRAT(262))),RXRAT(263)),DMUL(0.894,RXRAT(264))),DMUL(0.842,RXRAT(265))),RXRAT(266)),RXRAT(267)),RXRAT(268)),DMUL(1.37,RXRAT(269))),DMUL(1.2846,RXRAT(270))),DMUL(1.3218,RXRAT(271))),DMUL(1.2846,RXRAT(272))),RXRAT(273)),DMUL(1.279,RXRAT(274))),RXRAT(275)),DMUL(0.918,RXRAT(276))),DMUL(0.75,RXRAT(277))),RXRAT(278)),RXRAT(279)),DMUL(1.01,RXRAT(280))),DMUL(0.75,RXRAT(281))),DMUL(0.9,RXRAT(282))),DMUL(0.9,RXRAT(283))),DMUL(0.5,RXRAT(284))),DMUL(0.834,RXRAT(285))),RXRAT(286)),DMUL(0.5,RXRAT(287))),RXRAT(288)),RXRAT(289)),RXRAT(290)),RXRAT(291)),RXRAT(292)),DMUL(2.0,RXRAT(293))),RXRAT(294)),RXRAT(295)),DMUL(2.0,RXRAT(296))),DMUL(0.5,RXRAT(297))),RXRAT(298)),RXRAT(299)),DMUL(0.5,RXRAT(300))),DMUL(0.394,RXRAT(301))),DMUL(0.342,RXRAT(302))),DMUL(0.5,RXRAT(303))),DMUL(0.5,RXRAT(304))),DMUL(0.5,RXRAT(305))),RXRAT(306)),DMUL(0.9146,RXRAT(307))),DMUL(0.9518,RXRAT(308))),DMUL(0.9146,RXRAT(309))),DMUL(0.5,RXRAT(310))),RXRAT(311)),DMUL(0.175,RXRAT(313))),RXRAT(315)),DMUL(0.54,RXRAT(317))),DMUL(0.33,RXRAT(322))),DMUL(0.5,RXRAT(323))),DMUL(0.5,RXRAT(325))),DMUL(0.5,RXRAT(326))),DMUL(0.5,RXRAT(327))),DMUL(2.0,RXRAT(330))),RXRAT(331)),RXRAT(333)),RXRAT(335)),RXRAT(338)),RXRAT(339)),DMUL(0.254,RXRAT(340))),DMUL(0.488,RXRAT(341))),RXRAT(342)),DMUL(0.79,RXRAT(343))),DMUL(0.86,RXRAT(344))),RXRAT(345)),DMUL(0.9146,RXRAT(346))),DMUL(0.9518,RXRAT(347))),DMUL(0.9146,RXRAT(348))),RXRAT(349)),RXRAT(350)),RXRAT(351)),DMUL(0.175,RXRAT(352))),DMUL(0.54,RXRAT(353))),DMUL(0.67,RXRAT(357))),RXRAT(358)),RXRAT(360)),DMUL(0.3,RXRAT(361))),RXRAT(362)),RXRAT(365)),RXRAT(367)),RXRAT(368)),RXRAT(371)),DMUL(0.5,RXRAT(372))),DMUL(0.48,RXRAT(377))),DMUL(0.48,RXRAT(378))),DMUL(0.48,RXRAT(379))),DMUL(0.48,RXRAT(380))),DMUL(0.48,RXRAT(381))),DMUL(0.48,RXRAT(382))),DMUL(0.48,RXRAT(383))),DMUL(0.48,RXRAT(384))),DMUL(0.48,RXRAT(385))),DMUL(0.48,RXRAT(386))),DMUL(0.48,RXRAT(387))),DMUL(0.48,RXRAT(388))),DMUL(0.56,RXRAT(393))),DMUL(0.477,RXRAT(395))),DMUL(0.968,RXRAT(397))),RXRAT(398)),DMUL(0.87,RXRAT(400))),DMUL(0.8,RXRAT(401))),DMUL(0.42,RXRAT(402))),DMUL(0.75,RXRAT(405))),RXRAT(460)),RXRAT(461)),RXRAT(462)),RXRAT(463)),RXRAT(464)),RXRAT(465)),RXRAT(466)),DMUL(0.86,RXRAT(467))),DMUL(0.86,RXRAT(468))),DMUL(0.86,RXRAT(469))),DMUL(0.86,RXRAT(470))),DMUL(0.86,RXRAT(471))),DMUL(0.86,RXRAT(472))),DMUL(0.88,RXRAT(473))),RXRAT(474)),RXRAT(475)),RXRAT(476)),RXRAT(477)),RXRAT(478)),RXRAT(479)),RXRAT(480)),DMUL(0.998,RXRAT(490))),DMUL(0.9405,RXRAT(491))),DMUL(1.3105,RXRAT(492))),DMUL(0.9405,RXRAT(493))),DMUL(0.998,RXRAT(496))),DMUL(0.9405,RXRAT(497))),DMUL(1.3105,RXRAT(498))),DMUL(0.9405,RXRAT(499))),DMUL(0.998,RXRAT(502))),DMUL(0.9405,RXRAT(503))),DMUL(1.3105,RXRAT(504))),DMUL(0.9405,RXRAT(505))),RXRAT(527)),RXRAT(528)),DMUL(1.37,RXRAT(529))),RXRAT(530)); // 201
    p5 = DADD(YC0(11),DMUL(p5,dtc)); // 405
    r19_4 = DMUL(DMUL(RKI(55),YC(6)),dtc); // 409
    p19 = DMUL(0.5,RXRAT(423)); // 412
    p19 = DADD(YC0(8),DMUL(p19,dtc)); // 414
    r21_5 = DMUL(DMUL(RKI(72),YCP(5)),dtc); // 418
    p21 = YC0(10); // 421
    l4 = DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DMUL(RKI(50),YC(11)),DMUL(RKI(59),YC(8))),DMUL(RKI(62),YC(5))),DMUL(RKI(63),YC(9))),DMUL(RKI(74),YC(10))),RKI(77)),DMUL(RKI(78),YC(50))),DMUL(RKI(79),YC(51))),DMUL(RKI(80),YC(54))),DMUL(RKI(81),YC(56))),DMUL(RKI(82),YC(58))),DMUL(RKI(83),YC(60))),DMUL(DMUL(0.47,RKI(85)),YC(64))),DMUL(DMUL(0.82,RKI(86)),YC(67))),DMUL(DMUL(0.83,RKI(87)),YC(70))),DMUL(DMUL(0.82,RKI(88)),YC(72))),DMUL(RKI(91),YC(74))),DMUL(RKI(94),YC(78))),DMUL(DMUL(0.7,RKI(99)),YC(81))),DMUL(RKI(101),YC(80))),DMUL(RKI(102),YC(83))),DMUL(RKI(103),YC(86))),DMUL(RKI(104),YC(22))),DMUL(RKI(105),YC(24))),DMUL(RKI(107),YC(14))),DMUL(RKI(108),YC(16))),DMUL(RKI(109),YC(18))),DMUL(RKI(110),YC(25))),DMUL(RKI(111),YC(21))),DMUL(RKI(113),YC(27))),DMUL(RKI(114),YC(30))),DMUL(RKI(115),YC(20))),DMUL(RKI(117),YC(32))),DMUL(DMUL(0.48,RKI(118)),YC(33))),DMUL(DMUL(0.48,RKI(119)),YC(34))),DMUL(DMUL(0.44,RKI(120)),YC(98))),DMUL(RKI(121),YC(35))),DMUL(DMUL(0.381,RKI(122)),YC(66))),DMUL(DMUL(0.416,RKI(123)),YC(69))),DMUL(RKI(124),YC(101))),DMUL(DMUL(0.65,RKI(129)),YC(37))),DMUL(DMUL(0.99,RKI(130)),YC(38))),DMUL(DMUL(0.99,RKI(131)),YC(39))),DMUL(DMUL(0.99,RKI(132)),YC(40))),DMUL(RKI(133),YC(106))),DMUL(RKI(135),YC(107))),DMUL(DMUL(0.65,RKI(136)),YC(41))),DMUL(RKI(137),YC(43))),DMUL(RKI(138),YC(109))),DMUL(RKI(139),YC(110))),DMUL(RKI(140),YC(42))),DMUL(RKI(141),YC(44))),DMUL(RKI(142),YC(45))),DMUL(RKI(390),YC(128))),DMUL(RKI(391),YC(129))),DMUL(RKI(392),YC(130))),DMUL(DMUL(0.667,RKI(396)),YC(131))),DMUL(DMUL(0.51,RKI(404)),YC(133))),DMUL(DMUL(0.34,RKI(407)),YC(122))),DMUL(RKI(416),YC(136))),DMUL(RKI(432),YC(149))),DMUL(RKI(433),YC(151))),DMUL(RKI(434),YC(153))),DMUL(RKI(435),YC(155))),DMUL(RKI(436),YC(157))),DMUL(RKI(437),YC(159))),DMUL(RKI(438),YC(161))),DMUL(DMUL(0.84,RKI(488)),YC(172))),DMUL(DMUL(0.84,RKI(494)),YC(176))),DMUL(DMUL(0.84,RKI(500)),YC(178))),DMUL(RKI(522),YC(183))),DMUL(RKI(525),YC(187))); // 424
    l4 = DADD(DADD(DADD(1.0,DMUL(l4,dtc)),r5_4),r19_4); // 497
    l5 = DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DMUL(RKI(50),YC(4)),DMUL(RKI(57),YC(6))),DMUL(DMUL(0.3,RKI(65)),YC(7))),DMUL(DMUL(0.43,RKI(92)),YC(77))),DMUL(DMUL(0.55,RKI(96)),YC(76))),DMUL(RKI(224),YC(15))),DMUL(RKI(225),YC(17))),DMUL(RKI(226),YC(52))),DMUL(RKI(227),YC(55))),DMUL(RKI(228),YC(57))),DMUL(RKI(229),YC(59))),DMUL(RKI(230),YC(61))),DMUL(RKI(231),YC(65))),DMUL(RKI(232),YC(68))),DMUL(RKI(233),YC(71))),DMUL(RKI(234),YC(73))),DMUL(DMUL(0.4395,RKI(235)),YC(84))),DMUL(RKI(236),YC(85))),DMUL(DMUL(0.3805,RKI(237)),YC(114))),DMUL(RKI(238),YC(115))),DMUL(DMUL(0.8,RKI(239)),YC(87))),DMUL(RKI(240),YC(88))),DMUL(DMUL(0.23,RKI(241)),YC(116))),DMUL(RKI(242),YC(117))),DMUL(DMUL(0.75,RKI(243)),YC(89))),DMUL(DMUL(0.8,RKI(244)),YC(91))),DMUL(DMUL(0.56,RKI(245)),YC(19))),DMUL(DMUL(0.56,RKI(246)),YC(90))),DMUL(DMUL(0.85,RKI(247)),YC(92))),DMUL(RKI(248),YC(93))),DMUL(RKI(249),YC(94))),DMUL(RKI(250),YC(28))),DMUL(RKI(251),YC(95))),DMUL(RKI(252),YC(96))),DMUL(RKI(253),YC(97))),DMUL(RKI(254),YC(100))),DMUL(RKI(255),YC(36))),DMUL(RKI(256),YC(111))),DMUL(RKI(257),YC(108))),DMUL(RKI(258),YC(112))),DMUL(RKI(259),YC(113))),DMUL(RKI(260),YC(118))),DMUL(RKI(261),YC(29))),DMUL(RKI(399),YC(132))),DMUL(DMUL(0.28,RKI(406)),YC(134))),DMUL(RKI(412),YC(137))),DMUL(RKI(417),YC(139))),RKI(424)),DMUL(RKI(453),YC(150))),DMUL(RKI(454),YC(152))),DMUL(RKI(455),YC(154))),DMUL(RKI(456),YC(156))),DMUL(RKI(457),YC(158))),DMUL(RKI(458),YC(160))),DMUL(RKI(459),YC(23))),DMUL(RKI(481),YC(162))),DMUL(RKI(482),YC(163))),DMUL(RKI(483),YC(164))),DMUL(RKI(484),YC(166))),DMUL(RKI(485),YC(168))),DMUL(RKI(486),YC(169))),DMUL(RKI(487),YC(171))),DMUL(RKI(489),YC(173))),DMUL(RKI(495),YC(177))),DMUL(RKI(501),YC(179))),DMUL(RKI(526),YC(188))); // 500
    l5 = DADD(DADD(DADD(1.0,DMUL(l5,dtc)),r4_5),r21_5); // 567
    l19 = DMUL(RKI(59),YC(4)); // 570
    l19 = DADD(DADD(1.0,DMUL(l19,dtc)),r4_19); // 572
    l21 = DADD(DMUL(0.2,RKI(8)),DMUL(RKI(74),YC(4))); // 575
    l21 = DADD(DADD(1.0,DMUL(l21,dtc)),r5_21); // 578
    l21_inv = DDIV(1.0,l21); // 585
    t1 = DDIV(1.0,DSUB(DMUL(l4,l19),DMUL(r4_19,r19_4))); // 586
    t2 = DMUL(r5_4,t1); // 587
    t3 = DMUL(r5_21,l21_inv); // 588
    a = DMUL(DMUL(2.0,DADD(RKI(51),RKI(52))),dtc); // 591
    b = DSUB(DSUB(l5,DMUL(t3,r21_5)),DMUL(DMUL(t2,r4_5),l19)); // 593
    c = DADD(DADD(p5,DMUL(t3,p21)),DMUL(t2,DADD(DMUL(p4,l19),DMUL(p19,r4_19)))); // 595
    q = (-DMUL(0.5,DADD(b,DMUL(copysign(fabs(1.0),b),__dsqrt_rn(DADD(DMUL(b,b),DMUL(DMUL(4.0,a),c))))))); // 597
    YCP(11) = f2cu_maxd(DDIV(q,a),(-DDIV(c,q))); // 599
    YCP(4) = DMUL(DADD(DMUL(DADD(p4,DMUL(r4_5,YCP(11))),l19),DMUL(r4_19,p19)),t1); // 602
    YCP(10) = DMUL(DADD(p21,DMUL(r21_5,YCP(11))),l21_inv); // 604
    YCP(8) = DDIV(DADD(p19,DMUL(r19_4,YCP(4))),l19); // 606
    return; // 608
}
__device__ void cmaq_hrg3(CMAQ_WS, double dtc) {
    double a;
    double b;
    double c;
    double q;
    double cmn;
    double l8;
    double l9;
    double p8;
    double k8_8;
    double r8_9;
    double r9_8;
    p8 = DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(RXRAT(13),DMUL(0.784,RXRAT(15))),DMUL(0.9,RXRAT(18))),DMUL(0.5,RXRAT(19))),RXRAT(20)),DMUL(0.67,RXRAT(21))),RXRAT(26)),DMUL(0.25,RXRAT(27))),DMUL(0.25,RXRAT(28))),DMUL(0.018,RXRAT(89))),DMUL(0.11,RXRAT(95))),RXRAT(107)),DMUL(0.313,RXRAT(115))),RXRAT(117)),DMUL(0.65,RXRAT(136))),DMUL(0.09,RXRAT(145))),DMUL(0.33,RXRAT(147))),DMUL(0.1,RXRAT(150))),DMUL(0.28,RXRAT(151))),DMUL(0.002,RXRAT(152))),RXRAT(164)),RXRAT(169)),RXRAT(205)),DMUL(0.23,RXRAT(207))),DMUL(0.35,RXRAT(208))),DMUL(0.7,RXRAT(210))),DMUL(0.15,RXRAT(247))),DMUL(0.5,RXRAT(284))),DMUL(0.269,RXRAT(287))),DMUL(1.16,RXRAT(289))),DMUL(0.16,RXRAT(326))),RXRAT(356)),DMUL(0.538,RXRAT(359))),DMUL(0.7,RXRAT(361))),DMUL(0.354,RXRAT(395))); // 69
    l8 = DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DMUL(RKI(176),YC(5)),DMUL(RKI(203),YC(6))),DMUL(RKI(245),YC(11))),DMUL(RKI(282),YC(15))),DMUL(RKI(300),YC(17))),DMUL(RKI(301),YC(52))),DMUL(RKI(302),YC(55))),DMUL(RKI(303),YC(57))),DMUL(RKI(304),YC(59))),DMUL(RKI(305),YC(61))),DMUL(RKI(306),YC(65))),DMUL(RKI(307),YC(68))),DMUL(RKI(308),YC(71))),DMUL(RKI(309),YC(73))),DMUL(RKI(310),YC(77))),DMUL(RKI(311),YC(84))),DMUL(RKI(312),YC(85))),DMUL(RKI(313),YC(114))),DMUL(RKI(314),YC(115))),DMUL(RKI(315),YC(87))),DMUL(RKI(316),YC(88))),DMUL(RKI(317),YC(116))),DMUL(RKI(318),YC(117))),DMUL(RKI(320),YC(90))),DMUL(DMUL(0.5,RKI(321)),YC(92))),DMUL(RKI(322),YC(93))),DMUL(RKI(323),YC(94))),DMUL(DMUL(0.731,RKI(324)),YC(28))),DMUL(RKI(325),YC(95))),DMUL(RKI(327),YC(97))),DMUL(RKI(328),YC(99))),DMUL(RKI(329),YC(125))),DMUL(RKI(330),YC(100))),DMUL(RKI(331),YC(111))),DMUL(RKI(332),YC(108))),DMUL(RKI(333),YC(112))),DMUL(RKI(334),YC(113))),DMUL(RKI(335),YC(118))),DMUL(RKI(336),YC(29))),DMUL(RKI(354),YC(7))),DMUL(RKI(401),YC(132))),DMUL(RKI(493),YC(173))),DMUL(RKI(499),YC(177))),DMUL(RKI(505),YC(179))),DMUL(RKI(530),YC(188))); // 106
    l9 = DADD(DADD(DADD(RKI(36),RKI(37)),DMUL(RKI(137),YC(4))),RKI(177)); // 153
    k8_8 = DMUL(RKI(319),dtc); // 159
    r8_9 = DMUL(DADD(RKI(36),RKI(177)),dtc); // 161
    r9_8 = DMUL(DMUL(RKI(176),YC(5)),dtc); // 164
    cmn = DADD(((double)(1.0f)),DMUL(l9,dtc)); // 167
    a = DMUL(DMUL(2.0,k8_8),cmn); // 168
    b = DSUB(DMUL(cmn,DADD(1.0,DMUL(l8,dtc))),DMUL(r8_9,r9_8)); // 169
    c = DADD(DMUL(cmn,DADD(YC0(19),DMUL(p8,dtc))),DMUL(r8_9,YC0(43))); // 170
    q = (-DMUL(0.5,DADD(b,DMUL(copysign(fabs(1.0),b),__dsqrt_rn(DADD(DMUL(b,b),DMUL(DMUL(4.0,a),c))))))); // 172
    YCP(19) = f2cu_maxd(DDIV(q,a),(-DDIV(c,q))); // 174
    YCP(43) = DDIV(DADD(YC0(43),DMUL(r9_8,YCP(19))),cmn); // 176
    return; // 178
}
__device__ void cmaq_hrg4(CMAQ_WS, double dtc) {
    double a;
    double b;
    double c;
    double q;
    double cmn;
    double l15;
    double l16;
    double p15;
    double k15_15;
    double r15_16;
    double r16_15;
    p15 = DADD(DADD(DADD(DADD(DADD(DADD(DADD(DMUL(DMUL(0.2,RKI(8)),YC(10)),DMUL(RKI(37),YC(43))),DMUL(DMUL(RKI(43),YCP(0)),YCP(5))),DMUL(DMUL(RKI(61),YCP(5)),YCP(1))),DMUL(DMUL(RKI(63),YC(9)),YCP(4))),DMUL(DMUL(RKI(137),YC(43)),YCP(4))),DMUL(DMUL(RKI(138),YC(109)),YCP(4))),DMUL(DMUL(RKI(142),YC(45)),YCP(4))); // 71
    l15 = DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(RKI(4),RKI(5)),DMUL(RKI(64),YCP(4))),DMUL(RKI(65),YCP(11))),DMUL(RKI(66),YCP(6))),DMUL(RKI(67),YCP(5))),DMUL(RKI(69),YCP(5))),DMUL(RKI(90),YC(74))),DMUL(RKI(157),YC(56))),DMUL(RKI(158),YC(58))),DMUL(RKI(159),YC(60))),DMUL(RKI(160),YC(83))),DMUL(RKI(161),YC(86))),DMUL(RKI(162),YC(44))),DMUL(RKI(163),YC(12))),DMUL(RKI(164),YC(14))),DMUL(RKI(165),YC(16))),DMUL(RKI(166),YC(27))),DMUL(RKI(167),YC(20))),DMUL(RKI(168),YC(31))),DMUL(RKI(169),YC(32))),DMUL(RKI(170),YC(66))),DMUL(RKI(171),YC(69))),DMUL(RKI(172),YC(101))),DMUL(RKI(173),YC(110))),DMUL(RKI(338),YC(15))),DMUL(RKI(339),YC(17))),DMUL(RKI(340),YC(52))),DMUL(RKI(341),YC(55))),DMUL(RKI(342),YC(57))),DMUL(RKI(343),YC(59))),DMUL(RKI(344),YC(61))),DMUL(RKI(345),YC(65))),DMUL(RKI(346),YC(68))),DMUL(RKI(347),YC(71))),DMUL(RKI(348),YC(73))),DMUL(RKI(349),YC(77))),DMUL(RKI(350),YC(84))),DMUL(RKI(351),YC(87))),DMUL(RKI(352),YC(114))),DMUL(RKI(353),YC(116))),DMUL(RKI(354),YC(19))),DMUL(RKI(355),YC(90))),DMUL(RKI(356),YC(92))),DMUL(RKI(357),YC(93))),DMUL(RKI(358),YC(94))),DMUL(RKI(359),YC(28))),DMUL(RKI(360),YC(95))),DMUL(RKI(361),YC(96))),DMUL(RKI(362),YC(97))),DMUL(RKI(363),YC(99))),DMUL(RKI(364),YC(125))),DMUL(RKI(365),YC(100))),DMUL(RKI(366),YC(111))),DMUL(RKI(367),YC(108))),DMUL(RKI(368),YC(112))),DMUL(RKI(369),YC(113))),DMUL(RKI(370),YC(118))),DMUL(RKI(374),YC(29))),DMUL(RKI(394),YC(130))),DMUL(RKI(398),YC(132))),DMUL(RKI(403),YC(131))),DMUL(RKI(409),YC(133))),DMUL(RKI(411),YC(136))),DMUL(RKI(414),YC(137))),DMUL(RKI(418),YC(139))),RKI(425)),DMUL(RKI(446),YC(150))),DMUL(RKI(447),YC(152))),DMUL(RKI(448),YC(154))),DMUL(RKI(449),YC(156))),DMUL(RKI(450),YC(158))),DMUL(RKI(451),YC(160))),DMUL(RKI(452),YC(23))),DMUL(RKI(474),YC(162))),DMUL(RKI(475),YC(163))),DMUL(RKI(476),YC(164))),DMUL(RKI(477),YC(166))),DMUL(RKI(478),YC(168))),DMUL(RKI(479),YC(169))),DMUL(RKI(480),YC(171))),DMUL(RKI(491),YC(173))),DMUL(RKI(497),YC(177))),DMUL(RKI(503),YC(179))),DMUL(RKI(528),YC(188))); // 81
    l16 = DADD(DADD(RKI(70),RKI(71)),RKI(422)); // 168
    k15_15 = DMUL(RKI(68),dtc); // 173
    r15_16 = DMUL(RKI(70),dtc); // 175
    r16_15 = DMUL(DMUL(RKI(69),YCP(5)),dtc); // 178
    cmn = DADD(1.0,DMUL(l16,dtc)); // 181
    a = DMUL(DMUL(2.0,k15_15),cmn); // 182
    b = DSUB(DMUL(cmn,DADD(1.0,DMUL(l15,dtc))),DMUL(r15_16,r16_15)); // 183
    c = DADD(DMUL(cmn,DADD(YC0(7),DMUL(p15,dtc))),DMUL(r15_16,YC0(46))); // 184
    q = (-DMUL(0.5,DADD(b,DMUL(copysign(fabs(1.0),b),__dsqrt_rn(DADD(DMUL(b,b),DMUL(DMUL(4.0,a),c))))))); // 186
    YCP(7) = f2cu_maxd(DDIV(q,a),(-DDIV(c,q))); // 187
    YCP(46) = DDIV(DADD(YC0(46),DMUL(r16_15,YCP(7))),cmn); // 188
    return; // 190
}
__device__ void cmaq_hrprodloss(CMAQ_WS) {
    PROD(3) = DADD(DADD(DADD(DADD(DADD(DADD(DADD(RXRAT(51),RXRAT(52)),DMUL(0.09,RXRAT(89))),DMUL(0.068,RXRAT(144))),DMUL(0.026,RXRAT(145))),DMUL(0.255,RXRAT(146))),DMUL(0.33,RXRAT(147))),DMUL(0.02,RXRAT(148))); // 64
    LOSS(3) = DADD(RXRAT(2),RXRAT(53)); // 72
    PROD(9) = DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(RXRAT(57),RXRAT(62)),DMUL(0.3,RXRAT(65))),DMUL(2.0,RXRAT(71))),RXRAT(100)),RXRAT(163)),RXRAT(164)),RXRAT(165)),DMUL(0.32,RXRAT(166))),RXRAT(168)),RXRAT(169)),DMUL(0.424,RXRAT(170))),DMUL(0.4,RXRAT(171))),RXRAT(172)),DMUL(0.32,RXRAT(394))),DMUL(2.0,RXRAT(422))),DMUL(0.5,RXRAT(423))),RXRAT(425)),RXRAT(431)),RXRAT(523)),RXRAT(524)); // 75
    LOSS(9) = DADD(RXRAT(7),RXRAT(63)); // 96
    PROD(12) = DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DMUL(0.35,RXRAT(15)),RXRAT(20)),DMUL(0.67,RXRAT(21))),RXRAT(24)),RXRAT(30)),RXRAT(89)),DMUL(0.35,RXRAT(90))),DMUL(0.25,RXRAT(91))),DMUL(0.4,RXRAT(93))),DMUL(0.2,RXRAT(97))),RXRAT(99)),RXRAT(125)),DMUL(0.35,RXRAT(129))),DMUL(0.35,RXRAT(136))),RXRAT(137)),RXRAT(138)),DMUL(0.21,RXRAT(141))),RXRAT(143)),DMUL(0.56,RXRAT(144))),DMUL(0.09,RXRAT(145))),DMUL(0.459,RXRAT(146))),DMUL(0.33,RXRAT(147))),DMUL(0.62,RXRAT(148))),DMUL(0.21,RXRAT(149))),DMUL(0.1,RXRAT(151))),DMUL(0.08,RXRAT(152))),DMUL(0.05,RXRAT(153))),DMUL(0.05,RXRAT(154))),DMUL(0.21,RXRAT(162))),DMUL(0.68,RXRAT(166))),DMUL(0.332,RXRAT(167))),RXRAT(182)),DMUL(0.018,RXRAT(185))),DMUL(1.6,RXRAT(186))),DMUL(0.78,RXRAT(187))),DMUL(0.308,RXRAT(193))),DMUL(0.007,RXRAT(195))),DMUL(0.43,RXRAT(197))),DMUL(0.36,RXRAT(202))),RXRAT(205)),DMUL(0.33,RXRAT(206))),DMUL(0.65,RXRAT(208))),DMUL(0.5,RXRAT(209))),DMUL(0.3,RXRAT(210))),DMUL(0.03,RXRAT(211))),DMUL(0.287,RXRAT(218))),DMUL(0.0625,RXRAT(235))),DMUL(0.007,RXRAT(237))),DMUL(0.06,RXRAT(239))),DMUL(0.1,RXRAT(244))),DMUL(0.15,RXRAT(247))),DMUL(1.37,RXRAT(262))),DMUL(0.75,RXRAT(263))),DMUL(0.827,RXRAT(264))),DMUL(0.777,RXRAT(265))),DMUL(1.95,RXRAT(266))),DMUL(1.5,RXRAT(267))),DMUL(0.75,RXRAT(268))),DMUL(0.68,RXRAT(269))),DMUL(0.68,RXRAT(270))),DMUL(0.68,RXRAT(271))),DMUL(0.68,RXRAT(272))),DMUL(1.31,RXRAT(273))),DMUL(1.0295,RXRAT(274))),DMUL(0.75,RXRAT(275))),DMUL(0.964,RXRAT(276))),DMUL(0.75,RXRAT(277))),DMUL(1.03,RXRAT(278))),DMUL(0.75,RXRAT(279))),DMUL(0.91,RXRAT(280))),DMUL(0.75,RXRAT(281))),RXRAT(282)),RXRAT(283)),DMUL(1.5,RXRAT(284))),RXRAT(285)),DMUL(0.75,RXRAT(286))),DMUL(1.66,RXRAT(287))),DMUL(1.5,RXRAT(288))),DMUL(1.5,RXRAT(289))),DMUL(0.773,RXRAT(290))),RXRAT(291)),RXRAT(292)),RXRAT(293)),RXRAT(294)),RXRAT(295)),RXRAT(296)),DMUL(0.965,RXRAT(297))),RXRAT(298)),RXRAT(299)),DMUL(0.13,RXRAT(301))),DMUL(0.042,RXRAT(302))),DMUL(1.6,RXRAT(303))),RXRAT(304)),DMUL(1.048,RXRAT(310))),DMUL(0.403,RXRAT(311))),DMUL(0.007,RXRAT(313))),DMUL(0.56,RXRAT(315))),RXRAT(321)),DMUL(0.33,RXRAT(322))),RXRAT(324)),RXRAT(325)),RXRAT(326)),DMUL(0.03,RXRAT(327))),DMUL(0.287,RXRAT(334))),RXRAT(338)),DMUL(0.024,RXRAT(341))),DMUL(1.6,RXRAT(342))),DMUL(0.79,RXRAT(343))),DMUL(0.75,RXRAT(349))),DMUL(0.403,RXRAT(350))),DMUL(0.56,RXRAT(351))),DMUL(0.007,RXRAT(352))),RXRAT(356)),DMUL(0.33,RXRAT(357))),RXRAT(359)),RXRAT(360)),DMUL(0.3,RXRAT(361))),DMUL(0.03,RXRAT(362))),DMUL(0.287,RXRAT(369))),DMUL(0.202,RXRAT(372))),DMUL(0.504,RXRAT(373))),DMUL(0.48,RXRAT(379))),DMUL(0.48,RXRAT(382))),DMUL(0.48,RXRAT(385))),DMUL(0.48,RXRAT(388))),DMUL(0.72,RXRAT(393))),DMUL(0.68,RXRAT(394))),DMUL(0.15,RXRAT(395))),DMUL(0.895,RXRAT(397))),DMUL(0.925,RXRAT(398))),DMUL(1.143,RXRAT(400))),DMUL(0.74,RXRAT(401))),DMUL(0.83,RXRAT(402))),DMUL(0.68,RXRAT(492))),DMUL(0.68,RXRAT(498))),DMUL(0.68,RXRAT(504))),RXRAT(527)),RXRAT(528)),DMUL(1.68,RXRAT(529))),RXRAT(530)); // 99
    LOSS(12) = DADD(DADD(DADD(RXRAT(9),RXRAT(10)),RXRAT(106)),RXRAT(163)); // 239
    PROD(13) = DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(RXRAT(9),RXRAT(10)),RXRAT(11)),RXRAT(12)),RXRAT(14)),DMUL(1.22,RXRAT(15))),RXRAT(16)),RXRAT(17)),DMUL(0.1,RXRAT(18))),DMUL(0.5,RXRAT(19))),DMUL(0.67,RXRAT(21))),DMUL(0.7,RXRAT(22))),DMUL(2.0,RXRAT(23))),RXRAT(24)),DMUL(2.0,RXRAT(25))),RXRAT(26)),RXRAT(27)),RXRAT(28)),RXRAT(29)),DMUL(0.35,RXRAT(84))),DMUL(0.22,RXRAT(89))),RXRAT(95)),RXRAT(99)),RXRAT(106)),DMUL(2.0,RXRAT(116))),RXRAT(117)),DMUL(0.33,RXRAT(118))),DMUL(0.33,RXRAT(119))),DMUL(0.11,RXRAT(120))),DMUL(0.43,RXRAT(143))),DMUL(0.43,RXRAT(144))),DMUL(0.37,RXRAT(145))),DMUL(0.1105,RXRAT(146))),DMUL(0.22,RXRAT(150))),DMUL(0.56,RXRAT(151))),DMUL(0.243,RXRAT(152))),DMUL(1.5,RXRAT(153))),DMUL(1.5,RXRAT(154))),DMUL(1.5,RXRAT(155))),RXRAT(163)),DMUL(0.668,RXRAT(167))),DMUL(2.0,RXRAT(168))),RXRAT(169)),DMUL(0.65,RXRAT(208))),DMUL(0.61,RXRAT(211))),DMUL(0.5,RXRAT(287))),DMUL(0.305,RXRAT(290))),DMUL(0.5,RXRAT(324))),DMUL(0.5,RXRAT(327))),RXRAT(359)),DMUL(0.61,RXRAT(362))),DMUL(0.84,RXRAT(393))),RXRAT(395)),DMUL(0.63,RXRAT(402))),DMUL(0.43,RXRAT(407))); // 244
    LOSS(13) = RXRAT(76); // 299
    PROD(14) = DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(RXRAT(126),DMUL(0.184,RXRAT(127))),DMUL(0.01,RXRAT(144))),DMUL(0.457,RXRAT(145))),DMUL(0.42,RXRAT(152))),RXRAT(183)),DMUL(0.504,RXRAT(184))),DMUL(0.045,RXRAT(185))),DMUL(0.012,RXRAT(187))),DMUL(0.81,RXRAT(188))),DMUL(0.75,RXRAT(263))),RXRAT(300)),RXRAT(339)),DMUL(0.519,RXRAT(340))),DMUL(0.048,RXRAT(341))),DMUL(0.02,RXRAT(343))),DMUL(0.85,RXRAT(344))),DMUL(0.2581,RXRAT(506))),DMUL(0.0794,RXRAT(507))),DMUL(0.039,RXRAT(508))),DMUL(0.184,RXRAT(509))),DMUL(0.0646,RXRAT(510))),DMUL(0.0244,RXRAT(511))),DMUL(0.1068,RXRAT(512))),DMUL(0.0445,RXRAT(513))),DMUL(0.0818,RXRAT(514))),DMUL(0.0297,RXRAT(515))),DMUL(0.0628,RXRAT(516))),DMUL(0.0698,RXRAT(517))),DMUL(0.0786,RXRAT(518))),DMUL(0.0526,RXRAT(519))),DMUL(0.0571,RXRAT(520))),DMUL(0.2266,RXRAT(521))); // 301
    LOSS(14) = DADD(DADD(RXRAT(11),RXRAT(107)),RXRAT(164)); // 334
    PROD(15) = DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(RXRAT(11),RXRAT(13)),DMUL(2.0,RXRAT(14))),DMUL(0.1,RXRAT(18))),DMUL(0.3,RXRAT(22))),RXRAT(34)),RXRAT(37)),RXRAT(77)),DMUL(0.4,RXRAT(89))),DMUL(0.65,RXRAT(129))),DMUL(0.64,RXRAT(135))),DMUL(0.08,RXRAT(144))),DMUL(0.32,RXRAT(145))),DMUL(0.008,RXRAT(152))),DMUL(0.131,RXRAT(184))),DMUL(0.051,RXRAT(185))),RXRAT(203)),DMUL(0.65,RXRAT(208))),DMUL(0.44,RXRAT(245))),DMUL(0.5,RXRAT(300))),DMUL(0.58,RXRAT(301))),DMUL(0.518,RXRAT(302))),DMUL(0.5,RXRAT(303))),DMUL(0.5,RXRAT(304))),DMUL(0.5,RXRAT(305))),DMUL(0.7,RXRAT(306))),DMUL(0.7,RXRAT(307))),DMUL(0.7,RXRAT(308))),DMUL(0.7,RXRAT(309))),DMUL(0.5,RXRAT(310))),RXRAT(311)),DMUL(0.5,RXRAT(312))),RXRAT(313)),DMUL(0.5,RXRAT(314))),RXRAT(315)),DMUL(0.5,RXRAT(316))),RXRAT(317)),DMUL(0.5,RXRAT(318))),DMUL(2.0,RXRAT(319))),RXRAT(320)),DMUL(0.5,RXRAT(321))),DMUL(0.5,RXRAT(322))),DMUL(0.5,RXRAT(323))),DMUL(0.5,RXRAT(324))),DMUL(0.5,RXRAT(325))),DMUL(0.5,RXRAT(326))),DMUL(0.5,RXRAT(327))),RXRAT(328)),RXRAT(329)),RXRAT(330)),RXRAT(331)),RXRAT(332)),RXRAT(333)),DMUL(0.5,RXRAT(334))),RXRAT(335)),RXRAT(336)),DMUL(0.14,RXRAT(340))),DMUL(0.055,RXRAT(341))),RXRAT(354)),DMUL(0.027,RXRAT(395))),DMUL(0.7,RXRAT(401))),DMUL(0.17,RXRAT(405))),DMUL(0.08,RXRAT(406))),DMUL(0.34,RXRAT(407))),DMUL(0.7,RXRAT(493))),DMUL(0.7,RXRAT(499))),DMUL(0.7,RXRAT(505))),DMUL(0.2581,RXRAT(506))),DMUL(0.0794,RXRAT(507))),DMUL(0.039,RXRAT(508))),DMUL(0.184,RXRAT(509))),DMUL(0.0646,RXRAT(510))),DMUL(0.0244,RXRAT(511))),DMUL(0.1068,RXRAT(512))),DMUL(0.0445,RXRAT(513))),DMUL(0.0818,RXRAT(514))),DMUL(0.0297,RXRAT(515))),DMUL(0.0628,RXRAT(516))),DMUL(0.0698,RXRAT(517))),DMUL(0.0786,RXRAT(518))),DMUL(0.0526,RXRAT(519))),DMUL(0.0571,RXRAT(520))),DMUL(0.2266,RXRAT(521))),RXRAT(522)),DMUL(0.7,RXRAT(530))); // 338
    LOSS(15) = DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(RXRAT(182),RXRAT(224)),DMUL(2.0,RXRAT(262))),RXRAT(263)),DMUL(0.92,RXRAT(264))),DMUL(0.982,RXRAT(265))),RXRAT(266)),RXRAT(267)),RXRAT(268)),RXRAT(269)),RXRAT(270)),RXRAT(271)),RXRAT(272)),RXRAT(273)),RXRAT(274)),RXRAT(275)),RXRAT(276)),RXRAT(277)),RXRAT(278)),RXRAT(279)),RXRAT(280)),RXRAT(281)),DMUL(0.1,RXRAT(282))),DMUL(0.1,RXRAT(283))),RXRAT(284)),RXRAT(285)),RXRAT(286)),DMUL(0.75,RXRAT(287))),RXRAT(288)),RXRAT(289)),RXRAT(290)),RXRAT(291)),RXRAT(292)),RXRAT(293)),RXRAT(294)),RXRAT(295)),RXRAT(296)),RXRAT(297)),RXRAT(298)),RXRAT(299)),RXRAT(338)),RXRAT(400)),RXRAT(492)),RXRAT(498)),RXRAT(504)),RXRAT(529)); // 423
    PROD(16) = DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DMUL(0.434,RXRAT(15)),RXRAT(31)),RXRAT(32)),RXRAT(33)),DMUL(0.2,RXRAT(35))),DMUL(0.4,RXRAT(118))),DMUL(0.719,RXRAT(127))),RXRAT(128)),DMUL(0.08,RXRAT(130))),DMUL(0.08,RXRAT(131))),DMUL(0.08,RXRAT(132))),DMUL(0.02,RXRAT(141))),DMUL(0.44,RXRAT(144))),DMUL(0.73,RXRAT(145))),RXRAT(148)),DMUL(0.02,RXRAT(149))),DMUL(0.1,RXRAT(151))),DMUL(0.02,RXRAT(162))),DMUL(0.332,RXRAT(167))),DMUL(0.132,RXRAT(184))),DMUL(0.203,RXRAT(185))),DMUL(0.2,RXRAT(186))),DMUL(0.44,RXRAT(187))),DMUL(0.68,RXRAT(188))),DMUL(0.284,RXRAT(193))),DMUL(0.154,RXRAT(195))),DMUL(0.46,RXRAT(207))),DMUL(0.7,RXRAT(210))),DMUL(0.27,RXRAT(211))),DMUL(1.24,RXRAT(218))),DMUL(0.077,RXRAT(237))),DMUL(0.198,RXRAT(264))),DMUL(0.251,RXRAT(265))),DMUL(0.15,RXRAT(266))),DMUL(0.705,RXRAT(267))),DMUL(1.28,RXRAT(268))),DMUL(0.023,RXRAT(273))),DMUL(0.2385,RXRAT(274))),DMUL(0.119,RXRAT(276))),DMUL(1.75,RXRAT(289))),DMUL(0.203,RXRAT(290))),DMUL(0.93,RXRAT(297))),DMUL(0.273,RXRAT(301))),DMUL(0.381,RXRAT(302))),DMUL(0.2,RXRAT(303))),DMUL(0.94,RXRAT(304))),DMUL(1.71,RXRAT(305))),DMUL(0.371,RXRAT(311))),DMUL(0.168,RXRAT(313))),DMUL(2.3,RXRAT(326))),DMUL(0.27,RXRAT(327))),DMUL(1.24,RXRAT(334))),DMUL(0.147,RXRAT(340))),DMUL(0.241,RXRAT(341))),DMUL(0.2,RXRAT(342))),DMUL(0.47,RXRAT(343))),DMUL(0.72,RXRAT(344))),DMUL(0.031,RXRAT(349))),DMUL(0.371,RXRAT(350))),DMUL(0.168,RXRAT(352))),DMUL(0.7,RXRAT(361))),DMUL(0.27,RXRAT(362))),DMUL(1.24,RXRAT(369))),DMUL(0.64,RXRAT(372))),DMUL(1.21,RXRAT(373))),RXRAT(408)),DMUL(0.387,RXRAT(410))),DMUL(0.2581,RXRAT(506))),DMUL(0.0794,RXRAT(507))),DMUL(0.039,RXRAT(508))),DMUL(0.184,RXRAT(509))),DMUL(0.0646,RXRAT(510))),DMUL(0.0244,RXRAT(511))),DMUL(0.1068,RXRAT(512))),DMUL(0.0445,RXRAT(513))),DMUL(0.0818,RXRAT(514))),DMUL(0.0297,RXRAT(515))),DMUL(0.0628,RXRAT(516))),DMUL(0.0698,RXRAT(517))),DMUL(0.0786,RXRAT(518))),DMUL(0.0526,RXRAT(519))),DMUL(0.0571,RXRAT(520))),DMUL(0.2266,RXRAT(521))); // 470
    LOSS(16) = DADD(DADD(RXRAT(12),RXRAT(108)),RXRAT(165)); // 553
    PROD(17) = DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(RXRAT(12),RXRAT(18)),DMUL(1.5,RXRAT(19))),RXRAT(78)),DMUL(0.06,RXRAT(144))),DMUL(0.07,RXRAT(145))),DMUL(0.048,RXRAT(184))),DMUL(0.231,RXRAT(185))),RXRAT(204)),DMUL(0.44,RXRAT(246))),DMUL(0.026,RXRAT(264))),DMUL(0.14,RXRAT(265))),DMUL(0.026,RXRAT(301))),DMUL(0.14,RXRAT(302))),RXRAT(320)),DMUL(2.0,RXRAT(337))),DMUL(0.503,RXRAT(340))),DMUL(0.28,RXRAT(341))),RXRAT(355)),RXRAT(375)),DMUL(0.852,RXRAT(390))),RXRAT(391)),DMUL(0.2581,RXRAT(506))),DMUL(0.0794,RXRAT(507))),DMUL(0.039,RXRAT(508))),DMUL(0.184,RXRAT(509))),DMUL(0.0646,RXRAT(510))),DMUL(0.0244,RXRAT(511))),DMUL(0.1068,RXRAT(512))),DMUL(0.0445,RXRAT(513))),DMUL(0.0818,RXRAT(514))),DMUL(0.0297,RXRAT(515))),DMUL(0.0628,RXRAT(516))),DMUL(0.0698,RXRAT(517))),DMUL(0.0786,RXRAT(518))),DMUL(0.0526,RXRAT(519))),DMUL(0.0571,RXRAT(520))),DMUL(0.2266,RXRAT(521))); // 557
    LOSS(17) = DADD(DADD(DADD(DADD(RXRAT(183),RXRAT(225)),RXRAT(263)),RXRAT(300)),RXRAT(339)); // 595
    PROD(18) = DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DMUL(0.03,RXRAT(144)),DMUL(0.11,RXRAT(145))),DMUL(0.165,RXRAT(184))),DMUL(0.217,RXRAT(185))),DMUL(0.06,RXRAT(187))),DMUL(0.2,RXRAT(188))),DMUL(0.0865,RXRAT(193))),DMUL(0.039,RXRAT(235))),DMUL(0.067,RXRAT(274))),DMUL(0.1165,RXRAT(311))),DMUL(0.095,RXRAT(340))),DMUL(0.247,RXRAT(341))),DMUL(0.09,RXRAT(343))),DMUL(0.2,RXRAT(344))),DMUL(0.1165,RXRAT(350))); // 601
    LOSS(18) = DADD(DADD(RXRAT(13),RXRAT(14)),RXRAT(109)); // 616
    PROD(20) = DADD(DADD(DADD(DADD(DMUL(0.7,RXRAT(22)),DMUL(0.33,RXRAT(38))),DMUL(0.333,RXRAT(396))),DMUL(0.019,RXRAT(400))),DMUL(0.015,RXRAT(401))); // 620
    LOSS(20) = DADD(DADD(DADD(RXRAT(15),RXRAT(115)),RXRAT(152)),RXRAT(167)); // 625
    PROD(21) = DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DMUL(0.216,RXRAT(15)),DMUL(0.8,RXRAT(35))),DMUL(0.67,RXRAT(38))),DMUL(0.78,RXRAT(118))),DMUL(0.41,RXRAT(130))),DMUL(0.41,RXRAT(131))),DMUL(0.41,RXRAT(132))),DMUL(0.38,RXRAT(141))),DMUL(0.017,RXRAT(145))),DMUL(0.1785,RXRAT(146))),DMUL(0.38,RXRAT(149))),DMUL(0.028,RXRAT(152))),DMUL(0.38,RXRAT(162))),DMUL(0.033,RXRAT(185))),DMUL(0.09,RXRAT(188))),DMUL(0.084,RXRAT(193))),DMUL(0.007,RXRAT(195))),DMUL(0.7,RXRAT(211))),DMUL(0.464,RXRAT(218))),DMUL(0.0105,RXRAT(235))),DMUL(0.007,RXRAT(237))),DMUL(0.497,RXRAT(264))),DMUL(0.618,RXRAT(265))),DMUL(0.045,RXRAT(267))),DMUL(0.218,RXRAT(268))),DMUL(0.1835,RXRAT(274))),DMUL(0.007,RXRAT(276))),DMUL(0.525,RXRAT(290))),DMUL(0.348,RXRAT(297))),DMUL(0.662,RXRAT(301))),DMUL(0.824,RXRAT(302))),DMUL(0.06,RXRAT(304))),DMUL(0.29,RXRAT(305))),DMUL(0.112,RXRAT(311))),DMUL(0.007,RXRAT(313))),DMUL(0.7,RXRAT(327))),DMUL(0.464,RXRAT(334))),DMUL(0.06,RXRAT(341))),DMUL(0.11,RXRAT(344))),DMUL(0.112,RXRAT(350))),DMUL(0.007,RXRAT(352))),DMUL(0.7,RXRAT(362))),DMUL(0.464,RXRAT(369))),DMUL(0.149,RXRAT(372))),DMUL(0.285,RXRAT(373))),DMUL(0.65,RXRAT(407))),DMUL(0.88,RXRAT(473))),RXRAT(480)),DMUL(0.0794,RXRAT(507))),DMUL(0.184,RXRAT(509))),DMUL(0.1068,RXRAT(512))); // 630
    LOSS(21) = DADD(RXRAT(19),RXRAT(111)); // 681
    PROD(22) = DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DMUL(0.27,RXRAT(141)),DMUL(0.2535,RXRAT(146))),DMUL(0.27,RXRAT(149))),DMUL(0.27,RXRAT(162))),DMUL(0.195,RXRAT(193))),DMUL(0.6045,RXRAT(195))),DMUL(0.1885,RXRAT(235))),DMUL(0.455,RXRAT(237))),DMUL(0.273,RXRAT(274))),DMUL(0.533,RXRAT(276))),DMUL(0.2535,RXRAT(311))),DMUL(0.65,RXRAT(313))),DMUL(0.2535,RXRAT(350))),DMUL(0.65,RXRAT(352))),DMUL(0.48,RXRAT(377))),DMUL(0.48,RXRAT(380))),DMUL(0.48,RXRAT(383))),DMUL(0.48,RXRAT(386))); // 684
    LOSS(22) = DADD(RXRAT(16),RXRAT(104)); // 702
    PROD(23) = DADD(DADD(DADD(DADD(RXRAT(16),RXRAT(17)),DMUL(0.44,RXRAT(131))),DMUL(0.44,RXRAT(132))),RXRAT(438)); // 705
    LOSS(23) = DADD(DADD(RXRAT(445),RXRAT(452)),RXRAT(459)); // 710
    PROD(24) = DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DMUL(0.66,RXRAT(147)),DMUL(0.1285,RXRAT(193))),DMUL(0.77,RXRAT(197))),DMUL(0.43,RXRAT(199))),DMUL(0.039,RXRAT(235))),DMUL(0.1,RXRAT(239))),DMUL(0.23,RXRAT(241))),DMUL(0.2205,RXRAT(274))),RXRAT(278)),DMUL(0.31,RXRAT(280))),DMUL(0.1725,RXRAT(311))),RXRAT(315)),DMUL(0.46,RXRAT(317))),DMUL(0.1725,RXRAT(350))),RXRAT(351)),DMUL(0.46,RXRAT(353))),DMUL(0.48,RXRAT(378))),DMUL(0.48,RXRAT(381))),DMUL(0.48,RXRAT(384))),DMUL(0.48,RXRAT(387))); // 714
    LOSS(24) = DADD(DADD(RXRAT(17),RXRAT(105)),RXRAT(148)); // 734
    PROD(25) = DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DMUL(0.13,RXRAT(119)),DMUL(0.06,RXRAT(144))),DMUL(0.042,RXRAT(184))),DMUL(0.033,RXRAT(185))),DMUL(0.13,RXRAT(187))),DMUL(0.075,RXRAT(340))),DMUL(0.063,RXRAT(341))),DMUL(0.18,RXRAT(343))),DMUL(0.2581,RXRAT(506))),DMUL(0.0794,RXRAT(507))),DMUL(0.039,RXRAT(508))),DMUL(0.184,RXRAT(509))),DMUL(0.0646,RXRAT(510))),DMUL(0.0244,RXRAT(511))),DMUL(0.1068,RXRAT(512))),DMUL(0.0445,RXRAT(513))),DMUL(0.0818,RXRAT(514))),DMUL(0.0297,RXRAT(515))),DMUL(0.0628,RXRAT(516))),DMUL(0.0698,RXRAT(517))),DMUL(0.0786,RXRAT(518))),DMUL(0.0526,RXRAT(519))),DMUL(0.0571,RXRAT(520))),DMUL(0.2266,RXRAT(521))); // 738
    LOSS(25) = DADD(RXRAT(18),RXRAT(110)); // 762
    PROD(26) = DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(RXRAT(39),RXRAT(139)),RXRAT(142)),DMUL(0.01,RXRAT(144))),DMUL(0.044,RXRAT(145))),DMUL(0.272,RXRAT(185))),DMUL(0.02,RXRAT(188))),RXRAT(209)),DMUL(0.32,RXRAT(214))),DMUL(0.016,RXRAT(273))),DMUL(0.5,RXRAT(288))),DMUL(0.32,RXRAT(293))),DMUL(0.5,RXRAT(325))),DMUL(0.32,RXRAT(330))),DMUL(0.275,RXRAT(341))),DMUL(0.04,RXRAT(344))),DMUL(0.033,RXRAT(349))),RXRAT(360)),DMUL(0.32,RXRAT(365))),DMUL(0.613,RXRAT(410))),DMUL(0.039,RXRAT(508))),DMUL(0.0646,RXRAT(510))),DMUL(0.0244,RXRAT(511))),DMUL(0.0445,RXRAT(513))),DMUL(0.0818,RXRAT(514))),DMUL(0.0297,RXRAT(515))),DMUL(0.0628,RXRAT(516))),DMUL(0.0698,RXRAT(517))),DMUL(0.0786,RXRAT(518))),DMUL(0.0526,RXRAT(519))),DMUL(0.0571,RXRAT(520))); // 765
    LOSS(26) = DADD(RXRAT(20),RXRAT(112)); // 796
    PROD(27) = DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DMUL(0.3,RXRAT(89)),DMUL(0.028,RXRAT(90))),DMUL(0.03,RXRAT(91))),DMUL(0.18,RXRAT(93))),DMUL(0.03,RXRAT(95))),DMUL(0.57,RXRAT(101))),DMUL(0.159,RXRAT(273))),DMUL(0.219,RXRAT(310))),DMUL(0.318,RXRAT(349))); // 799
    LOSS(27) = DADD(DADD(DADD(RXRAT(21),RXRAT(113)),RXRAT(150)),RXRAT(166)); // 808
    PROD(28) = DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DMUL(0.33,RXRAT(21)),DMUL(0.3,RXRAT(22))),DMUL(0.1,RXRAT(89))),DMUL(0.57,RXRAT(113))),DMUL(0.21,RXRAT(120))),RXRAT(133)),DMUL(0.32,RXRAT(166))),RXRAT(173)),RXRAT(181)),DMUL(0.57,RXRAT(392))),DMUL(0.32,RXRAT(394))); // 813
    LOSS(28) = DADD(DADD(DADD(DADD(DADD(RXRAT(180),RXRAT(208)),RXRAT(250)),RXRAT(287)),RXRAT(324)),RXRAT(359)); // 824
    PROD(29) = DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DMUL(0.34,RXRAT(21)),DMUL(0.2,RXRAT(27))),DMUL(0.2,RXRAT(28))),DMUL(0.07,RXRAT(130))),DMUL(0.07,RXRAT(131))),DMUL(0.07,RXRAT(132))),DMUL(0.35,RXRAT(136))),RXRAT(137)),RXRAT(138)),DMUL(0.01,RXRAT(151))),DMUL(0.1,RXRAT(152))),DMUL(0.6,RXRAT(153))),DMUL(0.6,RXRAT(154))),DMUL(0.68,RXRAT(166))),RXRAT(167)),DMUL(0.089,RXRAT(184))),DMUL(0.235,RXRAT(185))),DMUL(0.16,RXRAT(207))),DMUL(0.7,RXRAT(210))),DMUL(0.026,RXRAT(264))),DMUL(0.191,RXRAT(265))),DMUL(1.16,RXRAT(289))),DMUL(0.026,RXRAT(301))),DMUL(0.191,RXRAT(302))),DMUL(1.16,RXRAT(326))),DMUL(0.092,RXRAT(340))),DMUL(0.485,RXRAT(341))),DMUL(0.7,RXRAT(361))),DMUL(0.68,RXRAT(394))); // 831
    LOSS(29) = DADD(DADD(DADD(DADD(DADD(DADD(RXRAT(220),RXRAT(261)),RXRAT(299)),RXRAT(336)),RXRAT(374)),RXRAT(375)),DMUL(2.0,RXRAT(376))); // 860
    PROD(30) = DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DMUL(0.14,RXRAT(89)),DMUL(0.26,RXRAT(90))),DMUL(0.51,RXRAT(93))),DMUL(0.13,RXRAT(95))),DMUL(0.15,RXRAT(97))),DMUL(0.43,RXRAT(101))),DMUL(0.25,RXRAT(273))),DMUL(0.305,RXRAT(310))),DMUL(0.5,RXRAT(349))),DMUL(0.48,RXRAT(379))),DMUL(0.48,RXRAT(382))),DMUL(0.48,RXRAT(385))),DMUL(0.48,RXRAT(388))),DMUL(0.231,RXRAT(400))),DMUL(0.185,RXRAT(401))); // 868
    LOSS(30) = DADD(DADD(RXRAT(22),RXRAT(114)),RXRAT(151)); // 883
    PROD(31) = DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DMUL(0.5,RXRAT(27)),DMUL(0.5,RXRAT(28))),DMUL(0.65,RXRAT(84))),DMUL(0.02,RXRAT(95))),DMUL(0.1,RXRAT(118))),DMUL(0.1,RXRAT(119))),DMUL(0.27,RXRAT(120))),DMUL(0.491,RXRAT(152))),DMUL(0.05,RXRAT(153))),DMUL(0.05,RXRAT(154))),DMUL(0.48,RXRAT(155))),DMUL(0.998,RXRAT(189))),DMUL(0.5477,RXRAT(190))),DMUL(0.7029,RXRAT(191))),DMUL(0.5477,RXRAT(192))),DMUL(0.18,RXRAT(211))),DMUL(0.68,RXRAT(214))),RXRAT(216)),RXRAT(219)),DMUL(0.05,RXRAT(264))),RXRAT(269)),DMUL(0.5488,RXRAT(270))),DMUL(0.7043,RXRAT(271))),DMUL(0.5488,RXRAT(272))),DMUL(0.018,RXRAT(273))),DMUL(0.135,RXRAT(290))),DMUL(0.68,RXRAT(293))),RXRAT(295)),DMUL(0.7,RXRAT(298))),DMUL(0.067,RXRAT(301))),RXRAT(306)),DMUL(0.5488,RXRAT(307))),DMUL(0.7043,RXRAT(308))),DMUL(0.5488,RXRAT(309))),DMUL(0.18,RXRAT(327))),DMUL(0.68,RXRAT(330))),RXRAT(332)),DMUL(0.7,RXRAT(335))),RXRAT(345)),DMUL(0.5488,RXRAT(346))),DMUL(0.7043,RXRAT(347))),DMUL(0.5488,RXRAT(348))),DMUL(0.024,RXRAT(349))),DMUL(0.18,RXRAT(362))),DMUL(0.68,RXRAT(365))),RXRAT(367)),RXRAT(370)),DMUL(0.62,RXRAT(393))),DMUL(0.31,RXRAT(407))),DMUL(0.4693,RXRAT(490))),DMUL(0.4702,RXRAT(491))),DMUL(0.4702,RXRAT(492))),DMUL(0.4702,RXRAT(493))),DMUL(0.4693,RXRAT(496))),DMUL(0.4702,RXRAT(497))),DMUL(0.4702,RXRAT(498))),DMUL(0.4702,RXRAT(499))),DMUL(0.4693,RXRAT(502))),DMUL(0.4702,RXRAT(503))),DMUL(0.4702,RXRAT(504))),DMUL(0.4702,RXRAT(505))); // 887
    LOSS(31) = DADD(DADD(DADD(DADD(DADD(RXRAT(23),RXRAT(24)),RXRAT(25)),RXRAT(116)),RXRAT(168)),RXRAT(420)); // 948
    PROD(32) = DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DMUL(0.5,RXRAT(27)),DMUL(0.5,RXRAT(28))),DMUL(0.05,RXRAT(91))),DMUL(0.04,RXRAT(95))),RXRAT(112)),DMUL(0.01,RXRAT(118))),DMUL(0.01,RXRAT(119))),DMUL(0.01,RXRAT(120))),DMUL(0.5,RXRAT(150))),DMUL(0.54,RXRAT(151))),DMUL(0.003,RXRAT(152))),DMUL(0.08,RXRAT(153))),DMUL(0.08,RXRAT(154))),DMUL(0.68,RXRAT(166))),DMUL(0.3651,RXRAT(190))),DMUL(0.247,RXRAT(191))),DMUL(0.3651,RXRAT(192))),DMUL(0.54,RXRAT(207))),DMUL(0.3,RXRAT(210))),DMUL(0.21,RXRAT(211))),DMUL(0.3659,RXRAT(270))),DMUL(0.2475,RXRAT(271))),DMUL(0.3659,RXRAT(272))),DMUL(0.5,RXRAT(289))),DMUL(0.105,RXRAT(290))),DMUL(0.3659,RXRAT(307))),DMUL(0.2475,RXRAT(308))),DMUL(0.3659,RXRAT(309))),DMUL(0.5,RXRAT(326))),DMUL(0.105,RXRAT(327))),DMUL(0.3659,RXRAT(346))),DMUL(0.2475,RXRAT(347))),DMUL(0.3659,RXRAT(348))),DMUL(0.3,RXRAT(361))),DMUL(0.21,RXRAT(362))),DMUL(0.68,RXRAT(394))),DMUL(0.4693,RXRAT(490))),DMUL(0.4702,RXRAT(491))),DMUL(0.4702,RXRAT(492))),DMUL(0.4702,RXRAT(493))),DMUL(0.4693,RXRAT(496))),DMUL(0.4702,RXRAT(497))),DMUL(0.4702,RXRAT(498))),DMUL(0.4702,RXRAT(499))),DMUL(0.4693,RXRAT(502))),DMUL(0.4702,RXRAT(503))),DMUL(0.4702,RXRAT(504))),DMUL(0.4702,RXRAT(505))); // 955
    LOSS(32) = DADD(DADD(DADD(RXRAT(26),RXRAT(117)),RXRAT(169)),RXRAT(421)); // 1003
    PROD(33) = DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DMUL(0.7,RXRAT(154)),DMUL(0.7,RXRAT(155))),DMUL(0.5477,RXRAT(190))),DMUL(0.67,RXRAT(206))),DMUL(0.5488,RXRAT(270))),DMUL(0.334,RXRAT(285))),DMUL(0.5,RXRAT(286))),DMUL(0.5488,RXRAT(307))),DMUL(0.334,RXRAT(322))),DMUL(0.5,RXRAT(323))),DMUL(0.5488,RXRAT(346))),DMUL(0.67,RXRAT(357))),RXRAT(358)),DMUL(0.49,RXRAT(404))),DMUL(0.8,RXRAT(409))),DMUL(0.2581,RXRAT(506))),DMUL(0.0794,RXRAT(507))),DMUL(0.039,RXRAT(508))),DMUL(0.184,RXRAT(509))),DMUL(0.0646,RXRAT(510))),DMUL(0.0244,RXRAT(511))),DMUL(0.1068,RXRAT(512))),DMUL(0.0445,RXRAT(513))),DMUL(0.0818,RXRAT(514))),DMUL(0.0297,RXRAT(515))),DMUL(0.0628,RXRAT(516))),DMUL(0.0698,RXRAT(517))),DMUL(0.0786,RXRAT(518))),DMUL(0.0526,RXRAT(519))),DMUL(0.0571,RXRAT(520))),DMUL(0.2266,RXRAT(521))); // 1008
    LOSS(33) = DADD(DADD(RXRAT(27),RXRAT(118)),RXRAT(153)); // 1039
    PROD(34) = DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DMUL(0.2495,RXRAT(189)),DMUL(0.5984,RXRAT(191))),DMUL(0.4564,RXRAT(192))),DMUL(0.25,RXRAT(269))),DMUL(0.5996,RXRAT(271))),DMUL(0.4573,RXRAT(272))),DMUL(0.25,RXRAT(306))),DMUL(0.5996,RXRAT(308))),DMUL(0.4573,RXRAT(309))),DMUL(0.25,RXRAT(345))),DMUL(0.5996,RXRAT(347))),DMUL(0.4573,RXRAT(348))),DMUL(0.4693,RXRAT(490))),DMUL(0.4702,RXRAT(491))),DMUL(0.4702,RXRAT(492))),DMUL(0.4702,RXRAT(493))),DMUL(0.4693,RXRAT(496))),DMUL(0.4702,RXRAT(497))),DMUL(0.4702,RXRAT(498))),DMUL(0.4702,RXRAT(499))),DMUL(0.4693,RXRAT(502))),DMUL(0.4702,RXRAT(503))),DMUL(0.4702,RXRAT(504))),DMUL(0.4702,RXRAT(505))); // 1043
    LOSS(34) = DADD(DADD(RXRAT(28),RXRAT(119)),RXRAT(154)); // 1067
    PROD(35) = DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DMUL(0.02,RXRAT(144)),DMUL(0.0852,RXRAT(190))),DMUL(0.0481,RXRAT(191))),DMUL(0.0852,RXRAT(192))),DMUL(0.0854,RXRAT(270))),DMUL(0.0482,RXRAT(271))),DMUL(0.0854,RXRAT(272))),DMUL(0.0854,RXRAT(307))),DMUL(0.0482,RXRAT(308))),DMUL(0.0854,RXRAT(309))),DMUL(0.0854,RXRAT(346))),DMUL(0.0482,RXRAT(347))),DMUL(0.0854,RXRAT(348))),DMUL(0.0594,RXRAT(490))),DMUL(0.0595,RXRAT(491))),DMUL(0.0595,RXRAT(492))),DMUL(0.0595,RXRAT(493))),RXRAT(527)),RXRAT(528)),RXRAT(529)),RXRAT(530)); // 1071
    LOSS(35) = DADD(RXRAT(29),RXRAT(121)); // 1092
    PROD(36) = DADD(DADD(DADD(DADD(RXRAT(29),DMUL(0.059,RXRAT(122))),DMUL(0.056,RXRAT(123))),DMUL(0.339,RXRAT(170))),DMUL(0.32,RXRAT(171))); // 1095
    LOSS(36) = DADD(RXRAT(222),RXRAT(255)); // 1100
    PROD(37) = DADD(DADD(DMUL(0.0385,RXRAT(146)),DMUL(0.23,RXRAT(148))),RXRAT(224)); // 1103
    LOSS(37) = DADD(RXRAT(30),RXRAT(129)); // 1106
    PROD(38) = DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DMUL(0.78,RXRAT(119)),DMUL(0.79,RXRAT(120))),DMUL(0.65,RXRAT(153))),DMUL(0.65,RXRAT(154))),DMUL(0.68,RXRAT(214))),RXRAT(219)),RXRAT(225)),RXRAT(226)),RXRAT(227)),RXRAT(228)),RXRAT(229)),RXRAT(230)),DMUL(0.6021,RXRAT(231))),DMUL(0.7195,RXRAT(232))),DMUL(0.0482,RXRAT(233))),DMUL(0.0854,RXRAT(234))),DMUL(0.85,RXRAT(247))),RXRAT(248)),RXRAT(249)),RXRAT(252)),RXRAT(253)),RXRAT(254)),RXRAT(256)),RXRAT(257)),RXRAT(260)),RXRAT(261)),DMUL(0.68,RXRAT(293))),DMUL(0.7,RXRAT(298))),DMUL(0.68,RXRAT(330))),DMUL(0.7,RXRAT(335))),DMUL(0.68,RXRAT(365))),RXRAT(370)),RXRAT(399)),DMUL(0.6,RXRAT(406))),RXRAT(459)),DMUL(0.004,RXRAT(507))),DMUL(0.0135,RXRAT(510))),DMUL(0.0062,RXRAT(511))),DMUL(0.0054,RXRAT(512))),DMUL(0.017,RXRAT(514))),DMUL(0.0025,RXRAT(515))),DMUL(0.0023,RXRAT(516))),DMUL(0.0114,RXRAT(517))),DMUL(0.0155,RXRAT(518))),DMUL(0.0384,RXRAT(519))),DMUL(0.0585,RXRAT(520))); // 1109
    LOSS(38) = DADD(RXRAT(31),RXRAT(130)); // 1155
    PROD(39) = DADD(DADD(DADD(DADD(DADD(DADD(DADD(DMUL(0.0715,RXRAT(193)),DMUL(0.762,RXRAT(235))),DMUL(0.9,RXRAT(239))),DMUL(0.75,RXRAT(243))),DMUL(0.9,RXRAT(244))),DMUL(0.0845,RXRAT(274))),DMUL(0.091,RXRAT(311))),DMUL(0.091,RXRAT(350))); // 1158
    LOSS(39) = DADD(RXRAT(32),RXRAT(131)); // 1166
    PROD(40) = DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DMUL(0.6747,RXRAT(233)),DMUL(0.6341,RXRAT(234))),DMUL(0.0308,RXRAT(507))),DMUL(0.0026,RXRAT(508))),DMUL(0.0163,RXRAT(511))),DMUL(0.0105,RXRAT(513))),DMUL(0.0154,RXRAT(514))),DMUL(0.0066,RXRAT(515))),DMUL(0.0041,RXRAT(516))),DMUL(0.0506,RXRAT(517))),DMUL(0.0607,RXRAT(518))),DMUL(0.0216,RXRAT(519))),DMUL(0.0316,RXRAT(520))); // 1169
    LOSS(40) = DADD(DADD(RXRAT(33),RXRAT(132)),RXRAT(521)); // 1182
    PROD(41) = DADD(DADD(DADD(DADD(DMUL(0.11,RXRAT(155)),DMUL(0.36,RXRAT(202))),DMUL(0.1,RXRAT(244))),DMUL(0.41,RXRAT(245))),DMUL(0.41,RXRAT(246))); // 1186
    LOSS(41) = DADD(RXRAT(34),RXRAT(136)); // 1191
    PROD(42) = DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(RXRAT(167),DMUL(0.065,RXRAT(184))),DMUL(0.136,RXRAT(185))),DMUL(0.03,RXRAT(187))),DMUL(0.05,RXRAT(188))),DMUL(0.0002,RXRAT(190))),DMUL(0.0001,RXRAT(191))),DMUL(0.0002,RXRAT(192))),DMUL(0.07,RXRAT(195))),DMUL(0.07,RXRAT(199))),RXRAT(217)),RXRAT(221)),RXRAT(222)),RXRAT(223)),RXRAT(258)),RXRAT(259)),RXRAT(296)),DMUL(0.5,RXRAT(297))),DMUL(0.3,RXRAT(298))),RXRAT(333)),DMUL(0.3,RXRAT(335))),RXRAT(368)),DMUL(2.0,RXRAT(371))),DMUL(1.5,RXRAT(372))),RXRAT(373)),DMUL(0.032,RXRAT(397))),DMUL(0.08,RXRAT(405))),DMUL(0.26,RXRAT(445))),DMUL(0.12,RXRAT(473))); // 1194
    LOSS(42) = DADD(RXRAT(35),RXRAT(140)); // 1223
    PROD(44) = DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DMUL(0.237,RXRAT(193)),DMUL(0.2345,RXRAT(195))),DMUL(0.23,RXRAT(197))),DMUL(0.57,RXRAT(199))),DMUL(0.36,RXRAT(201))),DMUL(0.64,RXRAT(202))),DMUL(0.461,RXRAT(237))),DMUL(0.77,RXRAT(241))),DMUL(0.341,RXRAT(276))),DMUL(0.69,RXRAT(280))),DMUL(0.175,RXRAT(313))),DMUL(0.54,RXRAT(317))),DMUL(0.175,RXRAT(352))),DMUL(0.54,RXRAT(353))); // 1226
    LOSS(44) = DADD(DADD(DADD(RXRAT(38),RXRAT(141)),RXRAT(149)),RXRAT(162)); // 1240
    PROD(45) = DADD(DADD(DMUL(0.33,RXRAT(141)),DMUL(0.33,RXRAT(149))),DMUL(0.33,RXRAT(162))); // 1245
    LOSS(45) = DADD(RXRAT(39),RXRAT(142)); // 1248
    PROD(47) = 0.0; // 1251
    LOSS(47) = RXRAT(75); // 1252
    PROD(48) = RXRAT(75); // 1254
    LOSS(48) = 0.0; // 1255
    PROD(49) = RXRAT(75); // 1257
    LOSS(49) = 0.0; // 1258
    PROD(50) = DADD(DMUL(0.02,RXRAT(144)),DMUL(0.01,RXRAT(145))); // 1260
    LOSS(50) = RXRAT(78); // 1262
    PROD(51) = DADD(DADD(DMUL(0.015,RXRAT(144)),DMUL(0.01,RXRAT(145))),DMUL(0.0665,RXRAT(146))); // 1264
    LOSS(51) = RXRAT(79); // 1267
    PROD(52) = DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(RXRAT(79),DMUL(0.44,RXRAT(130))),RXRAT(140)),DMUL(0.04,RXRAT(144))),DMUL(0.04,RXRAT(145))),DMUL(0.2581,RXRAT(506))),DMUL(0.0794,RXRAT(507))),DMUL(0.039,RXRAT(508))),DMUL(0.184,RXRAT(509))),DMUL(0.0646,RXRAT(510))),DMUL(0.0244,RXRAT(511))),DMUL(0.1068,RXRAT(512))),DMUL(0.0445,RXRAT(513))),DMUL(0.0818,RXRAT(514))),DMUL(0.0297,RXRAT(515))),DMUL(0.0628,RXRAT(516))),DMUL(0.0698,RXRAT(517))),DMUL(0.0786,RXRAT(518))),DMUL(0.0526,RXRAT(519))),DMUL(0.0571,RXRAT(520))),DMUL(0.2266,RXRAT(521))); // 1269
    LOSS(52) = DADD(DADD(DADD(DADD(RXRAT(184),RXRAT(226)),RXRAT(264)),RXRAT(301)),RXRAT(340)); // 1290
    PROD(53) = DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DMUL(2.81e-05,RXRAT(79)),DMUL(0.00134,RXRAT(80))),DMUL(0.152,RXRAT(122))),DMUL(0.2,RXRAT(123))),DMUL(0.152,RXRAT(170))),DMUL(0.2,RXRAT(171))),DMUL(0.149,RXRAT(390))),DMUL(0.00101,RXRAT(391))),DMUL(0.04,RXRAT(407))); // 1296
    LOSS(53) = 0.0; // 1305
    PROD(54) = DMUL(0.006,RXRAT(144)); // 1307
    LOSS(54) = RXRAT(80); // 1308
    PROD(55) = DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(RXRAT(80),DMUL(0.02,RXRAT(144))),DMUL(0.0794,RXRAT(507))),DMUL(0.0925,RXRAT(508))),DMUL(0.184,RXRAT(509))),DMUL(0.1753,RXRAT(510))),DMUL(0.0537,RXRAT(511))),DMUL(0.1068,RXRAT(512))),DMUL(0.1055,RXRAT(513))),DMUL(0.222,RXRAT(514))),DMUL(0.0654,RXRAT(515))),DMUL(0.1489,RXRAT(516))),DMUL(0.1656,RXRAT(517))),DMUL(0.173,RXRAT(518))),DMUL(0.128,RXRAT(519))),DMUL(0.1544,RXRAT(520))); // 1310
    LOSS(55) = DADD(DADD(DADD(DADD(RXRAT(185),RXRAT(227)),RXRAT(265)),RXRAT(302)),RXRAT(341)); // 1326
    PROD(56) = DADD(DMUL(0.25,RXRAT(395)),DMUL(0.17,RXRAT(402))); // 1332
    LOSS(56) = DADD(DADD(RXRAT(81),RXRAT(143)),RXRAT(157)); // 1334
    PROD(57) = RXRAT(81); // 1338
    LOSS(57) = DADD(DADD(DADD(DADD(RXRAT(186),RXRAT(228)),RXRAT(266)),RXRAT(303)),RXRAT(342)); // 1339
    PROD(58) = DADD(DMUL(0.153,RXRAT(89)),DMUL(0.25,RXRAT(400))); // 1345
    LOSS(58) = DADD(DADD(RXRAT(82),RXRAT(144)),RXRAT(158)); // 1347
    PROD(59) = RXRAT(82); // 1351
    LOSS(59) = DADD(DADD(DADD(DADD(RXRAT(187),RXRAT(229)),RXRAT(267)),RXRAT(304)),RXRAT(343)); // 1352
    PROD(60) = 0.0; // 1358
    LOSS(60) = DADD(DADD(RXRAT(83),RXRAT(145)),RXRAT(159)); // 1359
    PROD(61) = RXRAT(83); // 1363
    LOSS(61) = DADD(DADD(DADD(DADD(RXRAT(188),RXRAT(230)),RXRAT(268)),RXRAT(305)),RXRAT(344)); // 1364
    PROD(62) = 0.0; // 1370
    LOSS(62) = RXRAT(84); // 1371
    PROD(63) = DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DMUL(0.35,RXRAT(84)),DMUL(0.28,RXRAT(89))),DMUL(0.37,RXRAT(143))),DMUL(0.03,RXRAT(144))),DMUL(0.028,RXRAT(146))),DMUL(0.15,RXRAT(148))),DMUL(0.45,RXRAT(150))),DMUL(0.07,RXRAT(151))),DMUL(0.044,RXRAT(152))),DMUL(0.25,RXRAT(155))); // 1373
    LOSS(63) = RXRAT(134); // 1383
    PROD(64) = DMUL(0.032,RXRAT(144)); // 1385
    LOSS(64) = RXRAT(85); // 1386
    PROD(65) = DMUL(0.47,RXRAT(85)); // 1388
    LOSS(65) = DADD(DADD(DADD(DADD(RXRAT(189),RXRAT(231)),RXRAT(269)),RXRAT(306)),RXRAT(345)); // 1389
    PROD(66) = DMUL(0.53,RXRAT(85)); // 1395
    LOSS(66) = DADD(RXRAT(122),RXRAT(170)); // 1396
    PROD(67) = 0.0; // 1399
    LOSS(67) = RXRAT(86); // 1400
    PROD(68) = DMUL(0.82,RXRAT(86)); // 1402
    LOSS(68) = DADD(DADD(DADD(DADD(RXRAT(190),RXRAT(232)),RXRAT(270)),RXRAT(307)),RXRAT(346)); // 1403
    PROD(69) = DADD(DADD(DADD(DMUL(0.18,RXRAT(86)),DMUL(0.17,RXRAT(87))),DMUL(0.18,RXRAT(88))),RXRAT(255)); // 1409
    LOSS(69) = DADD(RXRAT(123),RXRAT(171)); // 1413
    PROD(70) = 0.0; // 1416
    LOSS(70) = RXRAT(87); // 1417
    PROD(71) = DMUL(0.83,RXRAT(87)); // 1419
    LOSS(71) = DADD(DADD(DADD(DADD(RXRAT(191),RXRAT(233)),RXRAT(271)),RXRAT(308)),RXRAT(347)); // 1420
    PROD(72) = 0.0; // 1426
    LOSS(72) = RXRAT(88); // 1427
    PROD(73) = DMUL(0.82,RXRAT(88)); // 1429
    LOSS(73) = DADD(DADD(DADD(DADD(RXRAT(192),RXRAT(234)),RXRAT(272)),RXRAT(309)),RXRAT(348)); // 1430
    PROD(74) = 0.0; // 1436
    LOSS(74) = DADD(DADD(RXRAT(89),RXRAT(90)),RXRAT(91)); // 1437
    PROD(75) = DADD(DADD(DMUL(0.045,RXRAT(90)),DMUL(0.13,RXRAT(93))),DMUL(0.05,RXRAT(97))); // 1441
    LOSS(75) = DADD(RXRAT(98),RXRAT(100)); // 1444
    PROD(76) = DMUL(0.555,RXRAT(90)); // 1447
    LOSS(76) = DADD(RXRAT(96),RXRAT(97)); // 1448
    PROD(77) = DADD(RXRAT(91),RXRAT(94)); // 1451
    LOSS(77) = DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(RXRAT(92),RXRAT(93)),RXRAT(273)),RXRAT(310)),RXRAT(349)),RXRAT(379)),RXRAT(382)),RXRAT(385)),RXRAT(388)); // 1453
    PROD(78) = RXRAT(92); // 1463
    LOSS(78) = DADD(RXRAT(94),RXRAT(95)); // 1464
    PROD(79) = DADD(DMUL(0.44,RXRAT(95)),DMUL(0.17,RXRAT(98))); // 1467
    LOSS(79) = DADD(RXRAT(389),RXRAT(427)); // 1469
    PROD(80) = DADD(DMUL(0.14,RXRAT(95)),DMUL(0.02,RXRAT(96))); // 1472
    LOSS(80) = DADD(RXRAT(101),RXRAT(430)); // 1474
    PROD(81) = DADD(DADD(DMUL(0.95,RXRAT(96)),DMUL(0.65,RXRAT(97))),DMUL(0.35,RXRAT(98))); // 1477
    LOSS(81) = DADD(RXRAT(99),RXRAT(431)); // 1480
    PROD(82) = DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(RXRAT(100),DMUL(0.25,RXRAT(264))),DMUL(0.25,RXRAT(265))),DMUL(0.25,RXRAT(267))),DMUL(0.25,RXRAT(268))),DMUL(0.25,RXRAT(273))),DMUL(0.25,RXRAT(284))),DMUL(0.25,RXRAT(285))),DMUL(0.25,RXRAT(286))),DMUL(0.25,RXRAT(287))),DMUL(0.25,RXRAT(288))),DMUL(0.25,RXRAT(289))),DMUL(0.25,RXRAT(290))),DMUL(0.25,RXRAT(297))),DMUL(0.48,RXRAT(377))),DMUL(0.48,RXRAT(378))),DMUL(0.48,RXRAT(379))),DMUL(0.48,RXRAT(380))),DMUL(0.48,RXRAT(381))),DMUL(0.48,RXRAT(382))),DMUL(0.48,RXRAT(383))),DMUL(0.48,RXRAT(384))),DMUL(0.48,RXRAT(385))),DMUL(0.48,RXRAT(386))),DMUL(0.48,RXRAT(387))),DMUL(0.48,RXRAT(388))); // 1483
    LOSS(82) = RXRAT(127); // 1509
    PROD(83) = 0.0; // 1511
    LOSS(83) = DADD(DADD(RXRAT(102),RXRAT(146)),RXRAT(160)); // 1512
    PROD(84) = DMUL(0.975,RXRAT(102)); // 1516
    LOSS(84) = DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(RXRAT(193),RXRAT(235)),RXRAT(274)),RXRAT(311)),RXRAT(350)),RXRAT(377)),RXRAT(380)),RXRAT(383)),RXRAT(386)); // 1517
    PROD(85) = DMUL(0.025,RXRAT(102)); // 1527
    LOSS(85) = DADD(DADD(DADD(DADD(DADD(DADD(RXRAT(194),RXRAT(236)),RXRAT(275)),RXRAT(312)),RXRAT(377)),RXRAT(378)),RXRAT(379)); // 1528
    PROD(86) = 0.0; // 1536
    LOSS(86) = DADD(DADD(RXRAT(103),RXRAT(147)),RXRAT(161)); // 1537
    PROD(87) = DMUL(0.945,RXRAT(103)); // 1541
    LOSS(87) = DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(RXRAT(197),RXRAT(239)),RXRAT(278)),RXRAT(315)),RXRAT(351)),RXRAT(378)),RXRAT(381)),RXRAT(384)),RXRAT(387)); // 1542
    PROD(88) = DMUL(0.055,RXRAT(103)); // 1552
    LOSS(88) = DADD(DADD(DADD(DADD(DADD(DADD(RXRAT(198),RXRAT(240)),RXRAT(279)),RXRAT(316)),RXRAT(380)),RXRAT(381)),RXRAT(382)); // 1553
    PROD(89) = DADD(DMUL(0.23,RXRAT(104)),DMUL(0.2145,RXRAT(146))); // 1561
    LOSS(89) = DADD(DADD(RXRAT(174),RXRAT(201)),RXRAT(243)); // 1563
    PROD(90) = DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DMUL(0.77,RXRAT(104)),DMUL(0.17,RXRAT(105))),RXRAT(108)),DMUL(0.2805,RXRAT(146))),DMUL(0.33,RXRAT(147))),DMUL(0.6,RXRAT(153))),DMUL(0.6,RXRAT(154))),RXRAT(165)),RXRAT(179)); // 1567
    LOSS(90) = DADD(DADD(DADD(DADD(DADD(DADD(DADD(RXRAT(178),RXRAT(204)),RXRAT(246)),RXRAT(283)),RXRAT(320)),DMUL(2.0,RXRAT(337))),RXRAT(355)),RXRAT(375)); // 1576
    PROD(91) = DMUL(0.83,RXRAT(105)); // 1585
    LOSS(91) = DADD(DADD(RXRAT(175),RXRAT(202)),RXRAT(244)); // 1586
    PROD(92) = RXRAT(109); // 1590
    LOSS(92) = DADD(DADD(DADD(DADD(RXRAT(205),RXRAT(247)),RXRAT(284)),RXRAT(321)),RXRAT(356)); // 1591
    PROD(93) = DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(RXRAT(110),DMUL(0.2581,RXRAT(506))),DMUL(0.0794,RXRAT(507))),DMUL(0.039,RXRAT(508))),DMUL(0.184,RXRAT(509))),DMUL(0.0646,RXRAT(510))),DMUL(0.0244,RXRAT(511))),DMUL(0.1068,RXRAT(512))),DMUL(0.0445,RXRAT(513))),DMUL(0.0818,RXRAT(514))),DMUL(0.0297,RXRAT(515))),DMUL(0.0628,RXRAT(516))),DMUL(0.0698,RXRAT(517))),DMUL(0.0786,RXRAT(518))),DMUL(0.0526,RXRAT(519))),DMUL(0.0571,RXRAT(520))),DMUL(0.2266,RXRAT(521))); // 1597
    LOSS(93) = DADD(DADD(DADD(DADD(RXRAT(206),RXRAT(248)),RXRAT(285)),RXRAT(322)),RXRAT(357)); // 1614
    PROD(94) = DADD(DADD(RXRAT(111),DMUL(0.0794,RXRAT(507))),DMUL(0.1068,RXRAT(512))); // 1620
    LOSS(94) = DADD(DADD(DADD(DADD(RXRAT(207),RXRAT(249)),RXRAT(286)),RXRAT(323)),RXRAT(358)); // 1623
    PROD(95) = DADD(DMUL(0.43,RXRAT(113)),DMUL(0.43,RXRAT(392))); // 1629
    LOSS(95) = DADD(DADD(DADD(DADD(RXRAT(209),RXRAT(251)),RXRAT(288)),RXRAT(325)),RXRAT(360)); // 1631
    PROD(96) = RXRAT(114); // 1637
    LOSS(96) = DADD(DADD(DADD(DADD(RXRAT(210),RXRAT(252)),RXRAT(289)),RXRAT(326)),RXRAT(361)); // 1638
    PROD(97) = DMUL(0.687,RXRAT(115)); // 1644
    LOSS(97) = DADD(DADD(DADD(DADD(RXRAT(211),RXRAT(253)),RXRAT(290)),RXRAT(327)),RXRAT(362)); // 1645
    PROD(98) = DADD(DADD(DADD(DADD(DMUL(0.2495,RXRAT(189)),DMUL(0.25,RXRAT(269))),DMUL(0.25,RXRAT(306))),DMUL(0.25,RXRAT(345))),DMUL(0.2,RXRAT(409))); // 1651
    LOSS(98) = DADD(RXRAT(120),RXRAT(155)); // 1656
    PROD(99) = RXRAT(121); // 1659
    LOSS(99) = DADD(DADD(DADD(RXRAT(212),RXRAT(291)),RXRAT(328)),RXRAT(363)); // 1660
    PROD(100) = DADD(DADD(DADD(DMUL(0.17,RXRAT(122)),DMUL(0.16,RXRAT(123))),DMUL(0.85,RXRAT(170))),DMUL(0.08,RXRAT(171))); // 1665
    LOSS(100) = DADD(DADD(DADD(DADD(RXRAT(214),RXRAT(254)),RXRAT(293)),RXRAT(330)),RXRAT(365)); // 1669
    PROD(101) = DADD(DMUL(0.619,RXRAT(122)),DMUL(0.584,RXRAT(123))); // 1675
    LOSS(101) = DADD(RXRAT(124),RXRAT(172)); // 1677
    PROD(102) = DADD(DADD(DADD(DADD(DADD(RXRAT(124),RXRAT(172)),RXRAT(215)),RXRAT(294)),RXRAT(331)),RXRAT(366)); // 1680
    LOSS(102) = DADD(RXRAT(156),RXRAT(223)); // 1686
    PROD(103) = DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DMUL(0.63,RXRAT(262)),DMUL(0.25,RXRAT(263))),DMUL(0.25,RXRAT(264))),DMUL(0.25,RXRAT(265))),DMUL(0.25,RXRAT(266))),DMUL(0.25,RXRAT(267))),DMUL(0.25,RXRAT(268))),DMUL(0.32,RXRAT(269))),DMUL(0.32,RXRAT(270))),DMUL(0.32,RXRAT(271))),DMUL(0.32,RXRAT(272))),DMUL(0.25,RXRAT(273))),DMUL(0.1105,RXRAT(274))),DMUL(0.25,RXRAT(275))),DMUL(0.043,RXRAT(276))),DMUL(0.25,RXRAT(277))),DMUL(0.25,RXRAT(278))),DMUL(0.25,RXRAT(279))),DMUL(0.09,RXRAT(280))),DMUL(0.25,RXRAT(281))),DMUL(0.25,RXRAT(284))),DMUL(0.25,RXRAT(285))),DMUL(0.25,RXRAT(286))),DMUL(0.25,RXRAT(287))),DMUL(0.25,RXRAT(288))),DMUL(0.25,RXRAT(289))),DMUL(0.25,RXRAT(290))),DMUL(0.25,RXRAT(297))),DMUL(0.32,RXRAT(400))),DMUL(0.32,RXRAT(492))),DMUL(0.32,RXRAT(498))),DMUL(0.32,RXRAT(504))),DMUL(0.32,RXRAT(529))); // 1689
    LOSS(103) = RXRAT(125); // 1722
    PROD(104) = DMUL(0.25,RXRAT(263)); // 1724
    LOSS(104) = RXRAT(126); // 1725
    PROD(105) = DMUL(0.25,RXRAT(266)); // 1727
    LOSS(105) = RXRAT(128); // 1728
    PROD(106) = DADD(RXRAT(250),RXRAT(251)); // 1730
    LOSS(106) = RXRAT(133); // 1732
    PROD(107) = DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DMUL(0.06,RXRAT(144)),DMUL(0.017,RXRAT(145))),DMUL(0.0065,RXRAT(146))),DMUL(0.01,RXRAT(147))),DMUL(0.07,RXRAT(151))),DMUL(0.25,RXRAT(155))),DMUL(0.15,RXRAT(245))),DMUL(0.15,RXRAT(246))),DMUL(0.1,RXRAT(282))),DMUL(0.1,RXRAT(283))),DMUL(0.125,RXRAT(284))),DMUL(0.067,RXRAT(287))),DMUL(0.292,RXRAT(289))),DMUL(0.5,RXRAT(300))),DMUL(0.5,RXRAT(301))),DMUL(0.5,RXRAT(302))),DMUL(0.5,RXRAT(303))),DMUL(0.5,RXRAT(304))),DMUL(0.5,RXRAT(305))),DMUL(0.3,RXRAT(306))),DMUL(0.3,RXRAT(307))),DMUL(0.3,RXRAT(308))),DMUL(0.3,RXRAT(309))),DMUL(0.5,RXRAT(310))),DMUL(0.5,RXRAT(312))),DMUL(0.5,RXRAT(314))),DMUL(0.5,RXRAT(316))),DMUL(0.5,RXRAT(318))),DMUL(0.75,RXRAT(321))),DMUL(0.5,RXRAT(322))),DMUL(0.5,RXRAT(323))),DMUL(0.635,RXRAT(324))),DMUL(0.5,RXRAT(325))),DMUL(1.083,RXRAT(326))),DMUL(0.5,RXRAT(327))),DMUL(0.5,RXRAT(334))),DMUL(0.3,RXRAT(401))),DMUL(0.3,RXRAT(493))),DMUL(0.3,RXRAT(499))),DMUL(0.3,RXRAT(505))),DMUL(0.3,RXRAT(530))); // 1734
    LOSS(107) = RXRAT(135); // 1775
    PROD(108) = DMUL(0.36,RXRAT(135)); // 1777
    LOSS(108) = DADD(DADD(DADD(DADD(RXRAT(216),RXRAT(257)),RXRAT(295)),RXRAT(332)),RXRAT(367)); // 1778
    PROD(109) = RXRAT(178); // 1784
    LOSS(109) = DADD(RXRAT(138),RXRAT(179)); // 1785
    PROD(110) = RXRAT(180); // 1788
    LOSS(110) = DADD(DADD(RXRAT(139),RXRAT(173)),RXRAT(181)); // 1789
    PROD(111) = RXRAT(156); // 1793
    LOSS(111) = DADD(DADD(DADD(DADD(RXRAT(215),RXRAT(256)),RXRAT(294)),RXRAT(331)),RXRAT(366)); // 1794
    PROD(112) = DADD(DADD(DADD(DMUL(0.8,RXRAT(157)),DMUL(0.43,RXRAT(158))),DMUL(0.11,RXRAT(159))),DMUL(0.9,RXRAT(403))); // 1800
    LOSS(112) = DADD(DADD(DADD(DADD(DADD(DADD(RXRAT(217),RXRAT(258)),RXRAT(296)),RXRAT(333)),RXRAT(368)),DMUL(2.0,RXRAT(371))),RXRAT(372)); // 1804
    PROD(113) = DADD(DADD(DADD(DMUL(0.2,RXRAT(157)),DMUL(0.57,RXRAT(158))),DMUL(0.89,RXRAT(159))),DMUL(0.1,RXRAT(403))); // 1812
    LOSS(113) = DADD(DADD(DADD(DADD(DADD(DADD(RXRAT(218),RXRAT(259)),RXRAT(297)),RXRAT(334)),RXRAT(369)),RXRAT(372)),DMUL(2.0,RXRAT(373))); // 1816
    PROD(114) = DMUL(0.975,RXRAT(160)); // 1824
    LOSS(114) = DADD(DADD(DADD(DADD(RXRAT(195),RXRAT(237)),RXRAT(276)),RXRAT(313)),RXRAT(352)); // 1825
    PROD(115) = DMUL(0.025,RXRAT(160)); // 1831
    LOSS(115) = DADD(DADD(DADD(DADD(DADD(DADD(RXRAT(196),RXRAT(238)),RXRAT(277)),RXRAT(314)),RXRAT(383)),RXRAT(384)),RXRAT(385)); // 1832
    PROD(116) = DMUL(0.945,RXRAT(161)); // 1840
    LOSS(116) = DADD(DADD(DADD(DADD(RXRAT(199),RXRAT(241)),RXRAT(280)),RXRAT(317)),RXRAT(353)); // 1841
    PROD(117) = DMUL(0.055,RXRAT(161)); // 1847
    LOSS(117) = DADD(DADD(DADD(DADD(DADD(DADD(RXRAT(200),RXRAT(242)),RXRAT(281)),RXRAT(318)),RXRAT(386)),RXRAT(387)),RXRAT(388)); // 1848
    PROD(118) = DADD(DMUL(0.424,RXRAT(170)),DMUL(0.4,RXRAT(171))); // 1856
    LOSS(118) = DADD(DADD(DADD(DADD(RXRAT(219),RXRAT(260)),RXRAT(298)),RXRAT(335)),RXRAT(370)); // 1858
    PROD(119) = DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(RXRAT(174),RXRAT(175)),RXRAT(194)),RXRAT(196)),RXRAT(198)),RXRAT(200)),DMUL(0.64,RXRAT(201))),RXRAT(236)),RXRAT(238)),RXRAT(240)),RXRAT(242)),DMUL(0.25,RXRAT(243))),RXRAT(275)),RXRAT(277)),RXRAT(279)),RXRAT(281)),RXRAT(312)),RXRAT(314)),RXRAT(316)),RXRAT(318)),DMUL(0.96,RXRAT(377))),DMUL(0.96,RXRAT(378))),DMUL(0.96,RXRAT(379))),DMUL(0.96,RXRAT(380))),DMUL(0.96,RXRAT(381))),DMUL(0.96,RXRAT(382))),DMUL(0.96,RXRAT(383))),DMUL(0.96,RXRAT(384))),DMUL(0.96,RXRAT(385))),DMUL(0.96,RXRAT(386))),DMUL(0.96,RXRAT(387))),DMUL(0.96,RXRAT(388))); // 1864
    LOSS(119) = 0.0; // 1896
    PROD(120) = DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DMUL(0.0012,RXRAT(189)),DMUL(0.0013,RXRAT(190))),DMUL(0.28,RXRAT(439))),RXRAT(466)),DMUL(0.16,RXRAT(488))),DMUL(0.0595,RXRAT(489))),DMUL(0.0001,RXRAT(490))),DMUL(0.0594,RXRAT(496))),DMUL(0.0595,RXRAT(497))),DMUL(0.0595,RXRAT(498))),DMUL(0.0595,RXRAT(499))),DMUL(0.0595,RXRAT(502))),DMUL(0.0595,RXRAT(503))),DMUL(0.0595,RXRAT(504))),DMUL(0.0595,RXRAT(505))),DMUL(0.0183,RXRAT(507))),DMUL(0.0455,RXRAT(508))),DMUL(0.0512,RXRAT(510))),DMUL(0.0509,RXRAT(511))),DMUL(0.0246,RXRAT(512))),DMUL(0.0519,RXRAT(513))),DMUL(0.0649,RXRAT(514))),DMUL(0.0668,RXRAT(515))),DMUL(0.0733,RXRAT(516))),DMUL(0.0426,RXRAT(517))),DMUL(0.0724,RXRAT(519))),DMUL(0.1463,RXRAT(520))); // 1898
    LOSS(120) = DMUL(0.9976,RXRAT(518)); // 1925
    PROD(121) = DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DMUL(0.0008,RXRAT(189)),DMUL(0.0006,RXRAT(190))),DMUL(0.3979,RXRAT(231))),DMUL(0.2805,RXRAT(232))),DMUL(0.0121,RXRAT(507))),DMUL(0.0153,RXRAT(508))),DMUL(0.0319,RXRAT(510))),DMUL(0.0122,RXRAT(511))),DMUL(0.032,RXRAT(512))),DMUL(0.0325,RXRAT(513))),DMUL(0.074,RXRAT(514))),DMUL(0.008,RXRAT(515))),DMUL(0.0513,RXRAT(516))),DMUL(0.0526,RXRAT(517))),DMUL(0.048,RXRAT(518))),DMUL(0.009,RXRAT(519))),DMUL(0.0061,RXRAT(520))),DMUL(0.039,RXRAT(521))); // 1927
    LOSS(121) = RXRAT(509); // 1945
    PROD(122) = DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DMUL(0.499,RXRAT(189)),DMUL(0.3651,RXRAT(190))),DMUL(0.3515,RXRAT(191))),DMUL(0.4564,RXRAT(192))),DMUL(0.5,RXRAT(269))),DMUL(0.3659,RXRAT(270))),DMUL(0.3522,RXRAT(271))),DMUL(0.4573,RXRAT(272))),DMUL(0.5,RXRAT(306))),DMUL(0.3659,RXRAT(307))),DMUL(0.3522,RXRAT(308))),DMUL(0.4573,RXRAT(309))),DMUL(0.5,RXRAT(345))),DMUL(0.3659,RXRAT(346))),DMUL(0.3522,RXRAT(347))),DMUL(0.4573,RXRAT(348))),DMUL(0.92,RXRAT(405))),DMUL(0.4,RXRAT(406))),DMUL(0.4693,RXRAT(490))),DMUL(0.4702,RXRAT(491))),DMUL(0.4702,RXRAT(492))),DMUL(0.4702,RXRAT(493))),DMUL(0.4693,RXRAT(496))),DMUL(0.4702,RXRAT(497))),DMUL(0.4702,RXRAT(498))),DMUL(0.4702,RXRAT(499))),DMUL(0.4693,RXRAT(502))),DMUL(0.4702,RXRAT(503))),DMUL(0.4702,RXRAT(504))),DMUL(0.4702,RXRAT(505))); // 1947
    LOSS(122) = RXRAT(407); // 1977
    PROD(123) = DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DMUL(0.0013,RXRAT(191)),DMUL(0.0013,RXRAT(192))),RXRAT(413)),RXRAT(414)),DMUL(0.982,RXRAT(415))),RXRAT(418)),DMUL(0.753,RXRAT(419))),DMUL(0.28,RXRAT(440))),RXRAT(453)),RXRAT(460)),DMUL(0.86,RXRAT(467))),RXRAT(474)),DMUL(0.16,RXRAT(494))),DMUL(0.0595,RXRAT(495))),DMUL(0.0001,RXRAT(496))),DMUL(0.16,RXRAT(500))),DMUL(0.0595,RXRAT(501))),DMUL(0.0398,RXRAT(507))),DMUL(0.0452,RXRAT(508))),DMUL(0.0462,RXRAT(510))),DMUL(0.0518,RXRAT(511))),DMUL(0.0535,RXRAT(512))),DMUL(0.0516,RXRAT(513))),DMUL(0.0585,RXRAT(514))),DMUL(0.0709,RXRAT(515))),DMUL(0.0293,RXRAT(516))),DMUL(0.0456,RXRAT(518))),DMUL(0.1566,RXRAT(519))),DMUL(0.1384,RXRAT(520))),RXRAT(526)); // 1979
    LOSS(123) = DMUL(0.9914,RXRAT(517)); // 2009
    PROD(124) = DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DMUL(0.0006,RXRAT(191)),DMUL(0.0006,RXRAT(192))),DMUL(0.2771,RXRAT(233))),DMUL(0.2805,RXRAT(234))),RXRAT(412)),DMUL(0.0624,RXRAT(507))),DMUL(0.0189,RXRAT(508))),DMUL(0.0194,RXRAT(510))),DMUL(0.0291,RXRAT(511))),DMUL(0.0307,RXRAT(513))),DMUL(0.0631,RXRAT(514))),DMUL(0.0292,RXRAT(515))),DMUL(0.1337,RXRAT(516))),DMUL(0.155,RXRAT(517))),DMUL(0.0881,RXRAT(518))),DMUL(0.0702,RXRAT(519))),DMUL(0.0224,RXRAT(520))),DMUL(0.0114,RXRAT(521))); // 2011
    LOSS(124) = DMUL(0.9989,RXRAT(512)); // 2029
    PROD(125) = DADD(DADD(DADD(RXRAT(212),RXRAT(291)),RXRAT(328)),RXRAT(363)); // 2031
    LOSS(125) = DADD(DADD(DADD(RXRAT(213),RXRAT(292)),RXRAT(329)),RXRAT(364)); // 2035
    PROD(126) = DADD(DADD(DADD(RXRAT(213),RXRAT(292)),RXRAT(329)),RXRAT(364)); // 2040
    LOSS(126) = RXRAT(221); // 2044
    PROD(127) = DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DMUL(0.04,RXRAT(377)),DMUL(0.04,RXRAT(378))),DMUL(0.04,RXRAT(379))),DMUL(0.04,RXRAT(380))),DMUL(0.04,RXRAT(381))),DMUL(0.04,RXRAT(382))),DMUL(0.04,RXRAT(383))),DMUL(0.04,RXRAT(384))),DMUL(0.04,RXRAT(385))),DMUL(0.04,RXRAT(386))),DMUL(0.04,RXRAT(387))),DMUL(0.04,RXRAT(388))); // 2046
    LOSS(127) = 0.0; // 2058
    PROD(128) = 0.0; // 2060
    LOSS(128) = RXRAT(390); // 2061
    PROD(129) = 0.0; // 2063
    LOSS(129) = RXRAT(391); // 2064
    PROD(130) = DADD(DADD(DADD(DADD(DADD(DMUL(0.895,RXRAT(397)),DMUL(0.925,RXRAT(398))),DMUL(0.463,RXRAT(400))),DMUL(0.74,RXRAT(401))),DMUL(0.62,RXRAT(402))),DMUL(0.9,RXRAT(403))); // 2066
    LOSS(130) = DADD(DADD(DADD(RXRAT(392),RXRAT(393)),RXRAT(394)),RXRAT(395)); // 2072
    PROD(131) = 0.0; // 2077
    LOSS(131) = DADD(DADD(RXRAT(396),RXRAT(402)),RXRAT(403)); // 2078
    PROD(132) = DMUL(0.667,RXRAT(396)); // 2082
    LOSS(132) = DADD(DADD(DADD(DADD(RXRAT(397),RXRAT(398)),RXRAT(399)),RXRAT(400)),RXRAT(401)); // 2083
    PROD(133) = DADD(DADD(DADD(DMUL(0.072,RXRAT(397)),DMUL(0.075,RXRAT(398))),DMUL(0.037,RXRAT(400))),DMUL(0.06,RXRAT(401))); // 2089
    LOSS(133) = DADD(DADD(RXRAT(404),RXRAT(408)),RXRAT(409)); // 2093
    PROD(134) = DMUL(0.51,RXRAT(404)); // 2097
    LOSS(134) = DADD(RXRAT(405),RXRAT(406)); // 2098
    PROD(135) = 0.0; // 2101
    LOSS(135) = RXRAT(410); // 2102
    PROD(136) = 0.0; // 2104
    LOSS(136) = DADD(DADD(RXRAT(411),RXRAT(415)),RXRAT(416)); // 2105
    PROD(137) = RXRAT(411); // 2109
    LOSS(137) = DADD(DADD(RXRAT(412),RXRAT(413)),RXRAT(414)); // 2110
    PROD(138) = DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DMUL(0.018,RXRAT(415)),RXRAT(458)),RXRAT(465)),DMUL(0.14,RXRAT(471))),RXRAT(472)),RXRAT(479)),RXRAT(484)),RXRAT(485)),RXRAT(486)),DMUL(0.0088,RXRAT(510))),DMUL(0.7261,RXRAT(511))),DMUL(0.1156,RXRAT(513))),DMUL(0.0004,RXRAT(514))),DMUL(0.3349,RXRAT(515))),DMUL(0.0104,RXRAT(516))),DMUL(0.0009,RXRAT(517))),DMUL(0.0006,RXRAT(519))); // 2114
    LOSS(138) = DMUL(0.7859,RXRAT(508)); // 2131
    PROD(139) = RXRAT(416); // 2133
    LOSS(139) = DADD(DADD(RXRAT(417),RXRAT(418)),RXRAT(419)); // 2134
    PROD(140) = DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(RXRAT(417),DMUL(0.28,RXRAT(443))),RXRAT(456)),RXRAT(463)),DMUL(0.14,RXRAT(469))),DMUL(0.86,RXRAT(470))),RXRAT(477)),RXRAT(482)),DMUL(0.9048,RXRAT(495))),DMUL(0.0456,RXRAT(508))),DMUL(0.0104,RXRAT(510))),DMUL(0.0454,RXRAT(511))),DMUL(0.0007,RXRAT(514))),DMUL(0.0766,RXRAT(515))),DMUL(0.0403,RXRAT(516))),DMUL(0.0155,RXRAT(517))),DMUL(0.0153,RXRAT(519))); // 2138
    LOSS(140) = DMUL(0.9976,RXRAT(513)); // 2155
    PROD(141) = DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DMUL(0.247,RXRAT(419)),DMUL(0.14,RXRAT(468))),RXRAT(481)),DMUL(0.9048,RXRAT(489))),DMUL(0.0018,RXRAT(496))),DMUL(0.9048,RXRAT(501))),DMUL(0.0388,RXRAT(507))),DMUL(0.0314,RXRAT(508))),DMUL(0.051,RXRAT(510))),DMUL(0.0234,RXRAT(511))),DMUL(0.0395,RXRAT(513))),DMUL(0.0277,RXRAT(515))),DMUL(0.0511,RXRAT(516))),DMUL(0.1051,RXRAT(517))),DMUL(0.0916,RXRAT(518))),DMUL(0.1038,RXRAT(519))),DMUL(0.0503,RXRAT(520))); // 2157
    LOSS(141) = DMUL(0.9994,RXRAT(514)); // 2174
    PROD(142) = DADD(RXRAT(420),RXRAT(421)); // 2176
    LOSS(142) = 0.0; // 2178
    PROD(143) = RXRAT(427); // 2180
    LOSS(143) = DADD(RXRAT(428),RXRAT(429)); // 2181
    PROD(144) = RXRAT(428); // 2184
    LOSS(144) = 0.0; // 2185
    PROD(145) = 0.0; // 2187
    LOSS(145) = RXRAT(429); // 2188
    PROD(146) = RXRAT(429); // 2190
    LOSS(146) = 0.0; // 2191
    PROD(147) = RXRAT(430); // 2193
    LOSS(147) = 0.0; // 2194
    PROD(148) = RXRAT(431); // 2196
    LOSS(148) = 0.0; // 2197
    PROD(149) = 0.0; // 2199
    LOSS(149) = RXRAT(432); // 2200
    PROD(150) = RXRAT(432); // 2202
    LOSS(150) = DADD(DADD(RXRAT(439),RXRAT(446)),RXRAT(453)); // 2203
    PROD(151) = 0.0; // 2207
    LOSS(151) = RXRAT(433); // 2208
    PROD(152) = RXRAT(433); // 2210
    LOSS(152) = DADD(DADD(RXRAT(440),RXRAT(447)),RXRAT(454)); // 2211
    PROD(153) = 0.0; // 2215
    LOSS(153) = RXRAT(434); // 2216
    PROD(154) = RXRAT(434); // 2218
    LOSS(154) = DADD(DADD(RXRAT(441),RXRAT(448)),RXRAT(455)); // 2219
    PROD(155) = 0.0; // 2223
    LOSS(155) = RXRAT(435); // 2224
    PROD(156) = RXRAT(435); // 2226
    LOSS(156) = DADD(DADD(RXRAT(442),RXRAT(449)),RXRAT(456)); // 2227
    PROD(157) = 0.0; // 2231
    LOSS(157) = RXRAT(436); // 2232
    PROD(158) = RXRAT(436); // 2234
    LOSS(158) = DADD(DADD(RXRAT(443),RXRAT(450)),RXRAT(457)); // 2235
    PROD(159) = 0.0; // 2239
    LOSS(159) = RXRAT(437); // 2240
    PROD(160) = RXRAT(437); // 2242
    LOSS(160) = DADD(DADD(RXRAT(444),RXRAT(451)),RXRAT(458)); // 2243
    PROD(161) = 0.0; // 2247
    LOSS(161) = RXRAT(438); // 2248
    PROD(162) = DADD(DMUL(0.72,RXRAT(439)),RXRAT(446)); // 2250
    LOSS(162) = DADD(DADD(DADD(RXRAT(460),RXRAT(467)),RXRAT(474)),RXRAT(481)); // 2252
    PROD(163) = DADD(DMUL(0.72,RXRAT(440)),RXRAT(447)); // 2257
    LOSS(163) = DADD(DADD(DADD(RXRAT(461),RXRAT(468)),RXRAT(475)),RXRAT(482)); // 2259
    PROD(164) = DADD(DMUL(0.72,RXRAT(441)),RXRAT(448)); // 2264
    LOSS(164) = DADD(DADD(DADD(RXRAT(462),RXRAT(469)),RXRAT(476)),RXRAT(483)); // 2266
    PROD(165) = DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DMUL(0.28,RXRAT(441)),RXRAT(454)),RXRAT(461)),DMUL(0.14,RXRAT(467))),DMUL(0.86,RXRAT(468))),RXRAT(475)),RXRAT(487)),DMUL(0.0018,RXRAT(490))),DMUL(0.0018,RXRAT(502))),DMUL(0.0491,RXRAT(507))),DMUL(0.0459,RXRAT(508))),DMUL(0.0512,RXRAT(510))),DMUL(0.0624,RXRAT(511))),DMUL(0.066,RXRAT(512))),DMUL(0.0539,RXRAT(513))),DMUL(0.0227,RXRAT(514))),DMUL(0.0651,RXRAT(515))),DMUL(0.0535,RXRAT(517))),DMUL(0.0972,RXRAT(518))),DMUL(0.165,RXRAT(519))),DMUL(0.0879,RXRAT(520))); // 2271
    LOSS(165) = DMUL(0.9764,RXRAT(516)); // 2292
    PROD(166) = DADD(DMUL(0.72,RXRAT(442)),RXRAT(449)); // 2294
    LOSS(166) = DADD(DADD(DADD(RXRAT(463),RXRAT(470)),RXRAT(477)),RXRAT(484)); // 2296
    PROD(167) = DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DMUL(0.28,RXRAT(442)),RXRAT(455)),RXRAT(462)),DMUL(0.86,RXRAT(469))),RXRAT(476)),DMUL(0.0199,RXRAT(508))),DMUL(0.0075,RXRAT(510))),DMUL(0.0352,RXRAT(511))),DMUL(0.0215,RXRAT(513))),DMUL(0.0068,RXRAT(516))),DMUL(0.0013,RXRAT(517))),DMUL(0.0073,RXRAT(518))),DMUL(0.0031,RXRAT(519))),DMUL(0.0022,RXRAT(520))); // 2301
    LOSS(167) = DMUL(0.9882,RXRAT(515)); // 2315
    PROD(168) = DADD(DMUL(0.72,RXRAT(443)),RXRAT(450)); // 2317
    LOSS(168) = DADD(DADD(DADD(RXRAT(464),RXRAT(471)),RXRAT(478)),RXRAT(485)); // 2319
    PROD(169) = DADD(DMUL(0.72,RXRAT(444)),RXRAT(451)); // 2324
    LOSS(169) = DADD(DADD(DADD(RXRAT(465),RXRAT(472)),RXRAT(479)),RXRAT(486)); // 2326
    PROD(170) = DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DMUL(0.28,RXRAT(444)),RXRAT(457)),RXRAT(464)),DMUL(0.14,RXRAT(470))),DMUL(0.86,RXRAT(471))),RXRAT(478)),RXRAT(483)),DMUL(0.0096,RXRAT(508))),DMUL(0.0046,RXRAT(513))),DMUL(0.0758,RXRAT(515))),DMUL(0.0013,RXRAT(516))); // 2331
    LOSS(170) = DMUL(0.993,RXRAT(511)); // 2342
    PROD(171) = DADD(DMUL(0.74,RXRAT(445)),RXRAT(452)); // 2344
    LOSS(171) = DADD(DADD(DADD(RXRAT(466),RXRAT(473)),RXRAT(480)),RXRAT(487)); // 2346
    PROD(172) = 0.0; // 2351
    LOSS(172) = RXRAT(488); // 2352
    PROD(173) = DMUL(0.84,RXRAT(488)); // 2354
    LOSS(173) = DADD(DADD(DADD(DADD(RXRAT(489),RXRAT(490)),RXRAT(491)),RXRAT(492)),RXRAT(493)); // 2355
    PROD(174) = DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DMUL(0.0357,RXRAT(489)),DMUL(0.0357,RXRAT(495))),DMUL(0.0001,RXRAT(496))),DMUL(0.5638,RXRAT(508))),DMUL(0.0071,RXRAT(509))),DMUL(0.4025,RXRAT(510))),DMUL(0.119,RXRAT(511))),DMUL(0.1165,RXRAT(512))),DMUL(0.4579,RXRAT(513))),DMUL(0.1924,RXRAT(514))),DMUL(0.134,RXRAT(515))),DMUL(0.1726,RXRAT(516))),DMUL(0.0765,RXRAT(517))),DMUL(0.0167,RXRAT(518))),DMUL(0.0103,RXRAT(519))),DMUL(0.0008,RXRAT(521))); // 2361
    LOSS(174) = DMUL(0.8023,RXRAT(507)); // 2377
    PROD(175) = DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DMUL(0.0001,RXRAT(490)),DMUL(0.0152,RXRAT(507))),DMUL(0.0298,RXRAT(508))),DMUL(0.0305,RXRAT(511))),DMUL(0.0183,RXRAT(512))),DMUL(0.0657,RXRAT(513))),DMUL(0.0452,RXRAT(514))),DMUL(0.1193,RXRAT(515))),DMUL(0.1118,RXRAT(516))),DMUL(0.0489,RXRAT(517))),DMUL(0.0246,RXRAT(518))),DMUL(0.0146,RXRAT(519))),DMUL(0.0049,RXRAT(520))); // 2379
    LOSS(175) = DMUL(0.9924,RXRAT(510)); // 2392
    PROD(176) = 0.0; // 2394
    LOSS(176) = RXRAT(494); // 2395
    PROD(177) = DMUL(0.84,RXRAT(494)); // 2397
    LOSS(177) = DADD(DADD(DADD(DADD(RXRAT(495),RXRAT(496)),RXRAT(497)),RXRAT(498)),RXRAT(499)); // 2398
    PROD(178) = 0.0; // 2404
    LOSS(178) = RXRAT(500); // 2405
    PROD(179) = DMUL(0.84,RXRAT(500)); // 2407
    LOSS(179) = DADD(DADD(DADD(DADD(RXRAT(501),RXRAT(502)),RXRAT(503)),RXRAT(504)),RXRAT(505)); // 2408
    PROD(180) = DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DMUL(0.0357,RXRAT(501)),DMUL(0.0001,RXRAT(502))),DMUL(0.464,RXRAT(507))),DMUL(0.1041,RXRAT(508))),DMUL(0.2036,RXRAT(509))),DMUL(0.2792,RXRAT(510))),DMUL(0.0074,RXRAT(511))),DMUL(0.2822,RXRAT(512))),DMUL(0.0659,RXRAT(513))),DMUL(0.1778,RXRAT(514))),DMUL(0.0023,RXRAT(515))),DMUL(0.0445,RXRAT(516))),DMUL(0.0317,RXRAT(517))),DMUL(0.0117,RXRAT(518))),DMUL(0.1188,RXRAT(521))); // 2414
    LOSS(180) = DMUL(0.9146,RXRAT(506)); // 2429
    PROD(181) = DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DADD(DMUL(0.0325,RXRAT(508)),DMUL(0.0138,RXRAT(510))),DMUL(0.0347,RXRAT(511))),DMUL(0.0371,RXRAT(513))),DMUL(0.0174,RXRAT(514))),DMUL(0.0423,RXRAT(515))),DMUL(0.0523,RXRAT(516))),DMUL(0.0582,RXRAT(517))),DMUL(0.0479,RXRAT(518))),DMUL(0.0432,RXRAT(520))); // 2431
    LOSS(181) = DMUL(0.9938,RXRAT(519)); // 2441
    PROD(182) = DADD(DADD(DADD(DADD(DADD(DADD(DADD(DMUL(0.0369,RXRAT(508)),DMUL(0.0748,RXRAT(511))),DMUL(0.0421,RXRAT(513))),DMUL(0.0911,RXRAT(515))),DMUL(0.0595,RXRAT(516))),DMUL(0.0661,RXRAT(517))),DMUL(0.0745,RXRAT(518))),DMUL(0.1398,RXRAT(519))); // 2443
    LOSS(182) = DMUL(0.9043,RXRAT(520)); // 2451
    PROD(183) = 0.0; // 2453
    LOSS(183) = RXRAT(522); // 2454
    PROD(184) = 0.0; // 2456
    LOSS(184) = RXRAT(523); // 2457
    PROD(185) = DADD(RXRAT(523),RXRAT(524)); // 2459
    LOSS(185) = 0.0; // 2461
    PROD(186) = 0.0; // 2463
    LOSS(186) = RXRAT(524); // 2464
    PROD(187) = 0.0; // 2466
    LOSS(187) = RXRAT(525); // 2467
    PROD(188) = RXRAT(525); // 2469
    LOSS(188) = DADD(DADD(DADD(DADD(RXRAT(526),RXRAT(527)),RXRAT(528)),RXRAT(529)),RXRAT(530)); // 2470
    return; // 2476
}
