// SPDX-License-Identifier: Apache-2.0
// IFS turbulent diffusion (EDMF), one column per thread, in binary64: a transcription of OpenIFS CY48R1.1
// (C) Copyright 1990- ECMWF, Apache License 2.0 (licenses/LICENSE-OpenIFS-Apache-2.0.txt,
// licenses/NOTICE-ECMWF-OpenIFS.txt), arpifs/phys_ec:
//   ifs_vdf_core_column -- VDFMAIN with the IFS flux boundary condition (LSFCFLX) and the over-implicit
//     scheme (LWDS off, RVDIFTS), less its surface calls (SURFEXCDRIVER, SURFSEB, SURFPP, whose results
//     arrive as the surface seam) and less the updraft (VDFHGHTN, whose results arrive as inputs): section
//     3 (slg, qt), 5.4 (flux boundary condition), VDFDPBL, 5.6 (the cloudy-PBL correction), VDFEXCU,
//     5.8, VDFTOFDC, VDFDIFM, VDFDIFH (its flux-boundary-condition branch; SURFSEB's words are all
//     overwritten there), VDFINCR, sections 9, 11 (T, q tendencies and the humidity floor) and 12.
// Every expression keeps the Fortran's operation order (gfortran -O2, x86-64 baseline, no contraction:
// compile with --fmad=false); pow, exp and log are glibc's words (glibc_pow, glibc_exp, glibc_log).
// Level arrays are (nlev, ncol), index (k - 1) * ncol + col for Fortran level k (1 = model top);
// half-level arrays (nlev + 1, ncol), index k * ncol + col for Fortran half level k = 0..nlev.
// Inputs and outputs travel as slot-stacked blocks (slot s of a level block at s * nlev * ncol).

#define VDF_LEV(a, s, k) (a)[((long long)(s) * nlev + (k) - 1) * ncol + col]
#define VDF_HALF(a, s, k) (a)[((long long)(s) * (nlev + 1) + (k)) * ncol + col]
#define VDF_COL(a, s) (a)[(long long)(s) * ncol + col]
// per-column workspace: slot s, Fortran index k (0..nlev + 1)
#define VDF_W(s, k) ws[((long long)(s) * (nlev + 2) + (k)) * ncol + col]

__device__ __forceinline__ double vdf_max(double a, double b) { return a > b ? a : b; }
__device__ __forceinline__ double vdf_min(double a, double b) { return a < b ? a : b; }
__device__ __forceinline__ double vdf_sign(double a, double b) { return b >= 0.0 ? fabs(a) : -fabs(a); }

// level inputs
#define LI_UM1 0
#define LI_VM1 1
#define LI_TM1 2
#define LI_QM1 3
#define LI_LM1 4
#define LI_IM1 5
#define LI_GEOM1 6
#define LI_HRLW 7
#define LI_HRSW 8
#define LI_SOTEU 9
#define LI_SOTEV 10
#define LI_SOBETA 11
#define LI_TE 12
#define LI_QE 13
#define LI_LE 14
#define LI_IE 15
#define LI_VOM 16
#define LI_VOL 17
#define LI_RI 18
#define VDF_LI 19
// half-level inputs
#define HI_APHM1 0
#define HI_GEOH 1
#define HI_MFLX 2
#define HI_SLGUH 3
#define HI_QTUH 4
#define HI_UUH 5
#define HI_VUH 6
#define VDF_HI 7
// column inputs
#define CI_Z0M 0
#define CI_SIGFLT 1
#define CI_UCURR 2
#define CI_VCURR 3
#define CI_KMFL 4
#define CI_CFMLEV 5
#define CI_KHLEV 6
#define CI_EVAPSNW 7
#define CI_FRTI7 8
#define CI_TSKTI1 9
#define CI_TSKTI7 10
#define CI_EXTSHF 11
#define CI_EXTLHF 12
#define CI_KHVFL 13
#define CI_ZINV 14
#define CI_DIFTS 15
#define CI_DIFTQ 16
#define VDF_CI 17
// integer column inputs (the updraft's; IINV, ICBASE, ICTOP are Fortran level numbers)
#define II_PBLTYPE 0
#define II_INV 1
#define II_CBASE 2
#define II_CTOP 3
#define VDF_II 4
// level outputs
#define LO_TE 0
#define LO_QE 1
#define LO_LE 2
#define LO_IE 3
#define LO_VOM 4
#define LO_VOL 5
#define LO_KH 6
#define LO_KM 7
#define LO_CFM 8
#define LO_CFH 9
#define LO_TOFDC 10
#define LO_DISGW3D 11
#define LO_UDIF 12
#define LO_VDIF 13
#define LO_SLGDIF 14
#define LO_QTDIF 15
#define LO_SLGE 16
#define LO_QTE 17
#define LO_SLGEWODIS 18
#define VDF_LO 19
// half-level outputs
#define HO_DIFTS 0
#define HO_DIFTQ 1
#define HO_DIFTL 2
#define HO_DIFTI 3
#define HO_STRTU 4
#define HO_STRTV 5
#define HO_STRSOU 6
#define HO_STRSOV 7
#define VDF_HO 8
// column outputs
#define CO_PBLH 0
#define CO_ZINV 1
#define CO_VDIS 2
#define CO_VDISG 3
#define CO_TOFDU 4
#define CO_TOFDV 5
#define CO_KHFL 6
#define CO_KQFL 7
#define VDF_CO 8
// integer column outputs (after the cloudy-PBL correction)
#define IO_PBLTYPE 0
#define IO_INV 1
#define IO_CBASE 2
#define IO_CTOP 3
#define VDF_IO 4

// workspace slots (each nlev + 2 long)
#define W_CPTGZ 0
#define W_SLGM1 1
#define W_QTM1 2
#define W_SLGEA 3
#define W_QTEA 4
#define W_MFLX 5
#define W_1DP 6
#define W_AA 7
#define W_BB 8
#define W_CC 9
#define W_GAM 10
#define W_UYY 11
#define W_VYY 12
#define W_DTUTOFD 13
#define W_DTVTOFD 14
#define W_DTUSO 15
#define W_DTVSO 16
#define W_DTUVDF 17
#define W_DTVVDF 18
#define W_SLGEVDF 19
#define W_QTEVDF 20
#define W_DIFTSLG 21
#define W_DIFTQT 22
#define W_STRTOFDU 23
#define W_STRTOFDV 24
#define W_MSL 25
#define W_MQT 26
#define VDF_WS 27

// Constants, as SETUP_CONSTANTS, SUPHEC, SUVDF, SUVDFS and PARPHY form them (the launcher fills them).
struct VdfConst {
    double rg, rd, rcpd, retv, rlvtt, rlstt, rvtmp2, rplrg, rpldare;
    double rkap, repdu2, repust, rcdhalf, rlam, rtofdalpha, repqmi, rvdifts;
};

extern "C" __global__ void ifs_vdf_core_column(
    const int ncol, const int nlev, const int njkt6, const double ptsphy,
    const double* __restrict__ cst,
    const double* __restrict__ lin, const double* __restrict__ hin, const double* __restrict__ cin,
    const int* __restrict__ iin,
    double* __restrict__ lout, double* __restrict__ hout, double* __restrict__ cout, int* __restrict__ iout,
    double* __restrict__ ws)
{
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= ncol) return;
    const int KLEV = nlev;
    const double RG = cst[0], RD = cst[1], RCPD = cst[2], RETV = cst[3], RLVTT = cst[4], RLSTT = cst[5];
    const double RVTMP2 = cst[6], RPLRG = cst[7], RPLDARE = cst[8], RKAP = cst[9], REPDU2 = cst[10];
    const double ZREPUST = cst[11], RCDHALF = cst[12], RLAM = cst[13], RTOFDALPHA = cst[14];
    const double REPQMI = cst[15], RVDIFTS = cst[16];
#define UM1(k) VDF_LEV(lin, LI_UM1, k)
#define VM1(k) VDF_LEV(lin, LI_VM1, k)
#define TM1(k) VDF_LEV(lin, LI_TM1, k)
#define QM1(k) VDF_LEV(lin, LI_QM1, k)
#define LM1(k) VDF_LEV(lin, LI_LM1, k)
#define IM1(k) VDF_LEV(lin, LI_IM1, k)
#define GEOM1(k) VDF_LEV(lin, LI_GEOM1, k)
#define APHM1(k) VDF_HALF(hin, HI_APHM1, k)
#define GEOH(k) VDF_HALF(hin, HI_GEOH, k)
#define CFM(k) VDF_LEV(lout, LO_CFM, k)
#define CFH(k) VDF_LEV(lout, LO_CFH, k)
    const double ZEPSILON = 100.0 * 2.220446049250313e-16;
    const double ZRG = 1.0 / RG;
    const int ILEV = 1;

    // 1.2 dry static energy
    for (int jk = ILEV; jk <= KLEV; ++jk)
        VDF_W(W_CPTGZ, jk) = GEOM1(jk) + TM1(jk) * RCPD * (1.0 + RVTMP2 * QM1(jk));
    // 3. slg, qt
    for (int jk = ILEV; jk <= KLEV; ++jk) {
        const double slgm1 = VDF_W(W_CPTGZ, jk) - RLVTT * LM1(jk);
        VDF_W(W_SLGM1, jk) = slgm1;
        const double slge = RCPD * ((1.0 + RVTMP2 * QM1(jk)) * VDF_LEV(lin, LI_TE, jk)
                                    + RVTMP2 * TM1(jk) * VDF_LEV(lin, LI_QE, jk))
                            - RLVTT * VDF_LEV(lin, LI_LE, jk);
        VDF_LEV(lout, LO_SLGE, jk) = slge;
        VDF_W(W_QTM1, jk) = QM1(jk) + LM1(jk);
        const double qte = VDF_LEV(lin, LI_QE, jk) + VDF_LEV(lin, LI_LE, jk);
        VDF_LEV(lout, LO_QTE, jk) = qte;
        VDF_W(W_SLGEA, jk) = slge;
        VDF_W(W_QTEA, jk) = qte;
    }
    // 5.4 the flux boundary condition
    double ZKHFL, ZKQFL;
    {
        const double zrho = APHM1(KLEV) / (RD * TM1(KLEV) * (1.0 + RETV * QM1(KLEV)));
        ZKHFL = VDF_COL(cin, CI_EXTSHF) / (RCPD * (1.0 + RVTMP2 * QM1(KLEV))) / zrho;
        ZKQFL = VDF_COL(cin, CI_EXTLHF) / RLVTT / zrho;
    }
    VDF_COL(cout, CO_KHFL) = ZKHFL;
    VDF_COL(cout, CO_KQFL) = ZKQFL;
    const double ZKMFL = VDF_COL(cin, CI_KMFL);
    const double ZKHVFL = VDF_COL(cin, CI_KHVFL);

    // 5.5 VDFDPBL
    double PBLH;
    {
        const double ZPARZI = 1000.0 / RPLRG;
        const double ZEPS = 1.E-10;
        const double zsvbot = RCPD * TM1(KLEV) * (1.0 + RETV * QM1(KLEV)) + GEOM1(KLEV);
        PBLH = ZPARZI;
        double zri = 0.0;
        const double zsvbotp = zsvbot + ZEPS;
        for (int jk = KLEV - 1; jk >= 1; --jk) {
            const double zsv = RCPD * TM1(jk) * (1.0 + RETV * QM1(jk)) + GEOM1(jk);
            const double zdu2 = vdf_max(REPDU2, UM1(jk) * UM1(jk) + VM1(jk) * VM1(jk));
            const double zdroro = (zsv - zsvbotp) / (zsv - GEOM1(jk));
            const double zrilev = (GEOM1(jk) - GEOM1(KLEV)) * zdroro / zdu2;
            if (zrilev > 0.25) {
                PBLH = ((zrilev - 0.25) * GEOM1(jk + 1) + (0.25 - zri) * GEOM1(jk)) / ((zrilev - zri) * RG);
                break;
            }
            zri = zrilev;
        }
    }

    // 5.6 the updraft's results, then the correction for an unstable PBL of type 1 with cloud or fog
    int KPBLTYPE = VDF_COL(iin, II_PBLTYPE);
    int IINV = VDF_COL(iin, II_INV), ICBASE = VDF_COL(iin, II_CBASE), ICTOP = VDF_COL(iin, II_CTOP);
    double PZINV = VDF_COL(cin, CI_ZINV);
    {
        double zlimin = 0.0;
        bool llfirst = true;
        const bool lltest = KPBLTYPE == 1 && PZINV < 200.0 && ZKHVFL * RCPD > -20.0;
        for (int jk = KLEV; jk >= njkt6; --jk) {
            if (GEOH(jk) * ZRG <= vdf_max(PBLH, PZINV) && lltest) {
                if (LM1(jk) + IM1(jk) > zlimin) {
                    PZINV = GEOM1(jk) * ZRG;
                    if (llfirst) ICBASE = jk;
                    llfirst = false;
                    ICTOP = jk;
                    IINV = jk;
                    KPBLTYPE = 2;
                    zlimin = LM1(jk) + IM1(jk);
                }
            }
        }
    }
    VDF_COL(iout, IO_PBLTYPE) = KPBLTYPE;
    VDF_COL(iout, IO_INV) = IINV;
    VDF_COL(iout, IO_CBASE) = ICBASE;
    VDF_COL(iout, IO_CTOP) = ICTOP;
    VDF_COL(cout, CO_ZINV) = PZINV;
    VDF_COL(cout, CO_PBLH) = PBLH;

    // 5.7 VDFEXCU
    CFM(KLEV) = VDF_COL(cin, CI_CFMLEV);
    VDF_LEV(lout, LO_KH, KLEV) = VDF_COL(cin, CI_KHLEV);
    {
        const double ZENTRSFC = 0.2, ZENTRRAD = 0.2, ZEPS = 1.E-10, ZRICRI = 0.25, ZLMIN = 30.0;
        const double ZCONS13 = 1.0 / 3.0;
        const double ZRCPD = 1.0 / RCPD;
        const double ZPRKAP = 1.0;
        const double zust = vdf_max(sqrt(ZKMFL), ZREPUST);
        const int iinv = IINV - 1;
        double zl = 1.0;
        if (ZKHVFL < 0.0) {
            zl = zust * zust * zust * TM1(KLEV) / (RKAP * ZPRKAP * RG * (ZKHVFL - ZEPS));
            zl = vdf_sign(vdf_max(ZEPSILON, fabs(zl)), zl);
        }
        double zdradflx = 0.0;
        if (KPBLTYPE == 2) {
            const int jk = iinv;
            zdradflx = -(vdf_min(VDF_LEV(lin, LI_HRLW, jk) + VDF_LEV(lin, LI_HRSW, jk),
                                 VDF_LEV(lin, LI_HRLW, jk - 1) + VDF_LEV(lin, LI_HRSW, jk - 1)))
                       * (GEOH(jk - 1) - GEOH(jk)) * ZRG;
            zdradflx = vdf_max(zdradflx / RPLDARE, 0.0);
        }
        double zpblheight = 0.0, zrib = 0.0;
        const double zsvbot = RCPD * TM1(KLEV) * (1.0 + RETV * QM1(KLEV)) + GEOM1(KLEV) + ZEPS;
        if (ZKHVFL > 0.0) {
            for (int jk = KLEV - 1; jk >= 1; --jk) {
                const double zsv = RCPD * TM1(jk) * (1.0 + RETV * QM1(jk)) + GEOM1(jk);
                const double zdu2 = vdf_max(REPDU2, UM1(jk) * UM1(jk) + VM1(jk) * VM1(jk));
                const double zdroro = (zsv - zsvbot) / (zsv - GEOM1(jk));
                const double zrilev = (GEOM1(jk) - GEOM1(KLEV)) * zdroro / zdu2;
                if (zrilev > ZRICRI) {
                    zpblheight = ((zrilev - ZRICRI) * GEOM1(jk + 1) + (ZRICRI - zrib) * GEOM1(jk))
                                 / ((zrilev - zrib) * RG);
                    zrib = zrilev;
                    break;
                }
                zrib = zrilev;
            }
        }
        const double pz0mm = VDF_COL(cin, CI_Z0M);
        for (int jk = KLEV - 1; jk >= 1; --jk) {
            double pcfm = 0.0, pcfh = 0.0;
            const double zmgeom = GEOM1(jk) - GEOM1(jk + 1);
            const double du = UM1(jk) - UM1(jk + 1), dv = VM1(jk) - VM1(jk + 1);
            const double zdu2 = vdf_max(REPDU2, du * du + dv * dv);
            const double zdudz = sqrt(zdu2) / zmgeom * RG;
            const double zri = VDF_LEV(lin, LI_RI, jk);
            const double zzh = 0.5 * ZRG * (GEOM1(jk) + GEOM1(jk + 1)) + pz0mm;
            double zklent;
            if (zri > 0.0) {
                if (GEOM1(jk) * ZRG <= zpblheight) {
                    zklent = vdf_max(ZLMIN, 0.1 * zpblheight * RPLRG);
                    zklent = vdf_min(300.0, zklent);
                } else {
                    zklent = ZLMIN;
                }
                zklent = zklent / RPLRG;
                const double zk = RKAP * ZPRKAP * zzh;
                const double zklen2 = zk * zklent / (zk + zklent);
                const double zscf = sqrt(1.0 + zri);
                const double ziflt_m = 1.0 / (1.0 + 10.0 * zri / zscf);
                const double ziflt_h = 1.0 / (1.0 + 10.0 * zri * zscf);
                pcfm = zdudz * (zklen2 * zklen2) * ziflt_m;
                pcfh = zdudz * (zklen2 * zklen2) * ziflt_h;
            } else {
                zklent = RLAM;
                const double zk = RKAP * ZPRKAP * zzh;
                const double zklen2 = zk * zklent / (zk + zklent);
                const double zsq = sqrt(1.0 - RCDHALF * zri);
                const double zphim = 1.0 / sqrt(zsq);
                const double zphih = 1.0 / zsq;
                const double zifmom = 1.0 / (zphim * zphim);
                const double zifmoh = 1.0 / (zphim * zphih);
                pcfm = zdudz * (zklen2 * zklen2) * zifmom;
                pcfh = zdudz * (zklen2 * zklen2) * zifmoh;
            }
            if (jk > iinv && iinv < KLEV - 1) {
                const double zz = GEOH(jk) * ZRG;
                double zdh = zz / vdf_max(ZEPSILON, GEOH(iinv) * ZRG);
                const double zdl = zz / zl;
                const double zphikh = glibc_pow(1.0 - 39.0 * zdl, -ZCONS13);
                const double zphikm = glibc_pow(1.0 - 15.0 * zdl, -ZCONS13);
                const double omdh = 1.0 - zdh;
                double zznorm = zz * (omdh * omdh);
                if (KPBLTYPE >= 2 && ICBASE > ICTOP + 1) {
                    if (RCPD * ZKHFL < -0.1 && -RCPD * ZKHFL < -0.25 * RLVTT * ZKQFL) {
                        const double sq = omdh * omdh;
                        zznorm = zz * (sq * sq);
                        zdh = vdf_min(1.0, zz / vdf_max(ZEPSILON, GEOH(ICBASE - 1) * ZRG));
                        const double omdh2 = 1.0 - zdh;
                        zznorm = zznorm + zz * (omdh2 * omdh2);
                    }
                }
                pcfh = RKAP * ZPRKAP / zphikh * zust * zznorm;
                pcfm = RKAP * ZPRKAP / zphikm * zust * zznorm;
                const double zml = GEOH(iinv) * ZRG;
                const double zbase = 0.0;
                if (KPBLTYPE == 2) {
                    const double zvsc = glibc_pow(RG / TM1(jk) * zml * zdradflx, ZCONS13);
                    const double d = zz - zbase;
                    const double zkcld = 0.85 * ZPRKAP * RKAP * zvsc * (d * d) / zml
                                         * glibc_pow(1.0 - (zz - zbase) / zml, 0.5);
                    pcfh = pcfh + zkcld;
                    pcfm = pcfm + zkcld;
                }
            }
            if (jk == iinv && iinv < KLEV - 1) {
                double zwtventr = -ZENTRSFC * ZKHVFL;
                if (KPBLTYPE == 2) zwtventr = zwtventr + ZENTRRAD * zdradflx;
                zwtventr = vdf_max(0.0, zwtventr);
                const double zdtv = (VDF_W(W_CPTGZ, jk - 1) - VDF_W(W_CPTGZ, jk)) * ZRCPD
                                    + RETV * 0.5 * (QM1(jk - 1) - QM1(jk)) * (TM1(jk) + TM1(jk - 1));
                double zkh = 0.0;
                if (zdtv > 1.E-3) zkh = zwtventr * (GEOM1(jk - 1) - GEOM1(jk)) * ZRG / zdtv;
                pcfh = zkh;
                pcfm = zkh;
            }
            pcfh = vdf_min(pcfh, 1000000.0);
            pcfm = vdf_min(pcfm, 1000000.0);
            VDF_LEV(lout, LO_KH, jk) = pcfh * RPLDARE;
            VDF_LEV(lout, LO_KM, jk) = pcfm * RPLDARE;
            const double zcfnc1 = RG * APHM1(jk)
                / (0.5 * RD * zmgeom * (TM1(jk) * (1.0 + RETV * QM1(jk)) + TM1(jk + 1) * (1.0 + RETV * QM1(jk + 1))));
            CFH(jk) = pcfh * zcfnc1 * RPLDARE;
            CFM(jk) = pcfm * zcfnc1 * RPLDARE;
        }
    }

    // 5.8 mass flux: zero a single mass-flux layer
    for (int jk = 0; jk <= KLEV; ++jk) VDF_W(W_MFLX, jk) = VDF_HALF(hin, HI_MFLX, jk);
    if (VDF_W(W_MFLX, KLEV - 2) < ZEPSILON) VDF_W(W_MFLX, KLEV - 1) = 0.0;

    // 5.9 VDFTOFDC
    {
        const double ZTOFDALPHA = RTOFDALPHA;
        const double ZTOFDBETA = 1.0;                  // 1.    (default real literals below)
        const double ZTOFDCMD = (double)0.005f;
        const double ZTOFDCORR = (double)0.6f;
        const double ZTOFDIC = (double)2.109f;
        const double ZTOFDIZ = 1500.0 / RPLRG;
        const double ZTOFDIN = (double)-1.2f;
        // ZFACT1 = ZTOFDK1**(ZTOFDN1-ZTOFDN2)/(ZTOFDIH*ZTOFDKFLT**ZTOFDN1): constants gfortran folds
        const double ZFACT1 = cst[17];
        const double ZFACT2 = ZTOFDALPHA * ZTOFDBETA * ZTOFDCMD * ZTOFDCORR * ZTOFDIC * ZFACT1;
        const double ZMAX = 5000.0 / RPLRG;
        const double sig = VDF_COL(cin, CI_SIGFLT);
        const double zcoef = ZFACT2 * (sig * sig);
        for (int jk = 1; jk <= KLEV; ++jk) {
            double c = 0.0;
            const double zz = GEOM1(jk) / RG;
            if (zz <= ZMAX) {
                const double zuabs = sqrt(vdf_max(REPDU2, UM1(jk) * UM1(jk) + VM1(jk) * VM1(jk)));
                c = zcoef * zuabs * glibc_exp(-glibc_pow(zz / ZTOFDIZ, 1.5)) * glibc_pow(zz, ZTOFDIN);
            }
            VDF_LEV(lout, LO_TOFDC, jk) = c;
        }
    }

    // 6.2 over-implicit scheme
    const double ZTMST = ptsphy * RVDIFTS;
    const int KTOP = 1;
    // VDFDIFM (its convective momentum transport is off: ZMF = 0)
    {
        const double ZMF = 0.0;
        const double ZCONS1 = RG * ZTMST;
        const double ZTMSTR = 1.0 / ZTMST;
#define ZMFLXM(k) (VDF_W(W_MFLX, k) * ZMF)
#define SOC(k) VDF_LEV(lin, LI_SOBETA, k)
#define TODC(k) VDF_LEV(lout, LO_TOFDC, k)
        for (int jk = KTOP + 1; jk <= KLEV - 1; ++jk) {
            const double z1dp = ZCONS1 / (APHM1(jk) - APHM1(jk - 1));
            VDF_W(W_1DP, jk) = z1dp;
            VDF_W(W_AA, jk) = (-CFM(jk - 1) - ZMFLXM(jk - 1)) * z1dp;
            VDF_W(W_CC, jk) = (-CFM(jk)) * z1dp;
            VDF_W(W_BB, jk) = 1.0 + (CFM(jk - 1) + CFM(jk) + ZMFLXM(jk)) * z1dp + (TODC(jk) + SOC(jk)) * ZTMST;
        }
        {
            // ZAA(KLEV) reads ZMFLX(JK-1) with JK as the loop above leaves it
            const int jkl = (KTOP + 1 <= KLEV - 1) ? KLEV : KTOP + 1;
            const double z1dp = ZCONS1 / (APHM1(KLEV) - APHM1(KLEV - 1));
            VDF_W(W_1DP, KLEV) = z1dp;
            VDF_W(W_CC, KLEV) = 0.0;
            VDF_W(W_AA, KLEV) = (-CFM(KLEV - 1) - ZMFLXM(jkl - 1)) * z1dp;
            VDF_W(W_BB, KLEV) = 1.0 + (CFM(KLEV - 1) + CFM(KLEV)) * z1dp + (TODC(KLEV) + SOC(KLEV)) * ZTMST;
        }
        {
            const double z1dp = ZCONS1 / (APHM1(KTOP) - APHM1(KTOP - 1));
            VDF_W(W_1DP, KTOP) = z1dp;
            VDF_W(W_AA, KTOP) = 0.0;
            VDF_W(W_CC, KTOP) = (-CFM(KTOP)) * z1dp;
            VDF_W(W_BB, KTOP) = 1.0 + (CFM(KTOP) + ZMFLXM(KTOP)) * z1dp + (TODC(KTOP) + SOC(KTOP)) * ZTMST;
        }
#define UVFLX1(k) (ZMFLXM(k) * VDF_HALF(hin, HI_UUH, k))
#define UVFLX2(k) (ZMFLXM(k) * VDF_HALF(hin, HI_VUH, k))
        for (int jk = KTOP + 1; jk <= KLEV - 1; ++jk) {
            VDF_W(W_UYY, jk) = UM1(jk) + ZTMST * (VDF_LEV(lin, LI_VOM, jk) + VDF_LEV(lin, LI_SOTEU, jk))
                               + (UVFLX1(jk) - UVFLX1(jk - 1)) * VDF_W(W_1DP, jk);
            VDF_W(W_VYY, jk) = VM1(jk) + ZTMST * (VDF_LEV(lin, LI_VOL, jk) + VDF_LEV(lin, LI_SOTEV, jk))
                               + (UVFLX2(jk) - UVFLX2(jk - 1)) * VDF_W(W_1DP, jk);
        }
        VDF_W(W_UYY, KLEV) = UM1(KLEV) + ZTMST * (VDF_LEV(lin, LI_VOM, KLEV) + VDF_LEV(lin, LI_SOTEU, KLEV))
                             - UVFLX1(KLEV - 1) * VDF_W(W_1DP, KLEV);
        VDF_W(W_VYY, KLEV) = VM1(KLEV) + ZTMST * (VDF_LEV(lin, LI_VOL, KLEV) + VDF_LEV(lin, LI_SOTEV, KLEV))
                             - UVFLX2(KLEV - 1) * VDF_W(W_1DP, KLEV);
        VDF_W(W_UYY, KTOP) = UM1(KTOP) + ZTMST * (VDF_LEV(lin, LI_VOM, KTOP) + VDF_LEV(lin, LI_SOTEU, KTOP))
                             + UVFLX1(KTOP) * VDF_W(W_1DP, KTOP);
        VDF_W(W_VYY, KTOP) = VM1(KTOP) + ZTMST * (VDF_LEV(lin, LI_VOL, KTOP) + VDF_LEV(lin, LI_SOTEV, KTOP))
                             + UVFLX2(KTOP) * VDF_W(W_1DP, KTOP);
#define UDIF(k) VDF_LEV(lout, LO_UDIF, k)
#define VDIF(k) VDF_LEV(lout, LO_VDIF, k)
        double z1bet = 1.0 / VDF_W(W_BB, KTOP);
        UDIF(KTOP) = VDF_W(W_UYY, KTOP) * z1bet;
        VDIF(KTOP) = VDF_W(W_VYY, KTOP) * z1bet;
        for (int jk = KTOP + 1; jk <= KLEV - 1; ++jk) {
            VDF_W(W_GAM, jk) = VDF_W(W_CC, jk - 1) * z1bet;
            z1bet = 1.0 / (VDF_W(W_BB, jk) - VDF_W(W_AA, jk) * VDF_W(W_GAM, jk));
            UDIF(jk) = (VDF_W(W_UYY, jk) - VDF_W(W_AA, jk) * UDIF(jk - 1)) * z1bet;
            VDIF(jk) = (VDF_W(W_VYY, jk) - VDF_W(W_AA, jk) * VDIF(jk - 1)) * z1bet;
        }
        VDF_W(W_GAM, KLEV) = VDF_W(W_CC, KLEV - 1) * z1bet;
        z1bet = 1.0 / (VDF_W(W_BB, KLEV) - VDF_W(W_AA, KLEV) * VDF_W(W_GAM, KLEV));
        const double zhucurr = CFM(KLEV) * VDF_W(W_1DP, KLEV);
        UDIF(KLEV) = (VDF_W(W_UYY, KLEV) - VDF_W(W_AA, KLEV) * UDIF(KLEV - 1) + zhucurr * VDF_COL(cin, CI_UCURR)) * z1bet;
        VDIF(KLEV) = (VDF_W(W_VYY, KLEV) - VDF_W(W_AA, KLEV) * VDIF(KLEV - 1) + zhucurr * VDF_COL(cin, CI_VCURR)) * z1bet;
        for (int jk = KLEV - 1; jk >= KTOP; --jk) {
            UDIF(jk) = UDIF(jk) - VDF_W(W_GAM, jk + 1) * UDIF(jk + 1);
            VDIF(jk) = VDIF(jk) - VDF_W(W_GAM, jk + 1) * VDIF(jk + 1);
        }
        for (int jk = KTOP; jk <= KLEV; ++jk) {
            const double zdudt = (UDIF(jk) - UM1(jk)) * ZTMSTR;
            const double zdvdt = (VDIF(jk) - VM1(jk)) * ZTMSTR;
            const double zhu2 = -TODC(jk);
            VDF_W(W_DTUTOFD, jk) = UDIF(jk) * zhu2;
            VDF_W(W_DTVTOFD, jk) = VDIF(jk) * zhu2;
            const double zhu3 = -SOC(jk);
            const double dtuso = UDIF(jk) * zhu3 + VDF_LEV(lin, LI_SOTEU, jk);
            const double dtvso = VDIF(jk) * zhu3 + VDF_LEV(lin, LI_SOTEV, jk);
            VDF_W(W_DTUSO, jk) = dtuso;
            VDF_W(W_DTVSO, jk) = dtvso;
            VDF_W(W_DTUVDF, jk) = zdudt - VDF_LEV(lin, LI_VOM, jk) - dtuso;
            VDF_W(W_DTVVDF, jk) = zdvdt - VDF_LEV(lin, LI_VOL, jk) - dtvso;
        }
#undef ZMFLXM
#undef UVFLX1
#undef UVFLX2
#undef UDIF
#undef VDIF
    }
    // VDFDIFH, the flux-boundary-condition branch
    {
        const double ZCONS1 = RG * ZTMST;
#define PMFLX(k) VDF_W(W_MFLX, k)
#define TDIF(k) VDF_LEV(lout, LO_SLGDIF, k)
#define QDIF(k) VDF_LEV(lout, LO_QTDIF, k)
        for (int jk = 0; jk <= KLEV; ++jk) {
            VDF_W(W_MSL, jk) = PMFLX(jk) * VDF_HALF(hin, HI_SLGUH, jk);
            VDF_W(W_MQT, jk) = PMFLX(jk) * VDF_HALF(hin, HI_QTUH, jk);
        }
        for (int jk = KTOP + 1; jk <= KLEV - 1; ++jk) {
            const double z1dp = ZCONS1 / (APHM1(jk) - APHM1(jk - 1));
            VDF_W(W_1DP, jk) = z1dp;
            VDF_W(W_AA, jk) = (-CFH(jk - 1) - PMFLX(jk - 1)) * z1dp;
            VDF_W(W_CC, jk) = (-CFH(jk)) * z1dp;
            VDF_W(W_BB, jk) = 1.0 + (CFH(jk - 1) + CFH(jk) + PMFLX(jk)) * z1dp;
        }
        {
            const double z1dp = ZCONS1 / (APHM1(KLEV) - APHM1(KLEV - 1));
            VDF_W(W_1DP, KLEV) = z1dp;
            VDF_W(W_CC, KLEV) = 0.0;
            VDF_W(W_AA, KLEV) = (-CFH(KLEV - 1) - PMFLX(KLEV - 1)) * z1dp;
            VDF_W(W_BB, KLEV) = 1.0 + (CFH(KLEV - 1)) * z1dp;
        }
        {
            const double z1dp = ZCONS1 / (APHM1(KTOP) - APHM1(KTOP - 1));
            VDF_W(W_1DP, KTOP) = z1dp;
            VDF_W(W_AA, KTOP) = 0.0;
            VDF_W(W_CC, KTOP) = (-CFH(KTOP)) * z1dp;
            VDF_W(W_BB, KTOP) = 1.0 + (CFH(KTOP) + PMFLX(KTOP)) * z1dp;
        }
        // ZTYY, ZQYY held in the UYY, VYY slots
        for (int jk = KTOP + 1; jk <= KLEV - 1; ++jk) {
            VDF_W(W_UYY, jk) = VDF_W(W_SLGM1, jk) + ZTMST * VDF_LEV(lout, LO_SLGE, jk)
                               + (VDF_W(W_MSL, jk) - VDF_W(W_MSL, jk - 1)) * VDF_W(W_1DP, jk);
            VDF_W(W_VYY, jk) = VDF_W(W_QTM1, jk) + ZTMST * VDF_LEV(lout, LO_QTE, jk)
                               + (VDF_W(W_MQT, jk) - VDF_W(W_MQT, jk - 1)) * VDF_W(W_1DP, jk);
        }
        VDF_W(W_UYY, KLEV) = VDF_W(W_SLGM1, KLEV) + ZTMST * VDF_LEV(lout, LO_SLGE, KLEV)
                             - VDF_W(W_MSL, KLEV - 1) * VDF_W(W_1DP, KLEV);
        VDF_W(W_VYY, KLEV) = VDF_W(W_QTM1, KLEV) + ZTMST * VDF_LEV(lout, LO_QTE, KLEV)
                             - VDF_W(W_MQT, KLEV - 1) * VDF_W(W_1DP, KLEV);
        VDF_W(W_UYY, KTOP) = VDF_W(W_SLGM1, KTOP) + ZTMST * VDF_LEV(lout, LO_SLGE, KTOP)
                             + VDF_W(W_MSL, KTOP) * VDF_W(W_1DP, KTOP);
        VDF_W(W_VYY, KTOP) = VDF_W(W_QTM1, KTOP) + ZTMST * VDF_LEV(lout, LO_QTE, KTOP)
                             + VDF_W(W_MQT, KTOP) * VDF_W(W_1DP, KTOP);
        {
            const double zcsnq = VDF_COL(cin, CI_FRTI7) * VDF_COL(cin, CI_EVAPSNW) * VDF_W(W_1DP, KLEV);
            const double zcsns = RCPD * RVTMP2 * VDF_COL(cin, CI_TSKTI7) * zcsnq;
            VDF_W(W_UYY, KLEV) = VDF_W(W_UYY, KLEV) - zcsns;
            VDF_W(W_VYY, KLEV) = VDF_W(W_VYY, KLEV) - zcsnq;
        }
        double z1bet = 1.0 / VDF_W(W_BB, KTOP);
        TDIF(KTOP) = VDF_W(W_UYY, KTOP) * z1bet;
        QDIF(KTOP) = VDF_W(W_VYY, KTOP) * z1bet;
        for (int jk = KTOP + 1; jk <= KLEV - 1; ++jk) {
            VDF_W(W_GAM, jk) = VDF_W(W_CC, jk - 1) * z1bet;
            z1bet = 1.0 / (VDF_W(W_BB, jk) - VDF_W(W_AA, jk) * VDF_W(W_GAM, jk));
            TDIF(jk) = (VDF_W(W_UYY, jk) - VDF_W(W_AA, jk) * TDIF(jk - 1)) * z1bet;
            QDIF(jk) = (VDF_W(W_VYY, jk) - VDF_W(W_AA, jk) * QDIF(jk - 1)) * z1bet;
        }
        VDF_W(W_GAM, KLEV) = VDF_W(W_CC, KLEV - 1) * z1bet;
        z1bet = 1.0 / (VDF_W(W_BB, KLEV) - VDF_W(W_AA, KLEV) * VDF_W(W_GAM, KLEV));
        const double zbsl = (VDF_W(W_UYY, KLEV) - VDF_W(W_AA, KLEV) * TDIF(KLEV - 1)) * z1bet;
        const double zbql = (VDF_W(W_VYY, KLEV) - VDF_W(W_AA, KLEV) * QDIF(KLEV - 1)) * z1bet;
        const double zqdp = 1.0 / (APHM1(KLEV) - APHM1(KLEV - 1));
        const double zasl = -RG * RPLDARE * ZTMST * zqdp * z1bet;
        const double zaql = zasl;
        // 1.10 the flux boundary condition (tile 1's words reach the lowest level)
        const double pfsh = VDF_COL(cin, CI_EXTSHF), pflh = VDF_COL(cin, CI_EXTLHF);
        const double zjs1 = pfsh + RCPD * VDF_COL(cin, CI_TSKTI1) * RVTMP2 * pflh / RLVTT;
        const double pjq1 = pflh / RLVTT;
        TDIF(KLEV) = zjs1 * zasl + zbsl;
        QDIF(KLEV) = pjq1 * zaql + zbql;
        for (int jk = KLEV - 1; jk >= KTOP; --jk) {
            TDIF(jk) = TDIF(jk) - VDF_W(W_GAM, jk + 1) * TDIF(jk + 1);
            QDIF(jk) = QDIF(jk) - VDF_W(W_GAM, jk + 1) * QDIF(jk + 1);
        }
        for (int jk = KTOP; jk <= KLEV; ++jk) {
            VDF_W(W_SLGEVDF, jk) = (TDIF(jk) - VDF_W(W_SLGM1, jk)) / ZTMST - VDF_LEV(lout, LO_SLGE, jk);
            VDF_W(W_QTEVDF, jk) = (QDIF(jk) - VDF_W(W_QTM1, jk)) / ZTMST - VDF_LEV(lout, LO_QTE, jk);
        }
#undef PMFLX
#undef TDIF
#undef QDIF
    }

    // 6.3 VDFINCR
    {
        const double ZCONS1 = 1.0 / ptsphy;
        const double ZCONS2 = 1.0 / (RG * ptsphy);
        double pvdis = 0.0, pvdisg = 0.0;
        double strtu = 0.0, strtv = 0.0, strsou = 0.0, strsov = 0.0, strtofdu = 0.0, strtofdv = 0.0;
        VDF_HALF(hout, HO_STRTU, 0) = 0.0;
        VDF_HALF(hout, HO_STRTV, 0) = 0.0;
        VDF_HALF(hout, HO_STRSOU, 0) = 0.0;
        VDF_HALF(hout, HO_STRSOV, 0) = 0.0;
        for (int jk = ILEV; jk <= KLEV; ++jk) {
            const double zdp = APHM1(jk) - APHM1(jk - 1);
            const double zgdph = -zdp * ZRG;
            const double vom = VDF_LEV(lin, LI_VOM, jk), vol = VDF_LEV(lin, LI_VOL, jk);
            const double zu1 = UM1(jk) + vom * ptsphy;
            const double zv1 = VM1(jk) + vol * ptsphy;
            const double zu2 = zu1 + VDF_W(W_DTUVDF, jk) * ptsphy;
            const double zv2 = zv1 + VDF_W(W_DTVVDF, jk) * ptsphy;
            const double zu3 = zu2 + VDF_W(W_DTUSO, jk) * ptsphy;
            const double zv3 = zv2 + VDF_W(W_DTVSO, jk) * ptsphy;
            const double zvdfdis = 0.5 * (zu1 - zu2) * (zu1 + zu2) + 0.5 * (zv1 - zv2) * (zv1 + zv2);
            const double zsodis = 0.5 * (zu2 - zu3) * (zu2 + zu3) + 0.5 * (zv2 - zv3) * (zv2 + zv3);
            VDF_LEV(lout, LO_DISGW3D, jk) = zsodis;
            strtu = VDF_W(W_DTUVDF, jk) * zgdph + strtu;
            strtv = VDF_W(W_DTVVDF, jk) * zgdph + strtv;
            strsou = VDF_W(W_DTUSO, jk) * zgdph + strsou;
            strsov = VDF_W(W_DTVSO, jk) * zgdph + strsov;
            strtofdu = VDF_W(W_DTUTOFD, jk) * zgdph + strtofdu;
            strtofdv = VDF_W(W_DTVTOFD, jk) * zgdph + strtofdv;
            VDF_HALF(hout, HO_STRTU, jk) = strtu;
            VDF_HALF(hout, HO_STRTV, jk) = strtv;
            VDF_HALF(hout, HO_STRSOU, jk) = strsou;
            VDF_HALF(hout, HO_STRSOV, jk) = strsov;
            VDF_LEV(lout, LO_VOM, jk) = vom + VDF_W(W_DTUVDF, jk) + VDF_W(W_DTUSO, jk);
            VDF_LEV(lout, LO_VOL, jk) = vol + VDF_W(W_DTVVDF, jk) + VDF_W(W_DTVSO, jk);
            pvdis = pvdis + zvdfdis * zdp;
            pvdisg = pvdisg + zsodis * zdp;
            VDF_LEV(lout, LO_QTE, jk) = VDF_LEV(lout, LO_QTE, jk) + VDF_W(W_QTEVDF, jk);
            const double slge = VDF_LEV(lout, LO_SLGE, jk);
            VDF_LEV(lout, LO_SLGEWODIS, jk) = slge + VDF_W(W_SLGEVDF, jk);
            VDF_LEV(lout, LO_SLGE, jk) = slge + VDF_W(W_SLGEVDF, jk) + (zvdfdis + zsodis) * ZCONS1;
        }
        VDF_COL(cout, CO_TOFDU) = strtofdu;
        VDF_COL(cout, CO_TOFDV) = strtofdv;
        VDF_COL(cout, CO_VDIS) = pvdis * ZCONS2;
        VDF_COL(cout, CO_VDISG) = pvdisg * ZCONS2;
    }

    // 9. slg, qt flux profiles (the lowest from the surface seam, SURFPP's PDIFTS/PDIFTQ at KLEV)
    VDF_W(W_DIFTQT, KLEV) = VDF_COL(cin, CI_DIFTQ);
    VDF_W(W_DIFTSLG, KLEV) = VDF_COL(cin, CI_DIFTS);
    VDF_W(W_DIFTQT, 0) = 0.0;
    VDF_W(W_DIFTSLG, 0) = 0.0;
    for (int jk = KLEV - 1; jk >= 1; --jk) {
        const double zgdph = -(APHM1(jk) - APHM1(jk + 1)) * ZRG;
        VDF_W(W_DIFTSLG, jk) = (VDF_LEV(lout, LO_SLGEWODIS, jk + 1) - VDF_W(W_SLGEA, jk + 1)) * zgdph
                               + VDF_W(W_DIFTSLG, jk + 1);
        VDF_W(W_DIFTQT, jk) = (VDF_LEV(lout, LO_QTE, jk + 1) - VDF_W(W_QTEA, jk + 1)) * zgdph
                              + VDF_W(W_DIFTQT, jk + 1);
    }
    // 11. T and q tendencies and the humidity floor
    for (int jk = 1; jk <= KLEV; ++jk) {
        double le = VDF_LEV(lin, LI_LE, jk), ie = VDF_LEV(lin, LI_IE, jk);
        double te = (VDF_LEV(lout, LO_SLGE, jk) + RLVTT * le) / (RCPD * (1.0 + RVTMP2 * QM1(jk)));
        double qe = VDF_LEV(lout, LO_QTE, jk) - le;
        double zw1 = QM1(jk) + qe * ptsphy;
        const double zw2 = LM1(jk) + IM1(jk) + (le + ie) * ptsphy;
        if (zw1 < REPQMI && zw2 > REPQMI) {
            zw1 = REPQMI - zw1;
            zw1 = vdf_min(zw1, zw2) / ptsphy;
            const double zw4 = 1.0 / vdf_max(REPQMI, zw2);
            qe = qe + zw1;
            double zw3 = vdf_max(0.0, LM1(jk) + le * ptsphy) * zw4;
            le = le - zw3 * zw1;
            te = te - RLVTT / RCPD * zw3 * zw1;
            zw3 = 1.0 - zw3;
            ie = ie - zw3 * zw1;
            te = te - RLSTT / RCPD * zw3 * zw1;
        }
        VDF_LEV(lout, LO_TE, jk) = te;
        VDF_LEV(lout, LO_QE, jk) = qe;
        VDF_LEV(lout, LO_LE, jk) = le;
        VDF_LEV(lout, LO_IE, jk) = ie;
    }
    // 12. q, ql, qi and s flux profiles
    VDF_HALF(hout, HO_DIFTQ, 0) = 0.0;
    VDF_HALF(hout, HO_DIFTL, 0) = 0.0;
    VDF_HALF(hout, HO_DIFTI, 0) = 0.0;
    VDF_HALF(hout, HO_DIFTS, 0) = 0.0;
    VDF_HALF(hout, HO_DIFTL, KLEV) = 0.0;
    VDF_HALF(hout, HO_DIFTI, KLEV) = 0.0;
    VDF_HALF(hout, HO_DIFTQ, KLEV) = VDF_COL(cin, CI_DIFTQ);
    VDF_HALF(hout, HO_DIFTS, KLEV) = VDF_COL(cin, CI_DIFTS);
    for (int jk = KLEV - 1; jk >= 1; --jk) {
        const double dl = VDF_HALF(hout, HO_DIFTL, jk + 1), di = VDF_HALF(hout, HO_DIFTI, jk + 1);
        VDF_HALF(hout, HO_DIFTL, jk) = dl;
        VDF_HALF(hout, HO_DIFTI, jk) = di;
        VDF_HALF(hout, HO_DIFTQ, jk) = VDF_W(W_DIFTQT, jk) - dl - di;
        VDF_HALF(hout, HO_DIFTS, jk) = VDF_W(W_DIFTSLG, jk) + RLVTT * dl + RLSTT * di;
    }
#undef UM1
#undef VM1
#undef TM1
#undef QM1
#undef LM1
#undef IM1
#undef GEOM1
#undef APHM1
#undef GEOH
#undef CFM
#undef CFH
#undef SOC
#undef TODC
}
