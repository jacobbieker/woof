// SPDX-License-Identifier: Apache-2.0
// IFS gravity-wave drag, one column per thread, in binary64: a transcription of OpenIFS CY48R1.1
// (C) Copyright 1989- ECMWF, Apache License 2.0 (licenses/LICENSE-OpenIFS-Apache-2.0.txt,
// licenses/NOTICE-ECMWF-OpenIFS.txt):
//   ifs_gwdrag_column -- GWDRAG with GWSETUP and GWPROFIL (arpifs/phys_ec): the Lott and Miller
//     (1997) subgrid-orography scheme, returning the coefficients the IFS vertical diffusion
//     applies (du/dt = soteu - sobeta u);
//   ifs_gwdrag_wms_column -- GWDRAG_WMS (arpifs/phys_ec): the Warner-McIntyre-Scinocca
//     non-orographic scheme (Scinocca 2003, Orr et al. 2010) at SUGWWMS's defaults (one launch
//     level, NSLOPE = 1, GPTWO = 2, LOZPR with NGAUSS = 2, LGSATL, LGINDL and LGACALC off).
// Every expression keeps the Fortran's operation order (gfortran -O2, x86-64, no contraction:
// compile with --fmad=false); ATAN/SIN/COS come from g239:: (the opt-in glibc 2.39 transcription
// for the oracle's words, else the correctly rounded stand-ins), EXP from glibc_exp.
// Level arrays are (nlev, ncol), index (k - 1) * ncol + col for Fortran level k (1 = model top);
// half-level arrays (nlev + 1, ncol), index k * ncol + col for Fortran half level k = 0..nlev.
// The launcher refuses what the Fortran would read out of bounds: nlev < 6 (GEOM1 at level 0),
// nktopg >= nlev (IKNUL = KLEV + 1) and nlaunch < 2 (the top half level's unset buoyancy).

#define IFS_RG 9.80665
#define IFS_LEV(a, k) (a)[((long long)(k) - 1) * ncol + col]
#define IFS_HALF(a, k) (a)[(long long)(k) * ncol + col]
// per-column workspace: slot s, Fortran index k (0..nlev + 1)
#define IFS_W(s, k) ws[((long long)(s) * (nlev + 2) + (k)) * ncol + col]

__device__ __forceinline__ double ifs_max(double a, double b) { return a > b ? a : b; }
__device__ __forceinline__ double ifs_min(double a, double b) { return a < b ? a : b; }

// Workspace slots (each nlev + 2 long per column).
#define S_TAU 0
#define S_STAB 1
#define S_VPH 2
#define S_RHO 3
#define S_RI 4
#define S_PSI 5
#define S_ZDEP 6
#define S_DP 7
#define S_SQST 8
#define S_VPF 9
#define S_LL1 10
#define S_DZ2 11
#define IFS_GWDRAG_SLOTS 12

extern "C" __global__ void ifs_gwdrag_column(
    const int ncol, const int nlev,
    const int nktopg, const int ngwdlim, const int ngwdtop,
    const double rd, const double rcpd,
    const double* __restrict__ aph, const double* __restrict__ ap, const double* __restrict__ geo,
    const double* __restrict__ t, const double* __restrict__ u, const double* __restrict__ v,
    const double* __restrict__ hstd, double* __restrict__ gamma_io,
    const double* __restrict__ theta, const double* __restrict__ sig,
    double* __restrict__ soteu, double* __restrict__ sotev, double* __restrict__ sobeta,
    double* __restrict__ ws)
{
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= ncol) return;
    // SUGWD's defaults
    const double GKDRAG = 0.15, GKWAKE = 3.0, GRCRIT = 0.25, GFRCRIT = 0.40;
    const double GVSEC = 0.10, GSSEC = 1.E-12, GTSEC = 1.E-07;
    const double GRFPLM = 9.9, GTENLIM = 80.0 / 3600.0;
    const double RG = IFS_RG;
    const int KLEV = nlev;
    const bool lgwd = hstd[col] > 50.0;
    const double ZKDRAG = GKDRAG;
    const double phstd = hstd[col];
    double pgamma = gamma_io[col];
    const double ptheta = theta[col];
    const double psig = sig[col];

    // ---------------- GWSETUP ----------------
    const int ILEVH = KLEV / 3;
    const double ZCONS1 = 1.0 / rd;
    const double ZCONS2 = (RG * RG) / rcpd;
    const double Z1D2RG = 1.0 / (2.0 * RG);
    int KKNU = KLEV, KKNU2 = KLEV, IKNUB = KLEV, IKNUL = KLEV, KKCRITH = KLEV, KKENVH = KLEV, KCRIT = 1;
    pgamma = ifs_max(pgamma, GTSEC);
    double PULOW = 0.0, PVLOW = 0.0, PNU = 0.0, ZNUM = 0.0;
    for (int k = 0; k <= KLEV + 1; ++k) {
        IFS_W(S_TAU, k) = 0.0; IFS_W(S_RHO, k) = 0.0; IFS_W(S_STAB, k) = 0.0;
        IFS_W(S_RI, k) = 9999.0; IFS_W(S_VPH, k) = 0.0; IFS_W(S_ZDEP, k) = 0.0;
        IFS_W(S_PSI, k) = 0.0; IFS_W(S_LL1, k) = 0.0;
    }
    double PD1 = 0.0, PD2 = 0.0, PDMOD = 0.0;
    if (lgwd) {
        // four passes: the heights 4, 3, 2 and 1 standard deviations up set KKNU, KKNU2, IKNUB, IKNUL
        for (int pass = 0; pass < 4; ++pass) {
            const double fac = 4.0 - (double)pass;
            int found = KLEV;
            for (int jk = KLEV; jk >= ILEVH; --jk) {
                const double zhcrit = fac * phstd;
                const double zhgeo = (IFS_LEV(geo, jk) + IFS_LEV(geo, jk - 1)) * Z1D2RG;
                const double ll = zhgeo > zhcrit ? 1.0 : 0.0;
                IFS_W(S_LL1, jk) = ll;
                if (ll != IFS_W(S_LL1, jk + 1)) found = jk;
            }
            if (pass == 0) KKNU = found;
            else if (pass == 1) KKNU2 = found;
            else if (pass == 2) IKNUB = found;
            else IKNUL = found;
        }
    }
    KKNU = KKNU < nktopg ? KKNU : nktopg;
    IKNUB = IKNUB < nktopg ? IKNUB : nktopg;
    if (IKNUB == nktopg) IKNUL = KLEV;
    if (IKNUB == IKNUL) IKNUL = IKNUL + 1;
    if (lgwd) {
        for (int jk = KLEV; jk >= 2; --jk) {
            const double tk = IFS_LEV(t, jk), tkm = IFS_LEV(t, jk - 1);
            const double zdp = IFS_LEV(ap, jk) - IFS_LEV(ap, jk - 1);
            IFS_W(S_DP, jk) = zdp;
            const double prho = 2.0 * IFS_HALF(aph, jk - 1) * ZCONS1 / (tk + tkm);
            IFS_W(S_RHO, jk) = prho;
            double pstab = 2.0 * ZCONS2 / (tk + tkm) * (1.0 - rcpd * prho * (tk - tkm) / zdp);
            pstab = ifs_max(pstab, GSSEC);
            IFS_W(S_STAB, jk) = pstab;
            IFS_W(S_SQST, jk) = sqrt(pstab);
        }
        for (int jk = ILEVH; jk <= KLEV; ++jk) {
            if (jk >= IKNUB + 1 && jk <= IKNUL) {
                const double tk = IFS_LEV(t, jk), tkm = IFS_LEV(t, jk - 1);
                const double zdp = IFS_W(S_DP, jk);
                const double zst = ZCONS2 / tk * (1.0 - rcpd * IFS_W(S_RHO, jk) * (tk - tkm) / zdp);
                IFS_W(S_STAB, KLEV + 1) = IFS_W(S_STAB, KLEV + 1) + zst * zdp;
                IFS_W(S_STAB, KLEV + 1) = ifs_max(IFS_W(S_STAB, KLEV + 1), GSSEC);
                IFS_W(S_RHO, KLEV + 1) = IFS_W(S_RHO, KLEV + 1) + IFS_HALF(aph, jk - 1) * 2.0 * zdp * ZCONS1 / (tk + tkm);
            }
        }
        const double dpn = IFS_LEV(ap, IKNUL) - IFS_LEV(ap, IKNUB);
        IFS_W(S_STAB, KLEV + 1) = IFS_W(S_STAB, KLEV + 1) / dpn;
        IFS_W(S_RHO, KLEV + 1) = IFS_W(S_RHO, KLEV + 1) / dpn;
        for (int jk = KLEV; jk >= ILEVH; --jk) {
            if (jk >= IKNUB && jk <= IKNUL) {
                const double dph = IFS_HALF(aph, jk) - IFS_HALF(aph, jk - 1);
                PULOW = PULOW + IFS_LEV(u, jk) * dph;
                PVLOW = PVLOW + IFS_LEV(v, jk) * dph;
            }
        }
        const double dph = IFS_HALF(aph, IKNUL) - IFS_HALF(aph, IKNUB - 1);
        PULOW = PULOW / dph;
        PVLOW = PVLOW / dph;
        const double ZNORM = ifs_max(sqrt(PULOW * PULOW + PVLOW * PVLOW), GVSEC);
        IFS_W(S_VPH, KLEV + 1) = ZNORM;
        {
            const bool llo = (PULOW < GVSEC) && (PULOW >= -GVSEC);
            const double zu = llo ? PULOW + 2.0 * GVSEC : PULOW;
            const double zphi = g239::g239_atan(PVLOW / zu);
            const double psi = ptheta - zphi;
            IFS_W(S_PSI, KLEV + 1) = psi;
            const double zb = 1.0 - 0.18 * pgamma - 0.04 * (pgamma * pgamma);
            const double zc = 0.48 * pgamma + 0.3 * (pgamma * pgamma);
            const double sn = g239::g239_sin(psi), cs = g239::g239_cos(psi);
            PD1 = zb - (zb - zc) * (sn * sn);
            PD2 = (zb - zc) * sn * cs;
            PDMOD = sqrt(PD1 * PD1 + PD2 * PD2);
        }
        for (int jk = 1; jk <= KLEV; ++jk) {
            const double uk = IFS_LEV(u, jk), vk = IFS_LEV(v, jk);
            const double zvt1 = PULOW * uk + PVLOW * vk;
            const double zvt2 = -(PVLOW * uk) + PULOW * vk;
            IFS_W(S_VPF, jk) = (zvt1 * PD1 + zvt2 * PD2) / (ZNORM * PDMOD);
        }
        for (int jk = 2; jk <= KLEV; ++jk) {
            const double zdp = IFS_LEV(ap, jk) - IFS_LEV(ap, jk - 1);
            IFS_W(S_DP, jk) = zdp;
            double pvph = ((IFS_HALF(aph, jk - 1) - IFS_LEV(ap, jk - 1)) * IFS_W(S_VPF, jk) +
                           (IFS_LEV(ap, jk) - IFS_HALF(aph, jk - 1)) * IFS_W(S_VPF, jk - 1)) / zdp;
            if (pvph < GVSEC) {
                pvph = GVSEC;
                if (jk <= IKNUL) KCRIT = jk;
            }
            IFS_W(S_VPH, jk) = pvph;
        }
        for (int jk = 2; jk <= KLEV; ++jk) {
            const double zdwind = ifs_max(fabs(IFS_W(S_VPF, jk) - IFS_W(S_VPF, jk - 1)), GVSEC);
            const double q = IFS_W(S_DP, jk) / (RG * IFS_W(S_RHO, jk) * zdwind);
            double pri = IFS_W(S_STAB, jk) * (q * q);
            IFS_W(S_RI, jk) = ifs_max(pri, GRCRIT);
        }
        const double wnorm = ifs_max(sqrt(PULOW * PULOW + PVLOW * PVLOW), GVSEC);
        for (int jk = 2; jk <= KLEV - 1; ++jk) {
            if (jk == KKNU2) {
                ZNUM = PNU;
                double zwind = (PULOW * IFS_LEV(u, jk) + PVLOW * IFS_LEV(v, jk)) / wnorm;
                zwind = ifs_max(fabs(zwind), GVSEC);
                const double zdelp = IFS_HALF(aph, jk) - IFS_LEV(ap, jk);
                const double zstabp = IFS_W(S_SQST, jk + 1);
                const double zrhop = IFS_W(S_RHO, jk + 1);
                PNU = PNU + (zdelp / RG) * (zstabp / zrhop) / zwind;
                if (ZNUM <= GFRCRIT && PNU > GFRCRIT && KKENVH == KLEV) KKENVH = jk;
            } else if (jk > KKNU2) {
                ZNUM = PNU;
                double zwind = (PULOW * IFS_LEV(u, jk) + PVLOW * IFS_LEV(v, jk)) / wnorm;
                zwind = ifs_max(fabs(zwind), GVSEC);
                const double zdelp = IFS_HALF(aph, jk) - IFS_HALF(aph, jk - 1);
                const double zstabm = IFS_W(S_SQST, jk), zstabp = IFS_W(S_SQST, jk + 1);
                const double zrhom = IFS_W(S_RHO, jk), zrhop = IFS_W(S_RHO, jk + 1);
                PNU = PNU + (zdelp / RG) * ((zstabp / zrhop + zstabm / zrhom) / 2.0) / zwind;
                if (ZNUM <= GFRCRIT && PNU > GFRCRIT && KKENVH == KLEV) KKENVH = jk;
            }
        }
        double ZNUP = 0.0;
        ZNUM = 0.0;
        for (int jk = KLEV - 1; jk >= 2; --jk) {
            if (jk < KKENVH) {
                ZNUM = ZNUP;
                double zwind = (PULOW * IFS_LEV(u, jk) + PVLOW * IFS_LEV(v, jk)) / wnorm;
                zwind = ifs_max(fabs(zwind), GVSEC);
                const double zdelp = IFS_HALF(aph, jk) - IFS_HALF(aph, jk - 1);
                const double zstabm = IFS_W(S_SQST, jk), zstabp = IFS_W(S_SQST, jk + 1);
                const double zrhom = IFS_W(S_RHO, jk), zrhop = IFS_W(S_RHO, jk + 1);
                ZNUP = ZNUP + (zdelp / RG) * ((zstabp / zrhop + zstabm / zrhom) / 2.0) / zwind;
                if (ZNUM <= 1.5 && ZNUP > 1.5 && KKCRITH == KLEV) KKCRITH = jk;
            }
        }
        KKCRITH = KKCRITH < KKNU ? KKCRITH : KKNU;
        for (int jk = ILEVH; jk <= KLEV; ++jk) {
            if (jk >= KKENVH) {
                const double uk = IFS_LEV(u, jk);
                const bool llo = (uk < GVSEC) && (uk >= -GVSEC);
                const double zu = llo ? uk + 2.0 * GVSEC : uk;
                const double zphi = g239::g239_atan(IFS_LEV(v, jk) / zu);
                IFS_W(S_PSI, jk) = ptheta - zphi;
            }
        }
        for (int jk = ILEVH; jk <= KLEV; ++jk) {
            if (jk >= KKENVH) {
                const double zggeenv = ifs_max(1.0, (IFS_LEV(geo, KKENVH) + IFS_LEV(geo, KKENVH - 1)) / 2.0);
                const double zggeom1 = ifs_max(IFS_LEV(geo, jk), 1.0);
                const double zgvar = ifs_max(phstd * RG, 1.0);
                IFS_W(S_ZDEP, jk) = sqrt((zggeenv - zggeom1) / (zggeom1 + zgvar));
            }
        }
    }

    // ---------------- GWDRAG: surface stress ----------------
    if (lgwd) {
        const double zblock = IFS_LEV(geo, KKENVH) / RG;
        const double zstd = phstd;
        const double zeff = ifs_max(0.0, 3.0 * zstd - zblock) * 2.0;
        IFS_W(S_TAU, KLEV + 1) = ZKDRAG * IFS_W(S_RHO, KLEV + 1) * psig * (zeff * zeff)
            / 9.0 / zstd * IFS_W(S_VPH, KLEV + 1) * PDMOD * sqrt(IFS_W(S_STAB, KLEV + 1));
    } else {
        IFS_W(S_TAU, KLEV + 1) = 0.0;
    }

    // ---------------- GWPROFIL ----------------
    if (lgwd) {
        const double zoro = psig * PDMOD / 4.0 / ifs_max(phstd, 1.0);
        const double ztau_top = IFS_W(S_TAU, KLEV + 1);
        double znorm = 0.0;
        for (int jk = KLEV; jk >= 2; --jk) {
            if (jk >= KKNU2) IFS_W(S_TAU, jk) = ztau_top;
            if (jk < KKNU2) {
                znorm = ZKDRAG * IFS_W(S_RHO, jk) * sqrt(IFS_W(S_STAB, jk)) * IFS_W(S_VPH, jk) * zoro;
                IFS_W(S_DZ2, jk) = IFS_W(S_TAU, jk + 1) / ifs_max(znorm, GSSEC);
            }
            if (jk < KKNU2) {
                if (IFS_W(S_TAU, jk + 1) < GTSEC || jk <= KCRIT) {
                    IFS_W(S_TAU, jk) = 0.0;
                } else {
                    const double zsqr = sqrt(IFS_W(S_RI, jk));
                    const double zalfa = sqrt(IFS_W(S_STAB, jk) * IFS_W(S_DZ2, jk)) / IFS_W(S_VPH, jk);
                    const double den = 1.0 + zalfa * zsqr;
                    const double zriw = IFS_W(S_RI, jk) * (1.0 - zalfa) / (den * den);
                    if (zriw < GRCRIT) {
                        const double zdel = 4.0 / zsqr / GRCRIT + 1.0 / (GRCRIT * GRCRIT) + 4.0 / GRCRIT;
                        const double zb = 1.0 / GRCRIT + 2.0 / zsqr;
                        const double zalpha = 0.5 * (-zb + sqrt(zdel));
                        const double w = IFS_W(S_VPH, jk) * zalpha;
                        const double zdz2n = (w * w) / IFS_W(S_STAB, jk);
                        IFS_W(S_TAU, jk) = znorm * zdz2n;
                    } else {
                        IFS_W(S_TAU, jk) = znorm * IFS_W(S_DZ2, jk);
                    }
                    IFS_W(S_TAU, jk) = ifs_min(IFS_W(S_TAU, jk), IFS_W(S_TAU, jk + 1));
                }
            }
        }
        const double ztau_envh = IFS_W(S_TAU, KKENVH);
        const double ztau_crith = IFS_W(S_TAU, KKCRITH);
        for (int jk = 1; jk <= KLEV; ++jk) {
            if (jk > KKCRITH && jk < KKENVH) {
                const double zdelp = IFS_HALF(aph, jk - 1) - IFS_HALF(aph, KKENVH - 1);
                const double zdelpt = IFS_HALF(aph, KKCRITH - 1) - IFS_HALF(aph, KKENVH - 1);
                IFS_W(S_TAU, jk) = ztau_envh + (ztau_crith - ztau_envh) * zdelp / zdelpt;
            }
        }
    }

    // ---------------- GWDRAG: coefficients ----------------
    const int ILEVP1 = KLEV + 1;
    const int IKTOP = ngwdtop;
    for (int jk = 1; jk <= KLEV; ++jk) {
        double su = 0.0, sv = 0.0, sb = 0.0;
        if (lgwd) {
            const double zdelp = IFS_HALF(aph, jk) - IFS_HALF(aph, jk - 1);
            double ztemp;
            if (IFS_LEV(ap, jk) < GRFPLM) {
                const double zdelp0 = IFS_HALF(aph, IKTOP) - IFS_HALF(aph, 0);
                ztemp = -(RG * (IFS_W(S_TAU, IKTOP + 1) - IFS_W(S_TAU, 1)) * zdelp
                          / (IFS_W(S_VPH, ILEVP1) * (zdelp0 * zdelp0)));
            } else {
                ztemp = -(RG * (IFS_W(S_TAU, jk + 1) - IFS_W(S_TAU, jk)) / (zdelp * IFS_W(S_VPH, ILEVP1)));
            }
            su = (PULOW * PD1 - PVLOW * PD2) * ztemp / PDMOD;
            sv = (PVLOW * PD1 + PULOW * PD2) * ztemp / PDMOD;
            sb = 0.0;
            if (jk < ngwdlim) {
                su = copysign(ifs_min(fabs(su), GTENLIM), su);
                sv = copysign(ifs_min(fabs(sv), GTENLIM), sv);
            }
            if (jk >= KKENVH) {
                const double zb = 1.0 - 0.18 * pgamma - 0.04 * (pgamma * pgamma);
                const double zc = 0.48 * pgamma + 0.3 * (pgamma * pgamma);
                const double c = g239::g239_cos(IFS_W(S_PSI, jk));
                const double zcs = c * c;
                const double zss = 1.0 - zcs;
                const double zconb = GKWAKE * psig / (2.0 * phstd);
                const double uk = IFS_LEV(u, jk), vk = IFS_LEV(v, jk);
                const double zabsv = 0.5 * sqrt(uk * uk + vk * vk);
                const double zzd1 = zb * zcs + zc * zss;
                const double g2 = pgamma * pgamma;
                const double zratio = sqrt((zcs + g2 * zss) / (g2 * zcs + zss));
                sb = ifs_max(0.0, 2.0 - 1.0 / zratio) * zconb * IFS_W(S_ZDEP, jk) * zzd1 * zabsv;
                su = 0.0;
                sv = 0.0;
            }
        }
        IFS_LEV(soteu, jk) = su;
        IFS_LEV(sotev, jk) = sv;
        IFS_LEV(sobeta, jk) = sb;
    }
    gamma_io[col] = pgamma;
}

// ---------------- GWDRAG_WMS ----------------
#define WMS_NAZ 4
#define WMS_NC 20
// workspace slots, (nlev + 2) per column each
#define W_UH 0
#define W_VH 1
#define W_BVF 2
#define W_RHO 3
#define W_TH 4
#define W_FCT 5
#define W_UI 6      // 4 slots
#define W_PU 10     // 4 slots
#define W_DFL 14    // 4 slots
#define W_CRT 18    // 4 slots
#define IFS_WMS_SLOTS 22

extern "C" __global__ void ifs_gwdrag_wms_column(
    const int ncol, const int nlev, const int ilaunch, const double ptstep,
    const double rd, const double rcpd, const double ra, const double rpi,
    const double* __restrict__ t, const double* __restrict__ u, const double* __restrict__ v,
    const double* __restrict__ ap, const double* __restrict__ aph, const double* __restrict__ geo,
    const double* __restrict__ gelat, const double* __restrict__ gaw,
    double* __restrict__ tenu, double* __restrict__ tenv,
    double* __restrict__ fluxu, double* __restrict__ fluxv,
    double* __restrict__ ws)
{
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= ncol) return;
    const int KLEV = nlev;
    const double RG = IFS_RG;
    // SUGWD / SUGWWMS defaults
    const double GSSEC = 1.E-12;
    const double GFLUXLAUN = 3.75E-3, GCSTAR = 1.0, GMSTAR = 2000.0, GGAUSSA = 20.0, GGAUSSB = -0.25;
    const double ZRADTODEG = 57.29577951;
    const int ILAUNCH = ilaunch;
    const double ZFLUXGLOB = GFLUXLAUN;
    const double ZMS = 2 * rpi / GMSTAR;

    // PAPHM1 here is (KLON, KLEV+1): Fortran index j is half level j - 1.
#define WMS_PH(j) IFS_HALF(aph, (j) - 1)
    for (int jk = 1; jk <= KLEV; ++jk) {
        IFS_LEV(tenu, jk) = 0.0;
        IFS_LEV(tenv, jk) = 0.0;
    }
    for (int a = 0; a < WMS_NAZ; ++a)
        for (int jk = 0; jk <= KLEV + 1; ++jk) {
            IFS_W(W_PU + a, jk) = 0.0; IFS_W(W_CRT + a, jk) = 0.0; IFS_W(W_DFL + a, jk) = 0.0;
        }
    for (int jk = 0; jk <= KLEV; ++jk) {
        IFS_HALF(fluxu, jk) = 0.0;
        IFS_HALF(fluxv, jk) = 0.0;
    }
#define WMS_FLUXU(j) IFS_HALF(fluxu, (j) - 1)
#define WMS_FLUXV(j) IFS_HALF(fluxv, (j) - 1)
    const double ZCIMIN = 0.50, ZCIMAX = 100.0;
    const double ZGAM = 0.25;
    double zci_min[WMS_NAZ];
    for (int a = 0; a < WMS_NAZ; ++a) zci_min[a] = ZCIMIN;
    for (int jk = 2; jk <= KLEV; ++jk) {
        IFS_W(W_TH, jk) = 0.5 * (IFS_LEV(t, jk - 1) + IFS_LEV(t, jk));
        IFS_W(W_UH, jk) = 0.5 * (IFS_LEV(u, jk - 1) + IFS_LEV(u, jk));
        IFS_W(W_VH, jk) = 0.5 * (IFS_LEV(v, jk - 1) + IFS_LEV(v, jk));
    }
    IFS_W(W_TH, 1) = IFS_LEV(t, 1);
    IFS_W(W_UH, 1) = IFS_LEV(u, 1);
    IFS_W(W_VH, 1) = IFS_LEV(v, 1);
    const double ZCONS1 = 1.0 / rd;
    const double ZCONS2 = (RG * RG) / rcpd;
    for (int jk = KLEV; jk >= 2; --jk) {
        const double zdelp = IFS_LEV(geo, jk) - IFS_LEV(geo, jk - 1);
        IFS_W(W_RHO, jk) = WMS_PH(jk) * ZCONS1 / IFS_W(W_TH, jk);
        double bvf = ZCONS2 / IFS_W(W_TH, jk) * (1.0 + rcpd * (IFS_LEV(t, jk) - IFS_LEV(t, jk - 1)) / zdelp);
        bvf = ifs_max(bvf, GSSEC);
        IFS_W(W_BVF, jk) = sqrt(bvf);
    }
    const double ZANG = 2 * rpi / WMS_NAZ;
    double ZAZ_FCT = 1.0, ZNORM = 0.0;
    double zcosang[WMS_NAZ], zsinang[WMS_NAZ];
    for (int a = 0; a < WMS_NAZ; ++a) {
        const double zang1 = a * ZANG;
        zcosang[a] = g239::g239_cos(zang1);
        zsinang[a] = g239::g239_sin(zang1);
        ZNORM = ZNORM + fabs(zcosang[a]);
    }
    ZAZ_FCT = 2.0 * ZAZ_FCT / ZNORM;
    const double ZXMAX = 1.0 / ZCIMIN, ZXMIN = 1.0 / ZCIMAX;
    const double ZXRAN = ZXMAX - ZXMIN;
    const double ZDX = ZXRAN / (double)(WMS_NC - 1);
    const double ZX1 = ZXRAN / (glibc_exp(ZXRAN / ZGAM) - 1.0);
    const double ZX2 = ZXMIN - ZX1;
    double zci[WMS_NC], zdci[WMS_NC];
    for (int n = 0; n < WMS_NC; ++n) {
        const double ztx = (double)n * ZDX + ZXMIN;
        const double zx = ZX1 * glibc_exp((ztx - ZXMIN) / ZGAM) + ZX2;
        zci[n] = 1.0 / zx;
        zdci[n] = (zci[n] * zci[n]) * (ZX1 / ZGAM) * glibc_exp((ztx - ZXMIN) / ZGAM) * ZDX;
    }
    double zul[WMS_NAZ];
    for (int a = 0; a < WMS_NAZ; ++a)
        zul[a] = zcosang[a] * IFS_W(W_UH, ILAUNCH) + zsinang[a] * IFS_W(W_VH, ILAUNCH);
    const double zbvfl = IFS_W(W_BVF, ILAUNCH);
    for (int jk = 2; jk <= ILAUNCH; ++jk)
        for (int a = 0; a < WMS_NAZ; ++a) {
            const double zu = zcosang[a] * IFS_W(W_UH, jk) + zsinang[a] * IFS_W(W_VH, jk);
            IFS_W(W_UI + a, jk) = zu - zul[a];
        }
    for (int jk = 2; jk <= ILAUNCH; ++jk) IFS_W(W_FCT, jk) = IFS_W(W_RHO, jk) / IFS_W(W_BVF, jk);
    // NSLOPE = 1, LGSATL off
    double zflux[WMS_NC][WMS_NAZ], zact[WMS_NC][WMS_NAZ], zacc[WMS_NC][WMS_NAZ];
    for (int n = 0; n < WMS_NC; ++n) {
        const double zcin = zci[n];
        const double m = ZMS * zcin;
        const double m2 = m * m;
        const double zcin4 = m2 * m2;
        const double b2 = zbvfl * zbvfl;
        const double zbvfl4 = b2 * b2;
        zflux[n][0] = IFS_W(W_FCT, ILAUNCH) * zbvfl4 * zcin / (zbvfl4 + zcin4);
        zact[n][0] = 1.0;
        zacc[n][0] = 0.0;
    }
    for (int n = 0; n < WMS_NC; ++n)
        IFS_W(W_PU, ILAUNCH) = IFS_W(W_PU, ILAUNCH) + zflux[n][0] * zdci[n];
    const double ZDXA = 1.0 / 29.E3, ZDXB = 1.0 / 3.5E3;
    double zfluxlaun, zfnorm;
    {
        const double zdx = ifs_max(1.E2, 2 * ra * sqrt(rpi * gaw[col]));
        const double zdxs = 1.0 - ifs_min(1.0, g239::g239_atan((ifs_max(1.0 / zdx, ZDXA) - ZDXA) / (ZDXB - ZDXA)));
        zfluxlaun = ZFLUXGLOB * zdxs;
        zfnorm = zfluxlaun / IFS_W(W_PU, ILAUNCH);
        // LOZPR, NGAUSS = 2
        const double zgelatdeg = gelat[col] * ZRADTODEG;
        const double zgauss = GGAUSSB * glibc_exp((-zgelatdeg * zgelatdeg) / (2 * GGAUSSA * GGAUSSA));
        zfluxlaun = (1.0 + zgauss) * zfluxlaun;
        zfnorm = zfluxlaun / IFS_W(W_PU, ILAUNCH);
    }
    for (int a = 0; a < WMS_NAZ; ++a) IFS_W(W_PU + a, ILAUNCH) = zfluxlaun;
    for (int jk = 2; jk <= ILAUNCH; ++jk) IFS_W(W_FCT, jk) = zfnorm * IFS_W(W_FCT, jk);
    for (int n = 0; n < WMS_NC; ++n) zflux[n][0] = zfnorm * zflux[n][0];
    for (int a = 1; a < WMS_NAZ; ++a)
        for (int n = 0; n < WMS_NC; ++n) {
            zflux[n][a] = zflux[n][0];
            zact[n][a] = 1.0;
            zacc[n][a] = 1.0;
        }
    for (int a = 0; a < WMS_NAZ; ++a) {
        for (int jk = ILAUNCH - 1; jk >= 2; --jk) {
            zci_min[a] = ifs_max(zci_min[a], IFS_W(W_UI + a, jk));
            const double Z0P5 = 0.5;
            for (int n = 0; n < WMS_NC; ++n) {
                const double zatmp = Z0P5 + copysign(Z0P5, zci[n] - zci_min[a]);
                zacc[n][a] = zact[n][a] - zatmp;
                zact[n][a] = zatmp;
            }
            for (int n = 0; n < WMS_NC; ++n)
                IFS_W(W_DFL + a, jk) = IFS_W(W_DFL + a, jk) + zacc[n][a] * zflux[n][a] * zdci[n];
            if (IFS_W(W_DFL + a, jk) > 0.0) {
                double zatmp = IFS_W(W_CRT + a, jk);
                for (int n = 0; n < WMS_NC; ++n)
                    zatmp = zatmp + zci[n] * zacc[n][a] * zflux[n][a] * zdci[n];
                IFS_W(W_CRT + a, jk) = zatmp / IFS_W(W_DFL + a, jk);
            } else {
                IFS_W(W_CRT + a, jk) = IFS_W(W_CRT + a, jk + 1);
            }
            // GPTWO = 2
            for (int n = 0; n < WMS_NC; ++n) {
                const double zcin = zci[n];
                const double zcinc = 1.0 / zcin;
                const double d = zcin - IFS_W(W_UI + a, jk);
                const double zfluxs = GCSTAR * IFS_W(W_FCT, jk) * (d * d) * zcinc;
                const double zdep = zact[n][a] * (zflux[n][a] - zfluxs);
                if (zdep > 0.0) zflux[n][a] = zfluxs;
            }
            for (int n = 0; n < WMS_NC; ++n)
                IFS_W(W_PU + a, jk) = IFS_W(W_PU + a, jk) + zact[n][a] * zflux[n][a] * zdci[n];
        }
    }
    const double Z0P0 = 0.0;
    const double ZRGPTS = 1.0 / (RG * ptstep);
    for (int a = 0; a < WMS_NAZ; ++a) {
        double zcngl = 0.0;
        for (int jk = 2; jk <= ILAUNCH; ++jk) {
            const double zulm = zcosang[a] * IFS_LEV(u, jk) + zsinang[a] * IFS_LEV(v, jk) - zul[a];
            IFS_W(W_DFL + a, jk - 1) = IFS_W(W_DFL + a, jk - 1) + zcngl;
            double zdft = ifs_min(IFS_W(W_DFL + a, jk - 1), 2.0 * (IFS_LEV(ap, jk - 1) - IFS_LEV(ap, jk)) *
                                  (IFS_W(W_CRT + a, jk - 1) - zulm) * ZRGPTS);
            zdft = ifs_max(zdft, Z0P0);
            zcngl = IFS_W(W_DFL + a, jk - 1) - zdft;
            IFS_W(W_PU + a, jk) = IFS_W(W_PU + a, jk) - zcngl;
        }
    }
    for (int a = 0; a < WMS_NAZ; ++a)
        for (int jk = ILAUNCH; jk >= 2; --jk) {
            WMS_FLUXU(jk) = WMS_FLUXU(jk) + IFS_W(W_PU + a, jk) * ZAZ_FCT * zcosang[a];
            WMS_FLUXV(jk) = WMS_FLUXV(jk) + IFS_W(W_PU + a, jk) * ZAZ_FCT * zsinang[a];
        }
    for (int jk = 1; jk <= ILAUNCH; ++jk) {
        const double zdelp = RG / (WMS_PH(jk + 1) - WMS_PH(jk));
        IFS_LEV(tenu, jk) = (WMS_FLUXU(jk + 1) - WMS_FLUXU(jk)) * zdelp;
        IFS_LEV(tenv, jk) = (WMS_FLUXV(jk + 1) - WMS_FLUXV(jk)) * zdelp;
    }
#undef WMS_PH
#undef WMS_FLUXU
#undef WMS_FLUXV
}
