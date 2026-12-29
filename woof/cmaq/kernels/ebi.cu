// CMAQ's Euler backward iterative gas solver (US EPA, MIT licence, licenses/LICENSE-CMAQ-MIT.txt):
// gas/ebi_*/hrsolver.F and hrdriver.F's loop over cells, the same in every mechanism.  The mechanism's own
// routines come before this file (mech_<name>.cuh).

#define CMAQ_NEBITER 1000    // iterations per step
#define CMAQ_DTMIN 1.0e-8    // smallest step, min
#define CMAQ_EPSLON 1.0e-30
#define CMAQ_MAXPRED 1.0e3   // largest predicted concentration, ppm
#define CMAQ_ZERO 1.0e-40
#define CMAQ_FLOOR 1.0e-8    // smallest concentration the relative tolerance sees

// HRSOLVER.  Returns the iteration count, or its negative where the smallest step did not converge.
// keep_clock: after a failed substep only the time still missing is stepped again; the source starts the whole
// step again from the concentrations already advanced.
__device__ int cmaq_solve(CMAQ_WS, int n_steps, double tmstep, int keep_clock) {
    double dtc = tmstep;
    int iterations = 0, backups = 0, n_inner = 1, step = 1;
    bool converged = true;
    unsigned int high[(CMAQ_NS + 31) / 32];
    for (int k = 0; k < (CMAQ_NS + 31) / 32; ++k) high[k] = 0u;
    for (int s = 0; s < CMAQ_NS; ++s) if (!(YC(s) <= CMAQ_MAXPRED)) high[s >> 5] |= 1u << (s & 31);
    for (;;) {
        int left = n_inner;
        while (left > 0) {
            if (converged) for (int s = 0; s < CMAQ_NS; ++s) YC0(s) = YC(s);
            for (int iter = 0; iter < CMAQ_NEBITER; ++iter) {
                ++iterations;
                cmaq_hrrates(CMAQ_WS_PASS);
                cmaq_hrg1(CMAQ_WS_PASS, dtc);
                cmaq_hrg2(CMAQ_WS_PASS, dtc);
                cmaq_hrg3(CMAQ_WS_PASS, dtc);
                cmaq_hrg4(CMAQ_WS_PASS, dtc);
                cmaq_hrprodloss(CMAQ_WS_PASS);
                for (int e = 0; e < CMAQ_NE; ++e) {
                    const int s = CMAQ_EBISP[e];
                    YCP(s) = DMUL(YC(s), DDIV(DADD(YC0(s), DMUL(PROD(s), dtc)), DADD(YC(s), DMUL(LOSS(s), dtc))));
                }
                converged = true;
                bool runaway = false;
                for (int s = 0; s < CMAQ_NS; ++s) {
                    const double old = YC(s), now = f2cu_maxd(CMAQ_ZERO, YCP(s));
                    const double aerror = f2cu_maxd(fabs(DSUB(old, now)), CMAQ_EPSLON);
                    const double rerror = DDIV(aerror, f2cu_maxd(CMAQ_FLOOR, fabs(DADD(old, now))));
                    if (rerror > CMAQ_RTOL[s] || aerror > 1.0e-5) converged = false;
                    if (now > CMAQ_MAXPRED && !((high[s >> 5] >> (s & 31)) & 1u)) { runaway = true; converged = false; }
                    YCP(s) = now;
                    YC(s) = now;
                }
                if (runaway || converged) break;
            }
            if (!converged) break;
            --left;
        }
        if (converged) {
            if (++step > n_steps) return iterations;
            if (backups == 0) continue;
            backups = 0;
            n_inner = 1;
            dtc = tmstep;
        } else {
            if (!(dtc > CMAQ_DTMIN)) return -iterations;
            ++backups;
            for (int s = 0; s < CMAQ_NS; ++s) YC(s) = YC0(s);
            dtc = DMUL(0.5, dtc);
            n_inner = keep_clock ? 2 * left : 1 << backups;
        }
    }
}

// HRDRIVER's loop body for points first .. first + count - 1 of a (levels, columns) field.
extern "C" __global__ void cmaq_gas(
    const unsigned long long *rows, const int *particle, const float *forward, const float *reverse,
    const float *temperature, const float *pressure, const float *qv, const float *density,
    const float *water, const float *ice, const float *photolysis, const float *surface,
    float vapour_ppm, double pa_to_atm, int n_steps, double tmstep, int keep_clock,
    long long points, int columns, long long first, int count, int stride_points, double *state, int *iterations) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= count) return;
    const long long p = first + t;
    const int column = (int)(p % columns), stride = stride_points;
    double *ws = state + t;
    const float inv_dens = __fdiv_rn(1.0f, density[p]);
    for (int s = 0; s < CMAQ_NS; ++s) {
        const float c = ((const float *)rows[s])[p];
        YC(s) = (double)(particle[s] ? f2cu_maxf(1.0e-30f, __fmul_rn(__fmul_rn(inv_dens, forward[s]), c))
                                     : f2cu_maxf(c, 1.0e-30f));
        PROD(s) = 0.0;
        LOSS(s) = 0.0;
    }
    for (int r = 0; r < CMAQ_NR; ++r) RXRAT(r) = 0.0;
    double rj[CMAQ_NJ], het[CMAQ_NH];
    bool sun = false;
    for (int j = 0; j < CMAQ_NJ; ++j) {
        rj[j] = (double)photolysis[j * points + p];
        if (rj[j] > 0.0) sun = true;
    }
    for (int h = 0; h < CMAQ_NH; ++h) het[h] = (double)surface[h * points + p];
    cmaq_calc_rconst(CMAQ_WS_PASS, (double)temperature[p], DMUL(pa_to_atm, (double)pressure[p]),
                     (double)f2cu_maxf(__fmul_rn(vapour_ppm, qv[p]), 0.0f), rj, het, sun,
                     f2cu_maxd(0.0, (double)__fsub_rn(water[column], ice[column])), 1);
    iterations[p] = cmaq_solve(CMAQ_WS_PASS, n_steps, tmstep, keep_clock);
    for (int s = 0; s < CMAQ_NS; ++s) {
        const double y = f2cu_maxd(YC(s), 1.0e-30);
        ((float *)rows[s])[p] = (float)(particle[s] ? DMUL((double)__fmul_rn(reverse[s], density[p]), y) : y);
    }
}
