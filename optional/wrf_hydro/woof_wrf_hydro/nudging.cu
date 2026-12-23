// WOOF-OPTIN: wrf-hydro
// Derived from WRF-Hydro (UCAR) as shipped in WRF 4.7.1 and 4.8.1 hydro/; see
// optional/wrf_hydro/LICENSE and NOTICE.md.  Not part of the default build or
// of any wheel.
//
// WRF-Hydro's streamflow nudging term, nudge_term_all / nudge_term_link and
// time_wt (hydro/nudging/module_stream_nudging.F90 :2039-2824 in 4.8.1),
// without temporal persistence, one MPP_LAND process.  The host
// (woof_wrf_hydro.nudging) holds the observation window and hands each link
// its contributions in WRF's order (observation time, then observation): the
// gauge's link, discharge, quality, G, tau, the observation's time in seconds
// after the step's start and the spatial weight at this link.  The innovation
// reads every gauge's flow before any link is nudged (WRF's gathered copy);
// here that copy is QLINK(:,1), which the commit has just set to QLINK(:,2).
// The sums start at 1.e-37 (WRF's "zero"), so a link with no observation
// takes a nudge of 1.e-37.  x**y with a real exponent is glibc's powf.

__device__ static float ng_time_wt(int obs_sec, int hydro_adv, float tau)
{
    int diff = obs_sec - hydro_adv;                       // geth_idts(obsTime, hydroTime)
    int minutes = (int)__fdiv_rn((float)diff, 60.0f);     // timeDiff = timeDiff / 60.
    int a = minutes < 0 ? -minutes : minutes;
    if ((float)a > tau) return 0.0f;
    const float ten = 10.0f, one = 1.0f;
    return __fmul_rn(10000000000.0f,
                     gfk_pow(__fdiv_rn(one, ten), __fdiv_rn((float)a, __fdiv_rn(tau, ten))));
}

extern "C" __global__
void ng_term(const int* __restrict__ start, const int* __restrict__ obs_link,
             const float* __restrict__ obs_q, const float* __restrict__ obs_qc,
             const float* __restrict__ obs_g, const float* __restrict__ obs_tau,
             const int* __restrict__ obs_sec, const float* __restrict__ obs_ws,
             const float* __restrict__ qlink1, float* __restrict__ qlink2,
             float* __restrict__ nudge, int hydro_adv, int nlinks)
{
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= nlinks) return;
    const float zero = 1.e-37f, smallest_weight = 1.e-8f;
    float term = zero, weighting = zero;
    for (int p = start[k]; p < start[k + 1]; ++p) {
        float innov = __fmul_rn(__fsub_rn(obs_q[p], qlink1[obs_link[p]]), obs_qc[p]);
        float tw = ng_time_wt(obs_sec[p], hydro_adv, obs_tau[p]);
        float ws = obs_ws[p];
        term = __fadd_rn(term, __fmul_rn(__fmul_rn(__fmul_rn(__fmul_rn(__fmul_rn(innov, obs_g[p]),
                                                                       tw), tw), ws), ws));
        weighting = __fadd_rn(weighting, __fmul_rn(__fmul_rn(__fmul_rn(tw, tw), ws), ws));
    }
    if (fabsf(weighting) > smallest_weight) term = __fdiv_rn(term, weighting);
    float q2 = __fadd_rn(qlink2[k], term);
    qlink2[k] = q2;
    nudge[k] = __fsub_rn(q2, qlink1[k]);                  // nudgeAdj = discharge(:,2) - discharge(:,1)
}

// discharge(:,1) = discharge(:,2), after every link is nudged.
extern "C" __global__
void ng_copy(const float* __restrict__ qlink2, float* __restrict__ qlink1, int nlinks)
{
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= nlinks) return;
    qlink1[k] = qlink2[k];
}
