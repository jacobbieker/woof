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

// ---------------------------------------------------------------------------
// temporalPersistence = .true.
//
// Times are seconds after the host's EPOCH (int32); MISSING stands for
// missingLastObsTime.  The lastObs window of gauge g is entries
// [g * nlast, (g + 1) * nlast), oldest first, as obsStaticStr_SoA's
// lastObs*(:, g).
#define NG_MISSING 2147483647

// The lastObs update of nudge_term_link :2345-2380, one thread per gauge.
// WRF makes it in the link loop, on the first reach the gauge affects, over
// the window's observations of the gauge in order (time slot, then
// observation); every later reach finds nothing newer, and the gauge's own
// reach (which it always affects) comes no earlier than that first one, so
// the window is complete before any reach reads it.  The modelled discharge
// is the gathered copy, QLINK(:,1) here (see ng_term).
extern "C" __global__
void ng_lastobs(const int* __restrict__ gstart, const int* __restrict__ obs_sec,
                const float* __restrict__ obs_q, const float* __restrict__ obs_qc,
                const int* __restrict__ cell, const float* __restrict__ qlink1,
                int* __restrict__ ltime, float* __restrict__ lq, float* __restrict__ lmq,
                float* __restrict__ lqc, int lsm, int hydro_adv, int nlast, int ngauges)
{
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= ngauges) return;
    const size_t b = (size_t)g * nlast;
    for (int p = gstart[g]; p < gstart[g + 1]; ++p) {
        int obs_time = obs_sec[p];                       // seconds after EPOCH
        int prst_dt = (lsm + hydro_adv) - obs_time;      // geth_idts(hydroTime, obsTime)
        int last = ltime[b + nlast - 1];
        int obs_dt = (last == NG_MISSING) ? 1 : obs_time - last;
        if (prst_dt >= 0 && obs_dt > 0 && obs_qc[p] == 1.0f) {
            for (int t = 0; t < nlast - 1; ++t) {
                ltime[b + t] = ltime[b + t + 1];
                lq[b + t] = lq[b + t + 1];
                lmq[b + t] = lmq[b + t + 1];
                lqc[b + t] = lqc[b + t + 1];
            }
            ltime[b + nlast - 1] = obs_time;
            lq[b + nlast - 1] = obs_q[p];
            lmq[b + nlast - 1] = qlink1[cell[g]];
            lqc[b + nlast - 1] = obs_qc[p];
        }
    }
}

// biasMask of nudge_term_link :2477-2549 for entry t (0-based): quality 1,
// a time, a modelled discharge above "zero", and t at or above cut (the
// age filter's or the pair-count filter's lowest kept entry).
__device__ static bool ng_base(const int* lt, const float* lmq, const float* lqc, int t)
{
    return lqc[t] == 1.0f && lt[t] != NG_MISSING && lmq[t] > 1.e-37f;
}

// The persisted nudge of nudge_term_link :2453-2730 at the reach of gauge g
// (whGageId), parameters row pr (whPrstParams), the reach's gathered flow d.
// err bit 1: last obs in the future; bit 2: no usable last obs.
__device__ static float ng_persist(int k, int g, int pr, float d, const int* __restrict__ ltime,
                                   const float* __restrict__ lq, const float* __restrict__ lmq,
                                   const float* __restrict__ lqc,
                                   const float* __restrict__ qthresh,
                                   const float* __restrict__ expcoeff,
                                   const float* __restrict__ t0, int nlast, int nmonth,
                                   int nthresh, int month, int hydro_time, int init_time,
                                   int persist_bias, int before_t0, int min_pairs, int max_age,
                                   int inv_dist, int no_const, float dtrt_ch,
                                   int* __restrict__ err)
{
    const float zero = 1.e-37f, smallest_nudge = 1.e-10f;
    const int* lt = ltime + (size_t)g * nlast;
    const float* o = lq + (size_t)g * nlast;
    const float* m = lmq + (size_t)g * nlast;
    const float* qc = lqc + (size_t)g * nlast;
    bool pbl = persist_bias != 0;
    int cut = 0;          // biasMask(t) = base(t) .and. t >= cut
    int wlow = nlast;     // biasWeights(t) set for t >= wlow (maxAge > 0), else -9999
    if (pbl) {
        if (max_age > 0) {
            int ref = before_t0 ? init_time : hydro_time;
            cut = nlast;
            for (int t = nlast - 1; t >= 0; --t) {
                if (lt[t] == NG_MISSING) break;
                int dt = ref - lt[t];
                wlow = t;
                if (dt > max_age * 60 * 60) break;
                cut = t;
            }
        } else if (max_age < 0 && -max_age < nlast) {
            int pairs = 0;
            for (int t = nlast - 1; t >= 0; --t) {
                if (ng_base(lt, m, qc, t)) {
                    pairs += 1;
                    if (pairs > -max_age) { cut = t + 1; break; }
                }
            }
            // entries below the (-maxAge)-th pair from the top are dropped; cut is the
            // lowest kept index (every true entry above it is among the first -maxAge)
            if (pairs <= -max_age) cut = 0;
        }
        int count = 0;
        for (int t = cut; t < nlast; ++t) count += ng_base(lt, m, qc, t);
        if (count < min_pairs) pbl = false;
    }
    if (lt[nlast - 1] == NG_MISSING) return zero;
    // 5)-7): the month's flow class and its decay coefficient
    int wh = 1;
    const float* qt = qthresh + ((size_t)pr * nmonth + (month - 1)) * nthresh;
    for (int t = 0; t < nthresh; ++t)
        if (d > qt[t]) wh = t + 2;
    float prst_b = expcoeff[((size_t)pr * nmonth + (month - 1)) * (nthresh + 1) + (wh - 1)];
    // 9) the time since the last usable obs
    int prst_int = -9999 * 60;
    for (int t = nlast - 1; t >= 0; --t) {
        if (pbl) {
            if (!(ng_base(lt, m, qc, t) && t >= cut)) continue;
        } else {
            if (qc[t] == 0.0f) continue;
        }
        prst_int = hydro_time - lt[t];
        if (prst_int < 0) atomicOr(err, 1);          // futureLastObsFatal: hydro_stop
        break;
    }
    if (prst_int == -9999 * 60) { atomicOr(err, 2); return zero; }
    float prst_dt = __fdiv_rn((float)prst_int, 60.0f);
    // 10) the observation error, and the bias
    float prst_err = __fsub_rn(o[nlast - 1], d);
    float bias = 0.0f;
    if (pbl) {
        if (inv_dist) {
            // biasWeights(t) = real(obsDtInt + dtrt_ch) for t >= wlow, -9999 below
            int n = 0;
            float wmin = 0.0f;
            bool first = true;
            for (int t = 0; t < nlast; ++t) {
                float w = (t >= wlow)
                    ? __fadd_rn((float)((before_t0 ? init_time : hydro_time) - lt[t]), dtrt_ch)
                    : -9999.0f;
                if (ng_base(lt, m, qc, t) && t >= cut && w > zero) {
                    n += 1;
                    if (first || w < wmin) wmin = w;
                    first = false;
                }
            }
            if (n < min_pairs) {
                pbl = false;
            } else {
                float wsum = 0.0f, num = 0.0f;
                for (int t = 0; t < nlast; ++t) {
                    float w = (t >= wlow)
                        ? __fadd_rn((float)((before_t0 ? init_time : hydro_time) - lt[t]),
                                    dtrt_ch)
                        : -9999.0f;
                    w = gfk_pow(__fdiv_rn(1.0f, __fdiv_rn(w, wmin)), 5.0f);
                    if (ng_base(lt, m, qc, t) && t >= cut && w > zero) {
                        wsum = __fadd_rn(wsum, w);
                        num = __fadd_rn(num, __fmul_rn(w, __fsub_rn(o[t], m[t])));
                    }
                }
                bias = __fdiv_rn(num, wsum);
            }
        } else {
            float num = 0.0f;
            int n = 0;
            for (int t = 0; t < nlast; ++t) {
                if (ng_base(lt, m, qc, t) && t >= cut) {
                    num = __fadd_rn(num, __fsub_rn(o[t], m[t]));
                    n += 1;
                }
            }
            bias = __fdiv_rn(num, (float)(n > 1 ? n : 1));
        }
        if (pbl && no_const) {
            float t0k = t0[k];
            float delta = __fsub_rn(d, t0k);
            const float q25 = 0.03125f;                   // .25**2.5, folded
            if (bias < zero && delta < zero) {
                if (t0k > 0.01f)
                    bias = __fmul_rn(bias, __fsub_rn(1.0f, __fmul_rn(1.0f, __fsub_rn(gfk_pow(
                        __fadd_rn(__fdiv_rn(fabsf(delta), t0k), 0.25f), 2.5f), q25))));
                else
                    bias = zero;
                bias = fminf(bias, zero);
                bias = fmaxf(bias, __fdiv_rn(__fmul_rn(-1.0f, d), 2.0f));
            }
            if (bias > zero && delta > zero) {
                if (t0k > 0.01f)
                    bias = __fmul_rn(bias, __fsub_rn(1.0f, __fmul_rn(1.0f, __fsub_rn(gfk_pow(
                        __fadd_rn(__fdiv_rn(fabsf(delta), t0k), 0.25f), 2.5f), q25))));
                else
                    bias = __fmul_rn(bias, __fsub_rn(1.0f, __fmul_rn(1.0f, __fsub_rn(gfk_pow(
                        __fadd_rn(__fdiv_rn(fabsf(delta), 0.01f), 0.25f), 2.5f), q25))));
                bias = fmaxf(bias, zero);
            }
        }
    }
    // 11) the persisted nudge
    float e = gfk_exp(__fdiv_rn(__fmul_rn(-1.0f, prst_dt), prst_b));
    float nudge = __fmul_rn(__fmul_rn(qc[nlast - 1], prst_err), e);
    if (pbl) nudge = __fadd_rn(nudge, __fmul_rn(bias, __fsub_rn(1.0f, e)));
    if (__fadd_rn(d, nudge) < zero) nudge = __fadd_rn(__fsub_rn(zero, d), smallest_nudge);
    return nudge;
}

// nudge_term_all with temporalPersistence: ng_term's terms; a reach whose
// weighting is not above 1.e-8 takes "zero", or, on a gauge's reach, the
// persisted nudge.  ng_lastobs has run first.
extern "C" __global__
void ng_term_prst(const int* __restrict__ start, const int* __restrict__ obs_link,
                  const float* __restrict__ obs_q, const float* __restrict__ obs_qc,
                  const float* __restrict__ obs_g, const float* __restrict__ obs_tau,
                  const int* __restrict__ obs_sec, const float* __restrict__ obs_ws,
                  const float* __restrict__ qlink1, float* __restrict__ qlink2,
                  float* __restrict__ nudge, int hydro_adv, int nlinks,
                  const int* __restrict__ gauge_of, const int* __restrict__ prm,
                  const int* __restrict__ ltime, const float* __restrict__ lq,
                  const float* __restrict__ lmq, const float* __restrict__ lqc,
                  const float* __restrict__ qthresh, const float* __restrict__ expcoeff,
                  const float* __restrict__ t0, int nlast, int nmonth, int nthresh, int month,
                  int lsm, int init_time, int persist_bias, int before_t0, int min_pairs,
                  int max_age, int inv_dist, int no_const, float dtrt_ch,
                  int* __restrict__ err)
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
    if (fabsf(weighting) > smallest_weight) {
        term = __fdiv_rn(term, weighting);
    } else {
        term = zero;
        int g = gauge_of[k];
        if (g >= 0)
            term = ng_persist(k, g, prm[g], qlink1[k], ltime, lq, lmq, lqc, qthresh, expcoeff,
                              t0, nlast, nmonth, nthresh, month, lsm + hydro_adv, init_time,
                              persist_bias, before_t0, min_pairs, max_age, inv_dist, no_const,
                              dtrt_ch, err);
    }
    float q2 = __fadd_rn(qlink2[k], term);
    qlink2[k] = q2;
    nudge[k] = __fsub_rn(q2, qlink1[k]);
}
