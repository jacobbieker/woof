// CREST water balance and EF5's kinematic-wave and linear-reservoir routing on the device
// (woof.hex.flood.crest).  A woof reference implementation of HyDROSLab/EF5 src/CRESTModel.cpp,
// src/KinematicRoute.cpp and src/LinearRoute.cpp at d71621b948c9e13c4d74c4cd69e11bdf6c09c50a (public domain,
// the Unlicense: EF5-NOTICE.txt beside this file).
//
// Every operation is written as EF5's C++ evaluates it on x86-64: float and double operands promoted as the
// C++ rules promote them, one rounding per operation (the CF_* / CD_* intrinsics, so no contraction whatever the
// compiler options), libm calls resolved as g++/libstdc++ resolves EF5's pow overloads (pow(float, float) is
// powf; any double argument makes it pow) and evaluated by woof's transcriptions of glibc's powf and pow as an
// FMA-capable x86-64 CPU runs them (gfk_pow_fma, glibc_pow).  Sums over upstream cells run in EF5's visiting
// order from 0.0, one thread per sum, so no float sum depends on the launch.
//
// mode: a bit mask of the corrections in crest.py (_FIX); 0 = exact (EF5's words).  Bit 1: CREST-C1, C2 and C3;
// bit 2: CREST-C4.

#define CF_ADD(a, b) __fadd_rn((a), (b))
#define CF_SUB(a, b) __fsub_rn((a), (b))
#define CF_MUL(a, b) __fmul_rn((a), (b))
#define CF_DIV(a, b) __fdiv_rn((a), (b))
#define CD_ADD(a, b) __dadd_rn((a), (b))
#define CD_SUB(a, b) __dsub_rn((a), (b))
#define CD_MUL(a, b) __dmul_rn((a), (b))
#define CD_DIV(a, b) __ddiv_rn((a), (b))

__device__ __forceinline__ float crest_powf(float x, float y) { return gfk_pow_fma(x, y); }
__device__ __forceinline__ double crest_pow(double x, double y) { return glibc_pow(x, y); }
__device__ __forceinline__ int crest_finite(float x) {
    return (__float_as_uint(x) & 0x7f800000u) != 0x7f800000u;
}

// ---- CRESTModel::InitializeParameters (scalar parameter path) -------------------------------------------
// In place on the per-node parameters: IM from percent, the initial soil moisture from IWU, and EF5's clamps
// in EF5's order (IWU is read before WM's fix-up; SM above WM is reported by EF5 and kept).
extern "C" __global__ void crest_init(int n, float *wm, float *b, float *im, float *fc, const float *iwu,
                                      float *sm) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    float IM = (float)CD_DIV((double)im[i], 100.0);
    float W = wm[i];
    float S = (float)CD_DIV((double)CF_MUL(iwu[i], W), 100.0);
    if (W < 0.0f) W = 100.0f;
    if (S < 0.0f) S = 0.0f;
    if (IM < 0.0f) IM = 0.0f;
    else if (IM > 1.0f) IM = 1.0f;
    float B = b[i];
    if (B < 0.0f) B = 1.0f;
    else if (B != B) B = 0.0f;
    float F = fc[i];
    if (F < 0.0f) F = 1.0f;
    wm[i] = W; b[i] = B; im[i] = IM; fc[i] = F; sm[i] = S;
}

// ---- CRESTModel::WaterBalanceInt + the SM percentage of WaterBalance -------------------------------------
extern "C" __global__ void crest_water_balance(
        int n, float step_hours, const float *precip_in, const float *pet_in, const float *wm, const float *b,
        const float *im, const float *ke, const float *fc, float *sm, double *excess_overland,
        double *excess_interflow, double *act_et, float *sm_percent, float *fast_flow, float *slow_flow) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    const float WM = wm[i], B = b[i], IM = im[i], KE = ke[i], FC = fc[i];
    float SM = sm[i];
    double precip = (double)CF_MUL(precip_in[i], step_hours);
    double pet = (double)CF_MUL(pet_in[i], step_hours);
    double R = 0.0, Wo = 0.0;
    double adjPET = CD_MUL(pet, (double)KE);
    double ex_o, ex_i, et;
    if (precip > adjPET) {
        double precipSoil = CD_MUL(CD_SUB(precip, adjPET), (double)CF_SUB(1.0f, IM));
        double precipImperv = CD_SUB(CD_SUB(precip, adjPET), precipSoil);
        double interflowExcess = (double)CF_SUB(SM, WM);
        if (interflowExcess < 0.0) interflowExcess = 0.0;
        if (SM > WM) SM = WM;
        if (SM < WM) {
            double Wmaxm = (double)CF_MUL(WM, CF_ADD(1.0f, B));
            double A = CD_MUL(Wmaxm, (double)CF_SUB(1.0f, crest_powf(CF_SUB(1.0f, CF_DIV(SM, WM)),
                                                                    CF_DIV(1.0f, CF_ADD(1.0f, B)))));
            if (CD_ADD(precipSoil, A) >= Wmaxm) {
                R = CD_SUB(precipSoil, (double)CF_SUB(WM, SM));
                if (R < 0.0) R = 0.0;
                Wo = (double)WM;
            } else {
                double b1 = (double)CF_ADD(1.0f, B);
                double infiltration = CD_MUL((double)WM,
                    CD_SUB(crest_pow(CD_SUB(1.0, CD_DIV(A, Wmaxm)), b1),
                           crest_pow(CD_SUB(1.0, CD_DIV(CD_ADD(A, precipSoil), Wmaxm)), b1)));
                if (infiltration > precipSoil) infiltration = precipSoil;
                R = CD_SUB(precipSoil, infiltration);
                if (R < 0.0) R = 0.0;
                Wo = CD_ADD((double)SM, infiltration);
            }
        } else {
            R = precipSoil;
            Wo = (double)WM;
        }
        double temX = CD_MUL(CD_DIV(CD_DIV(CD_ADD((double)SM, Wo), (double)WM), 2.0),
                             (double)CF_MUL(FC, step_hours));
        ex_i = (R <= temX) ? R : temX;
        ex_o = CD_ADD(CD_SUB(R, ex_i), precipImperv);
        et = adjPET;
        ex_i = CD_ADD(ex_i, interflowExcess);
    } else {
        ex_o = 0.0;
        double interflowExcess = (double)CF_SUB(SM, WM);
        if (interflowExcess < 0.0) interflowExcess = 0.0;
        ex_i = interflowExcess;
        if (SM > WM) SM = WM;
        double ExcessET = CD_DIV(CD_MUL(CD_SUB(adjPET, precip), (double)SM), (double)WM);
        if (ExcessET < (double)SM) {
            Wo = CD_SUB((double)SM, ExcessET);
        } else {
            Wo = 0.0;
            ExcessET = (double)SM;
        }
        et = CD_ADD(ExcessET, precip);
    }
    SM = (float)Wo;
    sm[i] = SM;
    excess_overland[i] = ex_o;
    excess_interflow[i] = ex_i;
    act_et[i] = et;
    double seconds = (double)CF_MUL(step_hours, 3600.0f);
    fast_flow[i] = (float)CD_ADD((double)fast_flow[i], CD_DIV(ex_o, seconds));
    slow_flow[i] = (float)CD_ADD((double)slow_flow[i], CD_DIV(ex_i, seconds));
    sm_percent[i] = (float)CD_DIV(CD_MUL((double)SM, 100.0), (double)WM);
}

// Runoff handed in from outside (woof.hex.flood.crest.Crest.route): added to the routing inputs in binary32.
extern "C" __global__ void crest_add_runoff(int n, const float *overland, const float *interflow,
                                            float *fast_flow, float *slow_flow) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    fast_flow[i] = CF_ADD(fast_flow[i], overland[i]);
    slow_flow[i] = CF_ADD(slow_flow[i], interflow[i]);
}

// ---- shared: the sqrt of the slope as EF5 takes it, pow(slope, 0.5f) (powf) widened to double ----------
extern "C" __global__ void route_slope_sqrt(int n, const float *slope, double *slope_sqrt) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    slope_sqrt[i] = (double)crest_powf(slope[i], 0.5f);
}

// ---- KWRoute::InitializeParameters (scalar path) and the interflow pass of InitializeRouting ------------
extern "C" __global__ void kw_init(int n, float *leaki, float *alpha, float *alpha0, float *beta,
                                   const float *isu, const float *under, const double *slope_sqrt,
                                   const float *hor_len, float *ir, double *nex_time) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    ir[i] = isu[i];
    float L = leaki[i];
    if (L < 0.0f) L = 0.0f;
    else if (L > 1.0f) L = 1.0f;
    leaki[i] = L;
    if (alpha[i] < 0.0f) alpha[i] = 1.0f;
    if (alpha0[i] < 0.0f) alpha0[i] = 1.0f;
    if (beta[i] < 0.0f) beta[i] = (float)0.6;
    float speedUnder = (float)CD_MUL((double)under[i], slope_sqrt[i]);
    nex_time[i] = (double)CF_DIV(hor_len[i], speedUnder);
}

// The cells a node's interflow leak reaches within one step (KWRoute::InitializeRouting's walk): downstream
// until the step's seconds run out, the basin ends or a channel cell is reached.  ``amount`` keeps its old
// word when the last cell crossed takes no time (EF5 leaves its zero-initialised entry).
extern "C" __global__ void kw_walk(int n, float seconds, const int *downstream, const int *channel,
                                   const double *nex_time, int *target0, int *target1, double *amount0,
                                   double *amount1) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    float cur_s = 0.0f, prev_s = 0.0f;
    int cur = i, prev = -1;
    while (cur_s < seconds && cur >= 0 && !channel[cur]) {
        prev_s = cur_s;
        prev = cur;
        cur_s = (float)CD_ADD((double)cur_s, nex_time[cur]);
        cur = downstream[cur];
    }
    target0[i] = cur;
    target1[i] = prev;
    if (cur >= 0 && !channel[cur]) {
        if (CF_SUB(cur_s, prev_s) > 0.0f) {
            double a = (double)CF_DIV(CF_SUB(seconds, prev_s), CF_SUB(cur_s, prev_s));
            amount0[i] = a;
            amount1[i] = CD_SUB(1.0, a);
        }
    } else {
        amount0[i] = 1.0;
        amount1[i] = 0.0;
    }
}

// The interflow reservoir of every hillslope (non-channel) node, KWRoute::RouteInt's second half: it depends
// only on the node's own state, so all nodes run at once.  leak[2 i + slot] is what reaches target<slot>.
extern "C" __global__ void kw_interflow(int n, const int *channel, const float *slow_flow, const float *leaki,
                                        const float *area, const int *target0, const int *target1,
                                        const double *amount0, const double *amount1, float *ir,
                                        double *leak) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    if (channel[i]) {
        leak[2 * i] = 0.0;
        leak[2 * i + 1] = 0.0;
        return;
    }
    float IR = CF_ADD(ir[i], slow_flow[i]);
    double interflowLeak = (double)CF_MUL(IR, leaki[i]);
    IR = (float)CD_SUB((double)IR, interflowLeak);
    if (IR < 0.0f) IR = 0.0f;
    ir[i] = IR;
    int t0 = target0[i], t1 = target1[i];
    leak[2 * i] = t0 >= 0 ? CD_DIV(CD_MUL(CD_MUL(interflowLeak, amount0[i]), (double)area[i]), (double)area[t0])
                          : 0.0;
    leak[2 * i + 1] = t1 >= 0 ? CD_DIV(CD_MUL(CD_MUL(interflowLeak, amount1[i]), (double)area[i]),
                                       (double)area[t1])
                              : 0.0;
}

// out[t] = 0.0 + the values listed for t, in the listed order (CSR); used for the kinematic interflow,
// whose list (sources from the last index to the first, slot 0 then 1: EF5's order) is fixed at setup.
extern "C" __global__ void route_gather(int n, const int *ptr, const int *index, const double *value,
                                        double *out) {
    int t = blockDim.x * blockIdx.x + threadIdx.x;
    if (t >= n) return;
    double s = 0.0;
    for (int e = ptr[t]; e < ptr[t + 1]; ++e) s = CD_ADD(s, value[index[e]]);
    out[t] = s;
}

// EF5's Newton solve of the kinematic-wave cell equation (the same block three times in RouteInt):
// (dt/dx) q + alpha q^beta = (dt/dx) q_in + alpha q_prev^beta + dt lateral.
__device__ float kw_solve(float seconds, float hor_len, double incoming, float prev, float lateral, float alpha,
                          float beta) {
    float backDiff = 0.0f;
    if (CD_ADD(incoming, (double)prev) > 0.0) {
        backDiff = (float)crest_pow(CD_DIV(CD_ADD(incoming, (double)prev), 2.0), CD_SUB((double)beta, 1.0));
        if (!crest_finite(backDiff)) backDiff = 0.0f;
    }
    float D = CF_DIV(seconds, hor_len);
    float A = (float)CD_MUL((double)D, incoming);
    float B = CF_MUL(CF_MUL(CF_MUL(alpha, beta), prev), backDiff);
    float C = CF_MUL(seconds, lateral);
    float E = CF_MUL(CF_MUL(alpha, beta), backDiff);
    float est = CF_DIV(CF_ADD(CF_ADD(A, B), C), CF_ADD(D, E));
    float rhs = CF_ADD(CF_ADD(A, CF_MUL(alpha, crest_powf(prev, beta))), CF_MUL(seconds, lateral));
    for (int itr = 0; itr < 10; itr++) {
        float resError = CF_SUB(CF_ADD(CF_MUL(D, est), CF_MUL(alpha, crest_powf(est, beta))), rhs);
        if (!crest_finite(resError)) resError = 0.0f;
        if ((double)fabsf(resError) < 0.01) break;
        float resErrorD1 = (float)CD_ADD((double)D, CD_MUL((double)CF_MUL(alpha, beta),
                                                          crest_pow((double)est, CD_SUB((double)beta, 1.0))));
        if (!crest_finite(resErrorD1)) resErrorD1 = 1.0f;
        est = CF_SUB(est, CF_DIV(resError, resErrorD1));
        if (est < 0.0f) est = 0.0f;
    }
    if (est < 0.0f) est = 0.0f;
    return est;
}

// CREST-C4 (mode bit 2): the same cell equation solved to convergence.  EF5 stops its Newton iteration once
// |residual| < 0.01 (m of depth on a hillslope cell, m2 of area on a channel cell), whatever the size of the
// right-hand side, and after at most 10 iterations; a Newton step that lands below 0 is clamped to 0, where the
// residual is -rhs, so a step that brings less than 0.01 of water stops at q = 0 and that water is lost (the
// kinematic state holds no storage but alpha q^beta), or keeps a first estimate with no storage.  Here the root is bracketed in [0, rhs / D] (f(0) = -rhs,
// f(rhs / D) = alpha (rhs / D)^beta >= 0), Newton steps that leave the bracket are replaced by bisection, and
// the solve stops when the step or the bracket is below 2^-40 of the bracket's upper end (so the volume error
// is under 2^-40 of the step's water).
__device__ float kw_solve_converged(float seconds, float hor_len, double incoming, float prev, float lateral,
                                    float alpha, float beta) {
    const double D = CD_DIV((double)seconds, (double)hor_len);
    const double a = (double)alpha, b = (double)beta;
    double stored = prev > 0.0f ? CD_MUL(a, crest_pow((double)prev, b)) : 0.0;
    double rhs = CD_ADD(CD_ADD(CD_MUL(D, incoming), stored), CD_MUL((double)seconds, (double)lateral));
    if (!(rhs > 0.0) || !(D > 0.0) || !(rhs < 1.0e300)) return 0.0f;
    double lo = 0.0, hi = CD_DIV(rhs, D);
    double q = hi;
    if (CD_ADD(incoming, (double)prev) > 0.0) {
        // EF5's first estimate: the equation linearised about the mean of the inflow and the previous flow.
        double slope = CD_MUL(CD_MUL(a, b), crest_pow(CD_DIV(CD_ADD(incoming, (double)prev), 2.0), CD_SUB(b, 1.0)));
        if (slope >= 0.0 && slope < 1.0e300) {
            double guess = CD_DIV(CD_ADD(CD_ADD(CD_MUL(D, incoming), CD_MUL(slope, (double)prev)),
                                         CD_MUL((double)seconds, (double)lateral)),
                                  CD_ADD(D, slope));
            if (guess > lo && guess < hi) q = guess;
        }
    }
    for (int itr = 0; itr < 200; itr++) {
        double aq = q > 0.0 ? CD_MUL(a, crest_pow(q, b)) : 0.0;
        double f = CD_SUB(CD_ADD(CD_MUL(D, q), aq), rhs);
        if (f == 0.0) break;
        if (f < 0.0) lo = q;
        else hi = q;
        double next = CD_ADD(lo, CD_MUL(CD_SUB(hi, lo), 0.5));
        if (q > 0.0) {
            double d1 = CD_ADD(D, CD_DIV(CD_MUL(b, aq), q));
            double newton = CD_SUB(q, CD_DIV(f, d1));
            if (newton > lo && newton < hi) next = newton;
        }
        double tol = CD_MUL(hi, 9.094947017729282e-13);  // 2^-40
        double change = CD_SUB(next, q);
        if ((change <= tol && -change <= tol) || CD_SUB(hi, lo) <= tol) {
            q = next;
            break;
        }
        q = next;
    }
    return (float)q;
}

// One topological level of KWRoute::Route's sweep (KWRoute::RouteInt's routing): each node first sums what its
// upstream neighbours sent this step (hillslope ones into the overland inflow, channel ones into the channel
// inflow, from 0.0 in EF5's order: descending index), then solves its cell.
extern "C" __global__ void kw_level(int count, int start, int mode, const int *level_nodes, const int *children_ptr,
                                    const int *children, const int *channel, float seconds, const float *hor_len,
                                    const float *fast_flow, const float *slow_flow, const float *alpha,
                                    const float *alpha0, const float *beta, float *pq, float *po,
                                    double *in_if, double *in_ff) {
    int k = blockDim.x * blockIdx.x + threadIdx.x;
    if (k >= count) return;
    int i = level_nodes[start + k];
    double in_ov = 0.0, in_ch = 0.0;
    for (int e = children_ptr[i]; e < children_ptr[i + 1]; ++e) {
        int c = children[e];
        if (channel[c]) in_ch = CD_ADD(in_ch, (double)pq[c]);
        else in_ov = CD_ADD(in_ov, (double)pq[c]);
    }
    float dx = hor_len[i];
    if (!channel[i]) {
        float ff = (float)CD_DIV((double)fast_flow[i], 1000.0);
        float q = (mode & 2) ? kw_solve_converged(seconds, dx, in_ov, pq[i], ff, alpha0[i], 0.6f)
                             : kw_solve(seconds, dx, in_ov, pq[i], ff, alpha0[i], 0.6f);
        pq[i] = q;
        in_ff[i] = (double)q;
    } else {
        float sf = (float)CD_ADD((double)slow_flow[i], in_if[i]);
        float ff = (float)CD_DIV((double)fast_flow[i], 1000.0);
        sf = (float)CD_DIV((double)sf, 1000.0);
        float q = (mode & 2) ? kw_solve_converged(seconds, dx, in_ov, po[i], CF_ADD(ff, sf), alpha0[i], 0.6f)
                             : kw_solve(seconds, dx, in_ov, po[i], CF_ADD(ff, sf), alpha0[i], 0.6f);
        po[i] = q;
        float Q = (mode & 2) ? kw_solve_converged(seconds, dx, in_ch, pq[i], q, alpha[i], beta[i])
                             : kw_solve(seconds, dx, in_ch, pq[i], q, alpha[i], beta[i]);
        pq[i] = Q;
        in_ff[i] = (double)Q;
        in_if[i] = 0.0;
    }
}

// The closing loop of KWRoute::Route: discharge, the interflow that arrived joins the reservoir, inputs zeroed.
// CREST-C2 (mode bit 1): a hillslope cell's interflow term converts mm/s over km2 to m3/s (x 1000), not as mm/h
// (EF5's / 3.6).
extern "C" __global__ void kw_finish(int n, int mode, const int *channel, const float *hor_len, const float *area,
                                     float *fast_flow, float *slow_flow, double *in_if, double *in_ff, float *ir,
                                     float *discharge) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    slow_flow[i] = 0.0f;
    fast_flow[i] = 0.0f;
    float q;
    if (!channel[i]) {
        q = (float)CD_MUL(in_ff[i], (double)hor_len[i]);
        double inter = (mode & 1) ? CD_MUL(CD_MUL(in_if[i], (double)area[i]), 1000.0)
                            : CD_DIV(CD_MUL(in_if[i], (double)area[i]), 3.6);
        q = (float)CD_ADD((double)q, inter);
    } else {
        q = (float)in_ff[i];
    }
    discharge[i] = q;
    ir[i] = (float)CD_ADD((double)ir[i], in_if[i]);
    in_if[i] = 0.0;
    in_ff[i] = 0.0;
}

// ---- LRRoute ---------------------------------------------------------------------------------------------
extern "C" __global__ void lr_init(int n, float *leako, float *leaki, const float *iso, const float *isu,
                                   double *reservoir) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    reservoir[2 * i] = (double)iso[i];
    reservoir[2 * i + 1] = (double)isu[i];
    float O = leako[i], L = leaki[i];
    if (O < 0.0f) O = 0.0f;
    else if (O > 1.0f) O = 1.0f;
    if (L < 0.0f) L = 0.0f;
    else if (L > 1.0f) L = 1.0f;
    leako[i] = O;
    leaki[i] = L;
}

// LRRoute::InitializeRouting's first pass: the seconds water takes to cross each cell, overland
// (nex_time[2 i]) and as interflow (nex_time[2 i + 1]).  EF5 adds the channel cell's arriving overland water
// to its depth after that water has been zeroed, so the term is always 0 (exact); CREST-C3 (mode bit 1) adds the
// water that arrived this step.
extern "C" __global__ void lr_nex_time(int n, int mode, const int *channel, const double *reservoir,
                                       const double *incoming, const float *leako, const float *leaki,
                                       const float *coem, const float *river, const float *under,
                                       const double *slope_sqrt, const float *hor_len, double *nex_time) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    float depth = (float)CD_DIV(CD_ADD(CD_MUL(reservoir[2 * i], (double)leako[i]),
                                       CD_MUL(reservoir[2 * i + 1], (double)leaki[i])), (double)1000.0f);
    if (channel[i]) {
        double arrived = (mode & 1) ? incoming[2 * i] : 0.0;
        depth = (float)CD_ADD((double)depth, CD_DIV(arrived, (double)1000.0f));
    }
    if ((double)depth < 0.0001) depth = (float)0.0001;
    float speed = (float)CD_MUL(crest_pow((double)depth, 0.66), slope_sqrt[i]);
    speed = channel[i] ? CF_MUL(speed, river[i]) : CF_MUL(speed, coem[i]);
    float speedUnder = (float)CD_MUL((double)under[i], slope_sqrt[i]);
    nex_time[2 * i] = (double)CF_DIV(hor_len[i], speed);
    nex_time[2 * i + 1] = (double)CF_DIV(hor_len[i], speedUnder);
}

// LRRoute::InitializeRouting's walk for both layers: target[4 i + 2 layer + slot], amount likewise (slot 0 the
// cell the step ends in, slot 1 the one before); ``amount`` keeps its old word when no time was crossed.
extern "C" __global__ void lr_walk(int n, float seconds, const int *downstream, const double *nex_time,
                                   int *target, double *amount) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    for (int layer = 0; layer < 2; ++layer) {
        float cur_s = 0.0f, prev_s = 0.0f;
        int cur = i, prev = -1;
        while (cur_s < seconds) {
            if (cur >= 0) {
                prev_s = cur_s;
                prev = cur;
                cur_s = (float)CD_ADD((double)cur_s, nex_time[2 * cur + layer]);
                cur = downstream[cur];
            } else {
                if (seconds > cur_s) prev = -1;
                break;
            }
        }
        target[4 * i + 2 * layer] = cur;
        target[4 * i + 2 * layer + 1] = prev;
        if (CF_SUB(cur_s, prev_s) > 0.0f) {
            double a = (double)CF_DIV(CF_SUB(seconds, prev_s), CF_SUB(cur_s, prev_s));
            amount[4 * i + 2 * layer] = a;
            amount[4 * i + 2 * layer + 1] = CD_SUB(1.0, a);
        }
    }
}

// LRRoute::RouteInt for every node at once (each depends on its own reservoirs and inputs only): entry
// 4 i + 2 layer + slot carries its leak to key 2 target + layer, or key -1.
extern "C" __global__ void lr_route(int n, const int *channel, const float *fast_flow, const float *slow_flow,
                                    const float *leako, const float *leaki, const float *area, const int *target,
                                    const double *amount, double *reservoir, int *key, double *value) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    double ov = reservoir[2 * i], in = reservoir[2 * i + 1];
    float ffv = fast_flow[i], sfv = slow_flow[i];
    if (!channel[i]) ov = CD_ADD(ov, (double)ffv);
    double overlandLeak = CD_MUL(ov, (double)leako[i]);
    ov = CD_SUB(ov, overlandLeak);
    if (ov < 0.0) ov = 0.0;
    if (channel[i]) overlandLeak = CD_ADD(overlandLeak, (double)ffv);
    in = CD_ADD(in, (double)sfv);
    double interflowLeak = CD_MUL(in, (double)leaki[i]);
    in = CD_SUB(in, interflowLeak);
    if (in < 0.0) in = 0.0;
    reservoir[2 * i] = ov;
    reservoir[2 * i + 1] = in;
    for (int layer = 0; layer < 2; ++layer) {
        double leak = layer ? interflowLeak : overlandLeak;
        for (int slot = 0; slot < 2; ++slot) {
            int e = 4 * i + 2 * layer + slot, t = target[e];
            if (t >= 0) {
                key[e] = 2 * t + layer;
                value[e] = CD_DIV(CD_MUL(CD_MUL(leak, amount[e]), (double)area[i]), (double)area[t]);
            } else {
                key[e] = -1;
                value[e] = 0.0;
            }
        }
    }
}

// Grouping the linear leaks by the key they go to, without a float sum depending on the launch: count (integer
// atomics), offsets (an exclusive scan on the host side of the call, cupy.cumsum on the device), place, then
// one thread per key sorts its entries by entry index (EF5's order: source ascending, slot 0 then 1) and sums
// them from 0.0.
extern "C" __global__ void group_count(int m, const int *key, int *count) {
    int e = blockDim.x * blockIdx.x + threadIdx.x;
    if (e >= m) return;
    if (key[e] >= 0) atomicAdd(&count[key[e]], 1);
}

extern "C" __global__ void group_place(int m, const int *key, const int *offset, int *cursor, int *slot) {
    int e = blockDim.x * blockIdx.x + threadIdx.x;
    if (e >= m) return;
    int k = key[e];
    if (k >= 0) slot[offset[k] + atomicAdd(&cursor[k], 1)] = e;
}

extern "C" __global__ void group_sum(int keys, const int *offset, int *slot, const double *value, double *out) {
    int k = blockDim.x * blockIdx.x + threadIdx.x;
    if (k >= keys) return;
    int lo = offset[k], hi = offset[k + 1];
    for (int a = lo + 1; a < hi; ++a) {
        int v = slot[a], b = a - 1;
        while (b >= lo && slot[b] > v) {
            slot[b + 1] = slot[b];
            --b;
        }
        slot[b + 1] = v;
    }
    double s = 0.0;
    for (int a = lo; a < hi; ++a) s = CD_ADD(s, value[slot[a]]);
    out[k] = s;
}

// The closing loop of LRRoute::Route: the water that arrived becomes the next step's routing input.  EF5 never
// writes the discharge under linear routing (it stays 0); CREST-C1 (mode bit 1) gives the arriving water as m3/s,
// (overland + interflow, mm/s) x area (km2) x 1000.
extern "C" __global__ void lr_finish(int n, int mode, const double *incoming, const float *area, float *fast_flow,
                                     float *slow_flow, float *discharge) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    fast_flow[i] = (float)incoming[2 * i];
    slow_flow[i] = (float)incoming[2 * i + 1];
    if (mode & 1) {
        discharge[i] = (float)CD_MUL(CD_MUL(CD_ADD(incoming[2 * i], incoming[2 * i + 1]), (double)area[i]),
                                     1000.0);
    }
}
