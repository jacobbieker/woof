// HAND (height above nearest drainage) and HAND inundation depth on the device (woof.hex.flood.hand).
// A woof reference implementation of HyDROSLab/EF5 src/SimpleInundation.cpp at
// d71621b948c9e13c4d74c4cd69e11bdf6c09c50a (public domain, the Unlicense: EF5-NOTICE.txt beside this file) and
// of the numeric core of NOAA-OWP/inundation-mapping tools/inundation.py at
// afce9e4e44ec800767c308cf331f5d25662dbe35 (Apache-2.0: OWP-INUNDATION-LICENSE.txt beside this file).
//
// Every float operation rounds once (the HF_* / HD_* intrinsics, so no contraction whatever the compiler
// options).  EF5's powf is glibc's (FMA variant, as on the x86-64 CPU the oracle ran on): gfk_pow_fma.  The
// rating-curve interpolation is np.interp's double arithmetic as numpy's x86-64 build evaluates it (two
// roundings, no FMA).  The drainage walk is integer pointer jumping, so every word is independent of the launch.
//
// mode: 0 = exact (upstream words), 1 = correct (the HAND-C* corrections in hand.py).

#define HF_SUB(a, b) __fsub_rn((a), (b))
#define HF_MUL(a, b) __fmul_rn((a), (b))
#define HD_ADD(a, b) __dadd_rn((a), (b))
#define HD_SUB(a, b) __dsub_rn((a), (b))
#define HD_MUL(a, b) __dmul_rn((a), (b))
#define HD_DIV(a, b) __ddiv_rn((a), (b))

__device__ __forceinline__ float hand_powf(float x, float y) { return gfk_pow_fma(x, y); }
__device__ __forceinline__ float hand_nanf() { return __int_as_float(0x7fc00000); }

// NaN words as x86-64 SSE writes them (the device's own NaN results differ: CUDA's is 0x7fffffff): an operation
// with a NaN operand returns that operand, quieted; an invalid operation on numbers returns the default NaN,
// sign set (0xffc00000).  glibc's powf returns x + y for a NaN argument.
__device__ __forceinline__ float hand_quiet(float x) { return __uint_as_float(__float_as_uint(x) | 0x00400000u); }
__device__ __forceinline__ float hand_x86_power_law_nan(float q, float a, float b) {
    if (q != q) return hand_quiet(q);
    if (b != b) return hand_quiet(b);
    if (a != a) return hand_quiet(a);
    return __uint_as_float(0xffc00000u);
}
// cvtsd2ss of a NaN double given as its two 32-bit words: sign, quiet bit, the top 22 payload bits.
__device__ __forceinline__ float hand_x86_nan_d2f(unsigned int lo, unsigned int hi) {
    return __uint_as_float((hi & 0x80000000u) | 0x7fc00000u | ((hi & 0x000fffffu) << 3) | (lo >> 29));
}

// ---- the drainage walk (SimpleInundation::InitializeModel) ------------------------------------------------
// EF5 walks downstream from each node until a channel cell or the outlet.  next[i] starts at the node's
// downstream node, or the node itself where the walk stops (a channel cell or an outlet); each jump replaces
// next[i] with next[next[i]], so after k jumps it is 2^k steps down or the stop.
extern "C" __global__ void hand_next_init(int n, const int *downstream, const int *channel, int *next) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    int d = downstream[i];
    next[i] = (channel[i] || d < 0) ? i : d;
}

extern "C" __global__ void hand_jump(int n, const int *next_in, int *next_out) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    next_out[i] = next_in[next_in[i]];
}

// elevDiff = DEM(node) - DEM(channel node), in float.  Correct mode (HAND-C1): a walk that ends at an outlet
// that is not a channel cell has no drainage: index -1, HAND NaN.
extern "C" __global__ void hand_finish(int n, int mode, const int *next, const int *channel, const float *dem,
                                       int *drainage, float *hand) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    int d = next[i];
    if (mode == 1 && !channel[d]) {
        drainage[i] = -1;
        hand[i] = hand_nanf();
        return;
    }
    drainage[i] = d;
    hand[i] = HF_SUB(dem[i], dem[d]);
}

// ---- EF5's depth (SimpleInundation::InundationInt) ---------------------------------------------------------
// height = alpha * powf(Q, beta) with the channel node's Q, alpha and beta; depth = max(height - HAND, 0)
// (NaN stays NaN, as EF5's d < 0.0 test lets it through).  Correct mode: no drainage gives 0 (HAND-C1) and a
// negative channel discharge counts as none (HAND-C2).
extern "C" __global__ void hand_power_law(int n, int mode, const int *drainage, const float *hand,
                                          const float *discharge, const float *alpha, float alpha_value,
                                          int alpha_per_node, const float *beta, float beta_value,
                                          int beta_per_node, float *depth) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    int d = drainage[i];
    if (d < 0) {
        depth[i] = 0.0f;
        return;
    }
    float q = discharge[d];
    if (mode == 1 && q < 0.0f) q = 0.0f;
    float a = alpha_per_node ? alpha[d] : alpha_value;
    float b = beta_per_node ? beta[d] : beta_value;
    float height = HF_MUL(a, hand_powf(q, b));
    float out = HF_SUB(height, hand[i]);
    if (out < 0.0f) out = 0.0f;
    if (out != out) out = hand_x86_power_law_nan(q, a, b);
    depth[i] = out;
}

// ---- the FIM rating-curve stage (inundation.py __subset_hydroTable_to_forecast) ---------------------------
// One thread per catchment: np.interp(q, discharge_table[c], stage_table[c]) with np.interp's defaults
// (left = fp[0], right = fp[-1]) over the row's leading non-NaN entries, then np.float32(h).  A row with no
// entries is a catchment with no rating curve (matched 0).  Correct mode (HAND-C3): a NaN discharge gives a
// NaN stage on a one-point curve too, where np.interp returns the point's stage.  ``q_words`` is ``q`` read as
// 32-bit words (the same buffer), so a NaN discharge's stage carries its payload as numpy's float32 cast does.
extern "C" __global__ void hand_rating_stage(int ncat, int m, int mode, const double *q,
                                             const unsigned int *q_words, const double *xp, const double *fp,
                                             float *stage, int *matched) {
    int c = blockDim.x * blockIdx.x + threadIdx.x;
    if (c >= ncat) return;
    const double *X = xp + (long long)c * m;
    const double *F = fp + (long long)c * m;
    int len = 0;
    while (len < m && X[len] == X[len]) len++;
    if (len == 0) {
        matched[c] = 0;
        stage[c] = hand_nanf();
        return;
    }
    matched[c] = 1;
    double x = q[c];
    if (x != x && (len > 1 || mode == 1)) {
        stage[c] = hand_x86_nan_d2f(q_words[2 * c], q_words[2 * c + 1]);  // np.interp returns x itself
        return;
    }
    double r;
    if (len == 1) {
        r = F[0];  // x < xp ? left : x > xp ? right : fp, all fp[0]
    } else {
        // binary_search_with_guess on a nondecreasing row: the last j with xp[j] <= x (-1 below the row)
        int j = -1;
        for (int k = 0; k < len && X[k] <= x; k++) j = k;
        if (j < 0) {
            r = F[0];
        } else if (j == len - 1) {
            r = F[len - 1];
        } else if (X[j] == x) {
            r = F[j];
        } else {
            double slope = HD_DIV(HD_SUB(F[j + 1], F[j]), HD_SUB(X[j + 1], X[j]));
            r = HD_ADD(HD_MUL(slope, HD_SUB(x, X[j])), F[j]);
            if (r != r) {
                r = HD_ADD(HD_MUL(slope, HD_SUB(x, X[j + 1])), F[j + 1]);
                if (r != r && F[j] == F[j + 1]) r = F[j];
            }
            if (r != r) {
                stage[c] = __uint_as_float(0xffc00000u);  // the default NaN of an invalid double, cast to float
                return;
            }
        }
    }
    stage[c] = __double2float_rn(r);
}

// ---- the FIM depth (inundation.py _fast_inundate, float32 rasters) -----------------------------------------
// depth = stage - HAND where the cell's catchment has a stage, HAND >= 0 and the depth reaches min_depth;
// 0 everywhere else.  Cells outside every catchment have index -1.
extern "C" __global__ void hand_rating_depth(int n, int ncat, const int *catchment, const int *matched,
                                             const float *stage, const float *hand, float min_depth,
                                             float *depth) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    int c = catchment[i];
    float out = 0.0f;
    if (c >= 0 && c < ncat && matched[c]) {
        float h = hand[i];
        float d = HF_SUB(stage[c], h);
        if (h >= 0.0f && d >= min_depth) out = d;
    }
    depth[i] = out;
}

// ---- raster helpers -----------------------------------------------------------------------------------------
extern "C" __global__ void hand_scatter(int n, const int *cell, const float *values, float *grid) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    grid[cell[i]] = values[i];
}

extern "C" __global__ void hand_gather_i32(int n, const int *cell, const int *grid, int *out) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    out[i] = grid[cell[i]];
}
