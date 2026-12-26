// SPDX-License-Identifier: Apache-2.0
// Derived from NOAA-OWP/t-route at 12a8eae0cdfed437143c590659fa7077605a5e70,
// src/kernel/diffusive/diffusive.f90 (diffnw with its synthetic cross-section
// path: readXsection, mesh_diffusive_forward, mesh_diffusive_backward, rtsafe,
// funcd_diffdepth, calculateDT, r_interpol, intp_xsec_tab, intp_y, locate,
// LInterpol).  Transcribed to CUDA C for woof.hex.flood.diffusive_wave.
// woof/hydro/kernels/t-route-LICENSE.txt and t-route-TERMS.txt retain the
// upstream terms.
//
// Every operation is rounded as gfortran -O2 rounds the pinned source on
// x86-64: binary64 throughout, no contraction, the source's single precision
// literals (0.1, 0.3, 0.01/4., 5.0/3.0, ...) as the binary32 words gfortran
// folds them to, x**2.0 as x*x (gfortran folds it), every other real power
// through glibc's pow (glibc_flt64.cuh, the MIT Arm optimized-routines
// transcription woof prepends to this text).
//
// One reach is one thread's sequential sweep, as upstream.  Reaches of one
// topological level run in parallel; a single block walks the levels with
// barriers, so a whole coupling step (adaptive internal time steps included)
// is one launch and nothing returns to the host.

#define DW_NEL 501
#define DW_COLS 8
// table columns: upstream xsec_tab rows 1, 2, 3, 5, 6, 9, 10, 11
#define DW_ELEV 0
#define DW_AREA 1
#define DW_PERE 2
#define DW_CONV 3
#define DW_TOPW 4
#define DW_DKDA 5
#define DW_UFLOW 6
#define DW_SKK 7

// network header (ints), offsets into the same array
#define DW_N_REACH 0
#define DW_N_NODE 1
#define DW_N_FWD 2
#define DW_N_BWD 3
#define DW_DSBC 4
#define DW_FIXES 5
#define DW_LAST 6
#define DW_O_NODE0 7
#define DW_O_DOWN 8
#define DW_O_UPOFF 9
#define DW_O_UPIDX 10
#define DW_O_FWD 11
#define DW_O_FWDLEV 12
#define DW_O_BWD 13
#define DW_O_BWDLEV 14
#define DW_N_DIFF 15
#define DW_O_DIFF 16

// parameters (doubles)
#define DW_DT 0
#define DW_TFIN 1
#define DW_CFL 2
#define DW_CLLM 3
#define DW_DLLM 4
#define DW_DULM 5
#define DW_QLLM 6
#define DW_SOLLM 7
#define DW_THETA 8
#define DW_DTMIN 9
#define DW_MINDX 10

// work arrays (doubles), each n_node long, then two per-reach arrays
#define DW_W_Z 0
#define DW_W_DX 1
#define DW_W_OLDQ 2
#define DW_W_NEWQ 3
#define DW_W_QP 4
#define DW_W_QPX 5
#define DW_W_OLDY 6
#define DW_W_NEWY 7
#define DW_W_AREA 8
#define DW_W_BO 9
#define DW_W_PERE 10
#define DW_W_SK 11
#define DW_W_EEI 12
#define DW_W_FFI 13
#define DW_W_EXI 14
#define DW_W_FXI 15
#define DW_W_CEL2 16
#define DW_W_DIF2 17
#define DW_W_LAT 18
#define DW_W_NODE_ARRAYS 19

// corrections (DW_FIXES bits)
#define DW_FIX_C1 1
#define DW_FIX_C2 2

// flags (ints): 0 records written, 1 internal steps, 2 unclosed cross-section, 3 r_interpol scan miss
#define DW_FLAG_RECORDS 0
#define DW_FLAG_STEPS 1
#define DW_FLAG_XSEC 2
#define DW_FLAG_SCAN 3

// binary32 literals of the pinned source, as gfortran folds them (binary64 words)
#define DW_F_TOL 9.99999993922529029077850282192230224609375e-9          // TOLERANCE = 1e-8
#define DW_F_0P0001 9.99999974737875163555145263671875e-5                // 0.0001 (LInterpol)
#define DW_F_1EM32 1.00000002374222799036108273658815415520405083747275818882e-32  // 1.e-32
#define DW_F_0P01 9.99999977648258209228515625e-3                        // 0.01
#define DW_F_0P0025 2.4999999441206455230712890625e-3                    // 0.01/4.
#define DW_F_0P005 4.999999888241291046142578125e-3                      // 0.01/4.*2. and 0.005
#define DW_F_0P0075 7.4999998323619365692138671875e-3                    // 0.01/4.*3.
#define DW_F_1EM5 9.99999974737875163555145263671875e-6                  // 0.00001
#define DW_F_2_3 6.66666686534881591796875e-1                            // 2. / 3.
#define DW_F_5_3 1.66666662693023681640625e+0                            // 5.0 / 3.0
#define DW_F_0P3 3.00000011920928955078125e-1                            // 0.3
#define DW_F_0P4 4.000000059604644775390625e-1                           // 0.4
#define DW_F_0P6 6.0000002384185791015625e-1                             // 0.6
#define DW_F_0P1 1.00000001490116119384765625e-1                         // 0.1
#define DW_F_XACC 9.99999974737875163555145263671875e-5                  // xacc = 1e-4

__device__ __forceinline__ double dw_max(double a, double b) { return a > b ? a : b; }

// Numerical Recipes locate (1-based result, 0 or n out of range)
__device__ int dw_locate(const double *xx, int n, double x) {
    bool ascnd = xx[n - 1] >= xx[0];
    int jl = 0, ju = n + 1;
    while (ju - jl > 1) {
        int jm = (ju + jl) / 2;
        if (ascnd == (x >= xx[jm - 1])) jl = jm;
        else ju = jm;
    }
    if (x == xx[0]) return 1;
    if (x == xx[n - 1]) return n - 1;
    return jl;
}

__device__ double dw_linterpol(double x1, double y1, double x2, double y2, double x) {
    if (fabs(x2 - x1) < DW_F_0P0001) return 0.5 * (y1 + y2);
    return (y2 - y1) / (x2 - x1) * (x - x1) + y1;
}

// intp_y on a two-row series (rows at times 0 and t1)
__device__ double dw_intp2(double t1, double y1, double y2, double x) {
    return dw_linterpol(0.0, y1, t1, y2, x);
}

// intp_xsec_tab: column ycol at x along column xcol of one node's table
__device__ double dw_intp_tab(const double *tab, int xcol, int ycol, double x) {
    const double *xarr = tab + xcol * DW_NEL;
    const double *yarr = tab + ycol * DW_NEL;
    int irow = dw_locate(xarr, DW_NEL, x);
    if (irow == 0) irow = 1;
    if (irow == DW_NEL) irow = DW_NEL - 1;
    return dw_linterpol(xarr[irow - 1], yarr[irow - 1], xarr[irow], yarr[irow], x);
}

// r_interpol; x[k] is xarr[k] or, with square = 1, (xarr[k] - shift)**2
__device__ double dw_r_interpol(const double *xarr, int square, double shift, const double *y,
                                double xrt, double previous, int *flags) {
    double xmax = -1.79769313486231570814527423731704356798070567525844996599e+308;
    double xmin = 1.79769313486231570814527423731704356798070567525844996599e+308;
    double ymin = 1.79769313486231570814527423731704356798070567525844996599e+308;
    for (int k = 0; k < DW_NEL; ++k) {
        double xk = xarr[k];
        if (square) { double d = xk - shift; xk = d * d; }
        if (xk > xmax) xmax = xk;
        if (xk < xmin) xmin = xk;
        if (y[k] < ymin) ymin = y[k];
    }
    if (xrt <= xmax && xrt >= xmin) {
        double xk = xarr[0];
        if (square) { double d = xk - shift; xk = d * d; }
        for (int k = 0; k < DW_NEL - 1; ++k) {
            double xk1 = xarr[k + 1];
            if (square) { double d = xk1 - shift; xk1 = d * d; }
            if ((xk - xrt) * (xk1 - xrt) <= 0.0) return (xrt - xk) / (xk1 - xk) * (y[k + 1] - y[k]) + y[k];
            xk = xk1;
        }
        atomicOr(flags + DW_FLAG_SCAN, 1);
        return previous;
    } else if (xrt >= xmax) {
        double xa = xarr[DW_NEL - 2], xb = xarr[DW_NEL - 1];
        if (square) { double d = xa - shift; xa = d * d; d = xb - shift; xb = d * d; }
        return (xrt - xa) / (xb - xa) * (y[DW_NEL - 1] - y[DW_NEL - 2]) + y[DW_NEL - 2];
    }
    return ymin;
}

// ---------------------------------------------------------------------------
// readXsection: the synthetic trapezoid + compound floodplain table of one node
// ---------------------------------------------------------------------------

__device__ double dw_tri_area(double el, double x0, double x1, double y1) {
    return fabs(0.5 * (x1 - x0) * (el - y1));
}

__device__ double dw_trap_area(double el, double x1, double y1, double x2, double y2) {
    return fabs(0.5 * (x2 - x1) * (el - y1 + el - y2));
}

__device__ double dw_dist(double x1, double y1, double x2, double y2) {
    return sqrt((x1 - x2) * (x1 - x2) + (y1 - y2) * (y1 - y2) + DW_F_1EM32);
}

// geom: 7 rows of n_node words: z, bottom width, side slope, top width, floodplain top width, n, n_cc
extern "C" __global__ void dw_xsec_tables(const int *net, const double *geom, double *tab, double *work,
                                          int *flags) {
    int n_diff = net[DW_N_DIFF];
    int k = blockDim.x * blockIdx.x + threadIdx.x;
    if (k >= n_diff) return;
    int n_node = net[DW_N_NODE];
    int node = net[net[DW_O_DIFF] + k];
    double z_g = geom[node], bo_g = geom[n_node + node], traps_g = geom[2 * n_node + node];
    double tw_g = geom[3 * n_node + node], twcc_g = geom[4 * n_node + node];
    double sk_main = 1.0 / geom[5 * n_node + node], sk_cc = 1.0 / geom[6 * n_node + node];
    double lft = 1.0 / sk_cc, mainn = 1.0 / sk_main, rgt = 1.0 / sk_cc;
    double hbf = (tw_g - bo_g) / (2.0 * traps_g);
    double xcs[8], ycs[8];
    xcs[0] = 0.0; ycs[0] = z_g + 4.0 * hbf;
    xcs[1] = 0.0; ycs[1] = z_g + hbf;
    xcs[2] = (twcc_g - tw_g) / 2.0; ycs[2] = z_g + hbf;
    xcs[3] = xcs[2] + traps_g * hbf; ycs[3] = z_g;
    xcs[4] = xcs[3] + bo_g; ycs[4] = z_g;
    xcs[5] = xcs[4] + traps_g * hbf; ycs[5] = z_g + hbf;
    xcs[6] = twcc_g; ycs[6] = z_g + hbf;
    xcs[7] = xcs[6]; ycs[7] = z_g + 4.0 * hbf;
    for (int i = 0; i < 8; ++i) { xcs[i] = xcs[i] * 1.0; ycs[i] = ycs[i] * 1.0; }
    double el_min = 99999.0, el_max = -99999.0;
    for (int i = 1; i < 8; ++i) {
        if (ycs[i] < el_min) el_min = ycs[i];
        if (ycs[i] > el_max) el_max = ycs[i];
    }
    double el_range = (el_max - el_min) * 2.0;
    double top = el_min + el_range + 1.0;
    // the three sub-sections (left floodplain, main channel, right floodplain), 1-based as upstream
    double ax[3][8], ay[3][8];
    for (int i = 1; i <= 3; ++i) { ax[0][i] = xcs[i - 1]; ay[0][i] = ycs[i - 1]; }
    ax[0][0] = xcs[0]; ay[0][0] = top;
    ax[0][4] = xcs[2]; ay[0][4] = top;
    for (int i = 3; i <= 4; ++i) { ax[1][i - 2] = xcs[i - 1]; ay[1][i - 2] = ycs[i - 1]; }
    for (int i = 5; i <= 6; ++i) { ax[1][i - 1] = xcs[i - 1]; ay[1][i - 1] = ycs[i - 1]; }
    ax[1][0] = xcs[2]; ay[1][0] = top;
    ax[1][6] = xcs[5]; ay[1][6] = top;
    for (int i = 6; i <= 8; ++i) { ax[2][i - 5] = xcs[i - 1]; ay[2][i - 5] = ycs[i - 1]; }
    ax[2][0] = ax[2][1]; ay[2][0] = top;
    ax[2][4] = ax[2][3]; ay[2][4] = top;
    int total[3] = {5, 7, 5};
    ax[1][3] = (ax[1][2] + ax[1][4]) / 2.0;
    ay[1][3] = ay[1][2] - DW_F_0P01;
    el_min = ay[1][3];
    double elev5[5];
    elev5[0] = el_min;
    elev5[1] = el_min + DW_F_0P0025;
    elev5[2] = el_min + DW_F_0P005;
    elev5[3] = el_min + DW_F_0P0075;
    elev5[4] = el_min + DW_F_0P01;
    double el_incr = el_range / 495.0;
    double mann[3] = {lft, mainn, rgt};
    double *t = tab + (long long)node * DW_COLS * DW_NEL;
    // pass 1: per-section area, perimeter, conveyance, top width summed over sections in order
    double prev_a = 0.0, prev_c = 0.0;
    for (int j = 0; j < DW_NEL; ++j) {
        double elev = j < 5 ? elev5[j] : elev5[4] + el_incr * (double)(j + 1 - 5);
        double a1[3], p1[3], c1[3], w1[3], el_now = elev;
        for (int s = 0; s < 3; ++s) {
            int num = total[s];
            el_now = elev;
            if (fabs(el_now - el_min) < DW_F_TOL) el_now = el_now + DW_F_1EM5;
            int i_start[4], i_end[4], ended[4];
            int i_area = 0, i_find = 0;
            for (int i = 1; i <= num - 1; ++i) {
                double y1 = ay[s][i - 1], y2 = ay[s][i];
                if (el_now <= y1 && el_now > y2 && i_find == 0) {
                    i_find = 1;
                    i_area = i_area + 1;
                    if (i_area > 4) { atomicOr(flags + DW_FLAG_XSEC, 1); return; }
                    i_start[i_area - 1] = i;
                    ended[i_area - 1] = 0;
                }
                if (el_now > y1 && el_now <= y2 && i_find == 1) {
                    i_find = 0;
                    i_end[i_area - 1] = i;
                    ended[i_area - 1] = 1;
                }
            }
            double cal_area = 0.0, cal_peri = 0.0, cal_topw = 0.0;
            for (int r = 0; r < i_area; ++r) {
                if (!ended[r]) { atomicOr(flags + DW_FLAG_XSEC, 1); return; }
                int i1 = i_start[r], i2 = i_end[r];
                double x1 = ax[s][i1 - 1], x2 = ax[s][i1], y1 = ay[s][i1 - 1], y2 = ay[s][i1];
                double x_start = y1 == y2 ? x1 : x1 + (el_now - y1) / (y2 - y1) * (x2 - x1);
                x1 = ax[s][i2 - 1]; x2 = ax[s][i2]; y1 = ay[s][i2 - 1]; y2 = ay[s][i2];
                double x_end = y1 == y2 ? x1 : x1 + (el_now - y1) / (y2 - y1) * (x2 - x1);
                cal_topw = x_end - x_start + cal_topw;
                double multi = 0.0;
                for (int i = i1 + 1; i <= i2 - 1; ++i)
                    multi = multi + dw_trap_area(el_now, ax[s][i - 1], ay[s][i - 1], ax[s][i], ay[s][i]);
                cal_area = cal_area + dw_tri_area(el_now, x_start, ax[s][i1], ay[s][i1]) + multi
                         + dw_tri_area(el_now, x_end, ax[s][i2 - 1], ay[s][i2 - 1]);
                double perim = 0.0;
                for (int i = i1 + 1; i <= i2 - 1; ++i)
                    perim = perim + dw_dist(ax[s][i - 1], ay[s][i - 1], ax[s][i], ay[s][i]);
                cal_peri = cal_peri + dw_dist(x_start, el_now, ax[s][i1], ay[s][i1]) + perim
                         + dw_dist(x_end, el_now, ax[s][i2 - 1], ay[s][i2 - 1]);
                if (i1 == 1) cal_peri = cal_peri - dw_dist(x_start, el_now, ax[s][i1], ay[s][i1]);
                if (i2 == num - 1) cal_peri = cal_peri - dw_dist(x_end, el_now, ax[s][i2 - 1], ay[s][i2 - 1]);
            }
            a1[s] = cal_area;
            p1[s] = cal_peri;
            double redi = a1[s] / p1[s];
            c1[s] = 1.0 / mann[s] * a1[s] * glibc_pow(redi, DW_F_2_3);
            if (p1[s] <= DW_F_TOL) c1[s] = 0.0;
            w1[s] = cal_topw;
        }
        double sa = 0.0, sp = 0.0, sc = 0.0;
        for (int s = 0; s < 3; ++s) { sa = sa + a1[s]; sp = sp + p1[s]; sc = sc + c1[s]; }
        double dkda = j == 0 ? sc / sa : (sc - prev_c) / (sa - prev_a);
        double compound = sqrt((fabs(p1[0]) * (lft * lft) + fabs(p1[1]) * (mainn * mainn)
                                + fabs(p1[2]) * (rgt * rgt)) / (fabs(p1[0]) + fabs(p1[1]) + fabs(p1[2])));
        t[DW_ELEV * DW_NEL + j] = el_now;
        t[DW_AREA * DW_NEL + j] = sa;
        t[DW_PERE * DW_NEL + j] = sp;
        t[DW_CONV * DW_NEL + j] = sc;
        t[DW_TOPW * DW_NEL + j] = fabs(w1[0]) + fabs(w1[1]) + fabs(w1[2]);
        t[DW_DKDA * DW_NEL + j] = dkda;
        t[DW_SKK * DW_NEL + j] = 1.0 / compound;
        prev_a = sa;
        prev_c = sc;
    }
    work[DW_W_Z * n_node + node] = el_min;
}

// the uniform-flow column (conveyance * sqrt(slope)), from the adjusted bed of the node and its neighbour
extern "C" __global__ void dw_uniform_flow(const int *net, const double *par, double *tab, const double *work) {
    int n_diff = net[DW_N_DIFF];
    int k = blockDim.x * blockIdx.x + threadIdx.x;
    if (k >= n_diff) return;
    int n_node = net[DW_N_NODE];
    int node = net[net[DW_O_DIFF] + k];
    int last = net[net[DW_O_DIFF] + n_diff + k];   // 1 at the bottom node of its reach
    const double *z = work + DW_W_Z * n_node, *dx = work + DW_W_DX * n_node;
    double slope = last ? (z[node - 1] - z[node]) / dx[node - 1] : (z[node] - z[node + 1]) / dx[node];
    if (slope <= par[DW_SOLLM]) slope = par[DW_SOLLM];
    double s = glibc_pow(slope, 0.5);
    double *t = tab + (long long)node * DW_COLS * DW_NEL;
    for (int j = 0; j < DW_NEL; ++j) t[DW_UFLOW * DW_NEL + j] = t[DW_CONV * DW_NEL + j] * s;
}

// ---------------------------------------------------------------------------
// the routing step
// ---------------------------------------------------------------------------

// device views: the work arrays are DW_W_NODE_ARRAYS rows of n_node words, then celerity and diffusivity
// (one word per reach)
#define DW_ARGS double *work, const double *tab, const double *par, int n_node, int n_reach, int *flags
#define DW_PASS work, tab, par, n_node, n_reach, flags
#define DW_ROW(k) (work + (long long)(k) * n_node)
#define V_Z DW_ROW(DW_W_Z)
#define V_DX DW_ROW(DW_W_DX)
#define V_OLDQ DW_ROW(DW_W_OLDQ)
#define V_NEWQ DW_ROW(DW_W_NEWQ)
#define V_QP DW_ROW(DW_W_QP)
#define V_QPX DW_ROW(DW_W_QPX)
#define V_OLDY DW_ROW(DW_W_OLDY)
#define V_NEWY DW_ROW(DW_W_NEWY)
#define V_AREA DW_ROW(DW_W_AREA)
#define V_BO DW_ROW(DW_W_BO)
#define V_PERE DW_ROW(DW_W_PERE)
#define V_SK DW_ROW(DW_W_SK)
#define V_EEI DW_ROW(DW_W_EEI)
#define V_FFI DW_ROW(DW_W_FFI)
#define V_EXI DW_ROW(DW_W_EXI)
#define V_FXI DW_ROW(DW_W_FXI)
#define V_CEL2 DW_ROW(DW_W_CEL2)
#define V_DIF2 DW_ROW(DW_W_DIF2)
#define V_LAT DW_ROW(DW_W_LAT)
#define V_CEL DW_ROW(DW_W_NODE_ARRAYS)
#define V_DIF (DW_ROW(DW_W_NODE_ARRAYS) + n_reach)
#define DW_TAB(node) (tab + (long long)(node) * DW_COLS * DW_NEL)

__device__ void dw_funcd(DW_ARGS, int i, double q_cur, double q_ds, double z_cur, double z_ds,
                         double y_cur, double y_ds, double &f, double &df) {
    double elv_ds = y_ds + z_ds;
    double conv_ds = dw_intp_tab(DW_TAB(i + 1), DW_ELEV, DW_CONV, elv_ds);
    double sf_ds = fabs(q_ds) * q_ds / (conv_ds * conv_ds);
    double elv_cur = y_cur + z_cur;
    double conv_cur = dw_intp_tab(DW_TAB(i), DW_ELEV, DW_CONV, elv_cur);
    double sf_cur = fabs(q_cur) * q_cur / (conv_cur * conv_cur);
    double slope = (V_Z[i] - V_Z[i + 1]) / V_DX[i];
    slope = dw_max(slope, par[DW_SOLLM]);
    f = y_cur - y_ds + slope * V_DX[i] - 0.5 * (sf_cur + sf_ds) * V_DX[i];
    double dkda = dw_intp_tab(DW_TAB(i), DW_ELEV, DW_DKDA, elv_cur);
    double topw = dw_intp_tab(DW_TAB(i), DW_ELEV, DW_TOPW, elv_cur);
    df = 1.0 + (fabs(q_cur) * q_cur / glibc_pow(conv_cur, 3.0)) * V_DX[i] * topw * dkda;
}

__device__ double dw_rtsafe(DW_ARGS, int i, double q_cur, double q_ds, double z_cur, double z_ds,
                            double y_ds) {
    double elv_norm = dw_intp_tab(DW_TAB(i), DW_UFLOW, DW_ELEV, fabs(q_cur));
    double y_norm = elv_norm - V_Z[i];
    double y_old = V_OLDY[i] - V_Z[i];
    double x1 = 0.5 * (y_norm + y_old) * DW_F_0P1;
    double x2 = 0.5 * (y_norm + y_old) * 2.0;
    double fl, fh, f, df;
    dw_funcd(DW_PASS, i, q_cur, q_ds, z_cur, z_ds, x1, y_ds, fl, df);
    dw_funcd(DW_PASS, i, q_cur, q_ds, z_cur, z_ds, x2, y_ds, fh, df);
    if ((fl > 0.0 && fh > 0.0) || (fl < 0.0 && fh < 0.0)) return y_norm;
    double xl, xh;
    if (fl == 0.0) return x1;
    else if (fh == 0.0) return x2;
    else if (fl < 0.0) { xl = x1; xh = x2; }
    else { xh = x1; xl = x2; }
    double rts = 0.5 * (x1 + x2);
    double dxold = fabs(x2 - x1);
    double dxx = dxold;
    dw_funcd(DW_PASS, i, q_cur, q_ds, z_cur, z_ds, rts, y_ds, f, df);
    for (int iter = 1; iter <= 40; ++iter) {
        if (((rts - xh) * df - f) * ((rts - xl) * df - f) > 0.0 || fabs(2.0 * f) > fabs(dxold * df)) {
            dxold = dxx;
            dxx = 0.5 * (xh - xl);
            rts = xl + dxx;
            if (xl == rts) return rts;
        } else {
            dxold = dxx;
            dxx = f / df;
            double temp = rts;
            rts = rts - dxx;
            if (temp == rts) return rts;
        }
        if (fabs(dxx) < DW_F_XACC) return rts;
        dw_funcd(DW_PASS, i, q_cur, q_ds, z_cur, z_ds, rts, y_ds, f, df);
        if (f < 0.0) xl = rts;
        else xh = rts;
    }
    return y_norm;
}

// mesh_diffusive_backward over the nodes [n0, n0 + nc) of reach r
__device__ void dw_backward(DW_ARGS, int r, int n0, int nc) {
    const double cfl = par[DW_CFL], dtmin = par[DW_DTMIN];
    int b = n0 + nc - 1;
    const double *tb = DW_TAB(b);
    V_AREA[b] = dw_r_interpol(tb + DW_ELEV * DW_NEL, 0, 0.0, tb + DW_AREA * DW_NEL, V_NEWY[b], V_AREA[b], flags);
    V_BO[b] = dw_r_interpol(tb + DW_ELEV * DW_NEL, 0, 0.0, tb + DW_TOPW * DW_NEL, V_NEWY[b], V_BO[b], flags);
    double co = 0.0;
    for (int ii = nc; ii >= 1; --ii) {
        int i = n0 + ii - 1;
        const double *t = DW_TAB(i);
        double xt = V_NEWY[i];
        double d = V_NEWY[i] - V_Z[i];
        co = dw_r_interpol(t + DW_ELEV * DW_NEL, 1, V_Z[i], t + DW_CONV * DW_NEL, d * d, co, flags);
        co = 1.0 * co;
        V_AREA[i] = dw_r_interpol(t + DW_ELEV * DW_NEL, 0, 0.0, t + DW_AREA * DW_NEL, xt, V_AREA[i], flags);
        V_PERE[i] = dw_r_interpol(t + DW_ELEV * DW_NEL, 0, 0.0, t + DW_PERE * DW_NEL, xt, V_PERE[i], flags);
        V_BO[i] = dw_r_interpol(t + DW_ELEV * DW_NEL, 0, 0.0, t + DW_TOPW * DW_NEL, xt, V_BO[i], flags);
        V_SK[i] = dw_r_interpol(t + DW_ELEV * DW_NEL, 0, 0.0, t + DW_SKK * DW_NEL, xt, V_SK[i], flags);
        double q = V_QP[i];
        double sfi = q * fabs(q) / (co * co);
        double c2 = DW_F_5_3 * glibc_pow(fabs(sfi), DW_F_0P3) * glibc_pow(fabs(q), DW_F_0P4)
                  / glibc_pow(V_BO[i], DW_F_0P4) / glibc_pow(1.0 / (V_SK[i] * 1.0), DW_F_0P6);
        double c_ulm = ii > 1 ? cfl * V_DX[i - 1] / dtmin : cfl * V_DX[i] / dtmin;
        if (c2 > c_ulm) c2 = c_ulm;
        V_CEL2[i] = c2;
        V_DIF2[i] = fabs(q) / 2.0 / V_BO[i] / fabs(sfi);
        if (ii > 1) {
            double y_ds = V_NEWY[i] - V_Z[i];
            y_ds = dw_max(y_ds, DW_F_0P005);
            double y_cur = dw_rtsafe(DW_PASS, i - 1, V_QP[i - 1], V_QP[i], V_Z[i - 1], V_Z[i], y_ds);
            V_NEWY[i - 1] = y_cur + V_Z[i - 1];
            if (V_NEWY[i - 1] > 100000.0) V_NEWY[i - 1] = 100000.0;
        }
    }
    double sc = 0.0, sd = 0.0;
    for (int ii = 0; ii < nc; ++ii) sc = sc + V_CEL2[n0 + ii];
    double cel = sc / (double)nc;
    if (cel < par[DW_CLLM]) cel = par[DW_CLLM];
    V_CEL[r] = cel;
    for (int ii = 0; ii < nc; ++ii) sd = sd + V_DIF2[n0 + ii];
    double dif = sd / (double)nc;
    if (dif > par[DW_DULM]) dif = par[DW_DULM];
    if (dif < par[DW_DLLM]) dif = par[DW_DLLM];
    V_DIF[r] = dif;
}

// mesh_diffusive_forward over reach r (newQ at its top node already holds the junction inflow)
__device__ void dw_forward(DW_ARGS, int r, int n0, int nc, double dtini) {
    const double theta = par[DW_THETA];
    double cel = V_CEL[r], dif = V_DIF[r];
    V_EEI[n0] = 1.0; V_FFI[n0] = 0.0; V_EXI[n0] = 0.0; V_FXI[n0] = 0.0;
    double allqlat = 0.0;
    for (int ii = 2; ii <= nc - 1; ++ii) allqlat = allqlat + V_LAT[n0 + ii - 1] * V_DX[n0 + ii - 1];
    for (int ii = 2; ii <= nc; ++ii) {
        int i = n0 + ii - 1;
        double dxm = V_DX[i - 1];
        double cour = dtini / dxm;
        double cour2 = fabs(cel) * cour;
        double c2 = cour2 * cour2, c3 = glibc_pow(cour2, 3.0);
        double a1 = 3.0 * c2 - 2.0 * c3;
        double a2 = 1.0 - a1;
        double a3 = (c2 - c3) * dxm;
        double a4 = (-1.0 * cour2 + 2.0 * c2 - c3) * dxm;
        double b1 = (6.0 * cour2 - 6.0 * c2) / (-1.0 * dxm);
        double b2 = -b1;
        double b3 = (2.0 * cour2 - 3.0 * c2) * (-1.0);
        double b4 = (-1.0 + 4.0 * cour2 - 3.0 * c2) * (-1.0);
        double dx2 = dxm * dxm;
        double dd1 = (6.0 - 12.0 * cour2) / dx2;
        double dd2 = -dd1;
        double dd3 = (2.0 - 6.0 * cour2) / dxm;
        double dd4 = (4.0 - 6.0 * cour2) / dxm;
        double h1 = 12.0 / glibc_pow(dxm, 3.0);
        double h2 = -h1;
        double h3 = 6.0 / dx2;
        double h4 = h3;
        double alpha = ii == nc ? 1.0 : V_DX[i] / dxm;
        double q0 = V_OLDQ[i - 1], q1 = V_OLDQ[i], p0 = V_QPX[i - 1], p1 = V_QPX[i];
        double qy = a1 * q0 + a2 * q1 + a3 * p0 + a4 * p1;
        double qxy = b1 * q0 + b2 * q1 + b3 * p0 + b4 * p1;
        double qxxy = dd1 * q0 + dd2 * q1 + dd3 * p0 + dd4 * p1;
        double qxxxy = h1 * q0 + h2 * q1 + h3 * p0 + h4 * p1;
        double ppi = -(theta * dif * dtini / dx2 * 2.0 / (alpha * (alpha + 1.0)) * alpha);
        double qqi = 1.0 - ppi * (alpha + 1.0) / alpha;
        double rri = ppi / alpha;
        double ssi = qy + dtini * dif * (1.0 - theta) * qxxy;
        double sxi = qxy + dtini * dif * (1.0 - theta) * qxxxy;
        V_EEI[i] = -1.0 * rri / (ppi * V_EEI[i - 1] + qqi);
        V_FFI[i] = (ssi - ppi * V_FFI[i - 1]) / (ppi * V_EEI[i - 1] + qqi);
        V_EXI[i] = -1.0 * rri / (ppi * V_EXI[i - 1] + qqi);
        V_FXI[i] = (sxi - ppi * V_FXI[i - 1]) / (ppi * V_EXI[i - 1] + qqi);
    }
    int b = n0 + nc - 1;
    double qp_ghost = V_OLDQ[b - 1];
    V_QP[b] = V_EEI[b] * qp_ghost + V_FFI[b];
    V_QPX[b] = V_EXI[b] * 0.0 + V_FXI[b];
    for (int ii = nc - 1; ii >= 1; --ii) {
        int i = n0 + ii - 1;
        V_QP[i] = V_EEI[i] * V_QP[i + 1] + V_FFI[i];
        V_QPX[i] = V_EXI[i] * V_QPX[i + 1] + V_FXI[i];
    }
    V_QP[n0] = V_NEWQ[n0];
    V_QP[n0] = V_QP[n0] + allqlat;
    const double q_llm = par[DW_QLLM];
    for (int ii = 0; ii < nc; ++ii) {
        int i = n0 + ii;
        if (fabs(V_QP[i]) < q_llm) V_QP[i] = q_llm;
        V_NEWQ[i] = V_QP[i];
    }
}

// One coupling step: diffnw over [0, dt] with t0 = 0, one lateral row, two
// boundary rows (start and end of the step), saveInterval = dt.
//   ql      lateral inflow per unit length (m2 s-1), one per node
//   up      tributary inflow (m3 s-1) per reach at the start (row 0) and end (row 1) of the step
//   db      outlet water depth (m) at the start and end of the step (dsbc = 1)
//   out     rows: discharge, water-surface elevation, depth (the step's record), initial elevation
extern "C" __global__ void dw_step(const int *net, const double *par, const double *tab, double *work,
                                   const double *ql, const double *up, const double *db, double *out,
                                   int *flags) {
    const int n_reach = net[DW_N_REACH], n_node = net[DW_N_NODE];
    const int *node0 = net + net[DW_O_NODE0], *down = net + net[DW_O_DOWN];
    const int *upoff = net + net[DW_O_UPOFF], *upidx = net + net[DW_O_UPIDX];
    const int *fwd = net + net[DW_O_FWD], *fwdlev = net + net[DW_O_FWDLEV];
    const int *bwd = net + net[DW_O_BWD], *bwdlev = net + net[DW_O_BWDLEV];
    const int n_fwd = net[DW_N_FWD], n_bwd = net[DW_N_BWD], dsbc = net[DW_DSBC], fixes = net[DW_FIXES];
    const int last = net[DW_LAST];
    double *q_out = out, *y_out = out + n_node, *d_out = out + 2 * n_node, *y_init = out + 3 * n_node;
    const int tid = threadIdx.x, nthreads = blockDim.x;
    const double dt = par[DW_DT], tfin = par[DW_TFIN], mindepth = DW_F_0P1;
    const double t_db = dt * 1.0 / 60.0;     // tarr(2) of every two-row series
    __shared__ double s_t, s_dtini, s_maxceldx;
    __shared__ int s_stop;

    // initial water surface: downstream to upstream (reverse levels), from the initial flows
    for (int lev = 0; lev < n_bwd; ++lev) {
        for (int k = bwdlev[lev] + tid; k < bwdlev[lev + 1]; k += nthreads) {
            int r = bwd[k], n0 = node0[r], nc = node0[r + 1] - n0, b = n0 + nc - 1;
            for (int i = n0; i < n0 + nc; ++i) V_QP[i] = V_OLDQ[i];
            if (down[r] < 0) {
                if (dsbc == 1) {
                    double y0 = db[0] + V_Z[b], y1 = db[1] + V_Z[b];
                    V_OLDY[b] = dw_intp2(t_db, y0, y1, 0.0);
                    V_NEWY[b] = V_OLDY[b];
                    if (V_NEWY[b] - V_Z[b] < mindepth) V_NEWY[b] = mindepth + V_Z[b];
                } else {
                    double q = (fixes & DW_FIX_C2) ? fabs(V_OLDQ[b]) : V_OLDQ[b];
                    V_OLDY[b] = dw_intp_tab(DW_TAB(b), DW_UFLOW, DW_ELEV, q);
                    V_NEWY[b] = V_OLDY[b];
                }
            } else {
                V_NEWY[b] = V_NEWY[node0[down[r]]];
            }
            double wdepth = V_NEWY[b] - V_Z[b];
            for (int i = n0; i < b; ++i) V_OLDY[i] = wdepth + V_Z[i];
            dw_backward(DW_PASS, r, n0, nc);
        }
        __syncthreads();
    }
    // copy to the first step's old elevations, raised to a floor node elevation: upstream, the bottom node
    // of the last reach (oldY(ncomp, nlinks)) with this reach's ncomp; C1, this reach's own bottom node
    if (!(fixes & DW_FIX_C1)) {
        if (tid == 0) {
            int n0 = node0[last], nc = node0[last + 1] - n0;
            for (int i = n0; i < n0 + nc; ++i) {
                V_OLDY[i] = V_NEWY[i];
                if (V_OLDY[i] < V_OLDY[n0 + nc - 1]) V_OLDY[i] = V_OLDY[n0 + nc - 1];
            }
        }
        __syncthreads();
    }
    for (int k = tid; k < fwdlev[n_fwd]; k += nthreads) {
        int r = fwd[k];
        if (!(fixes & DW_FIX_C1) && r == last) continue;
        int n0 = node0[r], nc = node0[r + 1] - n0;
        int floor_node = (fixes & DW_FIX_C1) ? n0 + nc - 1 : node0[last] + nc - 1;
        for (int i = n0; i < n0 + nc; ++i) {
            V_OLDY[i] = V_NEWY[i];
            double floor_y = (fixes & DW_FIX_C1) ? V_NEWY[floor_node] : V_OLDY[floor_node];
            if (V_OLDY[i] < floor_y) V_OLDY[i] = floor_y;
        }
    }
    for (int i = tid; i < n_node; i += nthreads) V_QPX[i] = 0.0;
    if (tid == 0) {
        s_t = 0.0;
        s_dtini = dt;
        s_maxceldx = 1.0 / par[DW_MINDX];
        s_stop = !(s_t < tfin * 60.0);
        flags[DW_FLAG_RECORDS] = 0;
        flags[DW_FLAG_STEPS] = 0;
        flags[DW_FLAG_SCAN] = 0;
    }
    __syncthreads();

    while (!s_stop) {
        if (tid == 0) {
            // calculateDT with initialTime = 0
            double time = s_t, dtini = par[DW_CFL] / s_maxceldx;
            double a = floor((time - 0.0 * 60.0) / (dt / 60.0));
            double b = floor(((time - 0.0 * 60.0) + dtini / 60.0) / (dt / 60.0));
            if (b > a) dtini = (a + 1.0) * dt - (time - 0.0 * 60.0) * 60.0;
            if (time + dtini / 60.0 > tfin * 60.0) dtini = (tfin * 60.0 - time) * 60.0;
            s_dtini = dtini;
            flags[DW_FLAG_STEPS] += 1;
        }
        __syncthreads();
        const double t = s_t, dtini = s_dtini;
        for (int k = tid; k < fwdlev[n_fwd]; k += nthreads) {
            int r = fwd[k], n0 = node0[r], nc = node0[r + 1] - n0;
            for (int i = n0; i < n0 + nc - 1; ++i) V_LAT[i] = dw_intp2(dt / 60.0, ql[i], ql[i], t);
        }
        __syncthreads();
        // predictor, upstream to downstream
        for (int lev = 0; lev < n_fwd; ++lev) {
            for (int k = fwdlev[lev] + tid; k < fwdlev[lev + 1]; k += nthreads) {
                int r = fwd[k], n0 = node0[r], nc = node0[r + 1] - n0;
                double q_in = 0.0;
                for (int e = upoff[r]; e < upoff[r + 1]; ++e) {
                    int u = upidx[e];
                    double q_usrch;
                    if (node0[u + 1] > node0[u]) q_usrch = V_NEWQ[node0[u + 1] - 1];
                    else q_usrch = dw_intp2(dt / 60.0, up[u], up[n_reach + u], t + dtini / 60.0);
                    q_in = q_in + q_usrch;
                }
                V_NEWQ[n0] = q_in;
                V_NEWQ[n0] = V_NEWQ[n0] + V_LAT[n0] * V_DX[n0];
                dw_forward(DW_PASS, r, n0, nc, dtini);
            }
            __syncthreads();
        }
        // corrector, downstream to upstream
        for (int lev = 0; lev < n_bwd; ++lev) {
            for (int k = bwdlev[lev] + tid; k < bwdlev[lev + 1]; k += nthreads) {
                int r = bwd[k], n0 = node0[r], nc = node0[r + 1] - n0, b = n0 + nc - 1;
                if (down[r] >= 0) {
                    V_NEWY[b] = V_NEWY[node0[down[r]]];
                } else if (dsbc == 1) {
                    double y0 = db[0] + V_Z[b], y1 = db[1] + V_Z[b];
                    V_NEWY[b] = dw_intp2(t_db, y0, y1, t + dtini / 60.0);
                    if (V_NEWY[b] - V_Z[b] < mindepth) V_NEWY[b] = mindepth + V_Z[b];
                    V_AREA[b] = dw_intp_tab(DW_TAB(b), DW_ELEV, DW_AREA, V_NEWY[b]);
                } else {
                    V_NEWY[b] = dw_intp_tab(DW_TAB(b), DW_UFLOW, DW_ELEV, fabs(V_NEWQ[b]));
                    V_AREA[b] = dw_intp_tab(DW_TAB(b), DW_ELEV, DW_AREA, V_NEWY[b]);
                }
                dw_backward(DW_PASS, r, n0, nc);
            }
            __syncthreads();
        }
        if (tid == 0) {
            double m = 0.0;
            for (int k = 0; k < fwdlev[n_fwd]; ++k) {
                int r = fwd[k], n0 = node0[r], nc = node0[r + 1] - n0;
                for (int i = n0; i < n0 + nc - 1; ++i) m = dw_max(m, V_CEL[r] / V_DX[i]);
            }
            s_maxceldx = m;
            s_t = t + dtini / 60.0;
        }
        __syncthreads();
        const double tn = s_t;
        bool record = fmod((tn - 0.0 * 60.0) * 60.0, dt) <= DW_F_TOL || tn == tfin * 60.0;
        bool initial = tn == 0.0 + dtini / 60.0;
        for (int k = tid; k < fwdlev[n_fwd]; k += nthreads) {
            int r = fwd[k], n0 = node0[r], nc = node0[r + 1] - n0;
            for (int i = n0; i < n0 + nc; ++i) {
                if (record) {
                    q_out[i] = V_NEWQ[i];
                    y_out[i] = V_NEWY[i];
                    d_out[i] = y_out[i] - V_Z[i];
                }
                if (initial) y_init[i] = V_OLDY[i];
                V_OLDY[i] = V_NEWY[i];
                V_NEWY[i] = -999.0;
                V_OLDQ[i] = V_NEWQ[i];
                V_NEWQ[i] = -999.0;
                V_AREA[i] = -999.0;
                V_PERE[i] = -999.0;
            }
        }
        if (tid == 0) {
            if (record) flags[DW_FLAG_RECORDS] += 1;
            s_stop = !(tn < tfin * 60.0);
        }
        __syncthreads();
    }
    // the next step starts from this step's recorded flows (t-route chains its diffusive windows so)
    for (int k = tid; k < fwdlev[n_fwd]; k += nthreads) {
        int r = fwd[k], n0 = node0[r], nc = node0[r + 1] - n0;
        for (int i = n0; i < n0 + nc; ++i) V_OLDQ[i] = q_out[i];
    }
}
