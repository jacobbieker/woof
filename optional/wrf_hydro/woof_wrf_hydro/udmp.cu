// WOOF-OPTIN: wrf-hydro
// Derived from WRF-Hydro (UCAR) as shipped in WRF 4.7.1 and 4.8.1 hydro/; see
// optional/wrf_hydro/LICENSE and NOTICE.md.  Not part of the default build or
// of any wheel.
//
// WRF-Hydro's user-defined mapping (UDMP_OPT = 1) on one MPP_LAND process:
// RunOffDisag (module_HYDRO_drv.F90 :1289-1317), drive_CHANNEL_RSL's lateral
// inflow (module_channel_routing.F90 :1838-1928 in 4.8.1) and the NHDPlus
// bucket simp_gw_buck_nhd (module_GW_baseflow.F90 :13-250).  Per local reach
// (LUDRSL(k), one thread) the sums are REAL*8 over REAL terms in udmap_file's
// entry order; updateLinkV then writes each REAL*8 sum, rounded to REAL, to
// the reach's Route_Link index (every other link 0).  The bucket level is
// REAL*8 inside the call and REAL between calls; EXP is glibc's binary64 exp.

// RunOffDisag and simp_gw_buck_nhd's runoff1x/runoff2x: an LSM field spread
// over its routing cells, 0 where it is below 0 or above 1000.
extern "C" __global__
void udmp_disag(const float* __restrict__ lsm, const float* __restrict__ area_lsm,
                const float* __restrict__ infxswgt, const float* __restrict__ dist9,
                float* __restrict__ out, int ix, int jx, int agg)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int ixrt = ix * agg;
    if (c >= ixrt * jx * agg) return;
    int ii = c % ixrt, jj = c / ixrt;
    int l = (jj / agg) * ix + ii / agg;
    float r = lsm[l];
    if ((r < 0.0f) || (r > 1000.0f)) out[c] = 0.0f;
    else out[c] = __fdiv_rn(__fmul_rn(__fmul_rn(r, area_lsm[l]), infxswgt[c]), dist9[c]);
}

// drive_CHANNEL_RSL :1838-1928: LQLateral per local reach -- with OVRTSWCRT = 0
// the cells' landRunOff, then (OVRTSWCRT or SUBRTSWCRT on) the channel
// pixels' QSTRMVOLRT, each term v*w/1000*area/DT in REAL -- written REAL to
// its link (qlateral zeroed for every link first).
extern "C" __global__
void udmp_lateral(const int* __restrict__ cstart, const int* __restrict__ ccell,
                  const float* __restrict__ cw, const float* __restrict__ carea,
                  const int* __restrict__ gstart, const int* __restrict__ gcell,
                  const float* __restrict__ gw, const float* __restrict__ garea,
                  const int* __restrict__ to_link, const float* __restrict__ landrunoff,
                  const float* __restrict__ qstrmvol, float dt, int cells_on, int grids_on,
                  float* __restrict__ qlateral, int nlocal)
{
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= nlocal) return;
    double acc = 0.0;
    if (cells_on) {
        for (int p = cstart[k]; p < cstart[k + 1]; ++p) {
            float t = __fdiv_rn(__fmul_rn(__fdiv_rn(__fmul_rn(landrunoff[ccell[p]], cw[p]),
                                                    1000.0f), carea[p]), dt);
            acc = __dadd_rn(acc, (double)t);
        }
    }
    if (grids_on) {
        for (int p = gstart[k]; p < gstart[k + 1]; ++p) {
            float t = __fdiv_rn(__fmul_rn(__fdiv_rn(__fmul_rn(qstrmvol[gcell[p]], gw[p]),
                                                    1000.0f), garea[p]), dt);
            acc = __dadd_rn(acc, (double)t);
        }
    }
    qlateral[to_link[k]] = __double2float_rn(acc);
}

// QLateral(1:NLINKSL) = QLateral + qout_gwsubbas (:1932-1934).
extern "C" __global__
void udmp_add_bucket(float* __restrict__ qlateral, const float* __restrict__ qout, int n)
{
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n) return;
    qlateral[k] = __fadd_rn(qlateral[k], qout[k]);
}

// simp_gw_buck_nhd :120-131: each local reach's drainage volume (m3),
// runoff2x * weight * mm_to_m * cell area per cell, to its link.
extern "C" __global__
void nhd_perc(const int* __restrict__ cstart, const int* __restrict__ ccell,
              const float* __restrict__ cw, const float* __restrict__ carea,
              const int* __restrict__ to_link, const float* __restrict__ runoff2x,
              float* __restrict__ net_perc, int nlocal)
{
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= nlocal) return;
    const float mm_to_m = __fdiv_rn(1.0f, 1000.0f);
    double acc = 0.0;
    for (int p = cstart[k]; p < cstart[k + 1]; ++p) {
        float t = __fmul_rn(__fmul_rn(__fmul_rn(runoff2x[ccell[p]], cw[p]), mm_to_m), carea[p]);
        acc = __dadd_rn(acc, (double)t);
    }
    net_perc[to_link[k]] = __double2float_rn(acc);
}

// simp_gw_buck_nhd :137-247, one thread per bucket (a Route_Link reach).
// GWBASESWCRT = 2: WRF's qout_spill is set only in the exponential arm and is
// left from the previous bucket (or the stack) here; the port's is 0.
extern "C" __global__
void nhd_bucket(const int* __restrict__ mask, const float* __restrict__ net_perc,
                const float* __restrict__ area, const float* __restrict__ C,
                const float* __restrict__ ex, const float* __restrict__ loss_fraction,
                const float* __restrict__ z_mx, float* __restrict__ z_tmp,
                float* __restrict__ qin, float* __restrict__ qout_out,
                float* __restrict__ qloss_out, float dt, int sw, int bucket_loss, int nb)
{
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= nb) return;
    const float mm_to_m = __fdiv_rn(1.0f, 1000.0f);
    const float sqm_to_sqkm = __fdiv_rn(1.0f, 1000000.0f);
    double z = (double)z_tmp[b];
    float qout = 0.0f, qloss = 0.0f;
    qin[b] = 0.0f;
    if (mask[b] == 1) {
        float net = net_perc[b];
        qin[b] = net;
        z = __dadd_rn(z, (double)__fdiv_rn(net, area[b]));
        float qout_spill = 0.0f;
        if (sw == 1 || sw == 4) {
            float zm = __fmul_rn(z_mx[b], mm_to_m);
            float z_gw_spill;
            if (z > (double)zm) {
                z_gw_spill = __double2float_rn(__dsub_rn(z, (double)zm));
                z = (double)zm;
            } else {
                z_gw_spill = 0.0f;
            }
            qout_spill = __fdiv_rn(__fmul_rn(z_gw_spill, area[b]), dt);
            float qout_max = __double2float_rn(__ddiv_rn(__dmul_rn(z, (double)area[b]), (double)dt));
            double e = __dsub_rn(glibc_exp(__ddiv_rn(__dmul_rn((double)ex[b], z), (double)zm)), 1.0);
            if (sw == 1)
                qout = __double2float_rn(__dmul_rn((double)C[b], e));
            else
                qout = __double2float_rn(__dmul_rn((double)__fmul_rn(C[b], __fmul_rn(area[b], sqm_to_sqkm)), e));
            qout = fminf(qout_max, qout);
            if (bucket_loss) {
                qloss = __fmul_rn(qout, loss_fraction[b]);
                qout = __fsub_rn(qout, qloss);
            }
        } else {
            qout = __fdiv_rn(qin[b], dt);
        }
        if (bucket_loss)
            z = __dsub_rn(z, (double)__fdiv_rn(__fmul_rn(__fadd_rn(qout, qloss), dt), area[b]));
        else
            z = __dsub_rn(z, (double)__fdiv_rn(__fmul_rn(qout, dt), area[b]));
        qout = __fadd_rn(qout, qout_spill);
    }
    z_tmp[b] = __double2float_rn(z);
    qout_out[b] = qout;
    if (bucket_loss) qloss_out[b] = qloss;
}
