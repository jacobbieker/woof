// WRF v4.8.1 GOCART DMS ocean emission (dmsemis_opt = 1):
// chem/module_gocart_dmsemis.F (gocart_dmsemis, srcdms), public domain.
// Every operation keeps the source precision and order; srcdms works in
// REAL*8 on REAL inputs, its default-real literals widened.  pow is glibc's
// binary64 pow (glibc_flt64.cuh), as gfortran's build calls it.
//
// One thread per cell; only the lowest level of the DMS row changes, and only
// over water (xland > 1.5).  dms is ppmv; dms_0 nmol/L; airmw is WRF's mwdry.
extern "C" __global__ void chem_dms_gocart(
    float* dms, int nc, const float* dms_0, const float* tsk, const float* xland,
    const float* u10, const float* v10, const float* u_phy, const float* v_phy,
    const float* dz8w, const float* p8w, float dx, float g, float dt, float airmw) {
    int c=blockDim.x*blockIdx.x+threadIdx.x;
    if(c>=nc || !(xland[c]>1.5f)) return;
    double tc=DMUL((double)dms[c],1.e-6);
    double dmso=(double)dms_0[c];
    float w=__fsqrt_rn(FADD(FMUL(u10[c],u10[c]),FMUL(v10[c],v10[c])));
    // airmas = -1.0*(p8w(kts+1) - p8w(kts))*dx*dx/g, REAL
    float airmas=FDIV(FMUL(FMUL(FMUL(-1.f,FSUB(p8w[nc+c],p8w[c])),dx),dx),g);
    float dxy=FMUL(dx,dx);
    if(dz8w[c]<12.f) w=__fsqrt_rn(FADD(FMUL(u_phy[c],u_phy[c]),FMUL(v_phy[c],v_phy[c])));
    double w10=(double)w;
    int ndt=(int)dt;                       // ifix(dt)
    double sst=DSUB((double)tsk[c],(double)273.15f);
    double sst2=DMUL(sst,sst);
    double sc=DSUB(DADD(DSUB((double)2674.0f,DMUL((double)147.12f,sst)),
                        DMUL((double)3.726f,sst2)),
                   DMUL((double)0.038f,DMUL(sst2,sst)));
    const double scco2=600.0;
    double akw;
    if(w10<=(double)3.6f) akw=DMUL((double)0.17f,w10);
    else if(w10<=13.0) akw=DSUB(DMUL((double)2.85f,w10),(double)9.65f);
    else akw=DSUB(DMUL((double)5.90f,w10),(double)49.3f);
    if(w10<=(double)3.6f) akw=DMUL(akw,glibc_pow(DDIV(scco2,sc),(double)0.667f));
    else akw=DMUL(akw,sqrt(DDIV(scco2,sc)));
    double erate=DMUL(DMUL(DMUL(DMUL(DMUL(DDIV(DDIV(akw,100.0),3600.0),dmso),
                 (double)1.0e-12f),1000.0),(double)(float)ndt),62.0);
    double dmssrc=DMUL(erate,(double)dxy);
    double cc=DDIV(DMUL(DDIV(dmssrc,(double)airmas),(double)airmw),62.0);
    tc=DADD(tc,cc);
    dms[c]=__double2float_rn(DMUL(tc,1.e6));
}
