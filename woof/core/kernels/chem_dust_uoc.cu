// WRF v4.8.1 University of Cologne dust emission (dust_opt = 4):
// chem/module_uoc_dust.F (uoc_dust_driver, psd_create), chem/module_qf03.F
// (qf03_driver, ustart0, qwhite, vhlys, h_c, pmass, r_c) and
// chem/module_soilpsd.F (the size-distribution coefficients).  WRF is public
// domain (licenses/LICENSE-WRF-public-domain.txt); these three files carry no
// other notice.  Every operation keeps the source precision and order;
// REAL*8 data initialised from default-real literals are those literals
// widened.  Binary64 exp/log/pow are glibc's words (glibc_flt64.cuh) and
// REAL ** REAL is glibc's powf (gfk_pow), as gfortran's build calls them.

#define UOC_IMAX 100
#define UOC_JMAX 4
#define UOC_STYPE 12
#define UOC_NBINS 5
// idst (particles <= 20 um) is 40 on psd_create's grid; the launcher checks.
#define UOC_FFF_MAX 48

// module_soilpsd.F: (w, ln d, sigma) for 4 log-normal modes, minimally
// (first block) and fully (second block) dispersed, for the 12 textures in
// uoc_dust_driver's order (sand ... clay).
#define F8(x) ((double)(x##f))
__device__ const double uoc_psd_coef[2][UOC_STYPE][3*UOC_JMAX] = 
{{
 {F8(0.0287),F8(3.6153),F8(0.2775),F8(0.2811),F8(4.9918),F8(0.3023),F8(0.0516),F8(3.9315),F8(0.1417),F8(0.6387),F8(4.7173),F8(0.2432)},
 {F8(0.5000),F8(6.0674),F8(0.4039),F8(0.1997),F8(4.3282),F8(0.3998),F8(0.2191),F8(5.2793),F8(0.3488),F8(0.0812),F8(6.6426),F8(0.2216)},
 {F8(0.0240),F8(6.6566),F8(0.1000),F8(0.0536),F8(6.0663),F8(0.1227),F8(0.3184),F8(5.1840),F8(0.7462),F8(0.6039),F8(6.0685),F8(0.4063)},
 {F8(0.0278),F8(5.2068),F8(0.1921),F8(0.5000),F8(4.3275),F8(0.4544),F8(0.3054),F8(3.5848),F8(1.0721),F8(0.1669),F8(4.1432),F8(0.1877)},
 {F8(0.0278),F8(5.2068),F8(0.1921),F8(0.5000),F8(4.3275),F8(0.4544),F8(0.3054),F8(3.5848),F8(1.0721),F8(0.1669),F8(4.1432),F8(0.1877)},
 {F8(0.0695),F8(6.9010),F8(0.1000),F8(0.1047),F8(6.6666),F8(0.1614),F8(0.5000),F8(5.5720),F8(0.7295),F8(0.3258),F8(6.3005),F8(0.3549)},
 {F8(0.4999),F8(5.1720),F8(0.3064),F8(0.2490),F8(4.6158),F8(0.2783),F8(0.0139),F8(4.9110),F8(0.1000),F8(0.2372),F8(5.0185),F8(0.9259)},
 {F8(1.2597),F8(4.7986),F8(0.3751),F8(0.8107),F8(5.2549),F8(0.3047),F8(0.4482),F8(5.1246),F8(1.2550),F8(0.0),F8(0.0),F8(0.0)},
 {F8(0.1842),F8(6.3110),F8(0.2071),F8(0.4243),F8(6.0792),F8(0.4049),F8(0.3273),F8(5.5946),F8(0.7726),F8(0.0642),F8(6.5793),F8(0.1000)},
 {F8(0.3124),F8(4.1426),F8(0.1717),F8(0.9564),F8(3.9501),F8(1.7750),F8(1.0340),F8(4.3088),F8(0.4340),F8(0.0),F8(0.0),F8(0.0)},
 {F8(0.2709),F8(4.9160),F8(0.1971),F8(0.0631),F8(4.5807),F8(0.1635),F8(0.1350),F8(3.8960),F8(0.8092),F8(0.5310),F8(4.5301),F8(0.4887)},
 {F8(0.2408),F8(4.5855),F8(0.6331),F8(0.0594),F8(3.3126),F8(1.1665),F8(0.0273),F8(5.3894),F8(0.1000),F8(0.6725),F8(5.3148),F8(0.3924)}
},{
 {F8(0.0231),F8(3.6724),F8(0.2341),F8(0.0362),F8(3.9598),F8(0.1257),F8(0.2628),F8(4.9933),F8(0.2986),F8(0.6779),F8(4.7374),F8(0.2498)},
 {F8(0.1354),F8(5.5976),F8(0.4288),F8(0.1073),F8(2.3499),F8(1.0898),F8(0.1692),F8(4.0550),F8(0.2113),F8(0.5880),F8(4.1982),F8(0.7748)},
 {F8(0.0115),F8(5.3900),F8(0.1141),F8(0.3043),F8(4.6980),F8(1.0132),F8(0.0840),F8(6.6115),F8(0.1339),F8(0.6002),F8(6.0494),F8(0.3178)},
 {F8(0.1816),F8(3.1175),F8(1.0169),F8(0.4454),F8(4.3491),F8(0.6154),F8(0.0568),F8(4.1250),F8(0.1000),F8(0.3162),F8(4.1594),F8(0.3017)},
 {F8(0.1816),F8(3.1175),F8(1.0169),F8(0.4454),F8(4.3491),F8(0.6154),F8(0.0568),F8(4.1250),F8(0.1000),F8(0.3162),F8(4.1594),F8(0.3017)},
 {F8(0.0378),F8(5.0205),F8(0.5601),F8(0.0511),F8(0.5580),F8(0.3886),F8(0.4003),F8(1.7677),F8(0.6877),F8(0.5108),F8(2.9973),F8(0.5489)},
 {F8(0.1364),F8(3.3869),F8(1.3277),F8(0.0642),F8(6.1715),F8(0.3463),F8(0.0767),F8(4.4147),F8(0.2243),F8(0.7227),F8(4.9219),F8(0.4983)},
 {F8(0.5844),F8(4.6079),F8(0.6141),F8(0.3304),F8(5.2050),F8(0.2897),F8(0.0522),F8(7.0553),F8(1.0000),F8(0.0330),F8(0.6931),F8(1.0000)},
 {F8(0.3988),F8(2.0568),F8(0.9444),F8(0.5000),F8(3.5758),F8(0.6679),F8(0.0145),F8(4.4626),F8(0.1000),F8(0.0867),F8(5.0406),F8(0.4590)},
 {F8(1.1285),F8(4.2288),F8(0.4296),F8(0.7275),F8(3.8558),F8(1.2898),F8(0.2438),F8(4.1222),F8(0.1379),F8(0.0),F8(0.0),F8(0.0)},
 {F8(0.3927),F8(3.6159),F8(0.5702),F8(0.1160),F8(1.3131),F8(0.2704),F8(0.4588),F8(2.3768),F8(0.6913),F8(0.0325),F8(1.0150),F8(0.1154)},
 {F8(0.5000),F8(3.0166),F8(0.7156),F8(0.1124),F8(0.6297),F8(0.4159),F8(0.3698),F8(1.5791),F8(0.6059),F8(0.0178),F8(3.8284),F8(0.1509)}
}};
#undef F8

// Table layout (binary64): d0[0..100], dd[1..100], then psd, dpsd, ppsd
// minimally dispersed and psd, dpsd, ppsd fully dispersed, each [12][100].
#define UOC_T_D0 0
#define UOC_T_DD (UOC_IMAX+1)
#define UOC_T_ARR(a) (2*UOC_IMAX+1+(a)*UOC_STYPE*UOC_IMAX)
#define UOC_TABLE_DOUBLES (2*UOC_IMAX+1+6*UOC_STYPE*UOC_IMAX)

// psd_create (module_uoc_dust.F:262-330), one thread per (dispersion, soil),
// working in its own slots of the table (no local arrays).
__device__ double uoc_d(int i) {
    double phi=DSUB(10.,DDIV(DMUL((double)i,DSUB(10.,-1.)),(double)UOC_IMAX));
    return DDIV(1000.,glibc_pow(2.,phi));
}
extern "C" __global__ void chem_dust_uoc_psd(double* table) {
    int t=blockDim.x*blockIdx.x+threadIdx.x;
    if(t>=2*UOC_STYPE) return;
    int disp=t/UOC_STYPE, p=t%UOC_STYPE;
    const double* cm=uoc_psd_coef[disp][p];
    double* psd=table+UOC_T_ARR(3*disp)+p*UOC_IMAX;
    double* dpsd=psd+UOC_STYPE*UOC_IMAX;
    double* ppsd=dpsd+UOC_STYPE*UOC_IMAX;
    const double eps=1.e-7;
    double cn=DDIV(1.,sqrt(DMUL(2.,3.14159)));
    double prev=uoc_d(0);
    for(int i=1;i<=UOC_IMAX;i++){
        double di=uoc_d(i);
        double dm=DDIV(DSUB(di,prev),glibc_log(DDIV(di,prev)));
        double pp=0.;
        for(int j=0;j<UOC_JMAX;j++){
            double w=cm[3*j],dln=cm[3*j+1],sig=cm[3*j+2],pv=0.;
            if(w>eps && sig!=0.){
                double x=DSUB(glibc_log(dm),dln);
                pv=DMUL(DDIV(DMUL(w,cn),sig),
                        glibc_exp(DDIV(-DMUL(x,x),DMUL(2.,DMUL(sig,sig)))));
            }
            pp=DADD(pp,pv);
        }
        dpsd[i-1]=DMUL(pp,DSUB(glibc_log(di),glibc_log(prev)));
        ppsd[i-1]=(i==1)?DADD(0.,dpsd[0]):DADD(ppsd[i-2],dpsd[i-1]);
        psd[i-1]=DDIV(pp,dm);
        if(t==0){table[UOC_T_D0+i]=di; table[UOC_T_DD+i-1]=dm; if(i==1) table[UOC_T_D0]=prev;}
        prev=di;
    }
    double norm=ppsd[UOC_IMAX-1];
    for(int i=0;i<UOC_IMAX;i++){
        dpsd[i]=DDIV(dpsd[i],norm);
        psd[i]=DDIV(psd[i],norm);
        ppsd[i]=DDIV(ppsd[i],norm);
    }
}

// h_c data (REAL*8 from default-real literals), Shao's soil classes.
__device__ const double uoc_hc_a[12]={(double)21.19f,(double)33.03f,(double)44.87f,(double)17.79f,(double)20.81f,(double)23.83f,(double)26.84f,(double)29.86f,(double)27.51f,(double)25.17f,(double)22.82f,(double)20.47f};
__device__ const double uoc_hc_b[12]={(double)0.68f,(double)0.71f,(double)0.85f,(double)0.61f,(double)0.66f,(double)0.71f,(double)0.75f,(double)0.80f,(double)0.75f,(double)0.70f,(double)0.64f,(double)0.59f};
// WRF soil class cc -> Shao class isl (qf03.F:153-168).
__device__ const int uoc_isl[12]={1,2,3,5,6,4,7,9,8,10,11,12};
// vhlys's alpha = 13d0*3.14159d0/180d0; glibc's sin of alpha and 2*alpha
// (binary64 words of glibc's sin, which rounds both correctly; module_qf03.o
// calls sin at run time on these constant arguments).
#define UOC_SIN_AL0  0x1.ccb30a5ca7300p-3
#define UOC_SIN_2AL0 0x1.c0e4468d55b06p-2

// One cell of qf03_driver (module_qf03.F:47-363): the soil-category weighted
// flux per bin into cell_fbin; the diagnostics it assigns, with flags (bit 0
// ust_min and rough_cor, bit 1 smois_cor).  An unassigned one keeps the
// driver's value from the previous cell in WRF's loop order (the carry kernel).
__device__ int uoc_qf03(int imod, int idst, const int* ibin, float g, float rho,
        float ustar, double w, double cf, const float* soilc, float tot_soilc,
        int domsoilc, float* cell_fbin, double* ust_min, double* rough_cor,
        double* smois_cor, const float* wr, const double* T) {
    const double* dd=T+UOC_T_DD;
    const double rhop=2650., rhos=1000., phl=30000., cys=(double)0.00001f;
    int set=0;
    // q(i) then, in place, ffq(i) = q(i)*dpsds(i); fff only for j <= idst.
    double ffq[UOC_IMAX], fff[UOC_FFF_MAX];
    for(int n=0;n<UOC_NBINS;n++) cell_fbin[n]=0.f;
    for(int cc=1;cc<=12;cc++){
        if(soilc[cc-1]==0.f) continue;
        const double* psdm=T+UOC_T_ARR(0)+(cc-1)*UOC_IMAX;
        const double* dpsdm=T+UOC_T_ARR(1)+(cc-1)*UOC_IMAX;
        const double* psdf=T+UOC_T_ARR(3)+(cc-1)*UOC_IMAX;
        const double* dpsdf=T+UOC_T_ARR(4)+(cc-1)*UOC_IMAX;
        double sigma=DDIV(rhop,(double)rho);
        if(cf>(double)0.95f) cf=(double)0.95f;
        // frontal area index and r_c (Raupach et al. 1992)
        double lambda=-DMUL((double)0.35f,glibc_log(DSUB(1.,cf)));
        double rc;
        if(lambda>=2.) rc=999.;
        else rc=DMUL(sqrt(DSUB(1.,DMUL(0.5,lambda))),sqrt(DADD(1.,DMUL(100.,lambda))));
        *rough_cor=rc;
        // h_c (Fecan et al. 1999).  WRF stops on w < 0; the process
        // refuses negative soil moisture before launch.
        int isl=uoc_isl[cc-1];
        double wrc=(double)wr[cc-1], h;
        if(w<=wrc) h=1.;
        else h=sqrt(DADD(1.,DMUL(uoc_hc_a[isl-1],glibc_pow(DSUB(w,wrc),uoc_hc_b[isl-1]))));
        double umin=999.;
        double a=(double)FDIV(rho,g);
        double u3=(double)gfk_pow(ustar,3.f);
        for(int i=0;i<UOC_IMAX;i++){
            double dm=DMUL(dd[i],1e-6);
            double u0=sqrt(DMUL((double)0.0123f,DADD(DMUL(DMUL(sigma,(double)g),dm),
                     DDIV(1.65e-4,DMUL((double)rho,dm)))));
            double ust=DMUL(DMUL(rc,h),u0);
            umin=fmin(umin,ust);
            double qv=0.;
            if(!((double)ustar<ust)){
                double b=DDIV(ust,(double)ustar), bp=DADD(1.,b);
                qv=DMUL(DMUL(DMUL(DMUL(2.3,a),u3),DSUB(1.,b)),DMUL(bp,bp));
            }
            ffq[i]=DMUL(DSUB(1.,cf),qv);
        }
        *ust_min=umin; set|=1;
        if(cc==domsoilc){*smois_cor=h; set|=2;}
        float fbin[UOC_NBINS]={0.f,0.f,0.f,0.f,0.f};
        if(!((double)ustar<=umin)){
            double x=DSUB((double)ustar,umin);
            double ghl=glibc_exp(-glibc_pow(x,3.));
            double qtotal=0.;
            for(int i=0;i<UOC_IMAX;i++){
                double dps=DADD(DMUL(ghl,dpsdm[i]),DMUL(DSUB(1.,ghl),dpsdf[i]));
                ffq[i]=DMUL(ffq[i],dps);
                qtotal=DADD(qtotal,ffq[i]);
            }
            double us2=(double)FMUL(ustar,ustar);
            for(int j=0;j<idst;j++) fff[j]=0.;
            if(imod==1){            // Shao (2001)
                const double pi=3.1415927;
                double u0=(double)FMUL(10.f,ustar);
                double t1s=DSUB(UOC_SIN_2AL0,DMUL(DMUL(4.,UOC_SIN_AL0),UOC_SIN_AL0));
                for(int i=idst;i<UOC_IMAX;i++){
                    double ddm=DMUL(dd[i],1e-6);
                    double smass=DDIV(DMUL(DMUL(pi,rhop),glibc_pow(ddm,3.)),6.);
                    double beta=sqrt(DDIV(DMUL(DMUL(phl,2.),ddm),smass));
                    double t1=DMUL(DDIV(DMUL(u0,u0),DMUL(beta,beta)),t1s);
                    double t2=DDIV(DMUL(u0,UOC_SIN_AL0),beta);
                    double t3=DDIV(DMUL(DMUL(7.5,pi),glibc_pow(t2,3.)),ddm);
                    double omega=DMUL(ddm,DADD(t1,t3));
                    double a2=DDIV(DDIV(DMUL(ffq[i],(double)g),us2),smass);
                    for(int j=0;j<idst;j++){
                        double rys=DDIV(psdm[j],psdf[j]);
                        if(rys>1.) rys=1.;
                        double a1=DMUL(cys,DADD(DSUB(1.,ghl),DMUL(ghl,rys)));
                        double a3=DMUL(DMUL(dpsdf[j],rhos),omega);
                        if(!(dpsdf[j]<dpsdm[j])) a3=DADD(a3,DMUL(DSUB(dpsdf[j],dpsdm[j]),smass));
                        fff[j]=DADD(fff[j],DMUL(DMUL(a1,a2),a3));
                    }
                }
                for(int j=0;j<idst;j++) fff[j]=DMUL(DSUB(1.,cf),fff[j]);
            } else if(imod==2){     // Shao (2004)
                double zeta=DMUL((double)ustar,sqrt(DDIV(rhos,phl)));
                double sigma_m=DMUL(DMUL(DMUL(12.,zeta),zeta),DADD(1.,DMUL(14.,zeta)));
                double a2=DADD(1.,sigma_m);
                for(int i=idst;i<UOC_IMAX;i++){
                    double a3=DDIV(DMUL(ffq[i],(double)g),us2);
                    for(int j=0;j<idst;j++){
                        double rys=DDIV(psdm[j],psdf[j]);
                        if(rys>1.) rys=1.;
                        double a1=DMUL(DMUL(cys,dpsdf[j]),DADD(DSUB(1.,ghl),DMUL(ghl,rys)));
                        fff[j]=DADD(fff[j],DMUL(DMUL(a1,a2),a3));
                    }
                }
                for(int j=0;j<idst;j++) fff[j]=DMUL(DSUB(1.,cf),fff[j]);
            } else {                // Shao (2011)
                double zeta=DMUL((double)ustar,sqrt(DDIV(rhos,phl)));
                double sigma_m=DMUL(DMUL(DMUL(12.,zeta),zeta),DADD(1.,DMUL(14.,zeta)));
                double a2=DADD(1.,sigma_m);
                double a3=DDIV(DMUL(qtotal,(double)g),us2);
                for(int j=0;j<idst;j++)
                    fff[j]=DMUL(DSUB(1.,cf),DMUL(DMUL(DMUL(cys,dpsdm[j]),a2),a3));
            }
            for(int n=0;n<UOC_NBINS;n++){
                int j0=(n==0)?1:ibin[n-1]+1;
                float fb=0.f;
                for(int j=j0;j<=ibin[n];j++) fb=__double2float_rn(DADD((double)fb,fff[j-1]));
                fbin[n]=fb;
            }
        }
        float share=FDIV(soilc[cc-1],tot_soilc);
        for(int n=0;n<UOC_NBINS;n++) cell_fbin[n]=FADD(cell_fbin[n],FMUL(share,fbin[n]));
    }
    return set;
}

// uoc_dust_driver (module_uoc_dust.F:20-255), one thread per cell.  The
// five dust rows are p_dust_1..5 in order; edust accumulates kg m-2.
// set_flags: bit 0 ust_t/rough_cor assigned, bit 1 smois_cor assigned.
extern "C" __global__ void chem_dust_uoc(
    const unsigned long long* species, const unsigned long long* edust, int nc,
    const float* soilctop, const float* erod, const float* smois,
    const float* ust, const float* vegfra, const int* isltyp,
    const float* rho, const float* dz8w, float* ust_t, float* rough_cor,
    float* smois_cor, int* set_flags, const double* table, const float* wr,
    int imod, float dt, float g) {
    int c=blockDim.x*blockIdx.x+threadIdx.x;
    if(c>=nc) return;
    float* sp[UOC_NBINS]; float* em[UOC_NBINS];
    for(int n=0;n<UOC_NBINS;n++){sp[n]=(float*)species[n]; em[n]=(float*)edust[n];}
    if(!(FADD(FADD(erod[c],erod[nc+c]),erod[2*nc+c])>0.f)){
        for(int n=0;n<UOC_NBINS;n++) em[n][c]=0.f;
        ust_t[c]=-9999.f; rough_cor[c]=1.f; smois_cor[c]=1.f; set_flags[c]=3;
        return;
    }
    const double* dd=table+UOC_T_DD; const double* d0=table+UOC_T_D0;
    int idst=0;
    while(idst<UOC_IMAX && dd[idst]<=20.) idst++;
    if(idst>UOC_FFF_MAX) idst=UOC_FFF_MAX;  // unreachable: uoc_psd_table checks
    const float dbin[UOC_NBINS]={2.f,3.6f,6.f,12.f,20.f};
    int ibin[UOC_NBINS];
    for(int n=0;n<UOC_NBINS;n++){
        ibin[n]=0;
        for(int i=UOC_IMAX;i>=1;i--) if(d0[i]>=(double)dbin[n]) ibin[n]=i;
    }
    float tc[UOC_NBINS];
    for(int n=0;n<UOC_NBINS;n++) tc[n]=__double2float_rn(DMUL((double)sp[n][c],(double)1.e-9f));
    float sm=smois[c];
    if(sm>1.f) sm=1.f;
    double cf=DDIV((double)vegfra[c],100.);
    float soilc[12], tot=0.f;
    for(int k=0;k<12;k++){soilc[k]=soilctop[k*nc+c]; tot=FADD(tot,soilc[k]);}
    float cell[UOC_NBINS];
    double umin=0., rc=0., hc=0.;
    float rho0=rho[c];
    int set=uoc_qf03(imod,idst,ibin,g,rho0,ust[c],(double)sm,cf,soilc,tot,
                     isltyp[c],cell,&umin,&rc,&hc,wr,table);
    float dz=dz8w[c];
    for(int n=0;n<UOC_NBINS;n++){
        tc[n]=FADD(tc[n],FMUL(FDIV(FDIV(cell[n],dz),rho0),dt));
        sp[n][c]=__double2float_rn(DMUL((double)tc[n],(double)1.e9f));
        em[n][c]=FADD(em[n][c],FMUL(cell[n],dt));
    }
    if(set&1){ust_t[c]=__double2float_rn(umin); rough_cor[c]=__double2float_rn(rc);}
    if(set&2) smois_cor[c]=__double2float_rn(hc);
    set_flags[c]=set;
}

// The driver's ust_min, rough_cor_in and smois_cor_in are locals carried
// from cell to cell (i fastest, then j): a cell that did not assign one
// takes the last assigned value before it in that order.  Before the first
// assignment WRF reads an undefined local; that cell keeps its array value.
extern "C" __global__ void chem_dust_uoc_carry(
    float* ust_t, float* rough_cor, float* smois_cor, const int* set_flags, int nc) {
    int c=blockDim.x*blockIdx.x+threadIdx.x;
    if(c>=nc) return;
    int s=set_flags[c];
    if(!(s&1)){
        for(int k=c-1;k>=0;k--) if(set_flags[k]&1){ust_t[c]=ust_t[k]; rough_cor[c]=rough_cor[k]; break;}
    }
    if(!(s&2)){
        for(int k=c-1;k>=0;k--) if(set_flags[k]&2){smois_cor[c]=smois_cor[k]; break;}
    }
}
