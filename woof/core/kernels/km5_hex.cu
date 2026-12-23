// SMS-3DTKE (km_opt = 5) on the MPAS Voronoi mesh: the mesh operators.
// WRF 4.8.1 module_diffusion_em.F maths (km5.cu) with C-grid averaging
// replaced by cell-centred and two-cell edge forms; design: docs/hex-km5.md.
// Fields are level-major: cell (k, c) at k*nc + c, edge (k, e) at k*ne + e.
// Connectivity is zero-based; edges_on_cell and the deformation weights are
// (nc, maxedges), cells_on_edge (ne, 2).
#define HXC(a,k) a[(size_t)(k)*nc+c]
#define HXCELL int c=blockIdx.x*blockDim.x+threadIdx.x; if(c>=nc)return
#define HXLEVEL HXCELL; int k=blockIdx.z; if(k>=nz)return

// phy_prep for the column kernels. Workspaces carry nz + 1 planes.
// theta: dry theta; rho: dry density rho_zz*zz; rdzw: physical 1/dz;
// rdz(k): 1/(zmid(k) - zmid(k-1)), rdz(0) = 2 rdzw(0); t8w: theta at the
// surface and top w-levels by linear extrapolation, with p8w = P0 there so
// the column kernels' t8w/(p8w/P0)^RCP returns it unchanged.
extern "C" __global__ void km5h_prep(
    const float* theta_m,const float* qv,int has_qv,const float* rho_zz,
    const float* zz,const float* zgrid,const float* ucell,const float* vcell,
    float* theta,float* rho,float* up,float* vp,float* qvw,float* rdzw,
    float* rdz,float* p8w,float* t8w,int nz,int nc) {
    HXCELL;
    for(int k=0;k<nz;k++) {
        float q=has_qv?HXC(qv,k):0.0f;
        HXC(theta,k)=HXC(theta_m,k)/(1.0f+RVOVRD*q);
        HXC(rho,k)=HXC(rho_zz,k)*HXC(zz,k);
        HXC(up,k)=HXC(ucell,k);HXC(vp,k)=HXC(vcell,k);HXC(qvw,k)=q;
        HXC(rdzw,k)=1.0f/(HXC(zgrid,k+1)-HXC(zgrid,k));
    }
    HXC(theta,nz)=0.0f;HXC(rho,nz)=0.0f;HXC(up,nz)=0.0f;HXC(vp,nz)=0.0f;
    HXC(qvw,nz)=0.0f;HXC(rdzw,nz)=0.0f;
    HXC(rdz,0)=2.0f*HXC(rdzw,0);
    for(int k=1;k<nz;k++) {
        float zm=0.5f*(HXC(zgrid,k)+HXC(zgrid,k+1)),zl=0.5f*(HXC(zgrid,k-1)+HXC(zgrid,k));
        HXC(rdz,k)=1.0f/(zm-zl);
    }
    HXC(rdz,nz)=0.0f;
    for(int k=0;k<=nz;k++){HXC(p8w,k)=P0;HXC(t8w,k)=0.0f;}
    float z0=0.5f*(HXC(zgrid,0)+HXC(zgrid,1)),z1=0.5f*(HXC(zgrid,1)+HXC(zgrid,2));
    HXC(t8w,0)=HXC(theta,0)+(HXC(theta,0)-HXC(theta,1))*(HXC(zgrid,0)-z0)/(z1-z0);
    float za=0.5f*(HXC(zgrid,nz-1)+HXC(zgrid,nz)),zb=0.5f*(HXC(zgrid,nz-2)+HXC(zgrid,nz-1));
    HXC(t8w,nz)=HXC(theta,nz-1)+(HXC(theta,nz-1)-HXC(theta,nz-2))*(HXC(zgrid,nz)-za)/(za-zb);
}

// les_models' cell deformation (MPAS v8.4.2 mpas_atm_dissipation_models.F
// 280-359): d_11..d_23 at cell centres on mass levels.
extern "C" __global__ void km5h_deform(
    const float* u,const float* v,const float* w,const float* ucell,
    const float* vcell,const float* zgrid,const float* c2,const float* s2,
    const float* cs,const float* cc,const float* ss,const int* edges_on_cell,
    const int* n_edges_on_cell,const int* cells_on_edge,float* d11,float* d22,
    float* d33,float* d12,float* d13,float* d23,int nz,int nc,int ne,int maxedges) {
    HXLEVEL;
    float dudx=0.0f,dudy=0.0f,dvdx=0.0f,dvdy=0.0f,dwdx=0.0f,dwdy=0.0f;
    for(int s=0;s<n_edges_on_cell[c];s++) {
        int slot=c*maxedges+s,e=edges_on_cell[slot];
        float ue=u[(size_t)k*ne+e],ve=v[(size_t)k*ne+e];
        dudx=dudx+(c2[slot]*ue-cs[slot]*ve);
        dudy=dudy+(cs[slot]*ue-s2[slot]*ve);
        dvdx=dvdx+(cs[slot]*ue+c2[slot]*ve);
        dvdy=dvdy+(s2[slot]*ue+cs[slot]*ve);
        int a=cells_on_edge[2*e],b=cells_on_edge[2*e+1];
        float wk=0.5f*(w[(size_t)k*nc+a]+w[(size_t)k*nc+b]);
        dwdx=dwdx+cc[slot]*wk;dwdy=dwdy+ss[slot]*wk;
    }
    float dwdz=(HXC(w,k+1)-HXC(w,k))*(1.0f/(HXC(zgrid,k+1)-HXC(zgrid,k)));
    float dudz,dvdz;
    if(k==0||k==nz-1) {
        int lo=k==0?0:nz-2;
        float rdz=1.0f/(HXC(zgrid,lo+1)-HXC(zgrid,lo));
        dudz=(HXC(ucell,lo+1)-HXC(ucell,lo))*rdz;
        dvdz=(HXC(vcell,lo+1)-HXC(vcell,lo))*rdz;
    } else {
        float rdz=1.0f/(HXC(zgrid,k+2)+HXC(zgrid,k+1)-HXC(zgrid,k)-HXC(zgrid,k-1));
        dudz=(HXC(ucell,k+1)-HXC(ucell,k-1))*rdz;
        dvdz=(HXC(vcell,k+1)-HXC(vcell,k-1))*rdz;
    }
    HXC(d11,k)=2.0f*dudx;HXC(d22,k)=2.0f*dvdy;HXC(d33,k)=2.0f*dwdz;
    HXC(d12,k)=dudy+dvdx;HXC(d13,k)=dwdx+dudz;HXC(d23,k)=dwdy+dvdz;
}

// |grad z| of each w-surface at the cell: (2/n) sum_e ((z2 - z1)/dcEdge)^2,
// exact for a plane on a regular hexagon. Planes 0..nz.
extern "C" __global__ void km5h_slope(
    const float* zgrid,const int* edges_on_cell,const int* n_edges_on_cell,
    const int* cells_on_edge,const float* dc_edge,float* slope,int nz,int nc,
    int maxedges) {
    HXCELL;int k=blockIdx.z;if(k>nz)return;
    float sum=0.0f;int n=n_edges_on_cell[c];
    for(int s=0;s<n;s++) {
        int e=edges_on_cell[c*maxedges+s];
        int a=cells_on_edge[2*e],b=cells_on_edge[2*e+1];
        float g=(zgrid[(size_t)k*nc+b]-zgrid[(size_t)k*nc+a])/dc_edge[e];
        sum=sum+g*g;
    }
    HXC(slope,k)=sqrtf(2.0f*sum/(float)n);
}

// tke_km (km5_coefficients) with the cell deformation and the cell slope.
extern "C" __global__ void km5h_coefficients(
    const float* theta,const float* tke,const float* grad,const float* rdzw,
    const float* d11,const float* d22,const float* d12,const float* slope,
    const float* msft,const float* hpbl,const float* dlk,
    float* kmh,float* khh,float* kmv,float* khv,float* kmv_meso,
    float c_s,float c_k,float prandtl,float seed,int nz,int nc) {
    HXLEVEL;
    float df=HXC(d11,k)-HXC(d22,k);
    float def2=0.25f*(df*df);
    float tmp=HXC(d12,k);
    def2=def2+tmp*tmp;
    float mlen=sqrtf(1.0f/msft[c]*1.0f/msft[c]);
    tmp=sqrtf(def2);
    float km_s=c_s*c_s*mlen*mlen*tmp;
    km_s=fminf(km_s,10.0f*mlen);
    float dxm=1.0f/msft[c];
    float alpha=fmaxf(0.5f*(HXC(slope,k)+HXC(slope,k+1))*HXC(rdzw,k)*dxm,1.0f);
    float def_limit=fmaxf(10.0f/mlen,1.e-3f);
    if(tmp>def_limit)km_s=km_s/(alpha*alpha);else km_s=km_s/alpha;
    float kh_s=km_s/prandtl;
    tmp=sqrtf(fmaxf(HXC(tke,k),seed));
    float deltas=1.0f/HXC(rdzw,k),mlen_v=deltas;
    if(HXC(grad,k)>0.0f) {
        float mlen_s=0.76f*tmp/K5POW(fabsf(G/HXC(theta,k)*HXC(grad,k)),0.5f);
        mlen_v=fminf(mlen_v,mlen_s);
    }
    float pth=km5_partial(mlen,hpbl[c],1),pu=km5_partial(mlen,hpbl[c],2);
    float km_t=c_k*tmp*mlen;
    float meso=0.4f*tmp*HXC(dlk,k);
    HXC(kmv_meso,k)=meso;
    float les=c_k*tmp*mlen_v;
    float kv=(1.0f-pu)*les+pu*meso;kv=fminf(kv,1000.0f);
    float pinv=1.0f+2.0f*mlen_v/deltas;
    float kh_t=km_t*(1.0f/prandtl);
    float hv=kv*(1.0f-pth)*pinv+pth*kv;
    HXC(kmv,k)=kv;HXC(khv,k)=fminf(hv,1000.0f);
    HXC(kmh,k)=pth*km_s+(1.0f-pth)*km_t;
    HXC(khh,k)=pth*kh_s+(1.0f-pth)*kh_t;
}

// tke_rhs (km5_tke_source) on the cell: the mass coupling is rho_zz. WRF
// holds d13/d23 at w-levels (zero at the surface and top planes) and averages
// the squares of planes k and k+1; hex forms those planes from its mass-level
// values with fzm/fzp. The k = 0 drag term reads w-level 1, as WRF's does.
extern "C" __global__ void km5h_tke_source(
    const float* theta,const float* tke,const float* bn2,
    const float* d11,const float* d22,const float* d33,const float* d12,
    const float* d13,const float* d23,const float* ucell,const float* vcell,
    const float* kmh,const float* kmv,const float* khv,const float* rho_zz,
    const float* rdzw,const float* fzm,const float* fzp,const float* msft,
    const float* ust,const float* hfx,const float* qv,const float* rho,
    const float* nlflux,const float* hpbl,const float* dlk,float* l_diss,
    float* tend,float dt,float c_k,float cd0,float heat_flux,int isfflx,
    int nz,int nc) {
    HXLEVEL;
    float chm=HXC(rho_zz,k);
    float t=HXC(tend,k),hm=HXC(kmh,k),vm=HXC(kmv,k);
    t=t+0.5f*chm*hm*(HXC(d11,k)*HXC(d11,k));
    t=t+0.5f*chm*hm*(HXC(d22,k)*HXC(d22,k));
    t=t+0.5f*chm*vm*(HXC(d33,k)*HXC(d33,k));
    t=t+chm*hm*(HXC(d12,k)*HXC(d12,k));
    float usum=0.0f,vsum=0.0f,absU=0.0f,cd=0.0f;
    if(k==0) {
        usum=2.0f*HXC(ucell,0);vsum=2.0f*HXC(vcell,0);
        absU=0.5f*sqrtf(usum*usum+vsum*vsum);
        if(isfflx==0)cd=cd0;
        else {absU=absU+1.e-15f;cd=(ust[c]*ust[c])/(absU*absU);}
    }
    for(int component=0;component<2;component++) {
        const float* d=component==0?d13:d23;
        float hi=k+1<nz?fzm[k+1]*HXC(d,k+1)+fzp[k+1]*HXC(d,k):0.0f;
        float lo=k>0?fzm[k]*HXC(d,k)+fzp[k]*HXC(d,k-1):0.0f;
        t=t+chm*vm*(0.5f*(hi*hi+lo*lo));
        if(k==0)t=t+chm*((component==0?usum:vsum)*0.5f*cd*absU*hi);
    }
    if(k>0) t=t-chm*(HXC(khv,k)*HXC(bn2,k)-0.5f*(HXC(nlflux,k+1)+HXC(nlflux,k))*G/HXC(theta,k));
    else {
        float hf=heat_flux;
        if(isfflx==1)hf=(hfx[c]/(CP*(1.0f+0.8f*HXC(qv,0))))/HXC(rho,0);
        t=t-chm*(HXC(khv,k)*HXC(bn2,k)-(G/HXC(theta,k))*hf)/2.0f;
    }
    float deltas=K5POW(1.0f/msft[c]*1.0f/msft[c]/HXC(rdzw,k),0.33333333f);
    float l=deltas;
    if(HXC(bn2,k)>1.e-6f)l=fmaxf(fminf(0.76f*sqrtf(fmaxf(HXC(tke,k),1.e-6f))/sqrtf(HXC(bn2,k)),deltas),0.001f*deltas);
    float ce1=(c_k/0.10f)*0.19f,ce2=fmaxf(0.0f,0.93f-ce1);
    float coefc=(k==0||k==nz-1)?3.9f:ce1+ce2*l/deltas;
    float pu=km5_partial(sqrtf(1.0f/msft[c]*1.0f/msft[c]),hpbl[c],2);
    HXC(l_diss,k)=(1.0f-pu)*l/coefc+pu*HXC(dlk,k)/0.3f;
    HXC(tend,k)=fmaxf(t,-chm*fmaxf(0.0f,HXC(tke,k))/dt);
}

__device__ float km5h_face(const float* diffusivity,const float* rho,
                           const float* fzm,const float* fzp,int k,int nz,
                           int nc,int c,int tke) {
    if(k==0||k==nz)return 0.0f;
    float coefficient=tke ? fzm[k]*2.0f*HXC(diffusivity,k)+fzp[k]*2.0f*HXC(diffusivity,k-1)
        :fzm[k]*HXC(diffusivity,k)+fzp[k]*HXC(diffusivity,k-1);
    return coefficient*(fzm[k]*HXC(rho,k)+fzp[k]*HXC(rho,k-1));
}

// vertical_diffusion_implicit for one cell column (km5_implicit_scalar).
// kind: 0 passive/moist species, 1 water vapour, 2 theta_m, 3 TKE.
// rw = rdzw_zeta/rho_zz is 1/(rho dz); the coupled tendency rho_zz (x' - x)/dt
// sums over the column (with 1/rdzw_zeta) to the surface flux exactly.
// q and solution: (nz, nc) device scratch.
extern "C" __global__ void km5h_implicit_scalar(
    const float* var,float* tendency,const float* diffusivity,const float* rho,
    const float* rho_zz,const float* rdzw_zeta,const float* fzm,const float* fzp,
    const float* rdz,const float* nlflux,const float* l_diss,const float* qv,
    const float* theta,const float* hfx,const float* qfx,float* q,float* solution,
    float dt,int kind,int nz,int nc) {
    HXCELL;
    float qb=1.0f+RVOVRD*HXC(qv,0);
    float cpm=CP*(1.0f+0.8f*HXC(qv,0));
    for(int k=0;k<nz;k++) {
        float x=HXC(var,k);
        float a=0.0f,b=1.0f,cc=0.0f,d=kind==3&&k==nz-1?0.0f:x;
        if(k<nz-1) {
            float rw=rdzw_zeta[k]/HXC(rho_zz,k);
            float lo=km5h_face(diffusivity,rho,fzm,fzp,k,nz,nc,c,kind==3);
            float hi=km5h_face(diffusivity,rho,fzm,fzp,k+1,nz,nc,c,kind==3);
            if(kind==3) {
                float ld=HXC(l_diss,k),tk=x;
                float beta=ld!=0.0f?1.5f*sqrtf(tk)/ld:0.0f;
                a=-2.0f*lo*dt*rw*HXC(rdz,k);
                b=1.0f+2.0f*dt*rw*(HXC(rdz,k)*lo+HXC(rdz,k+1)*hi)+dt*beta;
                cc=-2.0f*hi*dt*HXC(rdz,k+1)*rw;
                if(ld!=0.0f)d=d+0.5f*dt*K5POW(tk,1.5f)/ld;
            } else {
                a=k==0?0.0f:-rw*HXC(rdz,k)*lo*dt;
                b=k==0?1.0f+rw*(HXC(rdz,k+1)*hi)*dt
                    :1.0f+rw*(HXC(rdz,k+1)*hi+HXC(rdz,k)*lo)*dt;
                cc=-rw*HXC(rdz,k+1)*hi*dt;
                if(kind==1&&k==0)d=d+dt*rw*qfx[c];
                if(kind==2) {
                    float fh=HXC(nlflux,k+1)*(fzm[k+1]*HXC(rho,k+1)+fzp[k+1]*HXC(rho,k));
                    if(k==0)d=d-dt*rw*fh*qb+dt*rw*(qb*hfx[c]/cpm+1.61f*HXC(theta,0)*qfx[c]);
                    else {
                        float fl=HXC(nlflux,k)*(fzm[k]*HXC(rho,k)+fzp[k]*HXC(rho,k-1));
                        d=-rw*(fh-fl)*qb*dt+x;
                    }
                }
            }
        }
        size_t p=(size_t)k*nc+c;
        if(k==0){q[p]=-cc/b;solution[p]=d/b;}
        else {
            float inv=1.0f/(b+a*q[p-nc]);
            q[p]=-cc*inv;
            solution[p]=(d-a*solution[p-nc])*inv;
        }
    }
    for(int k=nz-2;k>=0;k--)HXC(solution,k)=HXC(q,k)*HXC(solution,k+1)+HXC(solution,k);
    for(int k=0;k<nz;k++)
        HXC(tendency,k)=HXC(tendency,k)+HXC(rho_zz,k)*(HXC(solution,k)-HXC(var,k))/dt;
}

// Implicit w at the interior w-levels with xkmh (km5_implicit_w). w is
// (nz+1, nc); the coupled tendency uses rho_zz at the w-level.
extern "C" __global__ void km5h_implicit_w(
    const float* w,float* tendency,const float* kmh,const float* rho,
    const float* rdzw,const float* rho_zz,const float* rdzu_zeta,
    const float* fzm,const float* fzp,float* q,float* solution,float dt,
    int nz,int nc) {
    HXCELL;
    for(int k=1;k<nz;k++) {
        float hi=HXC(kmh,k)*HXC(rho,k),lo=HXC(kmh,k-1)*HXC(rho,k-1);
        float rzw=fzm[k]*HXC(rho_zz,k)+fzp[k]*HXC(rho_zz,k-1);
        float rz=rdzu_zeta[k]/rzw;
        float a=-rz*HXC(rdzw,k-1)*lo*dt;
        float b=1.0f+rz*(HXC(rdzw,k)*hi+HXC(rdzw,k-1)*lo)*dt;
        float cc=-rz*HXC(rdzw,k)*hi*dt;
        size_t p=(size_t)k*nc+c;
        if(k==1){q[p]=-cc/b;solution[p]=HXC(w,k)/b;}
        else {
            float inv=1.0f/(b+a*q[p-nc]);
            q[p]=-cc*inv;
            solution[p]=(HXC(w,k)-a*solution[p-nc])*inv;
        }
    }
    for(int k=nz-2;k>=1;k--)HXC(solution,k)=HXC(q,k)*HXC(solution,k+1)+HXC(solution,k);
    for(int k=1;k<nz;k++) {
        float rzw=fzm[k]*HXC(rho_zz,k)+fzp[k]*HXC(rho_zz,k-1);
        HXC(tendency,k)=HXC(tendency,k)+rzw*(HXC(solution,k)-HXC(w,k))/dt;
    }
}

__device__ float km5h_edge_face(const float* km,const float* rho,const float* fzm,
                                const float* fzp,int k,int nc,int a,int b) {
    size_t p=(size_t)k*nc,r=(size_t)(k-1)*nc;
    float density=0.5f*(fzm[k]*(rho[p+a]+rho[p+b])+fzp[k]*(rho[r+a]+rho[r+b]));
    return 0.5f*density*(fzm[k]*(km[p+a]+km[p+b])+fzp[k]*(km[r+a]+km[r+b]));
}

// Implicit normal velocity on one edge column (km5_implicit_momentum): K,
// rho, rdz and the coupling from the edge's two cells; the nonlocal gamma
// projected on the edge normal; the surface stress speed from the normal
// and tangential velocity. rho_edge is MPAS's rho_zz at the edge.
extern "C" __global__ void km5h_implicit_u(
    const float* u,const float* vt,float* tendency,const float* kmv,
    const float* kmv_meso,const float* rho,const float* rdz,const float* rho_edge,
    const float* rdzw_zeta,const float* ust,const float* gamu,const float* gamv,
    const float* angle_edge,const int* cells_on_edge,const float* fzm,
    const float* fzp,float* q,float* solution,float dt,int nz,int nc,int ne) {
    int e=blockIdx.x*blockDim.x+threadIdx.x;if(e>=ne)return;
    int a=cells_on_edge[2*e],b=cells_on_edge[2*e+1];
    float vel=u[e],cross=vt[e];
    float speed=sqrtf(vel*vel+cross*cross)+1.e-15f;
    float us=0.5f*(ust[a]+ust[b]);
    float tau=us*us*(rho[a]+rho[b])/(2.0f*speed);
    float ce=cosf(angle_edge[e]),se=sinf(angle_edge[e]);
    float ga=0.5f*((gamu[a]+gamu[b])*ce+(gamv[a]+gamv[b])*se);
    for(int k=0;k<nz;k++) {
        size_t p=(size_t)k*ne+e;
        float aa=0.0f,bb=1.0f,cc=0.0f,d=u[p];
        if(k<nz-1) {
            float rw=rdzw_zeta[k]/rho_edge[p];
            float hi=km5h_edge_face(kmv,rho,fzm,fzp,k+1,nc,a,b);
            float rhi=2.0f/(1.0f/rdz[(size_t)(k+1)*nc+a]+1.0f/rdz[(size_t)(k+1)*nc+b]);
            cc=-rw*rhi*hi*dt;
            if(k==0)bb=1.0f+rw*(rhi*hi+tau)*dt;
            else {
                float lo=km5h_edge_face(kmv,rho,fzm,fzp,k,nc,a,b);
                float rlo=2.0f/(1.0f/rdz[(size_t)k*nc+a]+1.0f/rdz[(size_t)k*nc+b]);
                aa=-rw*rlo*lo*dt;
                bb=1.0f+rw*(rhi*hi+rlo*lo)*dt;
                float mh=km5h_edge_face(kmv_meso,rho,fzm,fzp,k+1,nc,a,b);
                float ml=km5h_edge_face(kmv_meso,rho,fzm,fzp,k,nc,a,b);
                d=-rw*(mh-ml)*dt*ga+d;
            }
        }
        if(k==0){q[p]=-cc/bb;solution[p]=d/bb;}
        else {
            float inv=1.0f/(bb+aa*q[p-ne]);
            q[p]=-cc*inv;
            solution[p]=(d-aa*solution[p-ne])*inv;
        }
    }
    for(int k=nz-2;k>=0;k--) {
        size_t p=(size_t)k*ne+e;
        solution[p]=q[p]*solution[p+ne]+solution[p];
    }
    for(int k=0;k<nz;k++) {
        size_t p=(size_t)k*ne+e;
        tendency[p]=tendency[p]+rho_edge[p]*(solution[p]-u[p])/dt;
    }
}

// Horizontal scalar diffusion in MPAS's del2 edge form with a per-call
// diffusivity factor (Khh = Kmh/Pr for scalars, 2 Kmh for TKE):
// tend += factor/area sum_e sign dv/dc (x2 - x1) rho_edge 0.5 (K1 + K2) scale.
extern "C" __global__ void km5h_horizontal_scalar(
    const float* var,float* tendency,const float* k_horz,const float* rho_edge,
    const int* edges_on_cell,const int* n_edges_on_cell,const int* cells_on_edge,
    const float* edge_sign,const float* dv_edge,const float* dc_edge,
    const float* area_cell,const float* scale,float factor,int nz,int nc,int ne,
    int maxedges) {
    HXLEVEL;
    float sum=0.0f;
    for(int s=0;s<n_edges_on_cell[c];s++) {
        int slot=c*maxedges+s,e=edges_on_cell[slot];
        int a=cells_on_edge[2*e],b=cells_on_edge[2*e+1];
        float flux=edge_sign[slot]*dv_edge[e]/dc_edge[e]
            *(var[(size_t)k*nc+b]-var[(size_t)k*nc+a])*rho_edge[(size_t)k*ne+e];
        sum=sum+flux*0.5f*(k_horz[(size_t)k*nc+a]+k_horz[(size_t)k*nc+b])*scale[e];
    }
    HXC(tendency,k)=HXC(tendency,k)+factor*sum/area_cell[c];
}
