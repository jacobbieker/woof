! CBMZ_MOSAIC_4BIN layout (chem_opt 7): chem/module_dep_simple.F:71,1618 with
! the 53 gases of Registry/registry.chem:3948 at chem indices 2:54, so
! numgas = p_isopo2 = 54 (share/module_chem_share.F get_last_gas).  The same
! columns as run_wesely_radm2.F90; wesely_driver's CBM-Z branch
! (:270-312) copies and zeroes after landusevg.
program run_wesely_cbmz
 use module_dep_simple
 use module_state_description
 use module_configure
 use oracle_io
 implicit none
 integer,parameter::nx=24,ny=18,nz=2,ng=54,ngas=53
 type(grid_config_rec_type)::cfg
 real::t(nx,nz,ny),p(nx,nz,ny),pw(nx,nz,ny),tw(nx,nz,ny),rho(nx,nz,ny)
 real::dz(nx,nz,ny),zlev(nx,nz,ny),zw(nx,nz,ny),moist(nx,nz,ny,4),chem(nx,nz,ny,ng)
 real::vel(nx,ny,ng),adef(nx,ny),acen(nx,ny)
 real::skin(nx,ny),sw(nx,ny),veg(nx,ny),pbl(nx,ny),mol(nx,ny),fric(nx,ny)
 real::rough(nx,ny),rain(nx,ny),lat(nx,ny),lon(nx,ny),snow(nx,ny)
 integer::land(nx,ny),i,j,c,day
 real::temp(9)=(/-10.,-5.,-3.,-1.,0.,1.,2.,3.,45./)
 character(len=48)::case_name,dataset
 num_chem=ng
 ! Registry/registry.chem:3948 order (package cbmz_mosaic_4bin).
 p_so2=2;p_sulf=3;p_no2=4;p_no=5;p_o3=6;p_hno3=7;p_h2o2=8;p_ald=9;p_hcho=10;p_op1=11;p_op2=12
 p_ora1=13;p_ora2=14;p_nh3=15;p_n2o5=16;p_no3=17;p_pan=18;p_eth=19;p_co=20;p_ol2=21;p_olt=22
 p_oli=23;p_tol=24;p_xyl=25;p_hono=26;p_hno4=27;p_ket=28;p_mgly=29;p_onit=30;p_csl=31;p_iso=32
 p_ho=33;p_ho2=34;p_hcl=35;p_ch3o2=36;p_ethp=37;p_ch3oh=38;p_c2h5oh=39;p_par=40;p_to2=41;p_cro=42
 p_open=43;p_op3=44;p_c2o3=45;p_ro2=46;p_ano2=47;p_nap=48;p_xo2=49;p_xpar=50;p_isoprd=51;p_isopp=52
 p_isopn=53;p_isopo2=54
 do c=1,4
  dataset='USGS'
  cfg%num_land_cat=25
  if(c>=3) then
   dataset='MODIFIED_IGBP_MODIS_NOAH'
   cfg%num_land_cat=20
  endif
  day=180
  if(c==2)day=89
  if(c==4)day=271
  cfg%chem_opt=CBMZ_MOSAIC_4BIN
  if(allocated(luse2usgs))deallocate(luse2usgs)
  call dep_init(1,cfg,ng,trim(dataset),1,nx,1,ny,nx+1,ny+1)
  write(case_name,'(a,i2.2)')'cbmz/case_',c
  call oracle_open(trim(case_name))
  call oracle_put('julday',day)
  call oracle_put('nrow',ngas)
  call oracle_put('chem_opt',cfg%chem_opt)
  call oracle_put('map_kind',merge(1,0,c>=3))
  call oracle_put('hstar',hstar(2:ng))
  call oracle_put('dhr',dhr(2:ng))
  call oracle_put('f0',f0(2:ng))
  call oracle_put('dratio',dratio(2:ng))
  call oracle_put('scpr23',scpr23(2:ng))
  t=290.;p=98000.;pw=100000.;tw=290.;rho=1.;dz=50.;zlev=25.
  moist=0.;chem=.01;chem(:,:,:,p_nh3)=.03
  chem(1:nx:2,:,:,p_nh3)=.005
  zw(:,1,:)=0.;zw(:,2,:)=50.
  veg=50.;pbl=500.;rain=0.;lat=35.;lon=0.;snow=0.
  do j=1,ny
   do i=1,nx
    land(i,j)=mod(i-1,cfg%num_land_cat)+1
    skin(i,j)=273.15+temp(mod(j-1,9)+1)
    sw(i,j)=0.
    if(mod(j,3)==1)sw(i,j)=50.
    if(mod(j,3)==2)sw(i,j)=800.
    mol(i,j)=0.
    if(mod(i+j,3)==0)mol(i,j)=.02
    if(mod(i+j,3)==1)mol(i,j)=-.02
    if(i==1)mol(i,j)=5.e-7
    fric(i,j)=.05
    if(mod(j,2)==0)fric(i,j)=1.2
    rough(i,j)=.001
    if(mod(i,2)==0)rough(i,j)=1.
    moist(i,1,j,p_qv)=.001
    if(mod(i+j,8)==0)moist(i,1,j,p_qv)=.1
    if(mod(i+j,8)==1)moist(i,1,j,p_qr)=1.e-5
    if(mod(i+j,8)==2)rain(i,j)=.1
    if(mod(i+j,8)==3)moist(i,1,j,p_qv)=.85*(3.80*exp(17.27*(290.-273.)/(290.-36.))/(.01*98000.))
    if(mod(i+j,8)==4)moist(i,1,j,p_qv)=.80*(3.80*exp(17.27*(290.-273.)/(290.-36.))/(.01*98000.))
    if(i==1)fric(i,j)=1.e-5
    moist(i,1,j,p_qc)=1.e-4
    if(mod(i+j,5)==0)moist(i,1,j,p_qc)=0.
   enddo
  enddo
  vel=-999.;adef=-999.;acen=-999.
  call wesely_driver(1,1,30.,cfg,6,12.,day,t,moist,pw,tw,rain,p,chem,rho,dz, &
  vel,adef,acen,land,skin,sw,veg,pbl,mol,fric,rough,lat,lon,zlev,zw,snow,ng, &
  1,nx+1,1,ny+1,1,nz,1,nx,1,ny,1,nz,1,nx,1,ny,1,nz)
  call oracle_put('t_phy_k1',t(:,1,:))
  call oracle_put('p_phy_k1',p(:,1,:))
  call oracle_put('p8w_k1',pw(:,1,:))
  call oracle_put('qv_k1',moist(:,1,:,p_qv))
  call oracle_put('qc_k1',moist(:,1,:,p_qc))
  call oracle_put('qr_k1',moist(:,1,:,p_qr))
  call oracle_put('dz1',zw(:,2,:)-zw(:,1,:))
  call oracle_put('tsk',skin)
  call oracle_put('gsw',sw)
  call oracle_put('vegfra',veg)
  call oracle_put('ust',fric)
  ! Original met, before WRF snaps |rmol|<1e-6 to zero.
  where(abs(mol)<1.e-6)mol=5.e-7
  call oracle_put('rmol',mol)
  call oracle_put('znt',rough)
  call oracle_put('raincv',rain)
  call oracle_put('ivgtyp',land)
  call oracle_put('chem_k1',chem(:,1,:,2:ng))
  call oracle_put('ddvel',vel(:,:,2:ng))
  call oracle_put('aer_res_def',adef)
  call oracle_put('aer_res_zcen',acen)
 enddo
end program
