! Wesely dry deposition through WRF's clock: the season day each step.
!
! chem_driver hands dry_dep_driver ijulian = ifix(grid%julian)
! (chem/chem_driver.F:349, :1050-1052, WRF 4.8.1), and dry_dep_driver hands
! it to wesely_driver as julday (chem/dry_dep_driver.F:278-280), whose season
! is winter when julday < 90 or julday > 270 (chem/module_dep_simple.F:
! 179-184).  grid%julian is REAL(dayOfYear_r8) - 1.0 of the clock's current
! time (frame/module_domain.F:2159-2165), set by setup_timekeeping
! (share/set_timekeeping.F:598) and after every domain_clockadvance
! (frame/module_domain.F:2405-2423).  chem_driver runs inside solve_em,
! before integrate advances the clock (frame/module_integrate.F:396), and
! solve_em counts grid%itimestep up first (dyn_em/solve_em.F:381), so step
! ktau reads the time start + (ktau-1)*dt.
!
! The clock is WRF 4.8.1's own time manager (external/esmf_time_f90,
! compiled unmodified), Gregorian as WRF's real-data runs are
! (main/real_em.F WRFU_Initialize).  The two derived-quantity lines of
! domain_clock_get that form grid%julian are copied below with their
! citation; everything else is WRF's.
!
! A restart (case 5) builds a NEW clock whose start is the restart time,
! as set_timekeeping does from the restart namelist, with itimestep the
! restart file's: julian depends on the current time only.
!
! Columns: run_wesely_radm2.F90's RADM2 layout (chem_opt 1, USGS, the 42
! gases at chem indices 2:43) on a 25 x 6 grid, every USGS class.
program run_wesely_clock
 use module_utility
 use module_dep_simple
 use module_state_description
 use module_configure
 use oracle_io
 implicit none
 integer,parameter::nx=25,ny=6,nz=2,ng=43,ngas=42,ncase=6
 type(grid_config_rec_type)::cfg
 type(WRFU_Time)::start,stop,curr
 type(WRFU_TimeInterval)::step
 type(WRFU_Clock)::clock
 real(WRFU_KIND_R8)::doy
 real::t(nx,nz,ny),p(nx,nz,ny),pw(nx,nz,ny),tw(nx,nz,ny),rho(nx,nz,ny)
 real::dz(nx,nz,ny),zlev(nx,nz,ny),zw(nx,nz,ny),moist(nx,nz,ny,4),chem(nx,nz,ny,ng)
 real::vel(nx,ny,ng),adef(nx,ny),acen(nx,ny)
 real::skin(nx,ny),sw(nx,ny),veg(nx,ny),pbl(nx,ny),mol(nx,ny),fric(nx,ny)
 real::rough(nx,ny),rain(nx,ny),lat(nx,ny),lon(nx,ny),snow(nx,ny),gmt,julian
 integer::land(nx,ny),i,j,c,n,ierr,ktau,ijulian
 real::temp(9)=(/-10.,-5.,-3.,-1.,0.,1.,2.,3.,45./)
 ! Case: start (yy,mm,dd,h,m,s), dt (s), first ktau, steps.
 ! 1: 2026-03-31 21Z, spring flip at 00Z (ijulian 89 -> 90).
 ! 2: 2026-09-28 22Z, autumn flip at 00Z (270 -> 271).
 ! 3: 2028-03-30 22:30Z, leap year: the flip is a day earlier (89 -> 90).
 ! 4: 2026-12-31 23Z, the year's end (364 -> 0, winter throughout).
 ! 5: case 1 restarted at its 4th step (2026-04-01 00Z, itimestep 3).
 ! 6: 2026-06-30 23:59:30Z, dt = 7.5 s: a mid-summer midnight seen at
 !    sub-minute times, every step summer.
 integer::ymd(6,ncase)
 integer::first(ncase)=(/1,1,1,1,4,1/),nstep(ncase)=(/6,6,8,6,3,8/)
 real::dts(ncase)=(/3600.,1800.,900.,1800.,3600.,7.5/)
 integer::isec,frac
 character(len=48)::case_name
 data ymd/2026,3,31,21,0,0, 2026,9,28,22,0,0, 2028,3,30,22,30,0, &
          2026,12,31,23,0,0, 2026,4,1,0,0,0, 2026,6,30,23,59,30/
 num_chem=ng
 ! Registry/registry.chem:3929 order (run_wesely_radm2.F90).
 p_so2=2;p_sulf=3;p_no2=4;p_no=5;p_o3=6;p_hno3=7;p_h2o2=8;p_ald=9;p_hcho=10
 p_op1=11;p_op2=12;p_paa=13;p_ora1=14;p_ora2=15;p_nh3=16;p_n2o5=17;p_no3=18
 p_pan=19;p_hc3=20;p_hc5=21;p_hc8=22;p_eth=23;p_co=24;p_ol2=25;p_olt=26
 p_oli=27;p_tol=28;p_xyl=29;p_aco3=30;p_tpan=31;p_hono=32;p_hno4=33;p_ket=34
 p_gly=35;p_mgly=36;p_dcb=37;p_onit=38;p_csl=39;p_iso=40;p_hcl=41;p_ho=42
 p_ho2=43
 call WRFU_Initialize(defaultCalKind=WRFU_CAL_GREGORIAN,rc=ierr)
 if(ierr/=WRFU_SUCCESS)error stop 'WRFU_Initialize'
 cfg%num_land_cat=25
 cfg%chem_opt=RADM2
 call dep_init(1,cfg,ng,'USGS',1,nx,1,ny,nx+1,ny+1)
 ! run_wesely_radm2.F90's met, on 25 x 6 columns.
 t=290.;p=98000.;pw=100000.;tw=290.;rho=1.;dz=50.;zlev=25.
 moist=0.;chem=.01;chem(:,:,:,p_nh3)=.03
 chem(1:nx:2,:,:,p_nh3)=.005
 zw(:,1,:)=0.;zw(:,2,:)=50.
 veg=50.;pbl=500.;rain=0.;lat=35.;lon=0.;snow=0.
 do j=1,ny
  do i=1,nx
   land(i,j)=mod(i-1,cfg%num_land_cat)+1
   skin(i,j)=273.15+temp(mod(i+j-2,9)+1)
   sw(i,j)=0.
   if(mod(j,3)==1)sw(i,j)=50.
   if(mod(j,3)==2)sw(i,j)=800.
   mol(i,j)=0.
   if(mod(i+j,3)==0)mol(i,j)=.02
   if(mod(i+j,3)==1)mol(i,j)=-.02
   fric(i,j)=.05
   if(mod(j,2)==0)fric(i,j)=1.2
   rough(i,j)=.001
   if(mod(i,2)==0)rough(i,j)=1.
   moist(i,1,j,p_qv)=.001
   if(mod(i+j,8)==0)moist(i,1,j,p_qv)=.1
   if(mod(i+j,8)==1)moist(i,1,j,p_qr)=1.e-5
   if(mod(i+j,8)==2)rain(i,j)=.1
   if(mod(i+j,8)==3)moist(i,1,j,p_qv)=.85*(3.80*exp(17.27*(290.-273.)/(290.-36.))/(.01*98000.))
   moist(i,1,j,p_qc)=1.e-4
   if(mod(i+j,5)==0)moist(i,1,j,p_qc)=0.
  enddo
 enddo
 do c=1,ncase
  isec=int(dts(c))
  frac=nint((dts(c)-real(isec))*1000.)
  call WRFU_TimeSet(start,YY=ymd(1,c),MM=ymd(2,c),DD=ymd(3,c),H=ymd(4,c), &
                    M=ymd(5,c),S=ymd(6,c),rc=ierr)
  if(ierr/=WRFU_SUCCESS)error stop 'WRFU_TimeSet'
  call WRFU_TimeSet(stop,YY=ymd(1,c)+1,MM=1,DD=1,H=0,M=0,S=0,rc=ierr)
  if(frac==0)then
   call WRFU_TimeIntervalSet(step,S=isec,rc=ierr)
  else
   call WRFU_TimeIntervalSet(step,S=isec,Sn=frac,Sd=1000,rc=ierr)
  endif
  if(ierr/=WRFU_SUCCESS)error stop 'WRFU_TimeIntervalSet'
  clock=WRFU_ClockCreate(TimeStep=step,StartTime=start,StopTime=stop,rc=ierr)
  if(ierr/=WRFU_SUCCESS)error stop 'WRFU_ClockCreate'
  gmt=real(ymd(4,c))+real(ymd(5,c))/60.+real(ymd(6,c))/3600.
  write(case_name,'(a,i2.2)')'clock/case_',c
  call oracle_open(trim(case_name))
  call oracle_put('start_ymdhms',ymd(:,c))
  call oracle_put('dt',dts(c))
  call oracle_put('first_ktau',first(c))
  call oracle_put('nstep',nstep(c))
  call oracle_put('nrow',ngas)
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
  call oracle_put('rmol',mol)
  call oracle_put('znt',rough)
  call oracle_put('raincv',rain)
  call oracle_put('ivgtyp',land)
  call oracle_put('chem_k1',chem(:,1,:,2:ng))
  do n=1,nstep(c)
   ktau=first(c)+n-1
   call WRFU_ClockGet(clock,CurrTime=curr,rc=ierr)
   if(ierr/=WRFU_SUCCESS)error stop 'WRFU_ClockGet'
   ! frame/module_domain.F:2159-2165 (domain_clock_get, currentDayOfYearReal)
   call WRFU_TimeGet(curr,dayOfYear_r8=doy,rc=ierr)
   if(ierr/=WRFU_SUCCESS)error stop 'WRFU_TimeGet'
   julian=REAL(doy)-1.0
   ! chem/chem_driver.F:349
   ijulian=ifix(julian)
   write(case_name,'(a,i2.2)')'ijulian_',n
   call oracle_put(trim(case_name),ijulian)
   write(case_name,'(a,i2.2)')'julian_',n
   call oracle_put(trim(case_name),julian)
   vel=0.;adef=-999.;acen=-999.
   ! chem/chem_driver.F:1048 (ktau > 2), :1050-1052.
   if(ktau>2)then
    call wesely_driver(1,ktau,dts(c),cfg,6,gmt,ijulian,t,moist,pw,tw,rain,p, &
     chem,rho,dz,vel,adef,acen,land,skin,sw,veg,pbl,mol,fric,rough,lat,lon, &
     zlev,zw,snow,ng,1,nx+1,1,ny+1,1,nz,1,nx,1,ny,1,nz,1,nx,1,ny,1,nz)
   endif
   write(case_name,'(a,i2.2)')'ddvel_',n
   call oracle_put(trim(case_name),vel(:,:,2:ng))
   call WRFU_ClockAdvance(clock,rc=ierr)
   if(ierr/=WRFU_SUCCESS)error stop 'WRFU_ClockAdvance'
  enddo
  call WRFU_ClockDestroy(clock,rc=ierr)
 enddo
end program
