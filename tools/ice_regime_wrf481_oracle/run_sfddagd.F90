! WRF v4.8.1's unmodified SFDDAGD over the regime its own surface layer computed (test tool; run.sh).
! Input: one line per column, a case id then 8 float32 words as hex: regime znt u v theta t qv p.
! The column is horizontally uniform (5 x 5), so the interior point is one hex cell.  Output: the case id, then
! the lowest-level U and V tendencies with that regime and with regime 0, as hex.
program run_sfddagd
  use iso_c_binding
  implicit none
  interface
    subroutine native_surface(nx,ny,nz,fasdas,dx,radius,coef,tfac,guv,gt,gq,u,v,theta,temp,qv,p,z,ht,regime,znt, &
        old,new,odis_old,odis_new,wpbl,wzfac,out,sda_hfx,sda_qfx) bind(C)
      use iso_c_binding
      integer(c_int),value :: nx,ny,nz,fasdas
      real(c_float),value :: dx,radius,coef,tfac,guv,gt,gq
      real(c_float) :: u(*),v(*),theta(*),temp(*),qv(*),p(*),z(*),ht(*),regime(*),znt(*),old(*),new(*)
      real(c_float) :: odis_old(*),odis_new(*),wpbl(*),wzfac(*),out(*),sda_hfx(*),sda_qfx(*)
    end subroutine
  end interface
  integer, parameter :: m=5, nz=3
  integer :: id,ios,words(8),pass,k
  real(c_float) :: x(8),r2(m,m),old(m,m,4),f3(m,nz,m,7),wpbl(m,nz,m,4),wzfac(nz,4),out(m,nz,m,4)
  real(c_float) :: ht(m,m),znt(m,m),odis(m,m),h(m,m),q(m,m),t(4)
  character(len=512) :: a,b
  call get_command_argument(1,a); call get_command_argument(2,b)
  open(11,file=trim(a),status='old'); open(12,file=trim(b),status='replace')
  do
    read(11,'(I6,8(1X,Z8))',iostat=ios) id,words
    if(ios/=0) exit
    x=transfer(words,x)
    do pass=1,2
      r2=merge(x(1),0.,pass==1); znt=x(2); ht=10.; odis=0.; wpbl=0.; wzfac=1.; out=0.
      do k=1,nz
        f3(:,k,:,1)=x(3); f3(:,k,:,2)=x(4); f3(:,k,:,3)=x(5); f3(:,k,:,4)=x(6)
        f3(:,k,:,5)=x(7); f3(:,k,:,6)=x(8)-500.*(k-1); f3(:,k,:,7)=30.+40.*(k-1)      ! 20 m above ground
      end do
      old(:,:,1)=6.; old(:,:,2)=-3.; old(:,:,3)=x(5); old(:,:,4)=x(7)
      call native_surface(m,m,nz,0,120.,240.,0.,1.,3.e-4,0.,0.,f3(1,1,1,1),f3(1,1,1,2),f3(1,1,1,3),f3(1,1,1,4), &
        f3(1,1,1,5),f3(1,1,1,6),f3(1,1,1,7),ht,r2,znt,old,old,odis,odis,wpbl,wzfac,out,h,q)
      t(2*pass-1)=out(3,1,3,1); t(2*pass)=out(3,1,3,2)
    end do
    write(12,'(I6,4(1X,Z8.8))') id,transfer(t,words(1:4))
  end do
end program
