program gate
  use ctlblk_mod
  use rnfile
  implicit none
  integer :: n, nl, c, k, kk
  real, allocatable :: t(:,:,:), q(:,:,:), pmid(:,:,:), pint(:,:,:), zint(:,:,:), lmh(:,:), prec(:,:), rr(:)
  integer, allocatable :: ptyp(:,:), pb(:,:)
  real :: psfc, a(5)
  real, allocatable :: tb(:), qb(:), pm(:), pi(:), zi(:)
  character(len=256) :: fin, fout
  call get_command_argument(1, fin); call get_command_argument(2, fout)
  open(10, file=trim(fin), status='old')
  read(10,*) n, nl
  im=n;
  lm=nl; lp1=nl+1; ista=1; iend=n; ista_2l=1; iend_2u=n; jsta=1; jend=1; jsta_2l=1; jend_2u=1
  allocate(t(n,1,nl), q(n,1,nl), pmid(n,1,nl), pint(n,1,nl+1), zint(n,1,nl+1), lmh(n,1), prec(n,1), ptyp(n,1), pb(n,1))
  allocate(store(2*n), tb(nl), qb(nl), pm(nl), pi(nl+1), zi(nl+1))
  do c=1,2*n
    read(10,*) store(c)
  end do
  do c=1,n
    read(10,*) psfc
    read(10,*) (tb(k),k=1,nl)
    read(10,*) (qb(k),k=1,nl)
    read(10,*) (pm(k),k=1,nl)
    read(10,*) (pi(k),k=1,nl+1)
    read(10,*) (zi(k),k=1,nl+1)
    do k=1,nl
      kk = nl-k+1
      t(c,1,kk)=tb(k); q(c,1,kk)=qb(k); pmid(c,1,kk)=pm(k)
    end do
    do k=1,nl+1
      kk = nl+1-k+1
      pint(c,1,kk)=pi(k); zint(c,1,kk)=zi(k)
    end do
    lmh(c,1)=nl; prec(c,1)=1.0
  end do
  ptyp=0
  call calwxt_ramer_post(t,q,pmid,pint,lmh,prec,ptyp)
  call calwxt_bourg_post(n,1,n,1,n,1,1,1,1,1,nl,nl+1,5,9.80665,0.0,t,q,pmid,pint,lmh,prec,zint,pb,0)
  open(11, file=trim(fout))
  do c=1,n
    write(11,*) ptyp(c,1), pb(c,1)
  end do
end program
