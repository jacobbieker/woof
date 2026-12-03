! Driver for WRF v4.8.1's MYNN and Noah WRF-Solar EPS hooks (multi_perturb = 1),
! called as the drivers call them:
!   MYNN  module_pbl_driver.F :1683-1691, :1763-1771   Add -> mynnedmf_driver -> Remove
!   Noah  module_surface_driver.F :2898-2906, :2999-3006 Add -> lsm -> Remove
! mynnedmf_driver writes theta, qv, qc, qke and qke_adv, and the LSM soil
! moisture and temperature, so those Removes run on supplied post-scheme
! values; the LSM does not write t_phy or qv_curr, so Noah's lowest-level
! Remove runs on Add's output.  MYNN runs both bl_mynn_tkeadvect branches.
!
! One tile, j = 1: i = 1..ni, mass levels k = 1..nk (kts..kte), memory
! levels 1..nk+1 (kms..kme), soil layers 1..ns.
!
! Input inputs481.bin (stream, little endian):
!   int ni, nk, ns, ncase
!   per case: real mynn(4) [qv qc t qke], noah(4) [qv t smois tslb]
!   real(ni, nk+1) perts: qvapor qcloud th tke smois tsoil
!   real(ni, nk+1) state: qv qc th t qke qke_adv
!   real(ni, nk+1) post-MYNN: qv qc th qke qke_adv
!   real(ni, ns)   state: smois tslb;  post-LSM: smois tslb
! Output eps481.out.bin, per case:
!   MYNN, tkeadvect false: after Add qv qc th qke qke_tmp; after Remove qv qc th qke
!   MYNN, tkeadvect true:  after Add qv qc th qke_adv qke_tmp; after Remove qv qc th qke qke_adv
!   Noah: after Add qv(:,1) t(:,1) smois tslb smois_tmp tslb_tmp;
!         after Remove qv(:,1) t(:,1) smois tslb
! 3-D arrays over the mass levels (ni, nk), soil over (ni, ns).
program run_eps481
  use eps_pbl_cut
  use eps_lsm_cut
  implicit none
  integer :: ni, nk, ns, ncase, c, u, v, kme
  real, allocatable :: fac(:, :)
  real, allocatable :: p_qv(:,:,:), p_qc(:,:,:), p_th(:,:,:), p_tke(:,:,:), &
      p_sm(:,:,:), p_ts(:,:,:)
  real, allocatable :: s_qv(:,:,:), s_qc(:,:,:), s_th(:,:,:), s_t(:,:,:), &
      s_qke(:,:,:), s_qka(:,:,:)
  real, allocatable :: m_qv(:,:,:), m_qc(:,:,:), m_th(:,:,:), m_qke(:,:,:), m_qka(:,:,:)
  real, allocatable :: s_sm(:,:,:), s_ts(:,:,:), l_sm(:,:,:), l_ts(:,:,:)
  real, allocatable :: qv(:,:,:), qc(:,:,:), th(:,:,:), t(:,:,:), qke(:,:,:), qka(:,:,:)
  real, allocatable :: sm(:,:,:), ts(:,:,:), qke_tmp(:,:,:), sm_tmp(:,:,:), ts_tmp(:,:,:)

  open(newunit=u, file='inputs481.bin', access='stream', form='unformatted', &
       status='old', convert='little_endian')
  open(newunit=v, file='eps481.out.bin', access='stream', form='unformatted', &
       status='replace', convert='little_endian')
  read(u) ni, nk, ns, ncase
  kme = nk + 1
  allocate(fac(8, ncase))
  read(u) fac
  allocate(p_qv(ni,kme,1), p_qc(ni,kme,1), p_th(ni,kme,1), p_tke(ni,kme,1), &
      p_sm(ni,kme,1), p_ts(ni,kme,1))
  read(u) p_qv, p_qc, p_th, p_tke, p_sm, p_ts
  allocate(s_qv(ni,kme,1), s_qc(ni,kme,1), s_th(ni,kme,1), s_t(ni,kme,1), &
      s_qke(ni,kme,1), s_qka(ni,kme,1))
  read(u) s_qv, s_qc, s_th, s_t, s_qke, s_qka
  allocate(m_qv(ni,kme,1), m_qc(ni,kme,1), m_th(ni,kme,1), m_qke(ni,kme,1), m_qka(ni,kme,1))
  read(u) m_qv, m_qc, m_th, m_qke, m_qka
  allocate(s_sm(ni,ns,1), s_ts(ni,ns,1), l_sm(ni,ns,1), l_ts(ni,ns,1))
  read(u) s_sm, s_ts, l_sm, l_ts
  close(u)
  allocate(qv(ni,kme,1), qc(ni,kme,1), th(ni,kme,1), t(ni,kme,1), qke(ni,kme,1), &
      qka(ni,kme,1), sm(ni,ns,1), ts(ni,ns,1), qke_tmp(ni,nk,1), sm_tmp(ni,ns,1), &
      ts_tmp(ni,ns,1))

  do c = 1, ncase
    ! ---- MYNN, bl_mynn_tkeadvect = .false. ----
    qv = s_qv; qc = s_qc; th = s_th; qke = s_qke; qka = s_qka
    call Add_multi_perturb_pbl_perturbations (p_qv, p_qc, p_th, p_tke, &
        fac(1,c), fac(2,c), fac(3,c), fac(4,c), th, qke, qka, qv, qc, &
        .false., qke_tmp, 1, ni, 1, 1, 1, ni, 1, 1, 1, kme, 1, nk)
    write(v) qv(:,1:nk,:), qc(:,1:nk,:), th(:,1:nk,:), qke(:,1:nk,:), qke_tmp
    qv = m_qv; qc = m_qc; th = m_th; qke = m_qke; qka = m_qka
    call Remove_multi_perturb_pbl_perturbations (p_qv, p_qc, p_th, p_tke, &
        fac(1,c), fac(2,c), fac(3,c), fac(4,c), th, qke, qka, qv, qc, &
        .false., qke_tmp, 1, ni, 1, 1, 1, ni, 1, 1, 1, kme, 1, nk)
    write(v) qv(:,1:nk,:), qc(:,1:nk,:), th(:,1:nk,:), qke(:,1:nk,:)

    ! ---- MYNN, bl_mynn_tkeadvect = .true. ----
    qv = s_qv; qc = s_qc; th = s_th; qke = s_qke; qka = s_qka
    call Add_multi_perturb_pbl_perturbations (p_qv, p_qc, p_th, p_tke, &
        fac(1,c), fac(2,c), fac(3,c), fac(4,c), th, qke, qka, qv, qc, &
        .true., qke_tmp, 1, ni, 1, 1, 1, ni, 1, 1, 1, kme, 1, nk)
    write(v) qv(:,1:nk,:), qc(:,1:nk,:), th(:,1:nk,:), qka(:,1:nk,:), qke_tmp
    qv = m_qv; qc = m_qc; th = m_th; qke = m_qke; qka = m_qka
    call Remove_multi_perturb_pbl_perturbations (p_qv, p_qc, p_th, p_tke, &
        fac(1,c), fac(2,c), fac(3,c), fac(4,c), th, qke, qka, qv, qc, &
        .true., qke_tmp, 1, ni, 1, 1, 1, ni, 1, 1, 1, kme, 1, nk)
    write(v) qv(:,1:nk,:), qc(:,1:nk,:), th(:,1:nk,:), qke(:,1:nk,:), qka(:,1:nk,:)

    ! ---- Noah ----
    qv = s_qv; t = s_t; sm = s_sm; ts = s_ts
    call Add_multi_perturb_lsm_perturbations (p_qv, p_th, p_sm, p_ts, &
        fac(5,c), fac(6,c), fac(7,c), fac(8,c), t, qv, ts, sm, ts_tmp, sm_tmp, &
        ns, 1, ni, 1, 1, 1, ni, 1, 1, 1, kme, 1, nk)
    write(v) qv(:,1,:), t(:,1,:), sm, ts, sm_tmp, ts_tmp
    sm = l_sm; ts = l_ts
    call Remove_multi_perturb_lsm_perturbations (p_qv, p_th, p_sm, p_ts, &
        fac(5,c), fac(6,c), fac(7,c), fac(8,c), t, qv, ts, sm, ts_tmp, sm_tmp, &
        ns, 1, ni, 1, 1, 1, ni, 1, 1, 1, kme, 1, nk)
    write(v) qv(:,1,:), t(:,1,:), sm, ts
  end do
  close(v)
end program run_eps481
