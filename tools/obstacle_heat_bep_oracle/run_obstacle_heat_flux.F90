! WRF v4.7.1 BEP+BEM flux_wall and flux_flat (phys/module_sf_bep_bem.F,
! byte-identical in v4.8.1) on the sample inputs of cases.py, for the
! obstacle heat exchange's oracle (woof/core/kernels/obstacle_heat.cu).
! stdin: n, then per sample "kind dz z0 ua va pt ps da dt" with the eight
! REAL(4) inputs as their int32 bit patterns; kind 0 = flux_wall (ps is
! the wall potential temperature), 1 = flux_flat (ps the roof's).
! stdout: one int32 bit pattern per sample, sfw or sf (W m-2).
program run_obstacle_heat_flux
  use module_sf_bep_bem, only: flux_wall, flux_flat
  implicit none
  integer :: n, i, kind
  integer(4) :: w(8)
  real :: dz, z0, ua, va, pt, ps, da, dt, out
  real :: uva, vva, uvb, vvb, sfw, sfwin, evb
  real :: uhb, vhb, sf, lf, ehb
  read(*, *) n
  do i = 1, n
     read(*, *) kind, w
     dz = transfer(w(1), dz); z0 = transfer(w(2), z0)
     ua = transfer(w(3), ua); va = transfer(w(4), va)
     pt = transfer(w(5), pt); ps = transfer(w(6), ps)
     da = transfer(w(7), da); dt = transfer(w(8), dt)
     if (kind == 0) then
        call flux_wall(ua, va, pt, da, ps, ps, uva, vva, uvb, vvb, &
                       sfw, sfwin, evb, 0., dt, 0.4)
        out = sfw
     else
        call flux_flat(dz, z0, ua, va, pt, pt, ps, 0.01, uhb, vhb, sf, lf, &
                       ehb, da, 1.e5)
        out = sf
     end if
     write(*, '(I0)') transfer(out, 0_4)
  end do
end program run_obstacle_heat_flux
