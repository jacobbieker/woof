! Dump of the RRTMG-IFS tables ecRad 1.8.0's gas optics read at run time, after ecRad's own setup
! (SURRTAB, SURRTPK, SURRTRF, RRTM_INIT_140GP, SRTM_INIT, as radiation_ifs_rrtm's setup_gas_optics
! calls them).  Links ecRad's libraries (tools/ecrad_oracle/build.sh); no ecRad source is copied.
! Writes <out>: for each array, a record "name" (64 bytes), kind (1 real, 2 integer), rank, shape(3)
! (Fortran order, 1 where unused), lower bounds(3), then the values (binary64 or int32, Fortran order).
module dump_util
  use parkind1, only : jprb, jpim
  implicit none
  integer :: iu
  interface put
    module procedure put_r0, put_r1, put_r2, put_r3, put_i0, put_i1
  end interface
contains
  subroutine head(name, kind, rank, shp, lb)
    character(*), intent(in) :: name
    integer, intent(in) :: kind, rank, shp(3), lb(3)
    character(len=64) :: n
    n = name
    write(iu) n, int(kind,4), int(rank,4), int(shp,4), int(lb,4)
  end subroutine
  subroutine put_r0(name, a)
    character(*), intent(in) :: name
    real(jprb), intent(in) :: a
    call head(name, 1, 0, [1,1,1], [1,1,1]); write(iu) real(a, 8)
  end subroutine
  subroutine put_r1(name, a)
    character(*), intent(in) :: name
    real(jprb), intent(in) :: a(:)
    call head(name, 1, 1, [size(a,1),1,1], [1,1,1]); write(iu) real(a, 8)
  end subroutine
  subroutine put_r2(name, a)
    character(*), intent(in) :: name
    real(jprb), intent(in) :: a(:,:)
    call head(name, 1, 2, [size(a,1),size(a,2),1], [1,1,1]); write(iu) real(a, 8)
  end subroutine
  subroutine put_r3(name, a)
    character(*), intent(in) :: name
    real(jprb), intent(in) :: a(:,:,:)
    call head(name, 1, 3, [size(a,1),size(a,2),size(a,3)], [1,1,1]); write(iu) real(a, 8)
  end subroutine
  subroutine put_i0(name, a)
    character(*), intent(in) :: name
    integer(jpim), intent(in) :: a
    call head(name, 2, 0, [1,1,1], [1,1,1]); write(iu) int(a, 4)
  end subroutine
  subroutine put_i1(name, a)
    character(*), intent(in) :: name
    integer(jpim), intent(in) :: a(:)
    call head(name, 2, 1, [size(a,1),1,1], [1,1,1]); write(iu) int(a, 4)
  end subroutine
end module dump_util

program dump_rrtm_tables
  use dump_util
  implicit none
  character(len=512) :: datadir, outfile
#include "surrtab.intfb.h"
#include "surrtpk.intfb.h"
#include "surrtrf.intfb.h"
#include "rrtm_init_140gp.intfb.h"
#include "srtm_init.intfb.h"
  call get_command_argument(1, datadir)
  call get_command_argument(2, outfile)
  call SURRTAB
  call SURRTPK
  call SURRTRF
  call RRTM_INIT_140GP(trim(datadir))
  call SRTM_INIT(trim(datadir))
  open(newunit=iu, file=trim(outfile), access='stream', form='unformatted', status='replace')

  call d_yoerrta1()
  call d_yoerrta2()
  call d_yoerrta3()
  call d_yoerrta4()
  call d_yoerrta5()
  call d_yoerrta6()
  call d_yoerrta7()
  call d_yoerrta8()
  call d_yoerrta9()
  call d_yoerrta10()
  call d_yoerrta11()
  call d_yoerrta12()
  call d_yoerrta13()
  call d_yoerrta14()
  call d_yoerrta15()
  call d_yoerrta16()
  call d_yoerrtrf()
  call d_yoerrtwn()
  call d_yoesrta16()
  call d_yoesrta17()
  call d_yoesrta18()
  call d_yoesrta19()
  call d_yoesrta20()
  call d_yoesrta21()
  call d_yoesrta22()
  call d_yoesrta23()
  call d_yoesrta24()
  call d_yoesrta25()
  call d_yoesrta26()
  call d_yoesrta27()
  call d_yoesrta28()
  call d_yoesrta29()
  call d_yoesrtwn()
  close(iu)
contains
  subroutine d_yoerrta1()
    use yoerrta1, only : absa, absb, forref, fracrefa, fracrefb, ka_mn2, kb_mn2, selfref
    call put('YOERRTA1%ABSA', absa)
    call put('YOERRTA1%ABSB', absb)
    call put('YOERRTA1%FORREF', forref)
    call put('YOERRTA1%FRACREFA', fracrefa)
    call put('YOERRTA1%FRACREFB', fracrefb)
    call put('YOERRTA1%KA_MN2', ka_mn2)
    call put('YOERRTA1%KB_MN2', kb_mn2)
    call put('YOERRTA1%SELFREF', selfref)
  end subroutine d_yoerrta1
  subroutine d_yoerrta2()
    use yoerrta2, only : absa, absb, forref, fracrefa, fracrefb, selfref
    call put('YOERRTA2%ABSA', absa)
    call put('YOERRTA2%ABSB', absb)
    call put('YOERRTA2%FORREF', forref)
    call put('YOERRTA2%FRACREFA', fracrefa)
    call put('YOERRTA2%FRACREFB', fracrefb)
    call put('YOERRTA2%SELFREF', selfref)
  end subroutine d_yoerrta2
  subroutine d_yoerrta3()
    use yoerrta3, only : absa, absb, forref, fracrefa, fracrefb, ka_mn2o, kb_mn2o, selfref
    call put('YOERRTA3%ABSA', absa)
    call put('YOERRTA3%ABSB', absb)
    call put('YOERRTA3%FORREF', forref)
    call put('YOERRTA3%FRACREFA', fracrefa)
    call put('YOERRTA3%FRACREFB', fracrefb)
    call put('YOERRTA3%KA_MN2O', ka_mn2o)
    call put('YOERRTA3%KB_MN2O', kb_mn2o)
    call put('YOERRTA3%SELFREF', selfref)
  end subroutine d_yoerrta3
  subroutine d_yoerrta4()
    use yoerrta4, only : absa, absb, forref, fracrefa, fracrefb, selfref
    call put('YOERRTA4%ABSA', absa)
    call put('YOERRTA4%ABSB', absb)
    call put('YOERRTA4%FORREF', forref)
    call put('YOERRTA4%FRACREFA', fracrefa)
    call put('YOERRTA4%FRACREFB', fracrefb)
    call put('YOERRTA4%SELFREF', selfref)
  end subroutine d_yoerrta4
  subroutine d_yoerrta5()
    use yoerrta5, only : absa, absb, ccl4, forref, fracrefa, fracrefb, ka_mo3, selfref
    call put('YOERRTA5%ABSA', absa)
    call put('YOERRTA5%ABSB', absb)
    call put('YOERRTA5%CCL4', ccl4)
    call put('YOERRTA5%FORREF', forref)
    call put('YOERRTA5%FRACREFA', fracrefa)
    call put('YOERRTA5%FRACREFB', fracrefb)
    call put('YOERRTA5%KA_MO3', ka_mo3)
    call put('YOERRTA5%SELFREF', selfref)
  end subroutine d_yoerrta5
  subroutine d_yoerrta6()
    use yoerrta6, only : absa, cfc11adj, cfc12, forref, fracrefa, ka_mco2, selfref
    call put('YOERRTA6%ABSA', absa)
    call put('YOERRTA6%CFC11ADJ', cfc11adj)
    call put('YOERRTA6%CFC12', cfc12)
    call put('YOERRTA6%FORREF', forref)
    call put('YOERRTA6%FRACREFA', fracrefa)
    call put('YOERRTA6%KA_MCO2', ka_mco2)
    call put('YOERRTA6%SELFREF', selfref)
  end subroutine d_yoerrta6
  subroutine d_yoerrta7()
    use yoerrta7, only : absa, absb, forref, fracrefa, fracrefb, ka_mco2, kb_mco2, selfref
    call put('YOERRTA7%ABSA', absa)
    call put('YOERRTA7%ABSB', absb)
    call put('YOERRTA7%FORREF', forref)
    call put('YOERRTA7%FRACREFA', fracrefa)
    call put('YOERRTA7%FRACREFB', fracrefb)
    call put('YOERRTA7%KA_MCO2', ka_mco2)
    call put('YOERRTA7%KB_MCO2', kb_mco2)
    call put('YOERRTA7%SELFREF', selfref)
  end subroutine d_yoerrta7
  subroutine d_yoerrta8()
    use yoerrta8, only : absa, absb, cfc12, cfc22adj, forref, fracrefa, fracrefb, ka_mco2, ka_mn2o, ka_mo3, kb_mco2, kb_mn2o, selfref
    call put('YOERRTA8%ABSA', absa)
    call put('YOERRTA8%ABSB', absb)
    call put('YOERRTA8%CFC12', cfc12)
    call put('YOERRTA8%CFC22ADJ', cfc22adj)
    call put('YOERRTA8%FORREF', forref)
    call put('YOERRTA8%FRACREFA', fracrefa)
    call put('YOERRTA8%FRACREFB', fracrefb)
    call put('YOERRTA8%KA_MCO2', ka_mco2)
    call put('YOERRTA8%KA_MN2O', ka_mn2o)
    call put('YOERRTA8%KA_MO3', ka_mo3)
    call put('YOERRTA8%KB_MCO2', kb_mco2)
    call put('YOERRTA8%KB_MN2O', kb_mn2o)
    call put('YOERRTA8%SELFREF', selfref)
  end subroutine d_yoerrta8
  subroutine d_yoerrta9()
    use yoerrta9, only : absa, absb, forref, fracrefa, fracrefb, ka_mn2o, kb_mn2o, selfref
    call put('YOERRTA9%ABSA', absa)
    call put('YOERRTA9%ABSB', absb)
    call put('YOERRTA9%FORREF', forref)
    call put('YOERRTA9%FRACREFA', fracrefa)
    call put('YOERRTA9%FRACREFB', fracrefb)
    call put('YOERRTA9%KA_MN2O', ka_mn2o)
    call put('YOERRTA9%KB_MN2O', kb_mn2o)
    call put('YOERRTA9%SELFREF', selfref)
  end subroutine d_yoerrta9
  subroutine d_yoerrta10()
    use yoerrta10, only : absa, absb, forref, fracrefa, fracrefb, selfref
    call put('YOERRTA10%ABSA', absa)
    call put('YOERRTA10%ABSB', absb)
    call put('YOERRTA10%FORREF', forref)
    call put('YOERRTA10%FRACREFA', fracrefa)
    call put('YOERRTA10%FRACREFB', fracrefb)
    call put('YOERRTA10%SELFREF', selfref)
  end subroutine d_yoerrta10
  subroutine d_yoerrta11()
    use yoerrta11, only : absa, absb, forref, fracrefa, fracrefb, ka_mo2, kb_mo2, selfref
    call put('YOERRTA11%ABSA', absa)
    call put('YOERRTA11%ABSB', absb)
    call put('YOERRTA11%FORREF', forref)
    call put('YOERRTA11%FRACREFA', fracrefa)
    call put('YOERRTA11%FRACREFB', fracrefb)
    call put('YOERRTA11%KA_MO2', ka_mo2)
    call put('YOERRTA11%KB_MO2', kb_mo2)
    call put('YOERRTA11%SELFREF', selfref)
  end subroutine d_yoerrta11
  subroutine d_yoerrta12()
    use yoerrta12, only : absa, forref, fracrefa, selfref
    call put('YOERRTA12%ABSA', absa)
    call put('YOERRTA12%FORREF', forref)
    call put('YOERRTA12%FRACREFA', fracrefa)
    call put('YOERRTA12%SELFREF', selfref)
  end subroutine d_yoerrta12
  subroutine d_yoerrta13()
    use yoerrta13, only : absa, forref, fracrefa, fracrefb, ka_mco, ka_mco2, kb_mo3, selfref
    call put('YOERRTA13%ABSA', absa)
    call put('YOERRTA13%FORREF', forref)
    call put('YOERRTA13%FRACREFA', fracrefa)
    call put('YOERRTA13%FRACREFB', fracrefb)
    call put('YOERRTA13%KA_MCO', ka_mco)
    call put('YOERRTA13%KA_MCO2', ka_mco2)
    call put('YOERRTA13%KB_MO3', kb_mo3)
    call put('YOERRTA13%SELFREF', selfref)
  end subroutine d_yoerrta13
  subroutine d_yoerrta14()
    use yoerrta14, only : absa, absb, forref, fracrefa, fracrefb, selfref
    call put('YOERRTA14%ABSA', absa)
    call put('YOERRTA14%ABSB', absb)
    call put('YOERRTA14%FORREF', forref)
    call put('YOERRTA14%FRACREFA', fracrefa)
    call put('YOERRTA14%FRACREFB', fracrefb)
    call put('YOERRTA14%SELFREF', selfref)
  end subroutine d_yoerrta14
  subroutine d_yoerrta15()
    use yoerrta15, only : absa, forref, fracrefa, ka_mn2, selfref
    call put('YOERRTA15%ABSA', absa)
    call put('YOERRTA15%FORREF', forref)
    call put('YOERRTA15%FRACREFA', fracrefa)
    call put('YOERRTA15%KA_MN2', ka_mn2)
    call put('YOERRTA15%SELFREF', selfref)
  end subroutine d_yoerrta15
  subroutine d_yoerrta16()
    use yoerrta16, only : absa, absb, forref, fracrefa, fracrefb, selfref
    call put('YOERRTA16%ABSA', absa)
    call put('YOERRTA16%ABSB', absb)
    call put('YOERRTA16%FORREF', forref)
    call put('YOERRTA16%FRACREFA', fracrefa)
    call put('YOERRTA16%FRACREFB', fracrefb)
    call put('YOERRTA16%SELFREF', selfref)
  end subroutine d_yoerrta16
  subroutine d_yoerrtrf()
    use yoerrtrf, only : chi_mls, preflog, tref
    call put('YOERRTRF%CHI_MLS', chi_mls)
    call put('YOERRTRF%PREFLOG', preflog)
    call put('YOERRTRF%TREF', tref)
  end subroutine d_yoerrtrf
  subroutine d_yoerrtwn()
    use yoerrtwn, only : nspa, nspb, totplnk, delwave
    call put('YOERRTWN%NSPA', nspa)
    call put('YOERRTWN%NSPB', nspb)
    call put('YOERRTWN%TOTPLNK', totplnk)
    call put('YOERRTWN%DELWAVE', delwave)
  end subroutine d_yoerrtwn
  subroutine d_yoesrta16()
    use yoesrta16, only : absa, absb, forrefc, layreffr, rayl, selfrefc, sfluxrefc, strrat1
    call put('YOESRTA16%ABSA', absa)
    call put('YOESRTA16%ABSB', absb)
    call put('YOESRTA16%FORREFC', forrefc)
    call put('YOESRTA16%LAYREFFR', layreffr)
    call put('YOESRTA16%RAYL', rayl)
    call put('YOESRTA16%SELFREFC', selfrefc)
    call put('YOESRTA16%SFLUXREFC', sfluxrefc)
    call put('YOESRTA16%STRRAT1', strrat1)
  end subroutine d_yoesrta16
  subroutine d_yoesrta17()
    use yoesrta17, only : absa, absb, forrefc, layreffr, rayl, selfrefc, sfluxrefc, strrat
    call put('YOESRTA17%ABSA', absa)
    call put('YOESRTA17%ABSB', absb)
    call put('YOESRTA17%FORREFC', forrefc)
    call put('YOESRTA17%LAYREFFR', layreffr)
    call put('YOESRTA17%RAYL', rayl)
    call put('YOESRTA17%SELFREFC', selfrefc)
    call put('YOESRTA17%SFLUXREFC', sfluxrefc)
    call put('YOESRTA17%STRRAT', strrat)
  end subroutine d_yoesrta17
  subroutine d_yoesrta18()
    use yoesrta18, only : absa, absb, forrefc, layreffr, rayl, selfrefc, sfluxrefc, strrat
    call put('YOESRTA18%ABSA', absa)
    call put('YOESRTA18%ABSB', absb)
    call put('YOESRTA18%FORREFC', forrefc)
    call put('YOESRTA18%LAYREFFR', layreffr)
    call put('YOESRTA18%RAYL', rayl)
    call put('YOESRTA18%SELFREFC', selfrefc)
    call put('YOESRTA18%SFLUXREFC', sfluxrefc)
    call put('YOESRTA18%STRRAT', strrat)
  end subroutine d_yoesrta18
  subroutine d_yoesrta19()
    use yoesrta19, only : absa, absb, forrefc, layreffr, rayl, selfrefc, sfluxrefc, strrat
    call put('YOESRTA19%ABSA', absa)
    call put('YOESRTA19%ABSB', absb)
    call put('YOESRTA19%FORREFC', forrefc)
    call put('YOESRTA19%LAYREFFR', layreffr)
    call put('YOESRTA19%RAYL', rayl)
    call put('YOESRTA19%SELFREFC', selfrefc)
    call put('YOESRTA19%SFLUXREFC', sfluxrefc)
    call put('YOESRTA19%STRRAT', strrat)
  end subroutine d_yoesrta19
  subroutine d_yoesrta20()
    use yoesrta20, only : absa, absb, absch4c, forrefc, layreffr, rayl, selfrefc, sfluxrefc
    call put('YOESRTA20%ABSA', absa)
    call put('YOESRTA20%ABSB', absb)
    call put('YOESRTA20%ABSCH4C', absch4c)
    call put('YOESRTA20%FORREFC', forrefc)
    call put('YOESRTA20%LAYREFFR', layreffr)
    call put('YOESRTA20%RAYL', rayl)
    call put('YOESRTA20%SELFREFC', selfrefc)
    call put('YOESRTA20%SFLUXREFC', sfluxrefc)
  end subroutine d_yoesrta20
  subroutine d_yoesrta21()
    use yoesrta21, only : absa, absb, forrefc, layreffr, rayl, selfrefc, sfluxrefc, strrat
    call put('YOESRTA21%ABSA', absa)
    call put('YOESRTA21%ABSB', absb)
    call put('YOESRTA21%FORREFC', forrefc)
    call put('YOESRTA21%LAYREFFR', layreffr)
    call put('YOESRTA21%RAYL', rayl)
    call put('YOESRTA21%SELFREFC', selfrefc)
    call put('YOESRTA21%SFLUXREFC', sfluxrefc)
    call put('YOESRTA21%STRRAT', strrat)
  end subroutine d_yoesrta21
  subroutine d_yoesrta22()
    use yoesrta22, only : absa, absb, forrefc, layreffr, rayl, selfrefc, sfluxrefc, strrat
    call put('YOESRTA22%ABSA', absa)
    call put('YOESRTA22%ABSB', absb)
    call put('YOESRTA22%FORREFC', forrefc)
    call put('YOESRTA22%LAYREFFR', layreffr)
    call put('YOESRTA22%RAYL', rayl)
    call put('YOESRTA22%SELFREFC', selfrefc)
    call put('YOESRTA22%SFLUXREFC', sfluxrefc)
    call put('YOESRTA22%STRRAT', strrat)
  end subroutine d_yoesrta22
  subroutine d_yoesrta23()
    use yoesrta23, only : absa, forrefc, givfac, layreffr, raylc, selfrefc, sfluxrefc
    call put('YOESRTA23%ABSA', absa)
    call put('YOESRTA23%FORREFC', forrefc)
    call put('YOESRTA23%GIVFAC', givfac)
    call put('YOESRTA23%LAYREFFR', layreffr)
    call put('YOESRTA23%RAYLC', raylc)
    call put('YOESRTA23%SELFREFC', selfrefc)
    call put('YOESRTA23%SFLUXREFC', sfluxrefc)
  end subroutine d_yoesrta23
  subroutine d_yoesrta24()
    use yoesrta24, only : absa, absb, abso3ac, abso3bc, forrefc, layreffr, raylac, raylbc, selfrefc, sfluxrefc, strrat
    call put('YOESRTA24%ABSA', absa)
    call put('YOESRTA24%ABSB', absb)
    call put('YOESRTA24%ABSO3AC', abso3ac)
    call put('YOESRTA24%ABSO3BC', abso3bc)
    call put('YOESRTA24%FORREFC', forrefc)
    call put('YOESRTA24%LAYREFFR', layreffr)
    call put('YOESRTA24%RAYLAC', raylac)
    call put('YOESRTA24%RAYLBC', raylbc)
    call put('YOESRTA24%SELFREFC', selfrefc)
    call put('YOESRTA24%SFLUXREFC', sfluxrefc)
    call put('YOESRTA24%STRRAT', strrat)
  end subroutine d_yoesrta24
  subroutine d_yoesrta25()
    use yoesrta25, only : absa, abso3ac, abso3bc, layreffr, raylc, sfluxrefc
    call put('YOESRTA25%ABSA', absa)
    call put('YOESRTA25%ABSO3AC', abso3ac)
    call put('YOESRTA25%ABSO3BC', abso3bc)
    call put('YOESRTA25%LAYREFFR', layreffr)
    call put('YOESRTA25%RAYLC', raylc)
    call put('YOESRTA25%SFLUXREFC', sfluxrefc)
  end subroutine d_yoesrta25
  subroutine d_yoesrta26()
    use yoesrta26, only : raylc, sfluxrefc
    call put('YOESRTA26%RAYLC', raylc)
    call put('YOESRTA26%SFLUXREFC', sfluxrefc)
  end subroutine d_yoesrta26
  subroutine d_yoesrta27()
    use yoesrta27, only : absa, absb, layreffr, raylc, scalekur, sfluxrefc
    call put('YOESRTA27%ABSA', absa)
    call put('YOESRTA27%ABSB', absb)
    call put('YOESRTA27%LAYREFFR', layreffr)
    call put('YOESRTA27%RAYLC', raylc)
    call put('YOESRTA27%SCALEKUR', scalekur)
    call put('YOESRTA27%SFLUXREFC', sfluxrefc)
  end subroutine d_yoesrta27
  subroutine d_yoesrta28()
    use yoesrta28, only : absa, absb, layreffr, rayl, sfluxrefc, strrat
    call put('YOESRTA28%ABSA', absa)
    call put('YOESRTA28%ABSB', absb)
    call put('YOESRTA28%LAYREFFR', layreffr)
    call put('YOESRTA28%RAYL', rayl)
    call put('YOESRTA28%SFLUXREFC', sfluxrefc)
    call put('YOESRTA28%STRRAT', strrat)
  end subroutine d_yoesrta28
  subroutine d_yoesrta29()
    use yoesrta29, only : absa, absb, absco2c, absh2oc, forrefc, layreffr, rayl, selfrefc, sfluxrefc
    call put('YOESRTA29%ABSA', absa)
    call put('YOESRTA29%ABSB', absb)
    call put('YOESRTA29%ABSCO2C', absco2c)
    call put('YOESRTA29%ABSH2OC', absh2oc)
    call put('YOESRTA29%FORREFC', forrefc)
    call put('YOESRTA29%LAYREFFR', layreffr)
    call put('YOESRTA29%RAYL', rayl)
    call put('YOESRTA29%SELFREFC', selfrefc)
    call put('YOESRTA29%SFLUXREFC', sfluxrefc)
  end subroutine d_yoesrta29
  subroutine d_yoesrtwn()
    use yoesrtwn, only : ngc, nspa, nspb, preflog, tref
    call put('YOESRTWN%NGC', ngc)
    call put('YOESRTWN%NSPA', nspa)
    call put('YOESRTWN%NSPB', nspb)
    call put('YOESRTWN%PREFLOG', preflog)
    call put('YOESRTWN%TREF', tref)
  end subroutine d_yoesrtwn
end program dump_rrtm_tables
