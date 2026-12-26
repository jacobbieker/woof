! WOOF-OPTIN: wrfchem_pnnl
! The 14 compositions of oracle/mosaic/run_mosaic.F90 (ug/m3 per section; gases in ppb: H2SO4 HNO3 HCl NH3 N2O5).
    select case (icomp)
    case (1)  ! acidic sulfate, little ammonia
      ugm3(1, :) = (/ 0.05, 0.8, 2.5, 0.3 /); ugm3(4, :) = (/ 0.005, 0.08, 0.2, 0.02 /)
      gas = (/ 0.0005, 0.3, 0.0, 0.1, 0.02 /)
    case (2)  ! ammonium sulfate with ammonia and nitric acid in excess: ammonium nitrate
      ugm3(1, :) = (/ 0.05, 1.0, 3.0, 0.4 /); ugm3(4, :) = (/ 0.019, 0.375, 1.125, 0.15 /)
      gas = (/ 0.0002, 3.0, 0.0, 8.0, 0.1 /)
    case (3)  ! fresh sea salt and nitric acid: chloride displacement
      ugm3(5, :) = (/ 0.0, 0.2, 3.0, 6.0 /); ugm3(3, :) = (/ 0.0, 0.31, 4.6, 9.2 /)
      ugm3(1, :) = (/ 0.0, 0.05, 0.5, 0.9 /)
      gas = (/ 0.0001, 2.0, 0.3, 0.5, 0.05 /)
    case (4)  ! dust with sulfate and nitrate
      ugm3(6, :) = (/ 0.0, 0.5, 8.0, 30.0 /); ugm3(1, :) = (/ 0.02, 0.4, 0.8, 0.5 /)
      ugm3(2, :) = (/ 0.0, 0.05, 0.4, 0.6 /); ugm3(4, :) = (/ 0.007, 0.15, 0.3, 0.2 /)
      gas = (/ 0.0003, 1.0, 0.0, 2.0, 0.0 /)
    case (5)  ! organic and black carbon dominated
      ugm3(7, :) = (/ 0.3, 4.0, 3.0, 0.2 /); ugm3(8, :) = (/ 0.1, 0.8, 0.3, 0.02 /)
      ugm3(1, :) = (/ 0.02, 0.3, 0.4, 0.05 /); ugm3(4, :) = (/ 0.0075, 0.11, 0.15, 0.02 /)
      gas = (/ 0.0001, 0.5, 0.05, 1.5, 0.01 /)
    case (6)  ! mixed polluted: every species, ammonium chloride possible
      ugm3(1, :) = (/ 0.1, 2.0, 4.0, 0.5 /); ugm3(2, :) = (/ 0.02, 0.8, 1.5, 0.4 /)
      ugm3(3, :) = (/ 0.0, 0.1, 0.6, 0.8 /); ugm3(4, :) = (/ 0.04, 0.9, 1.6, 0.3 /)
      ugm3(5, :) = (/ 0.0, 0.05, 0.4, 0.6 /); ugm3(6, :) = (/ 0.01, 0.2, 1.0, 2.0 /)
      ugm3(7, :) = (/ 0.2, 2.0, 1.5, 0.2 /); ugm3(8, :) = (/ 0.05, 0.4, 0.2, 0.02 /)
      gas = (/ 0.001, 4.0, 0.8, 6.0, 0.2 /)
    case (7)  ! nearly clean: two empty sections, traces elsewhere
      ugm3(1, 2) = 1.e-6; ugm3(4, 2) = 3.e-7; ugm3(1, 3) = 0.01; ugm3(7, 3) = 0.005
      gas = (/ 0.00001, 0.01, 0.0, 0.02, 0.0 /)
    case (8)  ! no aerosol at all; gases only
      gas = (/ 0.0002, 1.0, 0.1, 1.0, 0.05 /)
    case (9)  ! sea salt with no ammonia anywhere: the wet flux without NH3
      ugm3(5, :) = (/ 0.01, 0.3, 2.0, 5.0 /); ugm3(3, :) = (/ 0.0154, 0.46, 3.0, 7.6 /)
      ugm3(1, :) = (/ 0.0, 0.02, 0.2, 0.5 /); ugm3(2, :) = (/ 0.0, 0.01, 0.3, 0.4 /)
      gas = (/ 0.0001, 1.5, 0.4, 0.0, 0.0 /)
    case (10) ! ammonium nitrate and chloride rich, little sulfate: solid NH4NO3 / NH4Cl in the cold
      ugm3(1, :) = (/ 0.01, 0.1, 0.2, 0.02 /); ugm3(2, :) = (/ 0.05, 2.0, 4.0, 0.3 /)
      ugm3(3, :) = (/ 0.01, 0.4, 0.8, 0.1 /); ugm3(4, :) = (/ 0.027, 0.85, 1.7, 0.13 /)
      gas = (/ 0.00005, 0.5, 0.2, 3.0, 0.02 /)
    case (11) ! sodium sulfate and bisulfate (sulfate-rich sea salt), no ammonia
      ugm3(1, :) = (/ 0.02, 1.0, 2.0, 1.0 /); ugm3(5, :) = (/ 0.006, 0.35, 0.7, 0.4 /)
      gas = (/ 0.0002, 0.2, 0.05, 0.0, 0.0 /)
    case (12) ! aged sea salt and ammonium with high nitric and hydrochloric acid
      ugm3(5, :) = (/ 0.0, 0.1, 1.0, 2.0 /); ugm3(3, :) = (/ 0.0, 0.05, 0.6, 1.5 /)
      ugm3(2, :) = (/ 0.0, 0.2, 1.5, 2.0 /); ugm3(1, :) = (/ 0.05, 0.6, 0.8, 0.5 /)
      ugm3(4, :) = (/ 0.02, 0.3, 0.5, 0.2 /); ugm3(6, :) = (/ 0.0, 0.1, 0.5, 1.0 /)
      gas = (/ 0.0003, 6.0, 2.0, 0.5, 0.3 /)
    case (13) ! ammonium chloride with a little sulfate: solid NH4Cl in a partly wet particle
      ugm3(3, :) = (/ 0.02, 0.6, 1.5, 0.2 /); ugm3(4, :) = (/ 0.012, 0.32, 0.8, 0.11 /)
      ugm3(1, :) = (/ 0.005, 0.05, 0.1, 0.01 /)
      gas = (/ 0.00005, 0.1, 0.5, 1.0, 0.0 /)
    case (14) ! ammonium nitrate with sea salt: solid NH4NO3 beside NaCl
      ugm3(2, :) = (/ 0.03, 1.5, 3.0, 0.2 /); ugm3(4, :) = (/ 0.009, 0.45, 0.9, 0.06 /)
      ugm3(5, :) = (/ 0.0, 0.1, 0.5, 1.0 /); ugm3(3, :) = (/ 0.0, 0.15, 0.77, 1.54 /)
      gas = (/ 0.00005, 0.8, 0.1, 2.0, 0.0 /)
    end select
