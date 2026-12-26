# WRF v4.8.1 Wesely dry deposition through WRF's clock
GNU Fortran (Ubuntu 15.2.0-16ubuntu1) 15.2.0
ldd (Ubuntu GLIBC 2.43-2ubuntu2.4) 2.43
Flags: -O0 -fno-fast-math -cpp -ffree-form -ffree-line-length-none -fallow-argument-mismatch -Dwrfmodel -DEM_CORE=1 -DNMM_CORE=0 -DRWORDSIZE=4 -DIWORDSIZE=4 -DDWORDSIZE=8 -DLWORDSIZE=4
Command: nice -n 15 bash /harness/build_clock.sh /wrf /build/clock
063b72f585f6b48b7e487408431a0d2c80cf2109b4bed2c5efde7d01f1aeb811  chem/module_dep_simple.F
5b80377fecdc18a5f0ad38d3b6c15cfc86ad5d76701adbbbb08a08698d0f7062  share/module_model_constants.F
2ed7dc6e90e0fe442ffee84512b4998d31c8ec3400d3a7ab6078404065f784a6  frame/module_wrf_error.F
65b3b660a5e392a9eb74cb78213cee676feef34095ceca10493f52ba03ffded2  external/esmf_time_f90/ESMF_Base.F90
76d3de3ad982372470218d5e4c9424f892b312ea51cfbbe0b87d32c7a38645a7  external/esmf_time_f90/ESMF_BaseTime.F90
1fdee95189b2e7990dc7918659002861c05df73f0e68c9bd86450b9488be50eb  external/esmf_time_f90/ESMF_Fraction.F90
1d8bbd64343280314aed6de845218b04562a897e7d6973c1a00a3b776879bf79  external/esmf_time_f90/ESMF_Calendar.F90
4da849ab4fe365b245cd37f01460eacf2b3124785acb228d981ad9081afc327a  external/esmf_time_f90/ESMF_TimeInterval.F90
e0ebb40b5c61995306b8ff5f1982e39a041ea78ec1bd1fd29c619ff232e895cf  external/esmf_time_f90/ESMF_Stubs.F90
a118e70d66f269d7d2e79225c12fc0e794ab06e1cfb94f5b46658737e6052224  external/esmf_time_f90/ESMF_Time.F90
cbf8b8ccbfab56b6f9abfe3682db57b1234537428118a4d96932af39dce2099d  external/esmf_time_f90/ESMF_Alarm.F90
7981355af1585f3f44b0abde02cbf7b52bf2206e1ea78bba1678a8dc4082d1fe  external/esmf_time_f90/ESMF_Clock.F90
b220e9ea3373c107da0f0d11478d971813e9e06eb0df753c4d124ebe3f2e23b1  external/esmf_time_f90/ESMF_AlarmClock.F90
c67e2be3ac837f07e8d63b644c52392e810b1396736a8ccc095bc31e51aa31f7  external/esmf_time_f90/Meat.F90
2024466917cb1ad6493aab08fed23e0a55568dac852c4c313c942143abb79ea6  external/esmf_time_f90/ESMF_Mod.F90
92055c5224b7d4d2b6b3a8f8573c92634fec371f51ce5c13739d5c16cde85e0f  external/esmf_time_f90/module_symbols_util.F90
3df6b4895cb97a75df76fce49fb830fa1dd01b0a55b4271128b41a15b069361c  external/esmf_time_f90/module_utility.F90
ec171058739f6af479b25d9859fb9500be27e8b5deca762a8d8e59be885063e3  external/esmf_time_f90/ESMF_Macros.inc
8525fe3b78018f53badbfe7ad4411fc6a4f2400950e403fa911ce21429e2e955  external/esmf_time_f90/ESMF_TimeMgr.inc
0f8b82c888cf1d145c76ec34efffccdbf2a0c539c744fdcd01ea5caba89ca489  inc/streams.h
No NETCDF; non-MOZART path only. No GPU used.
Scalar objects have no _ZGV symbol. Positive control:
                 U _ZGVbN4v_expf
                 U expf
