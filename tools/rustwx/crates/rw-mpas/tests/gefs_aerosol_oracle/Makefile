# make REF=<ufs-community/MPAS-Model checkout at 85a3243e> [PYTHON=python3]
# The fork's gfortran build target flags (Makefile, target gfortran, single precision), unchanged.
FC = gfortran
PYTHON ?= python3
REF ?= $(error set REF to a ufs-community/MPAS-Model 85a3243e checkout)
HARNESS ?= .
FFLAGS = -O3 -ffree-line-length-none -fconvert=big-endian -ffree-form -cpp
all: oracle
sources.stamp: $(HARNESS)/extract.py
	$(PYTHON) $(HARNESS)/extract.py $(REF) .
	touch $@
stubs.o: $(HARNESS)/stubs.F90
	$(FC) $(FFLAGS) -c $< -o $@
mpas_init_atm_vinterp.o: sources.stamp stubs.o
	$(FC) $(FFLAGS) -c mpas_init_atm_vinterp.F -o $@
mpas_sort.o: sources.stamp stubs.o
	$(FC) $(FFLAGS) -c mpas_sort.F -o $@
driver.o: $(HARNESS)/driver.F90 mpas_init_atm_vinterp.o mpas_sort.o sources.stamp
	$(FC) $(FFLAGS) -I. -c $(HARNESS)/driver.F90 -o $@
oracle: driver.o mpas_init_atm_vinterp.o mpas_sort.o stubs.o
	$(FC) -O3 $^ -o $@
