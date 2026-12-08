# MPAS-JEDI 4.0.1 oracle (H0) - WORK IN PROGRESS, gate not met

CPU-only MPAS-JEDI reference built on pb in `jcsda/docker-gnu-openmpi-dev:1.9`
(spack-stack 1.9, gfortran 13.3, OpenMPI 5.0.5; image digest in `build.sh`).
Tree: `/mnt/NVME1/woof-work/mpasjedi/` (never NVME2). Pins: `PINS.txt`
(mpas-bundle 4.0.1 de74d32; mpas-jedi 4.0.1 7047ef5; oops 1.13.0; saber 1.13.0;
ufo 28e9c14; ioda 2.12.0; vader 1.10.0; CRTMv3 v3.1.4 (CC0); MPAS v8.4.1;
test data: mpas-jedi-data 4.0.0, ufo-data 1.13.0, ioda-data 2.12.0).

Scripts: `build.sh` (env BUILD, EXTRA_CMAKE, FOPT), `run_ctest.sh`, `dump.sh`
(harvests the 17-digit `testoutput/*.run.ref` J/Jb/Jo lines and Data/states
outputs; no source patch is needed for J). Status: see the H0 report; the
default build passes 3dvar_bumpcov, 3dfgat, 4dfgat, hofx3d/4d but ~22 of 61
mpasjedi ctests (BUMP/NICAS, 3denvar, geometry) crash with this stack.
