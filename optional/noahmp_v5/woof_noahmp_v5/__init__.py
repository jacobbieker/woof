# WOOF-OPTIN: noahmp-v5
"""Noah-MP v5.0 for woof's hex MPAS suite routes: an explicit opt-in under UCAR's Noah-MP terms (../LICENSE).

Its terms, not the Apache License 2.0, govern this package (../NOTICE.md): it may not be sold, licensed or
transferred for a fee, nor may any work that contains it. Loaded only through :func:`woof.optin.load` for a run
that names ``--licence-opt-in ucar-noahmp`` (or ``WOOF_HEX_LICENCE_OPT_IN=ucar-noahmp``).
"""

#: the tree the ports transcribe
SOURCE = ("Noah-MP v5.0 as MPAS-Model v8.4.2 carries it in src/core_atmosphere/physics/physics_noahmp "
          "(MPAS-Dev/MPAS-Model f34984b2c89353cf31c235b08d3b4acd96b37bb3), and as the RRFSx MPAS-Model fork carries "
          "it (RRFSx/MPAS-Model 1d6e370e7b43a332074809f170532a216c2212fb, 44c084944e17f7098668bef6d1e353d12e3c2d1a)")
#: sha256 of upstream's physics_noahmp/LICENSE.txt, which ../LICENSE is byte for byte
LICENSE_SHA256 = "bd58c64131e08711ea7eb436f7a9520187626e6dcd0550fd6947f3060697d212"

#: woof.hex.mpasphys module name -> this package's submodule; the licence gate resolves the suite table's
#: cuda_entries through it.  A row is added when its port lands.
PORTS: dict[str, str] = {"noahmp_v842": "noahmp_v842", "rrfs.noahmp": "rrfs_noahmp"}
