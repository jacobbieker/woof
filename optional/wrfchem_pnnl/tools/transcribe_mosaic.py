# WOOF-OPTIN: wrfchem_pnnl
"""Translate chem/module_mosaic_therm.F's ``mosaic`` box (MOSAIC v1) into mosaic.cu with tools/chem_f2cu.

    pixi run -e default python optional/wrfchem_pnnl/tools/transcribe_mosaic.py WRF_SRC [--check]

WRF_SRC is a WRF v4.8.1 tree; every file read must match oracle/mosaic/SOURCES.sha256.  The block between
``// BEGIN GENERATED`` and ``// END GENERATED`` in woof_wrfchem_pnnl/mosaic.cu is rewritten (``--check`` only
compares).

Translated: ``mosaic`` (one grid box of ``aerchemistry``: MESA phase state, ASTEM gas-particle mass transfer,
SOA partitioning, the dry and wet properties) and its whole call tree, 114 routines, with WRF's own
``load_mosaic_parameters``.  ``move_sections`` (the section regridding ``aerchemistry`` calls after each box) is
not part of this kernel.

The oracle (oracle/mosaic/build.sh) compiles WRF's files whole and unchanged.  The kernel is translated from the
same lines with the restatements below; the bitwise parity test holds them to the original on every branch the
oracle's cases reach:

* forward GO TOs as structured Fortran (the Metal Shading Language has no goto): ``IF (c) GO TO L`` ... ``L stmt``
  -> ``IF (.NOT. c) THEN`` ... ``END IF; stmt``, and a GO TO a RETURN -> RETURN;
* the backward GO TOs of ``aerosol_phase_state`` (Kelvin iteration), ``ASTEM_semi_volatiles`` (the ASTEM
  time loop) and ``equilibrium`` (the SOA re-partitioning retry) -> DO WHILE with CYCLE / EXIT; ``soap``'s bisection exits -> a state variable ``woof_l`` holding
  the label the original jumps to;
* the computed GO TOs of ``ASTEM_flux_dry_case4`` and ``cubic`` -> IF / ELSE IF chains (out-of-range values
  fall through to label 1, as Fortran does);
* ``load_mosaic_parameters``' ``first`` flag (a SAVEd local) -> always true: every box loads the parameters,
  which are constants, as the first box of a WRF run does;
* the bin refractive index (``COMPLEX`` ``ri_avg_a``, ``ref_index_a``) -> its real and imaginary parts as two
  REAL arrays, computed componentwise (gfortran's complex arithmetic against a zero imaginary part);
* ``print_input``, ``hijack_input`` (behind ``if (1.eq.0)``) and ``specialoutaa`` only print or are never
  reached: their CALLs are omitted; ``peg_error_fatal`` and the glyoxal SOA routines (``glysoa_param`` off in
  every WRF package) record a fatal if reached;
* every local variable starts at zero (``Translator.zero_locals``), as the oracle's ``-finit-local-zero`` makes
  it: ``mesa_estimate_eleliquid`` reads ``nc(jc_h)`` before setting it, so WRF's words there are whatever its
  stack held; zero is what a fresh stack holds;
* ``rsub``, ``cairclm``, ``ptotclm``, ``relhumclm`` hold one box (``kmaxd = 1``): the kernel runs
  ``mosaic(1, 1, ...)`` on the box it was handed.
"""
from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "tools" / "chem_f2cu"))
import f2cu  # noqa: E402

KERNEL = HERE / "woof_wrfchem_pnnl" / "mosaic.cu"
PINS = HERE / "oracle" / "mosaic" / "SOURCES.sha256"
INCLUDE = HERE / "oracle" / "mosaic" / "setup_fields.inc"
RESET = HERE / "oracle" / "mosaic" / "setup_reset.inc"
SOURCE = "chem/module_mosaic_therm.F"
DATA = ("chem/module_data_mosaic_asect.F", "chem/module_data_mosaic_therm.F", "chem/module_data_mosaic_other.F")
#: the CALLs that only print (no variable changes) or sit behind ``if (1.eq.0)``
IGNORED = {"print_input", "hijack_input", "specialoutaa"}
#: the CALLs that must not be reached: a fatal is recorded
FATAL = {"peg_error_fatal", "glysoa_simple", "glysoa_complex"}
#: the routines of the box, ``mosaic`` first (the call tree, minus IGNORED and FATAL)
ROUTINES = [
    "mosaic", "load_mosaic_parameters", "load_kappa_nonelectro", "initialize_mosaic_variables",
    "update_thermodynamic_constants", "mtem_compute_log_gamz", "fnlog_gamz", "molality_0", "fn_po", "fn_keq",
    "drh_mutual", "dhr_approx", "map_mosaic_species", "overall_massbal_in", "overall_massbal_out",
    "mosaic_dynamic_solver", "save_pregrow_props", "isize_itype_from_ibin", "calc_dry_n_wet_aerosol_props",
    "conform_electrolytes", "form_nh4so4_lvcite", "form_nh4so4", "form_nh4no3", "form_nh4msa", "form_nh4hso4",
    "form_nh4cl", "form_nano3", "form_namsa", "form_nahso4", "form_nacl", "form_na2so4_nahso4", "form_na2so4",
    "form_msa", "form_lvcite_nh4hso4", "form_h2so4", "form_caso4", "form_cano3", "form_camsa2", "form_caco3",
    "form_cacl2", "electrolytes_to_ions", "degas_nh3", "degas_hno3", "degas_hcl", "calculate_xt",
    "conform_aerosol_number", "check_aerosol_mass", "astem", "equilibrium", "soap", "spfcn",
    "astem_semi_volatiles", "form_electrolytes", "form_hno3", "form_hcl", "do_full_deliquescence",
    "astem_update_phase_eqblm", "mesa_ptc", "mesa_flux_salt", "mesa_estimate_eleliquid",
    "mesa_dissolve_small_salt", "ions_to_electrolytes", "compute_activities", "aerosol_water", "bin_molality",
    "mesa_convergence_criterion", "adjust_solid_aerosol", "astem_flux_wet", "astem_flux_wet_case4",
    "astem_flux_wet_case3", "quadratic", "equilibrate_acids", "equilibrate_hno3", "equilibrate_hcl_and_hno3",
    "cubic", "equilibrate_hcl", "astem_flux_wet_case2", "astem_flux_wet_case1", "absorb_tiny_nh4no3",
    "absorb_tiny_nh4cl", "absorb_tiny_hno3", "absorb_tiny_hcl", "astem_flux_mix", "degas_tiny_nh4no3",
    "degas_tiny_nh4cl", "astem_flux_mix_case4b", "degas_solid_nh4cl", "astem_flux_wet_case3a",
    "astem_flux_dry_case4b", "astem_flux_mix_case4a", "degas_solid_nh4no3", "astem_flux_wet_case3b",
    "astem_flux_dry_case4a", "astem_flux_dry_case4", "astem_flux_dry_case4ab", "astem_flux_dry_case3b",
    "astem_flux_dry_case3a", "astem_flux_dry", "astem_flux_dry_case2", "astem_flux_dry_case1",
    "astem_calculate_dtmax", "astem_non_volatiles", "aerosol_phase_state", "mesa", "adjust_liquid_aerosol",
    "calculate_kelvin", "aerosol_water_up", "bin_molality_60", "aerosolmtc", "split_n2o5_bert_thorn",
    "mean_molecular_speed", "gas_diffusivity", "fuchs_sutugin", "acc_n2o5_bert_thorn",
]
#: MOSAIC's bins: nbin_a_max (module_data_mosaic_aero); automatic arrays over nbin_a take this extent
NBIN_A_MAX = 8
#: ``equilibrium``'s N (Nsoa = ngas_ioa + ngas_soa - start_svoc + 1) is at most ngas_ioa + ngas_soa
N_SOA_MAX = 5 + 96

#: routine -> {line: (the line as WRF v4.8.1 has it, its restatement)}
PATCHES = {}  # filled below


def _p(routine, line, was, now):
    PATCHES.setdefault(routine, {})[line] = (was, now)


# aerosol_phase_state: the Kelvin iteration (10 ... if (...) then ... goto 10 ... endif)
_p("aerosol_phase_state", 2944, "10    iter_kelvin = iter_kelvin + 1",
   "      do while (.true.); iter_kelvin = iter_kelvin + 1")
_p("aerosol_phase_state", 2967, "        goto 10", "        cycle")
_p("aerosol_phase_state", 2968, "      endif", "      endif; exit; end do")
# mesa: no MDRH in the excess-sulfate domain
_p("mesa", 3156, "      if(xt .lt. 1. .and. xt .gt. 0. )goto 10	! excess sulfate domain - no mdrh exists",
   "      if (.not.(xt .lt. 1. .and. xt .gt. 0. )) then")
_p("mesa", 3193, "10    call do_full_deliquescence(ibin)", "      end if; call do_full_deliquescence(ibin)")
# mesa_estimate_eleliquid: label 10 is the RETURN
_p("mesa_estimate_eleliquid", 4119, "        if(store(iso4_a).eq.0.0)goto 10",
   "        if(store(iso4_a).eq.0.0) return")
_p("mesa_estimate_eleliquid", 4186, "10    return", "      return")
# soap: the bisection's exits (woof_l: the label the original jumps to, 0 = straight on)
_p("soap", 5668, "         integer i,N,znum", "         integer i,N,znum,woof_l")
_p("soap", 5670, "         sun=0.0", "         sun=0.0; woof_l = 0")
_p("soap", 5682, "         goto 900", "         return")
_p("soap", 5694, "              goto 100", "              woof_l = 100")
_p("soap", 5696, "          if(abs(fend).le.xtol*xend) goto 99 ! Check for tolerance",
   "      if (woof_l .eq. 0) then; if(abs(fend).le.xtol*xend) woof_l = 99; end if; if (woof_l .eq. 0) then")
_p("soap", 5699, "         goto 50", "         woof_l = 50")
_p("soap", 5700, "        endif", "        endif; end if; if (woof_l .eq. 0) then")
_p("soap", 5706, "          if(abs(fmid).le.xtol*xmid.or.dx.le.xtol*xmid) goto 100 ! converged",
   "          if(abs(fmid).le.xtol*xmid.or.dx.le.xtol*xmid) then; woof_l = 100; exit; end if")
_p("soap", 5708, "         enddo", "         enddo; if (woof_l .eq. 0) woof_l = 50; end if")
_p("soap", 5709, '50       call wrf_message("Error in SOAP")',
   '         if (woof_l .eq. 50) then; call wrf_message("Error in SOAP")')
_p("soap", 5710, '         call wrf_error_fatal("Error: max number of iterations reached")',
   '         call wrf_error_fatal("Error: max number of iterations reached"); woof_l = 99; end if')
_p("soap", 5713, "99     xmid=xend", "       if (woof_l .eq. 99) xmid=xend")
_p("soap", 5714, "100    continue", "       continue")
_p("soap", 5719, "900   continue", "      continue")
# equilibrium: skip a species too small (goto 120, the DO's last CONTINUE), and the re-partitioning retry
_p("equilibrium", 5426,
   "           if (Ctot(iv-start_ind+1).lt.1d-10) goto 120 ! If a given species concentration is too low skip",
   "           if (Ctot(iv-start_ind+1).lt.1d-10) cycle")
_p("equilibrium", 5545, "100         frt=1.0d0", "            do while (.true.); frt=1.0d0")
_p("equilibrium", 5592, "             goto 100", "             cycle")
_p("equilibrium", 5605, "               goto 100", "               cycle")
_p("equilibrium", 5613, "           endif ! for flagsoap", "           endif; exit; end do")
_p("equilibrium", 5623, "120       continue", "          continue")
# ASTEM_semi_volatiles: the ASTEM time loop (10 ... goto 10; goto 30 out of it)
_p("astem_semi_volatiles", 5760, "10    isteps_ASTEM = isteps_ASTEM + 1",
   "      do while (.true.); isteps_ASTEM = isteps_ASTEM + 1")
_p("astem_semi_volatiles", 5806,
   "      if(ieqblm_ASTEM .eq. mYES)goto 30	! all bins have reached eqblm, so quit.",
   "      if(ieqblm_ASTEM .eq. mYES) exit")
_p("astem_semi_volatiles", 5937, "        goto 30", "        exit")
_p("astem_semi_volatiles", 5939, "        goto 10", "        cycle")
_p("astem_semi_volatiles", 5944, "      if(t_new .lt. 0.9999*t_out) goto 10",
   "      if(t_new .lt. 0.9999*t_out) cycle; exit; end do")
_p("astem_semi_volatiles", 5946, "30    nsteps_astem = nsteps_astem + isteps_astem		! cumulative steps",
   "      nsteps_astem = nsteps_astem + isteps_astem")
# ASTEM_update_phase_eqblm: no MDRH in the excess-sulfate domain
_p("astem_update_phase_eqblm", 6194,
   "      if(XT .lt. 1. .and. XT .gt. 0. )goto 10	! excess sulfate domain - no MDRH exists",
   "      if (.not.(XT .lt. 1. .and. XT .gt. 0. )) then")
_p("astem_update_phase_eqblm", 6230, "10    if(jphase(ibin) .eq. jsolid)then",
   "      end if; if(jphase(ibin) .eq. jsolid)then")
# ASTEM_flux_wet / ASTEM_flux_mix: no ammonia in the system
_p("astem_flux_wet", 6301,
   "      if( (gas(inh3_g)+aer(inh4_a,jliquid,ibin)) .lt. 1.e-25)goto 10  ! no ammonia in the system",
   "      if (.not.( (gas(inh3_g)+aer(inh4_a,jliquid,ibin)) .lt. 1.e-25)) then")
_p("astem_flux_wet", 6362, "10    iadjust = mNO		! default", "      end if; iadjust = mNO")
_p("astem_flux_mix", 7689,
   "      if( (gas(inh3_g)+aer(inh4_a,jliquid,ibin)) .lt. 1.e-25)goto 10  ! no ammonia in the system",
   "      if (.not.( (gas(inh3_g)+aer(inh4_a,jliquid,ibin)) .lt. 1.e-25)) then")
_p("astem_flux_mix", 7751, "10    iadjust = mNO		! default", "      end if; iadjust = mNO")
# ASTEM_flux_dry_case4: goto (1,2,3), iactive
_p("astem_flux_dry_case4", 7339, "      goto (1,2,3),iactive",
   "      if (.not.(iactive .eq. 2 .or. iactive .eq. 3)) then")
_p("astem_flux_dry_case4", 7343, "1     call ASTEM_flux_dry_case4a(ibin)", "      call ASTEM_flux_dry_case4a(ibin)")
_p("astem_flux_dry_case4", 7350, "2     call ASTEM_flux_dry_case4b(ibin)",
   "      else if (iactive .eq. 2) then; call ASTEM_flux_dry_case4b(ibin)")
_p("astem_flux_dry_case4", 7357, "3     call ASTEM_flux_dry_case4ab(ibin)",
   "      else; call ASTEM_flux_dry_case4ab(ibin)")
_p("astem_flux_dry_case4", 7362, "      return", "      return; end if")
# calc_dry_n_wet_aerosol_props: the complex refractive index, componentwise
_p("calc_dry_n_wet_aerosol_props", 8714, "      complex(kind=8) ri_dum", "      real(kind=8) ri_dum_re, ri_dum_im")
_p("calc_dry_n_wet_aerosol_props", 8875, "        ri_dum = (0.0,0.0)", "        ri_dum_re = 0.0; ri_dum_im = 0.0")
_p("calc_dry_n_wet_aerosol_props", 8878,
   "          ri_dum = ri_dum + ref_index_a(jc)*comp_a(jc)/dens_comp_a(jc)",
   "          ri_dum_re = ri_dum_re + ref_index_a_re(jc)*comp_a(jc)/dens_comp_a(jc); "
   "ri_dum_im = ri_dum_im + ref_index_a_im(jc)*comp_a(jc)/dens_comp_a(jc)")
_p("calc_dry_n_wet_aerosol_props", 8882, "        ri_avg_a(ibin) = ri_dum/vol_wet_a(ibin)",
   "        ri_avg_a_re(ibin) = ri_dum_re/vol_wet_a(ibin); ri_avg_a_im(ibin) = ri_dum_im/vol_wet_a(ibin)")
_p("calc_dry_n_wet_aerosol_props", 8893, "        ri_avg_a(ibin) = (1.5,0.0)",
   "        ri_avg_a_re(ibin) = 1.5; ri_avg_a_im(ibin) = 0.0")
# compute_activities: no electrolytes (goto 10, goto 20 past the activity models)
_p("compute_activities", 8991, "        goto 10", "!")
_p("compute_activities", 8992, "      endif", "      else")
_p("compute_activities", 9202, "10    gam(jlvcite,ibin) = 1.0", "      end if; gam(jlvcite,ibin) = 1.0")
_p("compute_activities", 9256, "        goto 20", "!")
_p("compute_activities", 9257, "      endif", "      else")
_p("compute_activities", 9412, "20    gam(jnh4no3,ibin) = 1.0", "      end if; gam(jnh4no3,ibin) = 1.0")
# ASTEM_non_volatiles: nothing condensed (goto 100 past the update)
_p("astem_non_volatiles", 8213, "        goto 100", "!")
_p("astem_non_volatiles", 8214, "      endif", "      else")
_p("astem_non_volatiles", 8247, "100   if(iupdate_phase_state .eq. mYES)then",
   "      end if; if(iupdate_phase_state .eq. mYES)then")
# ions_to_electrolytes: label 10 is the RETURN
_p("ions_to_electrolytes", 10202, "          goto 10", "          return")
_p("ions_to_electrolytes", 10246, "10    return", "      return")
# conform_electrolytes / form_electrolytes: no sulfate left
_p("conform_electrolytes", 10356, "        if(store(iso4_a).eq.0.0)goto 10",
   "        if (.not.(store(iso4_a).eq.0.0)) then")
_p("conform_electrolytes", 10385, "10    call degas_hno3(store,jp,ibin)",
   "        end if; call degas_hno3(store,jp,ibin)")
_p("form_electrolytes", 10512, "        if(store(iso4_a).eq.0.0)goto 10",
   "        if (.not.(store(iso4_a).eq.0.0)) then")
_p("form_electrolytes", 10541, "10      if(jp .eq. jsolid)then", "        end if; if(jp .eq. jsolid)then")
# load_mosaic_parameters: every box loads the (constant) parameters
_p("load_mosaic_parameters", 11867, "      if(first)then", "      if(.true.)then")
_p("load_mosaic_parameters", 11868, "        first=.false.", "!")
# cubic: goto (1,2,3), icase
_p("cubic", 16639, "      goto (1,2,3), icase", "      if (.not.(icase .eq. 2 .or. icase .eq. 3)) then")
_p("cubic", 16642, "1     thesign = 1.", "      thesign = 1.")
_p("cubic", 16655, "2     thesign = 1.", "      else if (icase .eq. 2) then; thesign = 1.")
_p("cubic", 16675, "3     if(b.gt.0.)then", "      else; if(b.gt.0.)then")
_p("cubic", 16696, "      return", "      return; end if")

#: ref_index_a(j) = cmplx(re, im) in load_mosaic_parameters -> the two REAL parts
_CMPLX = re.compile(r"^(\s*)ref_index_a\((\w+)\)\s*=\s*cmplx\(\s*([-+.\deE]+)\s*,\s*([-+.\deE]+)\s*\)(.*)$", re.I)


def check_pins(src):
    for line in PINS.read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        digest, rel = line.split()
        got = hashlib.sha256((src / rel).read_bytes()).hexdigest()
        if got != digest:
            raise SystemExit(f"{rel}: sha256 {got}, pinned {digest}")


def _data_texts(src, kmaxd=1, l2maxd=None):
    """The data modules as the translator reads them: ``kmaxd`` levels (one box by default; WRF has 100),
    ``l2maxd`` species slots (WRF's 1200 by default) and the refractive indices split."""
    texts = ["      integer, parameter :: nbin_a_max = %d\n      integer, save :: nbin_a\n" % NBIN_A_MAX]
    for rel in DATA:
        text = (src / rel).read_text()
        if rel.endswith("mosaic_other.F"):
            was = "	integer, parameter :: imaxd=1, jmaxd=1, kmaxd=100"
            if was not in text:
                raise SystemExit(f"{rel}: kmaxd line changed")
            text = text.replace(was, f"	integer, parameter :: imaxd=1, jmaxd=1, kmaxd={kmaxd}")
            if l2maxd is not None:
                was = "	integer, parameter :: lmaxd=1200, l2maxd=1200"
                if was not in text:
                    raise SystemExit(f"{rel}: l2maxd line changed")
                text = text.replace(was, f"	integer, parameter :: lmaxd={l2maxd}, l2maxd={l2maxd}")
        if rel.endswith("mosaic_therm.F"):
            was = ("      complex, save ::			&\n"
                   "      		ref_index_a(naercomp),	&  ! refractive index of compounds\n"
                   "      		ri_avg_a(nbin_a_maxd)	   ! vol avg ref index of bin\n")
            if was not in text:
                raise SystemExit(f"{rel}: refractive index declaration changed")
            text = text.replace(was, "      real, save :: ref_index_a_re(naercomp), ref_index_a_im(naercomp), "
                                     "ri_avg_a_re(nbin_a_maxd), ri_avg_a_im(nbin_a_maxd)\n\n\n")
            text = text.replace("      use module_data_mosaic_aero, only:  nbin_a_max, nbin_a\n", "\n")
        texts.append(text)
    texts.append("      integer, parameter :: param_first_scalar = 2\n")
    return texts


def _patched_source(src):
    text = (src / SOURCE).read_text()
    lines = text.splitlines()
    patches = {}
    for routine, edits in PATCHES.items():
        for n, (was, now) in edits.items():
            if lines[n - 1] != was:
                raise SystemExit(f"{SOURCE}:{n} is {lines[n - 1]!r}, expected {was!r}")
        patches[routine] = {n: now for n, (_was, now) in edits.items()}
    # load_mosaic_parameters' refractive indices (single-precision complex literals) -> their parts
    found = find_lines = f2cu.find_routines(text)["load_mosaic_parameters"]
    edits = patches.setdefault("load_mosaic_parameters", {})
    count = 0
    for n, raw in find_lines:
        m = _CMPLX.match(raw)
        if m:
            edits[n] = f"{m.group(1)}ref_index_a_re({m.group(2)}) = {m.group(3)}; " \
                       f"ref_index_a_im({m.group(2)}) = {m.group(4)}"
            count += 1
        elif re.search(r"\bref_index_a\b|\bcmplx\b", raw.split("!")[0], re.I):
            raise SystemExit(f"{SOURCE}:{n}: refractive index line not in the cmplx pattern: {raw!r}")
    del found
    if count == 0:
        raise SystemExit("load_mosaic_parameters: no refractive indices found")
    return text, patches


def _translator(src, kmaxd=1, l2maxd=None, modules=(), extra=(), ignored=(), patches_extra=None, fatal=(),
                bounds=None, workspace=None, raw_goto=()):
    """``modules``: more module texts (the parts before CONTAINS); ``extra``: (source text, routines) added after
    the box; ``patches_extra``: their restatements, as PATCHES."""
    text, patches = _patched_source(src)
    tr = f2cu.Translator(_data_texts(src, kmaxd, l2maxd) + list(modules), struct_name="MosaicModule",
                         implicit=True, prefix="mo_")
    tr.zero_locals = True
    tr.raw_goto = set(raw_goto)
    tr.workspace = workspace
    tr.ignored_calls |= IGNORED | set(ignored)
    tr.unreachable_calls |= FATAL | set(fatal)
    for routine in ROUTINES + [r for _t, rs in extra for r in rs]:
        tr.dummy_bounds.update({(routine, "nbin_a"): NBIN_A_MAX, (routine, "n"): N_SOA_MAX})
        tr.dummy_bounds.update({(routine, name): extent for name, extent in (bounds or {}).items()})
    tr.add_source(text, ROUTINES, patches=patches)
    for etext, routines in extra:
        tr.add_source(etext, routines, patches=patches_extra or {})
    return tr


#: the box's own data, which the kernel loads from the caller's arrays (one box: k = m = 1)
BOX_FIELDS = ("rsub", "cairclm", "ptotclm", "relhumclm")


def _emitted(src, **kw):
    tr = _translator(src, **kw)
    names = ROUTINES + [r for _t, rs in kw.get("extra", ()) for r in rs]
    bodies = [tr.emit_routine(tr.routines[n]) for n in names]
    return tr, bodies


def setup_fields(tr, box_fields=None):
    """The module variables the box reads but never writes, minus BOX_FIELDS: what WRF's initialisation
    (init_data_mosaic_asect, init_data_mosaic_ptr, the namelist) leaves in them.  [(name, kind, size)],
    size None for a scalar, sorted by name; the kernel takes them in this order, and the oracle writes them in this order."""
    written = set().union(*(r.assigned for r in tr.routines.values()))
    module = f2cu.Routine("m", [], scope=tr.module)
    out = []
    for name in sorted(tr.module_vars_used):
        v = tr.module.vars[name]
        if name in written or name in (BOX_FIELDS if box_fields is None else box_fields) or v.param is not None:
            continue
        if v.kind not in ("int", "float", "double"):
            raise SystemExit(f"setup field {name} is {v.kind}")
        out.append((name, v.kind, None if v.dims is None else tr._size(v, module)))
    return out


def _data_init(tr):
    """mo_data_init: the module variables' declared initial values (gfortran's static data)."""
    module = f2cu.Routine("m", [], scope=tr.module)
    out = ["__device__ void mo_data_init(MosaicModule &mod) {"]
    for name in sorted(tr.module_vars_used):
        v = tr.module.vars[name]
        if v.data is None or v.param is not None:
            continue
        if v.dims is None:
            out.append(f"    mod.{name} = {f2cu.literal(v.data[0], v.kind)};")
        else:
            if len(v.data) != tr._size(v, module):
                raise SystemExit(f"{name}: DATA covers {len(v.data)} of {tr._size(v, module)} elements")
            for k, x in enumerate(v.data):
                out.append(f"    mod.{name}[{k}] = {f2cu.literal(x, v.kind)};")
    out.append("}")
    return out


def _setup(fields):
    """mo_setup: the setup fields from the caller's int / float / double arrays, in setup_fields order."""
    out = ["__device__ void mo_setup(MosaicModule &mod, const int *si, const float *sf, const double *sd) {",
           "    int ni = 0, nf = 0, nd = 0;"]
    for name, kind, size in fields:
        src = {"int": "si[ni++]", "float": "sf[nf++]", "double": "sd[nd++]"}[kind]
        if size is None:
            out.append(f"    mod.{name} = {src};")
        else:
            out.append(f"    for (int k = 0; k < {size}; ++k) mod.{name}[k] = {src};")
    out.append("}")
    counts = {kind: sum(size or 1 for _n, k, size in fields if k == kind) for kind in ("int", "float", "double")}
    out.append(f"#define MO_SETUP_NI {counts['int']}")
    out.append(f"#define MO_SETUP_NF {counts['float']}")
    out.append(f"#define MO_SETUP_ND {counts['double']}")
    return out


def generate(src: Path, *, header=None, box_fields=None, struct_extra=(), **kw) -> str:
    tr, bodies = _emitted(src, **kw)
    out = header or ["// BEGIN GENERATED by optional/wrfchem_pnnl/tools/transcribe_mosaic.py from",
                     "// chem/module_mosaic_therm.F and the MOSAIC data modules (WRF v4.8.1).  Do not edit by hand."]
    out = list(out)
    struct = tr.module_struct(extra=struct_extra)
    if any(re.search(r"\bf2cu_c[fd]\b", line) for part in (struct, *bodies) for line in part):
        out += f2cu.COMPLEX_HELPERS.strip().splitlines()
    out += struct
    out += f2cu.HELPERS.strip().splitlines()
    out += tr.constant_tables
    for name in ROUTINES + [r for _t, rs in kw.get("extra", ()) for r in rs]:
        out.append(tr.prototype(tr.routines[name]) + ";")
    for b in bodies:
        out += b
    out += _data_init(tr)
    out += _setup(setup_fields(tr, box_fields))
    out.append("// END GENERATED")
    return "\n".join(out) + "\n"


def setup_include(src: Path, *, tool="transcribe_mosaic.py", box_fields=None, **kw) -> str:
    """oracle/mosaic/setup_fields.inc: the oracle writes the setup fields in the kernel's order."""
    tr, _ = _emitted(src, **kw)
    out = [f"! Generated by optional/wrfchem_pnnl/tools/{tool}: the setup fields, in the kernel's",
           "! order (int, float and double streams).  Do not edit by hand."]
    for name, kind, size in setup_fields(tr, box_fields):
        put = {"int": "put_i", "float": "put_f", "double": "put_d"}[kind]
        out.append(f"      call {put}([{name}], {size or 1})")
    return "\n".join(out) + "\n"


def reset_include(src: Path) -> str:
    """oracle/mosaic/setup_reset.inc: init_data_mosaic_ptr's first step, every species pointer = 1 (absent)."""
    tr, _ = _emitted(src)
    out = ["! Generated by optional/wrfchem_pnnl/tools/transcribe_mosaic.py: every aerosol species pointer the box",
           "! reads starts at 1 (absent), as init_data_mosaic_ptr sets them.  Do not edit by hand."]
    for name, _kind, _size in setup_fields(tr):
        if name.startswith("lptr_") or name in ("numptr_aer", "waterptr_aer", "hyswptr_aer"):
            out.append(f"      {name} = 1")
    return "\n".join(out) + "\n"


def main(argv):
    src = Path(argv[1])
    check_pins(src)
    block = generate(src)
    text = KERNEL.read_text()
    start = text.index("// BEGIN GENERATED")
    end = text.index("// END GENERATED") + len("// END GENERATED\n")
    new = text[:start] + block + text[end:]
    if "--check" in argv:
        if new != text:
            raise SystemExit("mosaic.cu's generated block is stale")
        if INCLUDE.read_text() != setup_include(src):
            raise SystemExit("oracle/mosaic/setup_fields.inc is stale")
        if RESET.read_text() != reset_include(src):
            raise SystemExit("oracle/mosaic/setup_reset.inc is stale")
        return
    KERNEL.write_text(new)
    INCLUDE.write_text(setup_include(src))
    RESET.write_text(reset_include(src))


if __name__ == "__main__":
    main(sys.argv)
