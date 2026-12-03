"""WRF source generations of the NTU (56), UDM (27) and WDM7 (26) schemes.

THIRD-PARTY NOTICE: the statements below follow WRF v4.8.0 and v4.8.1
phys/module_mp_ntu.F, phys/module_mp_udm.F and phys/module_mp_wdm7.F
(public domain; see licenses/LICENSE-WRF-public-domain.txt and the root
NOTICE).

WRF v4.8.0 (06d4240a) changes three statements in these two schemes against
v4.7.1 (f52c197e), the release the shipping kernels transcribe:

* NTU: ``RATIO = (RHOGW/DNGRM)**THRD`` in the rain-graupel collection block
  is evaluated after DNGRM is set and clamped (v4.8.0 :5694-5707).  At
  v4.7.1 (:5695) it read DNGRM before the block set it: the value left by
  an earlier block or level, or undefined (the step-60 signalling-NaN
  witness in tools/ntu_wrf471_oracle/README.md).
* UDM: the ice-supersaturation budget ahead of ice nucleation subtracts hail
  deposition too, ``supice = satrdt-prevp-pidep-psdep-pgdep-phdep``
  (v4.8.0 :1959); and the graupel and hail fall densities ``denqg``/``denqh``
  are zeroed with the others at each substep (v4.8.0 :947), so the
  semi-Lagrangian fall no longer reads levels above the species top that
  were never written.

module_mp_radar.F's v4.8.0 ``xam_h``/``xbm_h`` guard changes no word here:
UDM is the only scheme that reads ``xoamh``/``xobmh``/``xocmh``, and it
sets ``xam_h``/``xbm_h`` > 0 before ``radar_init`` (module_mp_udm.F
:3479-3483), so the guard passes and the values are those already in
udm_generated.cuh.

WRF v4.8.1 (e209f84a) changes UDM once more (P10): rain sedimentation
loads a level whenever its rain is positive, ``qrs(k,i,1)>0.`` rather than
``>qrmin`` (v4.8.1:2536), and writes every level back after the
semi-Lagrangian fall, ``qrs = max(denqr/dend,0.)`` with no ``denqr>qrmin``
branch zeroing it (v4.8.1:2551-2554).  ``udm_version = "wrf_481"`` is
``wrf_480`` plus those two edits.  WRF v4.8.1 also changes WDM7 (P11); its
kernel (kernels/wdm7.cu) carries the change behind ``WDM7_WRF481``
(woof.core.wdm6.launch_wdm7), so ``wdm7_version`` has a row here and no
composition.

WRF v4.8.1 rewrites NTU (P3c): its own GAMLN log-gamma is replaced by the
Fortran LOG_GAMMA intrinsic at every call, and MP_NTU gains the effective
radii and the 10 cm reflectivity DBZM.  ``ntu_version = "wrf_481"`` swaps
the whole f2cu.py block for v4.8.1's (kernels/ntu_wrf481.cuh, unedited) and
supplies the intrinsics: LOG_GAMMA is the correctly rounded lgammaf (the
glibc >= 2.43 referee), ATAN glibc's correctly rounded atanf.

The newest generation of each scheme is the default (a fix ships
default-on).  ``wrf_471`` compiles today's frozen sources unchanged.  The
later kernels are those frozen sources with the edits below applied at
composition; each edit must match exactly once, so a moved anchor refuses
to compile rather than run the old arithmetic under the new name.
"""
from __future__ import annotations

#: Each selector's default: the newest generation.
DEFAULT_GENERATIONS = {"ntu_version": "wrf_481", "udm_version": "wrf_481",
                       "wdm7_version": "wrf_481"}
#: What a run that names no generation ran before each selector existed.
PREVIOUS_GENERATIONS = {"ntu_version": "wrf_471", "udm_version": "wrf_471",
                        "wdm7_version": "wrf_461"}

#: Selector -> the mp_physics option it belongs to.
MP_GENERATION_SELECTORS = {"ntu_version": 56, "udm_version": 27,
                           "wdm7_version": 26}

_WRF_471 = "f52c197ed39d12e087d02c50f412d90d418f6186"
_WRF_480 = "06d4240ae989cc3e50af412bb472df3d9048783c"
_WRF_481 = "e209f84a1a811424990a8f2f373a0b77c0d35f0d"
_WRF_461 = "d66e442fccc04111067e29274c9f9eaccc3cef28"

GENERATIONS = {
    "ntu_version": {
        "wrf_471": {
            "source_commit": _WRF_471,
            "source_sha256": "c864483fa572d42ab1dc51cc538f8062dc2f582369f597261e8c850c49ce34dd",
            # None: the checkpoint table's mp_physics row (checkpoint_identity).
            "restart_algorithm_identity": None,
        },
        "wrf_480": {
            "source_commit": _WRF_480,
            "source_sha256": "e94adbcb0a42c74c51674d47fa6b7d73697b5ec89dcd31c1f877ab00e29af7de",
            "restart_algorithm_identity":
                "ntu-native-wrf-v4.8.0-v1-log10-native-aero-moments-set-rain-graupel-ratio",
        },
        "wrf_481": {
            "source_commit": _WRF_481,
            "source_sha256": "34d0833287403aa03e7da4d5d5714e9f9ed7ea2ec8c27642538d6f39c04bab82",
            "restart_algorithm_identity":
                "ntu-native-wrf-v4.8.1-v1-log10-native-aero-moments-log-gamma-intrinsic-dbzm",
        },
    },
    "udm_version": {
        "wrf_471": {
            "source_commit": _WRF_471,
            "source_sha256": "9e0feb16cfa964bad85f7c8fca95309eebc09efbeaee0fca5c664208e44bb82e",
            "restart_algorithm_identity": None,
        },
        "wrf_480": {
            "source_commit": _WRF_480,
            "source_sha256": "c76e37d6ad81dd0fd86064857fc8a352bc9075b1370262713a6b4abb53ef50b4",
            "restart_algorithm_identity":
                "udm-wrf480-v1-native-kinds-frozen-tables-native-radius-flags-zero-"
                "hail-deposition-supice-zeroed-fall-densities",
        },
        "wrf_481": {
            "source_commit": _WRF_481,
            "source_sha256": "287c62dd42c3180c44719ca1ae38c110e34b3a627ef67091582dc7dff641c5b0",
            "restart_algorithm_identity":
                "udm-wrf481-v1-native-kinds-frozen-tables-native-radius-flags-zero-"
                "hail-deposition-supice-zeroed-fall-densities-positive-rain-fall-"
                "unconditional-write-back",
        },
    },
    # WRF v4.6.1 through v4.8.0 ship the same module_mp_wdm7.F (v4.8.0
    # changes only its first line's precision guard).
    "wdm7_version": {
        "wrf_461": {
            "source_commit": _WRF_461,
            "source_sha256": "384aa324dc3664af1a8d0e6244f671a76ef888a0018feb50f511803b7732edbb",
            "restart_algorithm_identity": None,
        },
        "wrf_481": {
            "source_commit": _WRF_481,
            "source_sha256": "816c2325d7055fb6197da35758d11d02d8aee88d9bad1e86ddfe9009e732b5be",
            "restart_algorithm_identity":
                "wdm7-wrf481-v1-mass-limited-rain-fall-guarded-wet-growth-"
                "wet-growth-density-switch",
        },
    },
}


def generation(selector: str, value) -> dict:
    """The row for ``selector = value``; a name it does not have is refused."""
    rows = GENERATIONS[selector]
    try:
        return rows[value]
    except (KeyError, TypeError):
        raise ValueError(
            f"{selector} must be one of {tuple(rows)}, got {value!r}") from None


def selected(cfg_or_values, selector: str) -> str:
    """The generation a configuration (or its value mapping) runs."""
    default = DEFAULT_GENERATIONS[selector]
    if isinstance(cfg_or_values, dict):
        value = cfg_or_values.get(selector, default)
    else:
        value = getattr(cfg_or_values, selector, default)
    generation(selector, value)
    return value


def drop_inactive(values: dict) -> None:
    """Omit each selector while it reaches nothing or names the previous pin.

    Shared by the checkpoint echo and digest and the run and experiment
    documents.  With its scheme off the key reaches no arithmetic, and at
    its previous pin (``wrf_471``; WDM7's ``wrf_461``) it is what every
    earlier header (which has no such key) ran, so those runs keep the bytes
    they had; a later selection binds.
    """
    scheme = int(values.get("mp_physics", 0) or 0)
    for selector, mp_physics in MP_GENERATION_SELECTORS.items():
        previous = PREVIOUS_GENERATIONS[selector]
        if (scheme != mp_physics
                or values.get(selector, previous) == previous):
            values.pop(selector, None)


def microphysics_algorithm_identity(cfg, table_identity: str) -> str:
    """The restart identity of the selected scheme's generation."""
    scheme = int(getattr(cfg, "mp_physics", 0) or 0)
    for selector, mp_physics in MP_GENERATION_SELECTORS.items():
        if scheme == mp_physics:
            row = generation(selector, selected(cfg, selector))
            return row["restart_algorithm_identity"] or table_identity
    return table_identity


def _once(source: str, old: str, new: str, label: str) -> str:
    if source.count(old) != 1:
        raise RuntimeError(
            f"WRF source anchor {label} moved; refusing to compile the "
            "older arithmetic under a newer generation's name")
    return source.replace(old, new, 1)


_NTU_RHOGW = ("            RHOGW = ((QG1D + QR1D) / (((QG1D / RHOG) + (QR1D / NTU_RHOW))"
              " + NTU_ISMALL));\n")
_NTU_RATIO = "            RATIO = NTU_POWF((RHOGW / DNGRM), NTU_THRD);\n"
_NTU_DNGRM = "            DNGRM = ntu_fmin(ntu_fmax(DNGRM, NTU_RHOIMIN), NTU_RHOG0);\n"
_NTU_RIMING = "            if (((MVDG >= 2.0E-4f) && (MVDG >= MVDR))) {\n"


_NTU_BEGIN = "// ---- BEGIN transcription (f2cu.py) ----\n"
_NTU_END = "// ---- END transcription ----"

#: v4.8.1's intrinsics.  gfortran calls the C library's lgammaf for
#: LOG_GAMMA; the referee (glibc >= 2.43, CORE-MATH) rounds it correctly.
#: The binary64 FDLIBM lgamma (MIT, vendor_libm64.cuh) rounded once to
#: binary32 is the correctly rounded value at every binary32 argument but
#: the two listed (tools/ntu_wrf481_oracle/lgammaf_exhaustive.py, all 2^32
#: words).  The argument is widened from its bits because the compiled
#: float-to-double conversion flushes a subnormal (shinhong.cu sh_f2d).
_NTU_481_INTRINSICS = """
#ifndef NTU_HOST
NTU_DEV_BIG float ntu_lgammaf(float x) {
    const unsigned int ix = ntu_f2u(x);
    if (ix == 0x3b7c53aau) return 0x1.63acc2p+2f;
    if (ix == 0x77ac5674u) return 0x1.9e4f66p+118f;
    double d;
    if (((ix >> 23) & 0xffu) == 0u) {
        d = (double)(ix & 0x7fffffu) * 0x1p-149;
        if (ix >> 31) d = -d;
    } else {
        d = (double)x;
    }
    return __double2float_rn(wlm_lgamma(d));
}
#define NTU_LGAMMAF(x) ntu_lgammaf(x)
#define NTU_ATANF(x)   glibc_atanf(x)
#endif
"""


def ntu_source(source: str, version: str, kernel_dir=None) -> str:
    """NTU's composed CUDA source for ``ntu_version``.

    The result's transcription block is f2cu.py's transcription of that
    release byte for byte (tools/ntu_wrf471_oracle/generate.py
    EXPECTED_BY_WRF; v4.8.0's with A146's ``__fdiv_rn`` spelling).
    """
    generation("ntu_version", version)
    if version == "wrf_471":
        return source
    if version == "wrf_481":
        return _ntu_481(source, kernel_dir)
    # module_mp_ntu.F v4.8.0:5694-5707: RATIO after the riming density.
    source = _once(source, _NTU_RHOGW + _NTU_RATIO, _NTU_RHOGW,
                   "NTU rain-graupel RATIO")
    return _once(source, _NTU_DNGRM + _NTU_RIMING,
                 _NTU_DNGRM + _NTU_RATIO + _NTU_RIMING,
                 "NTU rain-graupel riming density")


def _ntu_481(source: str, kernel_dir) -> str:
    from pathlib import Path
    from woof.backend.translate import cuda_libm64_prelude
    directory = (Path(kernel_dir) if kernel_dir is not None
                 else Path(__file__).parent / "core" / "kernels")
    block = (directory / "ntu_wrf481.cuh").read_text(encoding="utf-8")
    if source.count(_NTU_BEGIN) != 1 or source.count(_NTU_END) != 1:
        raise RuntimeError("NTU transcription markers moved; refusing to "
                           "compose ntu_version wrf_481")
    head, rest = source.split(_NTU_BEGIN)
    _, tail = rest.split(_NTU_END)
    # v4.8.1 has no GAMLN; WOOF's reflectivity operator outside the block
    # (ntu_m6, ntu_refl_cell) takes the scheme's own log-gamma instead.
    if "ntu_gamln(" not in tail:
        raise RuntimeError("NTU reflectivity operator no longer calls "
                           "ntu_gamln; recheck the wrf_481 composition")
    tail = tail.replace("ntu_gamln(", "NTU_LGAMMAF(")
    libm = ("#ifndef NTU_HOST\n" + cuda_libm64_prelude() + "\n#endif\n"
            + _NTU_481_INTRINSICS)
    return head + libm + _NTU_BEGIN + block + "\n" + _NTU_END + tail


def _udm_index(name: str) -> str:
    return f"{name}[0+(k-(kts))*(1)]"


def _udm_zero(name: str) -> str:
    return (f"for(int udmslice0=kts;udmslice0<=kte;++udmslice0) "
            f"{name}[0+(udmslice0-(kts))*(1)] = 0.f;\n")


_UDM_SUPICE = ("satrdt", "prevp", "pidep", "psdep", "pgdep")


def _udm_difference(names) -> str:
    text = _udm_index(names[0])
    for name in names[1:]:
        text = f"({text}-{_udm_index(name)})"
    return text


def udm_header(header: str, version: str) -> str:
    """udm_generated.cuh for ``udm_version``.

    ``// source:N`` comments keep their v4.7.1 line numbers; the added
    statements are marked with their v4.8.0 or v4.8.1 lines.
    """
    generation("udm_version", version)
    if version == "wrf_471":
        return header
    header = _udm_480(header)
    if version == "wrf_480":
        return header
    return _udm_481(header)


def _udm_qrs(species: int) -> str:
    return (f"qrs[0+(k-(kts))*(1)+(i-(its))*(1*((kte)-(kts)+1))"
            f"+({species}-(1))*(1*((kte)-(kts)+1)*((ite)-(its)+1))]")


def _udm_ncr(species: int) -> str:
    return _udm_qrs(species).replace("qrs[", "ncr[", 1)


_UDM_DEND = "dend[0+(k-(kts))*(1)+(i-(its))*(1*((kte)-(kts)+1))]"
_UDM_RAIN_STORE = (
    f"{_udm_qrs(1)} = tc_max(tc_div({_udm_index('denqr')},{_UDM_DEND}),0.f);\n",
    f"{_udm_ncr(3)} = tc_max(tc_div({_udm_index('denqn')},{_UDM_DEND}),0.f);\n")


def _udm_481(header: str) -> str:
    """WRF v4.8.1 (P10): the rain fall loads every level holding positive
    rain and stores every level back, with no ``qrmin`` branch."""
    # module_mp_udm.F v4.8.1:2536 (v4.7.1:2535).
    header = _once(
        header,
        f"// source:2535\nif(({_udm_qrs(1)}>qrmin)) {{\n",
        f"// source:2535 (v4.8.1:2536)\nif(({_udm_qrs(1)}>0.f)) {{\n",
        "UDM rain-fall load gate")
    # module_mp_udm.F v4.8.1:2551-2554 (v4.7.1:2550-2558).
    branch = (
        f"// source:2551\nif(({_udm_index('denqr')}>qrmin)) {{\n"
        f"// source:2552\n{_UDM_RAIN_STORE[0]}"
        f"// source:2553\n{_UDM_RAIN_STORE[1]}"
        f"// source:2554\n}} else {{\n"
        f"// source:2555\n{_udm_qrs(1)} = 0.0f;\n"
        f"// source:2556\n{_udm_ncr(3)} = 0.0f;\n"
        f"// source:2557\n}}\n")
    return _once(
        header, branch,
        f"// source:2552 (v4.8.1:2552)\n{_UDM_RAIN_STORE[0]}"
        f"// source:2553 (v4.8.1:2553)\n{_UDM_RAIN_STORE[1]}",
        "UDM rain-fall store")


def _udm_480(header: str) -> str:
    """WRF v4.8.0: zeroed graupel/hail fall densities, hail deposition in
    the ice-nucleation budget."""
    # module_mp_udm.F v4.8.0:947.
    anchor = "// source:946\n" + _udm_zero("denqi")
    header = _once(header, anchor,
                   anchor + "// source:947 (v4.8.0)\n" + _udm_zero("denqh")
                   + "// source:947 (v4.8.0)\n" + _udm_zero("denqg"),
                   "UDM fall-density initialisation")
    # module_mp_udm.F v4.8.0:1959.
    supice = _udm_index("supice")
    return _once(
        header,
        f"// source:1958\n{supice} = {_udm_difference(_UDM_SUPICE)};\n",
        f"// source:1958 (v4.8.0:1959)\n{supice} = "
        f"{_udm_difference(_UDM_SUPICE + ('phdep',))};\n",
        "UDM ice-nucleation supersaturation budget")
