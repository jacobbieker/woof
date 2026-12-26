# WOOF-OPTIN: gotm
"""E3SM v3.2.0's step with GOTM, one per case, over the closures GOTM runs.

    python optional/gotm/oracle/cases.py BUILD_DIR      # writes tests/fixtures/oracle-gotm.npz

BUILD_DIR holds ``run_split_step_r8`` from ``tools/e3sm_ocean_oracle/build.sh`` with ``GOTM_SOURCE`` set. The cases
are the E3SM ocean oracle's (``woof.verify.e3sm_ocean_split_step_oracle``) with GOTM's state fields added.
"""
from __future__ import annotations

import hashlib
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FIXTURE = HERE.parent / "tests" / "fixtures" / "oracle-gotm.npz"
STATE = ("gotmVertViscTopOfCell", "gotmVertDiffTopOfCell", "gotmTKETopOfCell", "gotmDissTopOfCell",
         "gotmLengthTopOfCell", "gotmKbTopOfCell", "gotmEpsbTopOfCell")
GROUPS = ("turbulence", "bc", "turb_param", "generic", "keps", "my", "scnd", "iw")
#: cases whose columns are stably stratified
STABLE = ("bougeault_andre",)
#: the same closure in the other cases' random columns, layers of any thickness stratified either way: at a few
#: interfaces E3SM's length is the root of a negative number (``woof_e3sm_gotm_length``)
NEGATIVE = "bougeault_andre_negative"
#: what the fixture keeps of a step: all GOTM writes, and what the solves make of it
KEEP = tuple(f"state/{name}{level}" for name in STATE for level in ("", "@2")) + (
    "diagnostics/vertViscTopOfCell", "diagnostics/vertDiffTopOfCell", "diagnostics/vertViscTopOfEdge",
    "diagnostics/surfaceFrictionVelocity", "state/normalVelocity@2", "tracers/activeTracers@2")
_GOTM = {"_min_levels": 3, "config_use_gotm": True, "config_use_cvmix": False, "config_do_restart": True}
_RK4 = {"config_time_integrator": "RK4"}

#: k-epsilon with Canuto et al. (2001) A's second-order model
KEPS = {"turbulence": {"turb_method": 3, "tke_method": 2, "len_scale_method": 8},
        "keps": {"ce1": 1.44, "ce2": 1.92, "ce3minus": -0.4, "ce3plus": 1.0, "sig_k": 1.0, "sig_e": 1.3},
        "scnd": {"scnd_method": 2, "kb_method": 1, "epsb_method": 1, "scnd_coeff": 5},
        "turb_param": {"length_lim": True, "galp": 0.27, "k_min": 1e-6, "eps_min": 1e-12}}


def _with(base: dict, **groups) -> dict:
    return {g: {**base.get(g, {}), **groups.get(g, {})} for g in GROUPS}


def _algebraic(method, **groups) -> dict:
    return _with({"turbulence": {"turb_method": 2, "tke_method": 2, "len_scale_method": method, "stab_method": 3}},
                 **groups)


#: name -> (namelist, E3SM options, or 'redi': its Redi cases')
CASES = {
    "keps_canuto_a": (_with(KEPS), {}),
    "keps_cold_start": (_with(KEPS), {"config_do_restart": False}),
    "keps_quasi_waves": (_with(KEPS, bc={"ubc_type": 2, "k_ubc": 0, "psi_ubc": 0}, keps={"sig_peps": True},
                               scnd={"scnd_method": 1, "scnd_coeff": 6, "kb_method": 2}), _RK4),
    "keps_flux_waves": (_with(KEPS, bc={"ubc_type": 2, "lbc_type": 2, "k_lbc": 0, "psi_lbc": 0},
                              turb_param={"compute_kappa": True, "compute_c3": True},
                              scnd={"scnd_coeff": 7}), "redi"),
    "komega_generic": (_with(KEPS, turbulence={"len_scale_method": 10},
                             generic={"gen_m": 0.5, "gen_n": -1.0, "gen_p": -1.0, "cpsi1": 0.55, "cpsi2": 0.833,
                                      "cpsi3minus": -0.6, "sig_kpsi": 2.0, "sig_psi": 2.0}), {}),
    "generic_computed": (_with(KEPS, turbulence={"len_scale_method": 10}, bc={"ubc_type": 2},
                               generic={"compute_param": True, "gen_m": 1.0, "gen_p": 2.0, "gen_d": -1.2,
                                        "gen_alpha": -2.0, "gen_l": 0.2},
                               turb_param={"compute_c3": True}, scnd={"scnd_method": 1}), {}),
    "generic_dirichlet_waves": (_with(KEPS, turbulence={"len_scale_method": 10},
                                      bc={"ubc_type": 2, "psi_ubc": 0, "psi_lbc": 0, "k_ubc": 0},
                                      generic={"gen_m": 1.0, "gen_n": -0.67, "gen_p": 3.0, "cpsi1": 1.0,
                                               "cpsi2": 1.22, "cpsi3minus": 0.05, "sig_kpsi": 0.8, "sig_psi": 1.07}),
                                {}),
    "mellor_yamada": (_with(KEPS, turbulence={"tke_method": 3, "len_scale_method": 9},
                            scnd={"scnd_method": 1, "scnd_coeff": 3}, my={"e3": 5.0},
                            turb_param={"length_lim": True, "galp": 0.53}), {}),
    "mellor_yamada_waves": (_with(KEPS, turbulence={"tke_method": 3, "len_scale_method": 9},
                                  bc={"ubc_type": 2, "k_lbc": 0, "psi_lbc": 0}, my={"my_length": 3},
                                  scnd={"scnd_method": 1, "scnd_coeff": 2}, turb_param={"compute_kappa": True}), {}),
    "mellor_yamada_dirichlet": (_with(KEPS, turbulence={"tke_method": 3, "len_scale_method": 9},
                                      bc={"ubc_type": 2, "k_ubc": 0, "psi_ubc": 0}, my={"my_length": 2},
                                      scnd={"scnd_coeff": 1}), {}),
    "scnd_listed": (_with(KEPS, scnd={"scnd_coeff": 0, "cc1": 3.0, "cc2": 0.8, "cc3": 2.0, "cc4": 1.118, "cc6": 0.5,
                                      "ct1": 3.0, "ct2": 0.3333, "ct3": 0.3333, "ct5": 0.3333, "ctt": 0.8}), {}),
    "ldor96": (_with(KEPS, scnd={"scnd_coeff": 4}), {}),
    "first_keps_schumann_gerz": (_with(_algebraic(8), turbulence={"stab_method": 3}, iw={"iw_model": 2, "klimiw": 1e-3},
                                       keps={"ce3minus": -0.5}), {}),
    "first_constant_alpha": (_with(_algebraic(8), turbulence={"stab_method": 1}, iw={"iw_model": 1, "alpha": 0.7}),
                             {}),
    "parabola_munk_anderson": (_algebraic(1, turbulence={"stab_method": 2, "tke_method": 1}), {}),
    "triangle": (_algebraic(2, turb_param={"length_lim": True}), {}),
    "xing": (_algebraic(3), {}),
    "robert_ouellet": (_algebraic(4), {}),
    "blackadar": (_algebraic(5), {}),
    "bougeault_andre": (_algebraic(6, turb_param={"length_lim": True}), {}),
    "ispra_eifler_schrimpf": (_algebraic(7, turbulence={"stab_method": 4}), {}),
}


def namelist(groups: dict) -> str:
    def text(v):
        return (".true." if v else ".false.") if isinstance(v, bool) else repr(v)
    return "\n".join(f"&{g}\n" + "".join(f"  {k} = {text(v)},\n" for k, v in groups.get(g, {}).items()) + "/"
                     for g in GROUPS) + "\n"


def make_case(name: str) -> dict:
    from woof.verify import e3sm_ocean_split_step_oracle as oo
    groups, options = CASES["bougeault_andre" if name == NEGATIVE else name]
    options = oo.REDI_BASE if options == "redi" else options
    case = oo.make_case(f"gotm_{name}", "split_defaults", {**_GOTM, **options})
    case["namelist"] = namelist(groups)
    oo._cvmix_inputs(case)  # the water columns and forcing its mixing cases have
    n = case["dims"]["nCells"]
    if name in STABLE:
        tracers = case["pools"]["tracers"]
        for level in ("activeTracers", "activeTracers@2"):
            held = np.sort(tracers[level], axis=1)
            tracers[level] = np.stack([held[:, ::-1, 0], held[:, :, 1]], axis=-1)
    rs = np.random.RandomState(case["seed"] + 113)
    state = case["pools"]["state"]
    for level in ("", "@2"):
        shape = (n + 1, case["dims"]["nVertLevels"] + 1)

        def factor():
            return 0.5 + 1.5 * rs.random_sample(shape)

        def decades(low, high):  # powers of two, so that any host's libm draws the same
            return np.ldexp(factor(), rs.randint(low, high, shape))

        # still water to a storm's turbulence; dissipation and mixing about what the first two imply
        root, length = decades(-10, -4), decades(-7, 4)
        mixing = root * length
        dissipation = 0.16 * (root * root * root) / length
        for field, value in zip(STATE, (0.5 * mixing * factor(), 0.6 * mixing * factor(), root * root,
                                        dissipation * factor(), length, 1e-8 * factor(), 1e-11 * factor()),
                                strict=True):
            state[field + level] = value
    return case


def fields(case: dict) -> tuple:
    from woof.verify import e3sm_ocean_split_step_oracle as oo
    from woof.verify import mpas_ocean_stream as stream
    held = {row[1] for row in oo.fields(case)}
    return oo.fields(case) + tuple(row for row in oo.CVMIX_FIELDS if row[1] not in held) + tuple(("state", f"{name}{level}", stream.REAL, ("LP1", "C1"))
                                   for name in STATE for level in ("", "@2"))


def digest(case: dict) -> str:
    """The namelist's and the oracle input's sha256."""
    from woof.verify import mpas_ocean_stream as stream
    return hashlib.sha256(case["namelist"].encode() + stream.input_bytes(fields(case), case)).hexdigest()


def run_e3sm(binary: Path, case: dict) -> dict[str, np.ndarray]:
    from woof.verify import mpas_ocean_stream as stream
    with tempfile.TemporaryDirectory() as tmp:
        src, dst = Path(tmp) / "in.bin", Path(tmp) / "out.bin"
        src.write_bytes(stream.input_bytes(fields(case), case))
        (Path(tmp) / str(case["config"]["config_gotm_namelist_file"])).write_text(case["namelist"], encoding="ascii")
        subprocess.run([str(binary), str(src), str(dst)], check=True, cwd=tmp)
        return stream.read_outputs(fields(case), dst.read_bytes(), case)


def run_woof(case: dict, tmp: Path, physics_mode: str = "exact", **options) -> dict[str, np.ndarray]:
    """The case's step on the device; ``tmp`` holds its namelist."""
    from unittest import mock

    from woof.hex.mpas_ocean_e3sm import split_step
    from woof.verify import e3sm_ocean_split_step_oracle as oo
    path = Path(tmp) / f"{case['name']}.nml"
    if not path.is_file() or path.read_text(encoding="ascii") != case["namelist"]:
        path.write_text(case["namelist"], encoding="ascii")
    table = fields(case)
    with mock.patch.object(oo, "fields", lambda _case: table):
        return split_step.run_case({**case, "config": {**case["config"], "config_gotm_namelist_file": str(path),
                                                       **options}}, physics_mode)


def load() -> dict[str, dict[str, np.ndarray]]:
    out: dict = {}
    with np.load(FIXTURE) as held:
        for key in held.files:
            name, field = key.split("/", 1)
            out.setdefault(name, {})[field] = held[key]
    return out


def main() -> int:
    arrays = {}
    for name in (*CASES, NEGATIVE):
        case = make_case(name)
        out = run_e3sm(Path(sys.argv[1]) / "run_split_step_r8", case)
        arrays[f"{name}/digest"] = np.array(digest(case))
        arrays |= {f"{name}/{field}": out[field] for field in KEEP}
    FIXTURE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(FIXTURE, **arrays)
    print(f"wrote {FIXTURE}: {len(CASES)} cases")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
