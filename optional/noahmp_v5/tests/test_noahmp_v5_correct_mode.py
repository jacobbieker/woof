# WOOF-OPTIN: noahmp-v5
"""Correct mode of the Noah-MP v5.0 port: dynamic VIC's OB6, RP11 and RP12 (UCAR's terms).

THE BREAKAGES THESE PREVENT
---------------------------
1. Correct mode (woof's default) under dynamic VIC (iopt_runsrf = 8) picks RunoffSurfaceDynamicVic's iteration from
   an unset DepthYTmp (OB6: gfortran's leftover frame word, a NaN on most substeps), or turns its infiltration excess
   NaN past the curve's domain (RP11), or computes a NaN infiltration capacity from a negative top-layer moisture
   (RP12), and the routine's final MIN then sends every NaN cell's inflow to runoff.
2. A correct-mode row stops matching its translation (a regenerated header without the exact text): the finding
   would be named applied in the receipt while the kernel runs MPAS's words.  driver_v842.correct_source refuses
   that by count; these tests run it on each translation.
3. Exact mode stops being MPAS's words: no row may change the exact text (exact mode compiles the header byte for
   byte), and the gfortran frame word, minss NaN select and glibc powf word stay there (test_noahmp_v5_glue).
4. The device's correct-mode words leave the host build's: the runsrf-8 heavy-inflow fixtures, run with OB6,
   RP11 and RP12, must give the words recorded from the host build (correct_mode_words.json: a SHA-256 of every NoahmpIO and
   pool word after each step), on CUDA and on Metal, and every float word must be finite.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
PACKAGE = HERE.parent
sys.path.insert(0, str(PACKAGE / "oracle"))
sys.path.insert(0, str(PACKAGE))
import dump  # noqa: E402

FIXTURES = HERE / "glue_fixtures"
WORDS = HERE / "correct_mode_words.json"
#: the heavy-inflow dynamic VIC fixtures (test_noahmp_v5_glue grades their exact words against gfortran)
CASES = ("runsrf-8-rain-10", "wrf-hydro-runsrf-8")
FINDINGS = ("OB6", "RP11", "RP12")
SCRATCH = ("i", "j", "ice")


@pytest.fixture(autouse=True)
def _registries(monkeypatch):
    """Importing noahmp_v842 registers sf_noahmp with the resident slot and the framework's init: keep that inside
    each test, so the rest of the session sees woof's own tables."""
    from woof.hex.mpasphys import framework_init_v842, resident_v842, wrf_hydro_v842
    monkeypatch.setattr(resident_v842, "RESIDENT_SCHEMES", dict(resident_v842.RESIDENT_SCHEMES))
    monkeypatch.setattr(framework_init_v842, "LAND_SURFACE_INITIALIZERS",
                        dict(framework_init_v842.LAND_SURFACE_INITIALIZERS))
    monkeypatch.setattr(wrf_hydro_v842, "SCHEMES", dict(wrf_hydro_v842.SCHEMES))
    monkeypatch.setattr(wrf_hydro_v842, "BUILDS", dict(wrf_hydro_v842.BUILDS))
    yield
    sys.modules.pop("woof_noahmp_v5.noahmp_v842", None)


def test_each_row_holds_in_every_translation_and_exact_text_is_the_header():
    from woof_noahmp_v5 import column
    assert set(column.TEXT_CORRECTIONS) == set(FINDINGS)
    for tree, header in column.HEADERS.items():
        text = header.read_text()
        assert column.translation(header) == text, tree
        corrected = column.translation(header, FINDINGS)
        # every row matched its count (correct_source refuses otherwise) and changed the text
        assert corrected != text
        for finding in FINDINGS:
            one = column.translation(header, (finding,))
            assert one != text and one != corrected, (tree, finding)
        # OB6: nothing reads the frame word any more; RP11: the curve's base is floored before powf
        assert "= depthytmpword;" not in corrected.replace("depthytmpword = depthytmp;", ""), tree
        assert "= depthytmpword;" in text, tree
        assert corrected.count("nmp_capacitybase = 0.0f;") == 1, tree
        # RP12: every infiltration capacity is computed from the floored top-layer moisture
        assert corrected.count("nmp_max_float(waterdepthtop, 0.0f)") == 6, tree
        assert "NMP_POWF(NMP_FDIV(waterdepthtop, waterdepthsattop)" not in corrected, tree
        # the substituted text compiles in the unit as the exact one does (same kernels, same entry points)
        assert column.unit_source(header=header, corrections=FINDINGS).count("__global__") == \
            column.unit_source(header=header).count("__global__")
    with pytest.raises(ValueError, match="no correct-mode text"):
        column.translation(column.GENERATED, ("RP6",))


def test_the_slot_declares_the_findings_it_has_text_for():
    from woof.hex.mpasphys.driver_v842 import CORRECTIONS_V842, Backend, table_declarations
    from woof_noahmp_v5 import noahmp_v842 as port
    assert set(port.TEXT_FINDINGS) == set(FINDINGS)
    declared = table_declarations("land_surface", "sf_noahmp", Backend.HEX_CUDA)
    assert declared == {"RP6", *FINDINGS}
    for finding in FINDINGS:
        row = CORRECTIONS_V842[finding]
        assert row["slots"] == {"land_surface": ("sf_noahmp",)} and row["breakage"]


def _selectors(scheme: str):
    from woof.hex.mpasphys.driver_v842 import Backend
    from woof.hex.physics_suites import load_table
    slots = load_table()["mpasphys_v842"]["slots"]
    selectors = {slot: "off" for slot in slots}
    selectors["land_surface"] = scheme
    backends = {slot: Backend.OFF for slot in slots}
    backends["land_surface"] = Backend.HEX_CUDA if scheme != "off" else Backend.OFF
    return selectors, {}, backends


@pytest.mark.parametrize("scheme, active", [("sf_noahmp", True), ("sf_noah", False), ("off", False)])
def test_ob6_and_rp11_follow_the_scheme(scheme, active):
    # the suite route's resolver does not read &physics_lsm_noahmp, so both findings follow sf_noahmp; their text
    # changes no word outside dynamic VIC (the option matrix, README)
    from woof.hex.mpasphys.driver_v842 import _active_corrections
    found = _active_corrections(*_selectors(scheme), frozenset())
    if active:
        assert set(FINDINGS) <= found
    else:
        assert not set(FINDINGS) & found
    # --physics-correct-skip drops either
    assert not set(FINDINGS) & _active_corrections(*_selectors("sf_noahmp"), frozenset(FINDINGS))


def _backend():
    from woof import backend
    if backend.active() not in ("cuda", "mlx", "host"):
        pytest.skip(f"the glue needs CUDA, Metal or the host build (WOOF_BACKEND={backend.active()})")
    import cupy as cp
    return cp, backend.active()


def _words(members: dict) -> str:
    """SHA-256 of every member's words, by name (NoahmpIO's loop scratch left out)."""
    h = hashlib.sha256()
    for name in sorted(members):
        if name in SCRATCH:
            continue
        m = members[name]
        h.update(name.encode())
        value = m.value if isinstance(m.value, bytes) else np.ascontiguousarray(np.asarray(m.value).ravel(order="F"))
        h.update(bytes(value) if isinstance(value, bytes) else value.tobytes())
    return h.hexdigest()


def run_case(case: str, corrections=FINDINGS):
    """The fixture's init and steps through the port with ``corrections``: per step (NoahmpIO, pools) members,
    and the exact (Fortran) NoahmpIO the fixture holds for each step."""
    cp, _ = _backend()
    from woof_noahmp_v5 import noahmp_v842 as port
    directory = FIXTURES / case
    init = json.loads((directory / "init000000-before.settings.json").read_text())
    tree = init.get("tree", "mpas-v842")
    configs = {f"config_noahmp_{k}": v for k, v in init["options"].items()}
    configs.update(config_do_restart=bool(init["config_do_restart"]),
                   config_urban_physics=bool(init["config_urban_physics"]),
                   config_microp_scheme=init["config_microp_scheme"],
                   config_convection_scheme=init["config_convection_scheme"], __index_qv=int(init["index_qv"]))
    table = port.glue_table(tree)

    def pools(path):
        members = dump.read(path)
        out = {}
        for ident, row in table["pools"].items():
            name = f"{row['pool']}/{row['field']}" + (f"/{row['component']}" if row["component"] else "")
            if name in members:
                out[ident] = np.asfortranarray(np.asarray(members[name].value))
        return out

    host = pools(directory / "init000000-before.pools.dump.gz")

    def get(pool, field):
        for ident, row in table["pools"].items():
            if row["pool"] == pool and row["field"] == field and ident in host:
                return host[ident]
        return None

    calendar = {k: init[k] for k in ("year", "month", "day", "curr_julday")}
    state = port.init_lsm_noahmp(get, configs, dims=init["dims"], llanduse=init["llanduse"],
                                 dt=np.float32(init["dt"]), calendar=calendar,
                                 xice_threshold=np.float32(init["xice_threshold"]), cp=cp, tree=tree,
                                 corrections=tuple(corrections))
    out = []
    for tag in sorted(p.name.split("-")[0] for p in directory.glob("step*-before.settings.json")):
        values = json.loads((directory / f"{tag}-before.settings.json").read_text())
        fields = {k: cp.asarray(v) for k, v in pools(directory / f"{tag}-before.pools.dump.gz").items()}
        fortran = dump.read(directory / f"{tag}-fortran.noahmpio.dump.gz")
        hydro = None
        if tree in port.HYDRO_TREES:
            hydro = {"sfcheadrt": cp.asarray(np.asarray(fortran["sfcheadrt"].value, np.float32))}
            hydro.update({name: cp.zeros(hydro["sfcheadrt"].size, cp.float32) for name in port.HYDRO_OUT})
        stops = port.driver_lsm_noahmp(state, fields, values, hydro=hydro)
        assert int(cp.asnumpy(stops).max()) == 0
        ours = {}
        for ident, a in fields.items():
            row = table["pools"][ident]
            name = f"{row['pool']}/{row['field']}" + (f"/{row['component']}" if row["component"] else "")
            h = cp.asnumpy(a)
            ours[name] = dump.Member(name, 1 if row["kind"] == "f" else 0, [1] * h.ndim, h)
        out.append((tag, state.members(), ours, fortran))
    return out


@pytest.mark.parametrize("case", CASES)
def test_correct_mode_is_finite_and_gives_the_host_builds_words(case):
    want = json.loads(WORDS.read_text())[case]
    steps = run_case(case)
    assert [tag for tag, *_ in steps] == sorted(want)
    changed = 0
    for tag, members, pools, fortran in steps:
        for name, m in {**members, **pools}.items():
            if m.kind in (1, 2) and np.ndim(m.value):
                assert np.all(np.isfinite(np.asarray(m.value))), f"{tag} {name}: a non-finite word in correct mode"
        changed += sum(v[0] for v in dump.compare(fortran, members, skip=SCRATCH, zero_sign=False).values()
                       if isinstance(v[0], int))
        assert {"noahmpio": _words(members), "pools": _words(pools)} == want[tag], tag
    # the findings act on these fixtures (the fixtures' exact words are gfortran's, test_noahmp_v5_glue)
    assert changed > 0


def main():
    """Record correct_mode_words.json from this backend's build (WOOF_BACKEND=host: the host C++ build)."""
    import woof  # noqa: F401  (installs the array backend before cupy)
    out = {}
    for case in CASES:
        out[case] = {tag: {"noahmpio": _words(members), "pools": _words(pools)}
                     for tag, members, pools, _ in run_case(case)}
    WORDS.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
