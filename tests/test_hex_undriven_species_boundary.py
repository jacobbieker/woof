"""WRF's flow-dependent specified zone for a regional hex run's undriven species.

``woof.hex.undriven_species_boundary`` carries WRF's ``flow_dep_bdy`` (WRF
4.7.1 share/module_bc.F:2335-2456) and its ``_qnn``/``_fixed_inflow`` variants
onto the mesh.  On a synthetic square patch whose rings count inward from the
edge as bdyMaskCell does, every specified cell but the four diagonal corners
matches WOOF's own port of WRF's routine (woof.ingest.lateral_bc) on the same
field and face fluxes, word for word; the corners, which WRF gives to its
y sides, take the net flux of both outer faces.  The species rules, the
default (``free``: nothing built) and the door's refusals are held too.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from woof.hex import undriven_species_boundary as usb
from woof.hex.regional_v841 import derive_regional_masks
from woof.ingest.lateral_bc import _apply_flow_dependent_boundary_generic

NX, NY, NLEV = 16, 14, 3
SPEC_ZONE = 2  # MPAS rings 6-7


def _patch():
    j, i = np.mgrid[0:NY, 0:NX]
    d = np.minimum.reduce([i, j, NX - 1 - i, NY - 1 - j])
    mask = np.where(d < 7, 7 - d, 0).reshape(-1)
    ncells = NX * NY
    cid = lambda jj, ii: jj * NX + ii if 0 <= jj < NY and 0 <= ii < NX else ncells  # noqa: E731
    # 8-connected cellsOnCell for MPAS's nearestRelaxationCell search (a hex cell's six neighbours
    # reach the diagonal ring-5 cell in two steps; four would not on a square patch).
    offsets = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    coc = np.array([[cid(jj + a, ii + b) for a, b in offsets]
                    for jj in range(NY) for ii in range(NX)], np.int64)
    coc = np.where(coc == ncells, -1, coc)
    mask_mesh = SimpleNamespace(
        bdyMaskCell=mask, bdyMaskEdge=np.zeros(1, np.int64), bdyMaskVertex=np.zeros(1, np.int64),
        nEdgesOnCell=np.full(ncells, 8), cellsOnCell=coc,
        xCell=i.reshape(-1).astype(np.float32), yCell=j.reshape(-1).astype(np.float32),
        zCell=np.zeros(ncells, np.float32))
    masks = derive_regional_masks(mask_mesh, np.dtype(np.float32))
    # Faces: x-normal edges (west cell, east cell) then y-normal edges (south cell, north cell).
    coe, ew, ns = [], {}, {}
    for jj in range(NY):
        for ii in range(NX + 1):
            ew[jj, ii] = len(coe)
            coe.append((cid(jj, ii - 1), cid(jj, ii)))
    for jj in range(NY + 1):
        for ii in range(NX):
            ns[jj, ii] = len(coe)
            coe.append((cid(jj - 1, ii), cid(jj, ii)))
    eoc = np.array([[ew[jj, ii], ew[jj, ii + 1], ns[jj, ii], ns[jj + 1, ii]]
                    for jj in range(NY) for ii in range(NX)], np.int64)
    geometry = usb.boundary_geometry(
        masks.bdy_mask_cell, masks.nearest_relaxation_cell, n_edges_on_cell=np.full(ncells, 4),
        edges_on_cell=eoc, cells_on_edge=np.array(coe, np.int64), dv_edge=np.ones(len(coe), np.float32))
    return masks, geometry, ew, ns, len(coe)


def _fluxes(rng, ew, ns, nedges):
    ru = rng.standard_normal((NLEV, nedges)).astype(np.float32)
    ru[:, rng.integers(0, nedges, 20)] = 0.0  # WRF's tie: a zero flux is inflow
    u = np.zeros((NLEV, NY, NX + 1), np.float32)
    v = np.zeros((NLEV, NY + 1, NX), np.float32)
    for (jj, ii), e in ew.items():
        u[:, jj, ii] = ru[:, e]
    for (jj, ii), e in ns.items():
        v[:, jj, ii] = ru[:, e]
    return ru, u, v


def _diagonal_corner(jj, ii):
    dj = min(jj, NY - 1 - jj)
    di = min(ii, NX - 1 - ii)
    return dj < SPEC_ZONE and di < SPEC_ZONE and dj == di


@pytest.mark.parametrize("inflow", [0.0, 1.0e8])
def test_the_mesh_rule_is_wrf_flow_dep_bdy_on_every_specified_cell_but_the_corners(inflow):
    masks, geometry, ew, ns, nedges = _patch()
    rng = np.random.default_rng(7)
    ru, u, v = _fluxes(rng, ew, ns, nedges)
    field = rng.uniform(1.0, 2.0, (NLEV, NY, NX)).astype(np.float32)
    wrf = field.copy()
    _apply_flow_dependent_boundary_generic(wrf, u, v, SPEC_ZONE, np, inflow)
    scalars = field.reshape(1, NLEV, NY * NX).copy()
    rule = usb.SpeciesRule(0, "qi", usb.ZERO_INFLOW if inflow == 0.0 else usb.CCN_INFLOW, inflow)
    usb.apply(np, scalars, ru, geometry, (rule,))
    mesh = scalars.reshape(NLEV, NY, NX)
    corners = np.array([[_diagonal_corner(jj, ii) for ii in range(NX)] for jj in range(NY)])
    assert np.array_equal(mesh[:, ~corners].view(np.uint32), wrf[:, ~corners].view(np.uint32))
    assert not np.array_equal(field[:, masks.bdy_mask_cell.reshape(NY, NX) > 5],
                              mesh[:, masks.bdy_mask_cell.reshape(NY, NX) > 5])
    # The corners: the net of both outer faces, the same inner cell WRF reads.
    for jj, ii in zip(*np.nonzero(corners)):
        c = jj * NX + ii
        s = int(np.flatnonzero(geometry["spec"] == c)[0])
        assert geometry["outer_edge_counts"][s] == 2
        inner = int(geometry["inner"][s])
        assert (inner // NX, inner % NX) == (min(max(jj, SPEC_ZONE), NY - 1 - SPEC_ZONE),
                                             min(max(ii, SPEC_ZONE), NX - 1 - SPEC_ZONE))
        net = (ru[:, geometry["edges"][s]] * geometry["weights"][s]).sum(-1)
        expect = np.where(net > 0, field.reshape(NLEV, -1)[:, inner], np.float32(inflow))
        assert np.array_equal(mesh[:, jj, ii], expect)


def test_fixed_inflow_keeps_its_own_value_and_the_interior_is_untouched():
    masks, geometry, ew, ns, nedges = _patch()
    rng = np.random.default_rng(3)
    ru, _u, _v = _fluxes(rng, ew, ns, nedges)
    field = rng.uniform(1.0, 2.0, (2, NLEV, NY * NX)).astype(np.float32)
    scalars = field.copy()
    usb.apply(np, scalars, ru, geometry, (usb.SpeciesRule(1, "qdcn", usb.FIXED_INFLOW, None),))
    assert np.array_equal(scalars[0], field[0])
    spec = geometry["spec"]
    out = usb.outflow_mask(np, ru, geometry["edges"], geometry["weights"])
    assert np.array_equal(scalars[1][:, spec], np.where(out, field[1][:, geometry["inner"]], field[1][:, spec]))
    others = np.setdiff1d(np.arange(NY * NX), spec)
    assert np.array_equal(scalars[1][:, others], field[1][:, others])


def test_the_species_rules_follow_wrf_solve_em():
    names = ("qv", "qc", "qr", "qi", "qs", "qg", "nn", "nc", "nr", "tracer_x")
    rules = usb.species_rules(names, driven=(0, 1, 2), row_names=names[:-1], mp_physics=16,
                              wdm6_ccn_conc=2.0e8)
    assert [(r.name, r.rule) for r in rules] == [
        ("qi", usb.ZERO_INFLOW), ("qs", usb.ZERO_INFLOW), ("qg", usb.ZERO_INFLOW),
        ("nn", usb.CCN_INFLOW), ("nc", usb.ZERO_INFLOW), ("nr", usb.ZERO_INFLOW)]
    assert [r.inflow for r in rules if r.name == "nn"] == [2.0e8]
    from woof.core.nssl2_contract import nssl2_background_ccn_per_kg
    nssl = usb.species_rules(("qv", "qc", "qnn", "nn"), driven=(0,), row_names=("qv", "qc", "qnn", "nn"),
                             mp_physics=18, nssl_cccn=0.6e9)
    assert {r.name: r.rule for r in nssl} == {"qc": usb.ZERO_INFLOW, "qnn": usb.CCN_INFLOW, "nn": usb.ZERO_INFLOW}
    assert [r.inflow for r in nssl if r.name == "qnn"] == [float(nssl2_background_ccn_per_kg(0.6e9))]
    ntu = usb.species_rules(("qv", "qdcn", "qtcn", "qnin", "qccn"), driven=(0,),
                            row_names=("qv", "qdcn", "qtcn", "qnin", "qccn"), mp_physics=None)
    assert {r.name: r.rule for r in ntu} == {"qdcn": usb.FIXED_INFLOW, "qtcn": usb.FIXED_INFLOW,
                                              "qnin": usb.FIXED_INFLOW, "qccn": usb.ZERO_INFLOW}
    with pytest.raises(ValueError, match="ccn_conc"):
        usb.species_rules(("qv", "qnn"), driven=(0,), row_names=("qv", "qnn"), mp_physics=None)


def test_free_builds_nothing_and_the_door_passes_nothing():
    assert usb.attach(None, {}, "free") is None
    assert usb.attach(None, {}, None) is None
    from woof.hex.forecast_door import _resolve_undriven_species_boundary
    assert _resolve_undriven_species_boundary(SimpleNamespace(undriven_species_boundary="free")) is None
    assert _resolve_undriven_species_boundary(SimpleNamespace()) is None
    assert _resolve_undriven_species_boundary(
        SimpleNamespace(undriven_species_boundary="wrf-flow-dependent")) == "wrf-flow-dependent"
    with pytest.raises(Exception, match="local-timestep"):
        _resolve_undriven_species_boundary(
            SimpleNamespace(undriven_species_boundary="wrf-flow-dependent", local_timestep=True))
    with pytest.raises(ValueError, match="global"):
        usb.attach(SimpleNamespace(regional_v841=None), {}, "wrf-flow-dependent")


# -- the MPAS v8.4.2 suite route (R2) ------------------------------------------


def _lbc_file(path, names):
    from netCDF4 import Dataset

    with Dataset(path, "w") as dataset:
        dataset.createDimension("nCells", 4)
        dataset.createDimension("nVertLevels", 2)
        for name in names:
            dataset.createVariable(f"lbc_{name}", "f4", ("nCells", "nVertLevels"))
    return str(path)


def test_the_suite_route_drives_only_the_leading_species_the_files_hold(tmp_path):
    names = ("qv", "qc", "qr", "qi", "qs", "qg")
    first = _lbc_file(tmp_path / "a.nc", ("qv", "qc", "qr", "u"))
    second = _lbc_file(tmp_path / "b.nc", ("qv", "qc", "qr"))
    assert usb.lbc_driven_prefix([first, second], names) == ("lbc_qv", "lbc_qc", "lbc_qr")
    # A held species after a missing one would put a pool row on the wrong species.
    gap = _lbc_file(tmp_path / "gap.nc", ("qv", "qc", "qi"))
    with pytest.raises(ValueError, match="leading block"):
        usb.lbc_driven_prefix([gap], names)
    # The held block may not change between boundary times.
    more = _lbc_file(tmp_path / "more.nc", ("qv", "qc", "qr", "qi"))
    with pytest.raises(ValueError, match="change"):
        usb.lbc_driven_prefix([first, more], names)
    with pytest.raises(ValueError, match="no boundary files"):
        usb.lbc_driven_prefix([], names)


def _registry_scalars():
    """The MPAS-A v8.4.2 ``scalars`` block, in Registry order, from the packaged Registry.xml."""
    import xml.etree.ElementTree as ET
    from pathlib import Path

    import woof.hex as hex_package

    path = Path(hex_package.__file__).parent / "data/mpasphys-framework/src/core_atmosphere/Registry.xml"
    for var_array in ET.parse(path).getroot().iter("var_array"):
        if var_array.get("name") == "scalars" and var_array.find("var") is not None:
            return [(v.get("name"), set(filter(None, (v.get("packages") or "").split(";"))))
                    for v in var_array.iter("var")]
    raise AssertionError("no scalars var_array")


def test_the_suite_schemes_take_wrf_flow_dep_bdy_for_what_the_files_do_not_hold():
    block = _registry_scalars()
    # every Registry microphysics scalar has its WRF rule; tke (no mp package) does not
    micro = {name for name, packages in block if any(p.startswith("mp_") for p in packages)}
    assert micro == set(usb.SUITE_MICROPHYSICS)
    for package in ("mp_wsm6_in", "mp_thompson_in", "mp_thompson_aers_in"):
        names = tuple(name for name, packages in block if name == "qv" or package in packages)
        rules = usb.suite_species_rules(names, (0, 1, 2))   # the qv/qc/qr stream init_atmosphere writes
        assert [(r.name, r.rule, r.inflow) for r in rules] == [(n, usb.ZERO_INFLOW, 0.0) for n in names[3:]]
    # A scalar with no WRF rule that the files do not drive is refused, not left without a boundary step.
    with pytest.raises(ValueError, match="tke"):
        usb.suite_species_rules(("qv", "qc", "qr", "tke"), (0, 1, 2))
    assert usb.suite_species_rules(("qv", "qc", "qr", "tke"), (0, 1, 2, 3)) == ()


def test_the_suite_route_attach_builds_nothing_for_free_and_refuses_a_global_mesh():
    assert usb.attach_v842(None, ("qv",), "free") is None
    assert usb.attach_v842(None, ("qv",), None) is None
    with pytest.raises(ValueError, match="global"):
        usb.attach_v842(SimpleNamespace(regional_v841=None), ("qv",), "wrf-flow-dependent")
    with pytest.raises(ValueError, match="must be one of"):
        usb.attach_v842(SimpleNamespace(regional_v841=None), ("qv",), "nearest")


def test_the_suite_route_door_carries_the_rule_on_its_one_card_runtime(monkeypatch):
    from woof.hex import forecast_door as door

    for key in ("WOOF_HEX_HOSTS",):
        monkeypatch.delenv(key, raising=False)
    v842 = SimpleNamespace(table_key="mpasphys_v842")
    rrfs = SimpleNamespace(table_key="mpasphys_rrfs")
    # The flag alone turns it on: correct mode and --quirk-corrections all leave a suite run native.
    assert door._resolve_undriven_species_boundary(SimpleNamespace(lbc_dir="x"), v842) is None
    assert door._resolve_undriven_species_boundary(
        SimpleNamespace(lbc_dir="x", quirk_corrections="all"), v842) is None
    assert door._resolve_undriven_species_boundary(
        SimpleNamespace(lbc_dir="x", physics_mode="exact"), v842) is None
    assert door._resolve_undriven_species_boundary(
        SimpleNamespace(lbc_dir="x", physics_mode="exact", undriven_species_boundary="wrf-flow-dependent"),
        v842) == "wrf-flow-dependent"
    assert door._resolve_undriven_species_boundary(SimpleNamespace(lbc_dir="x"), rrfs) is None
    # An explicit flag where it cannot act is refused by name: a fork dycore, a global mesh, other seats.
    with pytest.raises(Exception, match="no --lbc-dir"):
        door._resolve_undriven_species_boundary(
            SimpleNamespace(lbc_dir=None, undriven_species_boundary="wrf-flow-dependent"), v842)
    with pytest.raises(Exception, match="fork dycore"):
        door._resolve_undriven_species_boundary(
            SimpleNamespace(lbc_dir="x", undriven_species_boundary="wrf-flow-dependent"), rrfs)
    explicit = SimpleNamespace(lbc_dir="x", hosts="a,b", undriven_species_boundary="wrf-flow-dependent")
    explicit.undriven_species_boundary_mode = door._resolve_undriven_species_boundary(explicit, v842)
    assert "--undriven-species-boundary" in door.suite_route_seat_refusal(explicit, environ={})
    one_card = SimpleNamespace(undriven_species_boundary_mode="wrf-flow-dependent")
    assert door.suite_route_seat_refusal(one_card, environ={}) is None


# -- MAD-WRF's tracer rows on a limited-area suite mesh ------------------------


def _wrf_flow_dep_bdy_481(field, u, v, spec_zone):
    """WRF 4.8.1 share/module_bc.F:2335-2456 ``flow_dep_bdy``, statement for statement, on one tile covering the
    domain (not periodic).  ``field`` is (k, j, i) with mass points i = 0..NX-1, j = 0..NY-1; ``u`` (k, j, i) is
    the west face of mass point i (WRF's ``u(i,k,j)``, east face ``u(i+1)``); ``v`` (k, j, i) the south face of j."""

    field = field.copy()
    nk, ny, nx = field.shape
    ibs, ibe, jbs, jbe = 0, nx - 1, 0, ny - 1
    for j in range(jbs, jbs + spec_zone):                      # Y-start boundary
        b_limit = j - jbs
        for k in range(nk):
            for i in range(b_limit + ibs, ibe - b_limit + 1):
                i_inner = min(max(i, ibs + spec_zone), ibe - spec_zone)
                field[k, j, i] = field[k, jbs + spec_zone, i_inner] if v[k, j, i] < 0.0 else 0.0
    for j in range(jbe - spec_zone + 1, jbe + 1):              # Y-end boundary
        b_limit = jbe - j
        for k in range(nk):
            for i in range(b_limit + ibs, ibe - b_limit + 1):
                i_inner = min(max(i, ibs + spec_zone), ibe - spec_zone)
                field[k, j, i] = field[k, jbe - spec_zone, i_inner] if v[k, j + 1, i] > 0.0 else 0.0
    for i in range(ibs, ibs + spec_zone):                      # X-start boundary
        b_dist = i - ibs
        for k in range(nk):
            for j in range(b_dist + jbs + 1, jbe - b_dist - 1 + 1):
                j_inner = min(max(j, jbs + spec_zone), jbe - spec_zone)
                field[k, j, i] = field[k, j_inner, ibs + spec_zone] if u[k, j, i] < 0.0 else 0.0
    for i in range(ibe - spec_zone + 1, ibe + 1):              # X-end boundary
        b_dist = ibe - i
        for k in range(nk):
            for j in range(b_dist + jbs + 1, jbe - b_dist - 1 + 1):
                j_inner = min(max(j, jbs + spec_zone), jbe - spec_zone)
                field[k, j, i] = field[k, j_inner, ibe - spec_zone] if u[k, j, i + 1] > 0.0 else 0.0
    return field


def test_the_madwrf_tracer_rows_take_wrfs_flow_dep_bdy_word_for_word():
    """&madwrf on a limited-area suite mesh: the tracer rows (after the Registry scalars) take WRF's
    flow_dep_bdy, word for word WRF 4.8.1's statements (and WOOF's WRF-route port) on every specified cell but
    the diagonal corners; the Registry rows and every cell outside the specified rings keep their words."""

    from woof.hex.mpasphys.madwrf_v842 import MadwrfOptions, SuiteMadwrf

    names = ("qv", "qc", "qr", "qi", "qs", "qg")
    masks, geometry, ew, ns, nedges = _patch()
    rows = SuiteMadwrf(MadwrfOptions(), registry_names=names, ncells=NX * NY)
    rules = rows.boundary_rules()
    assert [(r.index, r.name, r.rule, r.inflow) for r in rules] == [
        (6, "tr_qc", usb.ZERO_INFLOW, 0.0), (7, "tr_qi", usb.ZERO_INFLOW, 0.0), (8, "tr_qs", usb.ZERO_INFLOW, 0.0)]
    rng = np.random.default_rng(11)
    ru, u, v = _fluxes(rng, ew, ns, nedges)
    scalars = rng.uniform(1.0e-6, 1.0e-3, (len(names) + 3, NLEV, NY * NX)).astype(np.float32)
    before = scalars.copy()
    usb.apply(np, scalars, ru, geometry, rules)
    assert np.array_equal(scalars[:len(names)].view(np.uint32), before[:len(names)].view(np.uint32))
    corners = np.array([[_diagonal_corner(jj, ii) for ii in range(NX)] for jj in range(NY)])
    spec = masks.bdy_mask_cell.reshape(NY, NX) > usb.N_RELAX_ZONE
    for row in rows.tracer_rows:
        field = before[row].reshape(NLEV, NY, NX)
        wrf = _wrf_flow_dep_bdy_481(field, u, v, SPEC_ZONE)
        port = field.copy()
        _apply_flow_dependent_boundary_generic(port, u, v, SPEC_ZONE, np, 0.0)
        assert np.array_equal(port.view(np.uint32), wrf.view(np.uint32))
        mesh = scalars[row].reshape(NLEV, NY, NX)
        assert np.array_equal(mesh[:, ~corners].view(np.uint32), wrf[:, ~corners].view(np.uint32))
        assert np.array_equal(mesh[:, ~spec], field[:, ~spec])
        # both outcomes occur: zero inflow and the copied inner value
        assert (mesh[:, spec & ~corners] == 0.0).any() and (mesh[:, spec & ~corners] != 0.0).any()


def _fake_runtime(geometry_patch):
    masks, _geometry, ew, ns, nedges = geometry_patch
    ncells = NX * NY
    coe, eoc = [], None
    for jj in range(NY):
        for ii in range(NX + 1):
            coe.append((jj * NX + ii - 1 if ii > 0 else -1, jj * NX + ii if ii < NX else -1))
    for jj in range(NY + 1):
        for ii in range(NX):
            coe.append(((jj - 1) * NX + ii if jj > 0 else -1, jj * NX + ii if jj < NY else -1))
    eoc = np.array([[ew[jj, ii], ew[jj, ii + 1], ns[jj, ii], ns[jj + 1, ii]]
                    for jj in range(NY) for ii in range(NX)], np.int64)
    mesh = SimpleNamespace(n_edges_on_cell=np.full(ncells, 4), edges_on_cell=eoc, max_edges=4,
                           cells_on_edge=np.array(coe, np.int64), dv_edge=np.ones(len(coe), np.float32))
    return SimpleNamespace(atmosphere=SimpleNamespace(mesh=mesh), masks_host=masks, padded=SimpleNamespace(),
                           undriven_species_boundary=None)


def test_the_madwrf_rows_bind_beside_the_flags_species_and_report_apart():
    pytest.importorskip("cupy")
    from woof.hex.mpasphys.madwrf_v842 import MadwrfOptions, SuiteMadwrf

    names = ("qv", "qc", "qr", "qi", "qs", "qg")
    patch = _patch()
    rows = SuiteMadwrf(MadwrfOptions(), registry_names=names, ncells=NX * NY)
    # Without the flag: only the tracer rows take the rule, and the flag's receipt stays "free".
    alone = SimpleNamespace(regional_v841=_fake_runtime(patch))
    receipt = rows.attach_limited_area(alone)
    rule = alone.regional_v841.undriven_species_boundary
    assert rule.mode is None and rule.rules == () and rule.receipt()["mode"] == "free"
    assert [r["name"] for r in receipt["rows"]] == ["tr_qc", "tr_qi", "tr_qs"]
    assert receipt["specified_cells"] == int((patch[0].bdy_mask_cell > usb.N_RELAX_ZONE).sum())
    assert int(rows.spec_cells.size) == receipt["specified_cells"]
    # With the flag: the flag's species and the tracer rows share one outflow mask; each reports its own.
    both = SimpleNamespace(regional_v841=_fake_runtime(patch))
    flag = usb.suite_species_rules(names, (0, 1, 2))
    both.regional_v841.undriven_species_boundary = usb.UndrivenSpeciesBoundary(both.regional_v841, flag)
    SuiteMadwrf(MadwrfOptions(), registry_names=names, ncells=NX * NY).attach_limited_area(both)
    combined = both.regional_v841.undriven_species_boundary
    assert [r["name"] for r in combined.receipt()["species"]] == ["qi", "qs", "qg"]
    assert [r.name for r in combined._all_rules] == ["qi", "qs", "qg", "tr_qc", "tr_qi", "tr_qs"]
    with pytest.raises(ValueError, match="already take"):
        combined.add_rows("again", rows.boundary_rules())
    with pytest.raises(ValueError, match="global"):
        usb.attach_rows_v842(SimpleNamespace(regional_v841=None), "x", ())
