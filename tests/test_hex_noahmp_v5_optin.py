"""Noah-MP v5.0 lives only in the optional package optional/noahmp_v5, and only the licence opt-in loads it.

THE BREAKAGES THESE PREVENT
---------------------------
1. A run that does not name UCAR's Noah-MP terms loads the optional package, or a sf_noahmp selection without
   ``--licence-opt-in ucar-noahmp`` stops being refused by name.
2. A second switch creeps in: the licence opt-in alone (flag or WOOF_HEX_LICENCE_OPT_IN) must enable it, and
   ``WOOF_HEX_LICENCE_OPT_IN=1`` (the shape of the other opt-ins' switches) must not.
3. The hex-cuda refusal stops saying where a held port lives, or a port the package carries is not what the suite
   table's cuda_entries resolve to (``woof.hex.mpasphys.<module>``).
5. sf_noahmp joins the resident land-surface slot (and its derived seaice row) and the ported framework's init
   when the package is not loaded: only the opted-in run's load registers them.  On the RRFS fork row
   (mpasphys_rrfs) the same: rrfs.noahmp, its init on the ported RRFS framework and its resident targets (the row's
   Noah targets with sf_noahmp in their place) exist only after the opted-in load.  On the default RRFS row
   (mpasphys_rrfs_44c0849) the opted-in load adds each RUC target (hrrrv5 and its named variants) with sf_noahmp in
   sf_ruc's place, and its sea ice runs the fork's sf_noahmp case on hex-cuda; without the load the row's resident
   glue still refuses sf_noahmp by name.
6. --wrf-hydro couples Noah-MP v5.0 on the MPAS v8.4.2 row only when the package loads (its -DWRF_HYDRO
   translation); without it the coupling refuses sf_noahmp by name as before, and an RRFS row stays refused.
4. optional/noahmp_v5/LICENSE stops being UCAR's file byte for byte.

CPU only: configuration resolution and file reads.
"""
from __future__ import annotations

import hashlib
import io
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from woof import optin
from woof.hex import licence_gate
from woof.hex.mpasphys.driver_v842 import resolve_namelist

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "optional" / "noahmp_v5"
UCAR_LICENSE_SHA256 = "bd58c64131e08711ea7eb436f7a9520187626e6dcd0550fd6947f3060697d212"


def _config(backends: str = ""):
    text = "&physics\nconfig_physics_suite='mesoscale_reference'\nconfig_lsm_scheme='sf_noahmp'\n/\n"
    if backends:
        text += f"&hex_mpasphys\n{backends}/\n"
    return resolve_namelist(text)


def _arguments(*opt_in: str) -> SimpleNamespace:
    return SimpleNamespace(licence_opt_in=list(opt_in) or None)


@pytest.fixture(autouse=True)
def _no_ambient_opt_in(monkeypatch):
    monkeypatch.delenv(licence_gate.ENVIRONMENT, raising=False)
    monkeypatch.delenv("WOOF_OPTIONAL_ROOT", raising=False)
    # optin.load puts the package's directory on sys.path; keep that, and any module it imports, in this test
    monkeypatch.setattr(sys, "path", list(sys.path))
    before = set(sys.modules)
    import woof.hex.mpasphys as mpasphys
    import woof.hex.mpasphys.rrfs as rrfs
    from woof.hex.mpasphys import framework_init_v842, resident_v842, route_table
    from woof.hex.mpasphys.rrfs import framework_init_rrfs
    had = hasattr(mpasphys, "noahmp_v842")
    had_rrfs = hasattr(rrfs, "noahmp")
    monkeypatch.setattr(route_table, "REGISTERED_TARGETS", dict(route_table.REGISTERED_TARGETS))
    from woof.hex.mpasphys import wrf_hydro_v842
    monkeypatch.setattr(wrf_hydro_v842, "SCHEMES", dict(wrf_hydro_v842.SCHEMES))
    monkeypatch.setattr(wrf_hydro_v842, "BUILDS", dict(wrf_hydro_v842.BUILDS))
    monkeypatch.setattr(framework_init_rrfs, "LAND_SURFACE_INITIALIZERS",
                        dict(framework_init_rrfs.LAND_SURFACE_INITIALIZERS))
    # the package registers its resident slot and its init as it loads: each test starts and ends without them
    monkeypatch.setattr(resident_v842, "RESIDENT_SCHEMES", dict(resident_v842.RESIDENT_SCHEMES))
    monkeypatch.setattr(framework_init_v842, "LAND_SURFACE_INITIALIZERS",
                        dict(framework_init_v842.LAND_SURFACE_INITIALIZERS))
    yield
    for name in set(sys.modules) - before:
        if name == "woof_noahmp_v5" or name.startswith("woof_noahmp_v5.") or name in (
                "woof.hex.mpasphys.noahmp_v842", "woof.hex.mpasphys.rrfs.noahmp"):
            sys.modules.pop(name, None)
    if not had and hasattr(mpasphys, "noahmp_v842"):
        delattr(mpasphys, "noahmp_v842")
    if not had_rrfs and hasattr(rrfs, "noahmp"):
        delattr(rrfs, "noahmp")


def test_the_licence_is_ucars_file_byte_for_byte():
    if not PACKAGE.is_dir():
        pytest.skip("optional/ is only in a source checkout")
    assert hashlib.sha256((PACKAGE / "LICENSE").read_bytes()).hexdigest() == UCAR_LICENSE_SHA256
    notice = " ".join((PACKAGE / "NOTICE.md").read_text(encoding="utf-8").split())
    assert "Research Applications Laboratory" in notice and "not the Apache License 2.0" in notice
    assert "f34984b2c89353cf31c235b08d3b4acd96b37bb3" in notice and UCAR_LICENSE_SHA256 in notice


def test_only_naming_the_terms_enables_the_package(monkeypatch):
    if not optin.present("noahmp_v5"):
        pytest.skip("optional/ is only in a source checkout")
    assert "--licence-opt-in ucar-noahmp" in optin.unavailable_reason("noahmp_v5")
    monkeypatch.setenv(licence_gate.ENVIRONMENT, "1")
    assert optin.unavailable_reason("noahmp_v5") is not None
    monkeypatch.setenv(licence_gate.ENVIRONMENT, "ucar-noahmp")
    assert optin.unavailable_reason("noahmp_v5") is None
    monkeypatch.delenv(licence_gate.ENVIRONMENT)
    assert optin.unavailable_reason("noahmp_v5", licence_named=True) is None
    with pytest.raises(optin.OptInUnavailable, match="ucar-noahmp"):
        optin.load("noahmp_v5")
    assert optin.load("noahmp_v5", licence_named=True).LICENSE_SHA256 == UCAR_LICENSE_SHA256


def test_without_the_opt_in_sf_noahmp_is_still_refused_by_name():
    for backends in ("", "config_lsm_backend='hex-cuda'\n"):
        with pytest.raises(licence_gate.LicenceRefusal) as refused:
            licence_gate.admit(_config(backends), _arguments(), environ={})
        text = str(refused.value)
        assert "land_surface=sf_noahmp" in text and "--licence-opt-in ucar-noahmp" in text
        assert "optional/noahmp_v5" in text


def test_hex_cuda_names_the_package_that_does_not_carry_the_port_yet():
    if licence_gate.optional_port("noahmp_v842", "ucar-noahmp-v5") is not None:
        pytest.skip("this checkout's optional package carries the port")
    with pytest.raises(licence_gate.LicenceRefusal) as refused:
        licence_gate.admit(_config("config_lsm_backend='hex-cuda'\n"), _arguments("ucar-noahmp"), environ={})
    text = str(refused.value)
    assert "woof.hex.mpasphys.noahmp_v842" in text and "hold ucar-noahmp-v5" in text
    expected = ("which does not carry this one yet" if optin.present("noahmp_v5")
                else "which this tree does not have")
    assert "optional/noahmp_v5" in text and expected in text


def test_a_tree_without_the_package_refuses_as_every_distribution(monkeypatch, tmp_path):
    monkeypatch.setenv("WOOF_OPTIONAL_ROOT", str(tmp_path))
    assert not optin.present("noahmp_v5")
    assert licence_gate.optional_port("noahmp_v842", "ucar-noahmp-v5") is None
    with pytest.raises(licence_gate.LicenceRefusal, match="which this tree does not have"):
        licence_gate.admit(_config("config_lsm_backend='hex-cuda'\n"), _arguments("ucar-noahmp"), environ={})
    # native-cpu with the opt-in is admitted as before (the user's own MPAS build runs it)
    stream = io.StringIO()
    admitted = licence_gate.admit(_config(), _arguments("ucar-noahmp"), stream=stream, environ={})
    assert admitted.receipt()["licence_opt_in"][0]["backend"] == "native-cpu"


def test_a_port_the_package_carries_is_what_cuda_entries_resolve_to(monkeypatch, tmp_path):
    """A stand-in package (not the real port) with one PORTS row: the opted-in run registers it by the table's
    module name, and only then."""
    package = tmp_path / "noahmp_v5" / "woof_noahmp_v5"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text('# WOOF-OPTIN: noahmp-v5\nPORTS: dict[str, str] = {"noahmp_v842": "core"}\n'
                                         'LICENSE_SHA256 = "stand-in"\n')
    (package / "core.py").write_text("# WOOF-OPTIN: noahmp-v5\nSTAND_IN = True\n")
    monkeypatch.setenv("WOOF_OPTIONAL_ROOT", str(tmp_path))
    for name in [n for n in sys.modules if n == "woof_noahmp_v5" or n.startswith("woof_noahmp_v5.")]:
        monkeypatch.delitem(sys.modules, name)
    qualified = "woof.hex.mpasphys.noahmp_v842"
    import woof.hex.mpasphys as mpasphys
    assert qualified not in sys.modules and not hasattr(mpasphys, "noahmp_v842")

    assert licence_gate.optional_port("noahmp_v842", "ucar-noahmp-v5") == "core"
    with pytest.raises(licence_gate.LicenceRefusal):
        licence_gate.admit(_config("config_lsm_backend='hex-cuda'\n"), _arguments(), environ={})
    assert qualified not in sys.modules and "woof_noahmp_v5" not in sys.modules
    stream = io.StringIO()
    admitted = licence_gate.admit(_config("config_lsm_backend='hex-cuda'\n"), _arguments("ucar-noahmp"),
                                  stream=stream, environ={})
    assert sys.modules[qualified].STAND_IN and mpasphys.noahmp_v842 is sys.modules[qualified]
    assert "the hex-cuda port in this build" in stream.getvalue()
    assert admitted.receipt()["licence_opt_in"][0]["backend"] == "hex-cuda"


def test_a_package_whose_ports_are_not_a_literal_is_refused_by_name(monkeypatch, tmp_path):
    package = tmp_path / "noahmp_v5" / "woof_noahmp_v5"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("# WOOF-OPTIN: noahmp-v5\nPORTS = dict(noahmp_v842='core')\n")
    monkeypatch.setenv("WOOF_OPTIONAL_ROOT", str(tmp_path))
    with pytest.raises(licence_gate.LicenceRefusal, match="PORTS as a literal"):
        licence_gate.admit(_config("config_lsm_backend='hex-cuda'\n"), _arguments("ucar-noahmp"), environ={})


def test_the_resident_slot_and_init_register_only_when_the_package_loads():
    if not optin.present("noahmp_v5"):
        pytest.skip("optional/ is only in a source checkout")
    from woof.hex.mpasphys import framework_init_v842, resident_v842
    config = _config("config_lsm_backend='hex-cuda'\n")
    assert "sf_noahmp" not in resident_v842.RESIDENT_SCHEMES["land_surface"]
    assert "sf_noahmp" not in framework_init_v842.LAND_SURFACE_INITIALIZERS
    with pytest.raises(licence_gate.LicenceRefusal):
        licence_gate.admit(config, _arguments(), environ={})
    assert "sf_noahmp" not in resident_v842.RESIDENT_SCHEMES["land_surface"]
    admitted = licence_gate.admit(config, _arguments("ucar-noahmp"), stream=io.StringIO(), environ={})
    assert "sf_noahmp" in resident_v842.RESIDENT_SCHEMES["land_surface"]
    assert "sf_noahmp" in resident_v842.RESIDENT_SCHEMES["seaice"]
    assert framework_init_v842.LAND_SURFACE_INITIALIZERS["sf_noahmp"].__module__ == "woof_noahmp_v5.noahmp_v842"
    assert sys.modules["woof.hex.mpasphys.noahmp_v842"].SCHEME == "sf_noahmp"
    assert admitted.receipt()["licence_opt_in"][0]["backend"] == "hex-cuda"


def _rrfs_config(table_key="mpasphys_rrfs"):
    text = ("&physics\nconfig_physics_suite='convection_permitting'\nconfig_lsm_scheme='sf_noahmp'\n/\n"
            "&hex_mpasphys\nconfig_lsm_backend='hex-cuda'\n/\n")
    from woof.hex.mpasphys.rrfs.driver_rrfs import resolve_namelist as resolve_rrfs
    return resolve_rrfs(text, default_backend="hex-cuda", table_key=table_key)


def test_the_rrfs_port_registers_only_when_the_package_loads():
    if not optin.present("noahmp_v5"):
        pytest.skip("optional/ is only in a source checkout")
    from woof.hex.mpasphys import route_table
    from woof.hex.mpasphys.resident_v842 import ported_route_refusal
    from woof.hex.mpasphys.rrfs import framework_init_rrfs
    from woof.hex.mpasphys.runtime_v842 import framework_only
    config = _rrfs_config()
    if not framework_only(config):
        pytest.skip("the ported RRFS framework is not in this distribution")
    assert config.selectors["land_surface"] == "sf_noahmp" and config.selectors["seaice"] == "sf_noahmp"
    assert not any(t.get("land_surface") == "sf_noahmp" for t in route_table.resident_targets(config))
    assert "sf_noahmp" not in framework_init_rrfs.LAND_SURFACE_INITIALIZERS
    with pytest.raises(licence_gate.LicenceRefusal):
        licence_gate.admit(config, _arguments(), environ={})
    assert "woof.hex.mpasphys.rrfs.noahmp" not in sys.modules
    admitted = licence_gate.admit(config, _arguments("ucar-noahmp"), stream=io.StringIO(), environ={})
    port = sys.modules["woof.hex.mpasphys.rrfs.noahmp"]
    assert port.__name__ == "woof_noahmp_v5.rrfs_noahmp" and port.tree_for(config) == "rrfs-1d6e370e"
    assert framework_init_rrfs.LAND_SURFACE_INITIALIZERS["sf_noahmp"] is port.initialize
    targets = [t for t in route_table.resident_targets(config) if t.get("land_surface") == "sf_noahmp"]
    assert targets and all(dict(t, land_surface="sf_noah") in [dict(r) for r in route_table.resident_targets(config)]
                           for t in targets)
    assert ported_route_refusal(admitted) is None
    assert admitted.receipt()["licence_opt_in"][0]["component"] == "noahmp-v5-rrfs"
    # 44c0849 lists convection_permitting's schemes among its targets (upstream 1.2.13), Noah-MP included
    other = _rrfs_config("mpasphys_rrfs_44c0849")
    admitted = licence_gate.admit(other, _arguments("ucar-noahmp"), stream=io.StringIO(), environ={})
    assert port.tree_for(other) == "mpas-v842"
    from woof.hex.mpasphys.resident_v842 import _resident_gaps
    assert _resident_gaps(admitted) == []


def _hrrrv5_noahmp(table_key="mpasphys_rrfs_44c0849"):
    from woof.hex.mpasphys.rrfs.driver_rrfs import resolve_namelist as resolve_rrfs
    text = ("&physics\nconfig_physics_suite='hrrrv5'\nconfig_lsm_scheme='sf_noahmp'\n/\n"
            "&hex_mpasphys\nconfig_lsm_backend='hex-cuda'\n/\n")
    return resolve_rrfs(text, default_backend="hex-cuda", table_key=table_key)


def test_hrrrv5_with_noahmp_runs_resident_on_the_default_rrfs_row_only_when_the_package_loads():
    if not optin.present("noahmp_v5"):
        pytest.skip("optional/ is only in a source checkout")
    from woof.hex.mpasphys import route_table
    from woof.hex.mpasphys.resident_v842 import _resident_gaps
    from woof.hex.mpasphys.runtime_v842 import framework_only
    config = _hrrrv5_noahmp()
    if not framework_only(config):
        pytest.skip("the ported RRFS framework is not in this distribution")
    assert config.table_key == "mpasphys_rrfs_44c0849" and config.selectors["seaice"] == "sf_noahmp"
    # the fork's driver_seaice sf_noahmp case runs on the device (the suite table's rrfs.noah_seaice entry)
    assert str(config.backends["seaice"]) == "hex-cuda" and str(config.backends["land_surface"]) == "hex-cuda"
    ruc = [dict(t) for t in route_table.resident_targets(config) if t.get("land_surface") == "sf_ruc"]
    assert ruc and not any(t.get("land_surface") == "sf_noahmp" for t in route_table.resident_targets(config))
    with pytest.raises(licence_gate.LicenceRefusal):
        licence_gate.admit(config, _arguments(), environ={})
    admitted = licence_gate.admit(config, _arguments("ucar-noahmp"), stream=io.StringIO(), environ={})
    assert admitted.receipt()["licence_opt_in"][0]["component"] == "noahmp-v5-rrfs-44c0849"
    noahmp = [dict(t) for t in route_table.resident_targets(config) if t.get("land_surface") == "sf_noahmp"]
    assert sorted(map(sorted, (dict(t, land_surface="sf_ruc").items() for t in noahmp))) == \
        sorted(map(sorted, (t.items() for t in ruc)))
    assert _resident_gaps(admitted) == []
    assert sys.modules["woof.hex.mpasphys.rrfs.noahmp"].tree_for(admitted) == "mpas-v842"


def test_the_rrfs_fork_header_is_the_forks_translation():
    if not optin.present("noahmp_v5"):
        pytest.skip("optional/ is only in a source checkout")
    optin.load("noahmp_v5", licence_named=True)
    from woof_noahmp_v5 import column
    fork = column.HEADERS["rrfs-1d6e370e"].read_text()
    assert "RRFSx/MPAS-Model 1d6e370e7b43a332074809f170532a216c2212fb" in fork.splitlines()[1]
    # the fork's Q2MXY (EnergyVarOutTransferMod.F90:139): the mixing ratio of the 2 m specific humidity
    assert "NMP_FDIV(noahmp.energy.state.spechumidity2m, NMP_FSUB(1.0f, noahmp.energy.state.spechumidity2m))" in fork
    assert "spechumidity2m, NMP_FSUB" not in column.HEADERS["mpas-v842"].read_text()


def test_wrf_hydro_couples_noahmp_only_when_the_package_loads():
    if not optin.present("noahmp_v5"):
        pytest.skip("optional/ is only in a source checkout")
    from woof.hex.mpasphys import wrf_hydro_v842
    layout = SimpleNamespace(configs={})
    config = _config("config_lsm_backend='hex-cuda'\n")
    refused = wrf_hydro_v842.refusal(None, config, layout, moving=None, execution=None)
    assert refused is not None and "'sf_noahmp' carries no WRF_HYDRO hook" in refused
    licence_gate.admit(config, _arguments("ucar-noahmp"), stream=io.StringIO(), environ={})
    assert wrf_hydro_v842.SCHEMES["sf_noahmp"] == 4 and "-DWRF_HYDRO" in wrf_hydro_v842.BUILDS["sf_noahmp"]
    assert wrf_hydro_v842.refusal(None, config, layout, moving=None, execution=None) is None
    rrfs = _rrfs_config()
    licence_gate.admit(rrfs, _arguments("ucar-noahmp"), stream=io.StringIO(), environ={})
    assert "mpasphys_rrfs" in wrf_hydro_v842.refusal(None, rrfs, layout, moving=None, execution=None)
    from woof_noahmp_v5 import column, noahmp_v842
    assert noahmp_v842.HYDRO_TREES[0] in column.HEADERS
