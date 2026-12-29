"""The nest edge into Milbrandt-Yau takes the scheme's own air density, and only where the scheme's repair is on
(host only; the numbers are compared in tests/test_milbrandt_nest_edge_gpu.py)."""
import pytest

from woof import physics_repairs
from woof.core import kernels, microphysics_transition as mt

OLD, NEW = kernels.MY2_EDGE_DRY_EDIT


@pytest.mark.parametrize("on", [True, False])
def test_only_a_milbrandt_target_with_the_repair_on_asks_for_it(monkeypatch, on):
    monkeypatch.setattr(physics_repairs, "repairs_on", lambda: on)
    assert mt._my2_edge_defines(9) == (((kernels.MY2_EDGE_DRY_DEFINE, 1),) if on else ())
    assert mt._my2_edge_defines(8) == mt._my2_edge_defines(18) == ()


def test_the_launcher_asks_for_it_by_the_target_scheme():
    import inspect
    assert "+ _my2_edge_defines(contract.target_mp_physics))" in inspect.getsource(mt.launch_microphysics_edge_field)


def test_the_unit_changes_in_one_statement():
    define = ((kernels.MY2_EDGE_DRY_DEFINE, 1),)
    theta = (("GPUWM_USE_THETA_M", 1),)
    plain = kernels.module_source_int_defines("nest_microphysics", theta)
    dry = kernels.module_source_int_defines("nest_microphysics", define + theta)
    assert OLD in plain and NEW not in plain
    assert dry == plain.replace(OLD, NEW).replace("#define GPUWM_USE_THETA_M", f"#define {define[0][0]} 1\n#define GPUWM_USE_THETA_M", 1)
    assert "#define RVOVRD" in dry[:dry.index(NEW)] or "RVOVRD =" in dry[:dry.index(NEW)]
    fast = mt.fast_edge_source(define)
    assert NEW in fast and fast == mt.fast_edge_source().replace(OLD, NEW)


def test_the_density_is_the_one_the_scheme_takes():
    """milbrandt2.cu's MY2_DRY, in the words of the edge."""
    text = kernels.module_source("milbrandt2")
    assert "#define MY2_DRY(t, q) ((287.0f * (t)) * (1.0f + RVOVRD * (q)))" in text
    assert "float de = pr / MY2_DRY(t, Q[gid]);" in text
    assert NEW.split("pr / ")[1].strip() == "((287.0f * t) * (1.0f + RVOVRD * qv));"
