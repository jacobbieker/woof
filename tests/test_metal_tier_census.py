"""tools/metal_translation_census.py --tiers takes every level-tiered unit (host)."""
import re


def test_the_tier_census_covers_every_level_macro_a_kernel_declares():
    """A new ``#ifndef <level macro>`` needs a row in tier_units() or a reason in
    UNTIERED_LEVEL_MACROS: its deeper builds can crash Metal's compiler."""
    from tools import metal_translation_census as census
    macros = set()
    for path in sorted((census.ROOT / "woof" / "core" / "kernels").glob("*.cu*")):
        macros |= set(re.findall(r"^\s*#\s*ifndef\s+(\w*(?:KMAX|MAX_LEV(?:ELS)?|MAX_?LAY(?:ERS)?|CAM_LEVELS|NZ|NZS|NZ_MAX))\s*$",
                                 path.read_text(encoding="utf-8", errors="replace"), re.M))
    from woof.core.kernels import LIFTABLE_LIMIT_DEFINES
    macros |= LIFTABLE_LIMIT_DEFINES
    covered = {key for _, defines in census.tier_units().values() for key, _ in defines}
    assert "WSM5_KMAX" in macros
    assert sorted(macros - covered - set(census.UNTIERED_LEVEL_MACROS)) == []


def test_every_tier_composes():
    from tools import metal_translation_census as census
    for name in census.tier_units():
        source, options = census._tier_unit(name)
        assert "__global__" in source and options, name


def test_the_deep_wsm7_and_wdm7_builds_are_the_ones_metal_loads():
    from tools import metal_translation_census as census
    deep = [dict(defines) for unit, defines in census.tier_units().values()
            if unit in ("wsm7", "wdm7") and max(dict(defines).values()) > 256]
    assert len(deep) == 4 and not any("GPUWM_COLUMN_WORKSPACE" in d for d in deep)
