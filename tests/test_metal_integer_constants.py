"""Integer constants made from floats: Metal's software floats are not constexpr, so the translator writes the value."""
import pytest

pytest.importorskip("clang.cindex", reason="the translator needs libclang (pip install libclang)")

from woof.backend import translate  # noqa: E402

UNIT = """
struct Table { static constexpr float low = -0x1.e666660000000p-1f; static constexpr float inverse = 0x1.0p+4f;
  static constexpr int start = %s; };
extern "C" __global__ void run(int* out) { out[0] = Table::start; }
"""


@pytest.mark.parametrize("value, want", [("((low) * (inverse))", "-15"), ("(int)(2.5 * 4.)", "10")])
def test_an_integer_constant_made_from_floats_is_folded(value, want):
    assert f"start = {want};" in translate.translate(UNIT % value, unit="integer_constant", retain_subnormals=True).msl


def test_a_size_is_not_a_floating_term():
    assert "sizeof" in translate.translate(UNIT % "sizeof(low)", unit="size_constant", retain_subnormals=True).msl


def test_one_that_does_not_fold_is_refused_here_and_not_by_apples_compiler():
    unit = (UNIT % "__builtin_ffs((int)low)")
    with pytest.raises(translate.TranslationError, match="start: Metal needs an integer constant's value"):
        translate.translate(unit, unit="unfolded_constant", retain_subnormals=True)
