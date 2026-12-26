"""Metal has no derived classes: two statements on whole objects that the translator respells, and one it must not misread.

RRFS's NSSL two-moment scheme (woof/hex/mpasphys/rrfs/mp_nssl2m.py) uses all three.  Needs libclang, no Metal device.
"""
import pytest

pytest.importorskip("clang.cindex", reason="the translator needs libclang")

from woof.backend import translate  # noqa: E402


DERIVED_OBJECTS = """
struct Arena { unsigned char* data; unsigned long long offset; int width = 1; };
struct State { int native_error = 0; static constexpr int k = 3; float a = 2.f; float b; };
struct Column : State { Arena& arena; __device__ void go(const State& other) { a = other.a + arena.width; b = k; } };
extern "C" __global__ void run(unsigned char* parameters, unsigned char* ws, float* out) {
  Arena arena{ws,0}; Column column{{},arena}; column.go(*reinterpret_cast<const State*>(parameters));
  *reinterpret_cast<State*>(parameters)=column; out[0]=column.b+column.a; }
"""


def test_a_derived_struct_is_initialised_and_assigned_to_its_base():
    """RRFS's NSSL scheme keeps its module in a struct with a base (woof/hex/mpasphys/rrfs/mp_nssl2m.py)."""
    msl = translate.translate(DERIVED_OBJECTS, unit="derived_objects").msl
    assert "Column column{.arena = arena}" in msl
    assert "to.native_error = from.native_error; to.a = from.a; to.b = from.b;" in msl
    with pytest.raises(translate.TranslationError, match="initialises the base of 'Column' with values"):
        translate.translate(DERIVED_OBJECTS.replace("{{},arena}", "{{1},arena}"), unit="derived_values")


def test_a_number_array_of_template_size_is_not_a_pointer():
    """``int value[R]`` made its struct one per memory space, and every struct that returns it."""
    msl = translate.translate("""
template<int R> struct Index { int value[R]; };
template<class T, int R> struct Array { T* data = nullptr; int lo[R];
  __device__ void rebase(Index<R> lower) { for (int d=0; d<R; ++d) lo[d] = lower.value[d]; } };
__device__ float first(Array<float,1> a, Array<float,1> missing) { return missing.data ? 0.f : a.data[-a.lo[0]]; }
extern "C" __global__ void run(float* x) { constexpr int one = 1; int n = blockIdx.x;
  Array<float,1> a; a.data = x; a.rebase({n}); a.rebase({one}); x[1] = first(a, {}); }
""", unit="number_array").msl
    assert "struct Array { device T* data = nullptr;" in " ".join(msl.split())


def test_a_member_template_called_with_dependent_arguments_is_found():
    """``column.f<Phase>(context.driver)`` in a template: its device object once met a copy made for thread memory."""
    msl = translate.translate("""
struct Driver { float a; };
struct Column { float a = 2.f; template<int Phase> __device__ void go(Driver& saved, int n) { saved.a = a + Phase + n; } };
template<int Phase> __device__ void body(int c, Driver* all) { Column column{}; column.go<Phase>(all[c], 1); }
extern "C" __global__ void run(Driver* all) { body<0>(blockIdx.x, all); body<2>(1, all); }
""", unit="dependent_member").msl
    assert "void go(device Driver& saved, int n)" in msl


def test_an_integer_constant_made_from_floats_is_folded():
    """``constexpr int n = a * b;`` over floats: a subnormal-keeping unit's float arithmetic is not constexpr in Metal."""
    msl = translate.translate("""
struct Table { static constexpr float low = -0x1.e666660000000p-1f; static constexpr float inverse = 0x1.0p+4f;
  static constexpr int start = ((low) * (inverse)); };
extern "C" __global__ void run(int* out) { out[0] = Table::start; }
""", unit="integer_constant", retain_subnormals=True).msl
    assert "start = -15;" in msl
