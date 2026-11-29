"""The Metal MYNN arena (workers * stride bytes) must fit MLX's int32 element limit."""
from woof.hex.mpasphys.bl_mynn_v842 import _compact_workers


def test_metal_arena_stays_under_the_int32_limit():
    stride = 99088          # 55 levels
    workers = _compact_workers(28309, stride, 40, 100 * 2**30, metal=True)
    assert workers % 64 == 0 and workers >= 64
    assert workers * stride <= 2**31 - 1
    # a mesh that fits is unchanged: a worker per column
    assert _compact_workers(14751, stride, 40, 100 * 2**30, metal=True) == ((14751 + 63) // 64) * 64


def test_cuda_cap_is_unchanged():
    assert _compact_workers(28309, 99088, 84, 40 * 2**30, metal=False) == 128 * 84 // 64 * 64
