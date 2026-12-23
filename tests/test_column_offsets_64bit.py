"""Whole-domain arrays of a column scheme are indexed in 64 bits.

Deng (shcu 5), NSSL one-moment (mp 19, 21) and GFDL Eta radiation (ra 99)
launch the whole domain at once over arrays of many slots per column.  The
position was an int product, which wraps past 2**31 elements (8 GiB of
float32) and pointed outside the array.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest

KERNELS = Path(__file__).resolve().parents[1] / "woof/core/kernels"

def test_the_generator_writes_the_64_bit_offset():
    text = (KERNELS.parents[2] / "tools/gfdleta_wrf461_oracle/make_column_wrapper.py").read_text()
    assert text.count("floats+(size_t)c*{offsets['real']}") == 3
    assert "floats+c*" not in text and "integers+c*" not in text


def test_no_slot_product_is_formed_in_int():
    nssl = (KERNELS / "nssl1_driver.cuh").read_text()
    # Every slot term (species or velocity times the level count) is cast.
    slots = re.findall(r"cells(?:\[|\+)([^\]]*?NZ[^\],]*ncol)", nssl)
    assert len(slots) >= 19
    # off already is a size_t; its own +NZ*ncol is one field.
    assert [s for s in slots if "(size_t)" not in s and s != "off+NZ*ncol"] == []
    assert "size_t off=(size_t)" in nssl
    for tier in ("19", "21"):
        text = (KERNELS / f"nssl1_mp{tier}.cuh").read_text()
        assert re.findall(r"precalculated\[(?!\(size_t\))", text) == []
    deng = (KERNELS / "deng_support.cuh").read_text()
    assert re.findall(r"data\[(?!\(size_t\))", deng) == [] and "data+(size_t)offset*stride" in deng
    for name in ("gfdleta_column.cu", "gfdleta_column_l256.cu", "gfdleta_column_l1024.cu"):
        text = (KERNELS / name).read_text()
        assert not re.search(r"(floats|integers)\+c\*", text), name


@pytest.mark.parametrize("scheme, words, nz, columns", [
    ("deng", 125, 256, 67_200), ("nssl1 mp19", 27, 256, 311_000),
    ("nssl1 mp21", 22, 256, 382_000), ("gfdleta", 3627, 1, 592_100)])
def test_the_int_product_wraps_at_the_documented_size(scheme, words, nz, columns):
    """The arithmetic behind the changelog's sizes: int32 wraps, 64 bits do not."""
    offset = words * nz * columns
    assert offset > 2**31 - 1 > words * nz * (columns - columns // 50)
    assert int(np.array(offset, np.int64).astype(np.int32)) < 0
