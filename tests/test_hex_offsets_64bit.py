"""Offsets into whole-mesh workspaces and species stacks are formed in 64 bits.

The hex Kain-Fritsch and Tiedtke columns, the RRFS scalar transport, MICM
chemistry, the chemistry column mixing and the KF-CuP packing each launch
over the whole mesh with many slots per cell.  An int product wraps past
2**31 elements (8 GiB of float32) and pointed outside the array.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

WOOF = Path(__file__).resolve().parents[1] / "woof"


@pytest.mark.parametrize("name, wanted, refused", [
    ("hex/mpasphys/kain_fritsch_v842.py", "p+(long long)used*stride", r"p\+used\*stride"),
    ("hex/mpasphys/tiedtke_v842.py", "data[(long long)index * stride]",
     r"(data\[index|data \+ \(i - 1\)|f \+ nf|i \+ ni|b \+ nb) ?\* stride"),
    ("hex/cuda_transport_rrfs.py", "edge[(long long)(t*nl+k)*ne+e]",
     r"edge\[\(t\*nl|define Q\(s,k,c,nl,nc\) \(\(\(s\)"),
    ("hex/cuda_monotonic_rrfs.py", "((long long)((s)*nl+(k))*nc+(c))", r"define Q\(s,k,c\) \(\(\(s\)"),
    ("chem_micm.py", "conc[(long long)cell * NS + i]", r"conc\[cell|params \+ cell"),
    ("hex/chem_transport.cu", "long long plane=(long long)nz*nc", r"int plane|q\[s\*nz|int j="),
    ("core/kernels/kfcup.cu", "lev[(size_t)11*cells+i]", r"lev\[\d+\*cells"),
])
def test_the_offset_starts_from_64_bits(name, wanted, refused):
    text = (WOOF / name).read_text()
    assert wanted in text
    assert re.findall(refused, text) == []


@pytest.mark.parametrize("words_per_level, extra, nz, cells", [
    (112, 1, 55, 349_000), (58, 25, 55, 668_000)])
def test_the_int_product_wrapped_at_the_documented_mesh(words_per_level, extra, nz, cells):
    """Kain-Fritsch and Tiedtke arenas at 55 levels."""
    words = words_per_level * nz + extra
    assert words * (cells - 2_000) < 2**31 <= words * (cells + 2_000)
