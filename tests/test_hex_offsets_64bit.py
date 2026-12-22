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
     r"edge\[\(t\*nl|define Q\(s,k,c,nl,nc\) \(\(\(s\)|\bint \w+ *= *Q\("),
    ("hex/cuda_monotonic_rrfs.py", "((long long)((s)*nl+(k))*nc+(c))", r"define Q\(s,k,c\) \(\(\(s\)|\bint \w+ *= *Q\("),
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


def test_a_species_pass_past_the_int_limit_is_refused_by_name(monkeypatch):
    """The monotonic transport still indexes in int, so the pass width is bounded."""
    from types import SimpleNamespace

    from woof.hex import cuda_transport_v841 as transport

    mesh = dict(nlev=50, ncells=600_000, nedges=1_800_000)
    all_in_one = transport.limiter_species_per_pass(25, SimpleNamespace(fct_scale_parts=1), **mesh)
    assert all_in_one == 25
    with pytest.raises(ValueError, match=r"at most 23 species per pass.*more GPUs"):
        transport.refuse_wide_pass(all_in_one, **mesh)
    transport.refuse_wide_pass(23, **mesh)
    with pytest.raises(ValueError, match="32-bit limit"):
        transport.refuse_wide_pass(24, **mesh)
    # One GPU's own pass width stays inside the limit on the same mesh.
    monkeypatch.delenv("WOOF_HEX_LIMITER_SPECIES_PER_PASS", raising=False)
    transport.refuse_wide_pass(transport.limiter_species_per_pass(25, **mesh), **mesh)


def test_both_transport_routes_check_the_pass_width():
    text = (WOOF / "hex/cuda_transport_v841.py").read_text()
    plans = text.split("passes, copies = _species_work(cp, old,")
    assert len(plans) == 3
    assert all(part.rstrip().endswith("refuse_wide_pass(per_pass, nlev, ncells, nedges)") for part in plans[:2])
