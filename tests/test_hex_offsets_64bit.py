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

    from woof.hex import cuda_edge_hoist as hoist
    from woof.hex import cuda_transport_v841 as transport

    monkeypatch.setenv("WOOF_HEX_HOIST_LPT", "8")  # no card: nothing is timed
    monkeypatch.delenv("WOOF_HEX_LIMITER_SPECIES_PER_PASS", raising=False)
    mesh = dict(nlev=50, ncells=600_000, nedges=1_800_000)

    def size_a_pass(species, name="transport_edge_values_mono_hoist_v841"):
        return hoist.levels_per_thread(name, species * mesh["nedges"], mesh["nlev"], None, None)

    all_in_one = transport.limiter_species_per_pass(25, SimpleNamespace(fct_scale_parts=1), **mesh)
    assert all_in_one == 25
    for name in ("transport_edge_values_mono_hoist_v841", "transport_edge_values_hoist_v841"):
        with pytest.raises(ValueError, match=r"32-bit limit.*more GPUs"):
            size_a_pass(all_in_one, name)
    with pytest.raises(ValueError, match="32-bit limit"):
        size_a_pass(24)
    assert size_a_pass(23) == 8
    # One GPU's own pass width stays inside the limit on the same mesh.
    assert size_a_pass(transport.limiter_species_per_pass(25, **mesh)) == 8


def test_both_transport_routes_size_their_pass_first():
    """Each route's first launch over the species goes through levels_per_thread."""
    text = (WOOF / "hex/cuda_transport_v841.py").read_text()
    for name in ("transport_edge_values_hoist_v841", "transport_edge_values_mono_hoist_v841"):
        assert re.search(rf'levels_per_thread\(\s*"{name}", ntracers \* nedges, nlev,', text), name


def _narrowed(text):
    """Names declared as a 32-bit integer and set from the 64-bit ``Q`` position."""
    return re.findall(r"(?<!long )\b(?:unsigned|int)\s+(\w+)\s*=\s*\(?[^;]*\bQ\(", text)


@pytest.mark.parametrize("name, kernels", [
    ("hex/cuda_transport_rrfs.py", ("gsl_scalar_laplacian_rrfs", "gsl_scalar_filter4_rrfs", "scalar_finish_rrfs")),
    ("hex/cuda_monotonic_rrfs.py", ("mono_source_rrfs",))])
def test_the_rrfs_positions_are_stored_in_64_bits(name, kernels):
    """A 64-bit ``Q`` kept in an int wraps again: each of the four kernels holds it in a long long."""
    text = (WOOF / name).read_text()
    assert _narrowed(text) == []
    for kernel in kernels:
        start = text.index(f"void {kernel}(")
        end = text.find('extern "C"', start)
        body = text[start:end if end > 0 else len(text)]
        assert body.count("long long q=Q(") == 1, kernel
        assert _narrowed(body.replace("long long q=Q(", "int q=Q(")) == ["q"], kernel
