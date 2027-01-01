"""IFS SPP's table and law (woof.ensemble.ifs_spp) word for word against OpenIFS CY48R1.1's own definition.

tests/data/ifs_spp_oracle/define_spp_ifs.txt is DEFINE_SPP_IFS and UPDATE_MU_SPP_PERTN run as the OpenIFS objects
(tools/ifs_spp_oracle), every real as its binary64 bit pattern.  Checked: every defined perturbation, in order, with
its amplitudes, the Gaussian mean the IFS applies, the log-normal flag, distribution, seed offsets, random-field
count, radiation grid, shared field, and the pattern's tau, sdev and correlation length.  The law: a log-normal
factor with ln1 has mean 1; the additive rows are refused by name.
"""
import struct
from pathlib import Path

import numpy as np
import pytest

from woof.ensemble import ifs_spp

FIXTURE = Path(__file__).resolve().parent / "data" / "ifs_spp_oracle" / "define_spp_ifs.txt"


def _word(token):
    return struct.unpack(">d", bytes.fromhex(token))[0]


def _rows():
    out = []
    for line in FIXTURE.read_text().splitlines():
        t = line.split()
        head = {"label": t[1], "idistr": int(t[2]), "nmag": int(t[3]), "ln1": t[4] == "T", "nrf": int(t[5]),
                "radgrid": t[6] == "T", "shares": None if t[7].startswith("?") else t[7]}
        rest = t[8:]
        head["xmag"] = tuple(_word(w[1:]) for w in rest if w[0] == "x" and not w.startswith("xlcor"))
        head["mu"] = tuple(_word(w[1:]) for w in rest if w[0] == "m")
        head["seeds"] = tuple(int(w[1:]) for w in rest if w[0] == "s" and not w.startswith("sdev"))
        for key in ("tau", "sdev", "xlcor"):
            head[key] = _word(next(w[len(key):] for w in rest if w.startswith(key)))
        out.append(head)
    return out


def test_the_table_is_define_spp_ifs_word_for_word():
    rows = _rows()
    assert [r["label"] for r in rows] == [p.label for p in ifs_spp.IFS_SPP_PARAMETERS]
    for r, p in zip(rows, ifs_spp.IFS_SPP_PARAMETERS):
        assert p.xmag == r["xmag"] and len(p.xmag) == r["nmag"], p.label
        assert [struct.pack(">d", m) for m in p.mu] == [struct.pack(">d", m) for m in r["mu"]], p.label
        assert (p.ln1, p.idistr, p.seed_offsets, p.nrf, p.radgrid, p.shares) == (
            r["ln1"], r["idistr"], r["seeds"], r["nrf"], r["radgrid"], r["shares"]), p.label
        assert (ifs_spp.TAU_S, ifs_spp.SDEV, ifs_spp.XLCOR_M) == (r["tau"], r["sdev"], r["xlcor"])
    assert ifs_spp.BY_LABEL["HSDT"].xmag == (0.52,)


def test_the_log_normal_factor_has_mean_one_and_additive_rows_are_refused():
    psi = np.random.default_rng(0).standard_normal(2_000_000)
    f = ifs_spp.factor("HSDT", psi)
    assert abs(f.mean() - 1.0) < 2e-3 and np.all(f > 0)
    assert ifs_spp.factor("CFM", psi[:10], magnitude=1).shape == (10,)
    with pytest.raises(ValueError, match="additively"):
        ifs_spp.factor("CUDUDV", psi)
    with pytest.raises(ValueError, match="no IFS SPP parameter"):
        ifs_spp.factor("NOPE", psi)
    with pytest.raises(ValueError, match="amplitude"):
        ifs_spp.factor("HSDT", psi, magnitude=1)
