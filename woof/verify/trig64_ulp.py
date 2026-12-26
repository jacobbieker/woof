"""How far a correctly rounded trig route lands from the glibc-exact oracle words.

The routes that compile ``cr_trig64_g239.cuh`` in place of the opt-in glibc 2.39
transcription (corrected-mode E3SM flux and orbital albedo) are within 1 ulp of
glibc per call, not word-exact. These count the words that differ and their
largest distance in binary64 ulps, so a gate can pin both.
"""
from __future__ import annotations

import numpy as np


def ulp_distance(got, want) -> np.ndarray:
    """Binary64 ulp distance (sign-magnitude ordered: -0 and +0 are 0 apart), as float64; exact for
    operands of one sign; NaN pairs count 0."""
    g, w = np.asarray(got, np.float64), np.asarray(want, np.float64)
    mag = np.int64(0x7FFFFFFFFFFFFFFF)
    ag, aw = g.view(np.int64) & mag, w.view(np.int64) & mag
    same = (np.signbit(g) == np.signbit(w)) | (ag == 0) | (aw == 0)
    d = np.where(same, np.abs(ag - aw).astype(np.float64), ag.astype(np.float64) + aw.astype(np.float64))
    d = np.where(same & ((ag == 0) | (aw == 0)), (ag + aw).astype(np.float64), d)
    return np.where(np.isnan(g) & np.isnan(w), 0.0, d)


def summary(got, want) -> tuple[int, float]:
    """(words that differ, the largest ulp distance)."""
    d = ulp_distance(got, want)
    return int(np.count_nonzero(d)), float(d.max()) if d.size else 0.0
