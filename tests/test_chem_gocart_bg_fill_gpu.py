"""wrf-gocart-bg's start-frame fill into a device-resident state (CuPy rows).

The reader is host arithmetic; this checks that its fields land word for
word in the card's prescribed oxidant rows, as the CAMS fill's do.
"""
import cupy

from tests.test_chem_gocart_bg_wrf481_parity import check_start_frame_fill


def test_start_frame_fill_into_device_rows(tmp_path, monkeypatch):
    check_start_frame_fill(tmp_path, monkeypatch, cupy)
