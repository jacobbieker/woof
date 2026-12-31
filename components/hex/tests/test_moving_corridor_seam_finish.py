"""The corridor's opt-in acute seam finish (``mesh.corridor.seam_finish: 'acute'``).

Default corridors keep their words and stitch: the generator is called with no words, geometry 2 is refused,
and :func:`woof.hex.moving_zone.build_insert_member` leaves the seam where the surgery put it.  The opt-in
builds frame and template with ``--geometry 2 --field steps`` and runs the acute finish on the seam generators
alone: every seam edge's dvEdge/dcEdge is lifted to SEAM_FINISH_TARGET and fixed generators never move."""
from __future__ import annotations

import numpy as np
import pytest

from woof.hex import moving_members, moving_zone
from woof.hex.moving_case import MovingCaseError

CORRIDOR = {"cross_track_km": 450.0}


def _block(**corridor):
    return {"mesh": {"fine_km": 3.0, "background_km": 48.0, "rings": [], "corridor": {**CORRIDOR, **corridor}}}


def test_a_default_corridor_is_built_as_it_always_was() -> None:
    assert moving_members.mesh_words(_block()) == []
    assert moving_members.corridor_seam_finish(_block()) is None
    # Asked for (1.2.12), geometry 2 keeps the corridor's fixed rings as regions.
    assert moving_members.mesh_words({"mesh": {**_block()["mesh"], "generator": {"geometry": 2}}})[-2:] == ["--rings", "keep"]


def test_the_opt_in_builds_geometry_2_on_the_stepped_rings() -> None:
    case = _block(seam_finish="acute")
    assert moving_members.mesh_words(case) == ["--geometry", "2", "--field", "steps"]
    assert moving_members.mesh_words({"mesh": {**case["mesh"], "generator": {"geometry": 2}}}) == \
        ["--geometry", "2", "--field", "steps"]
    with pytest.raises(MovingCaseError, match="drop the generator block"):
        moving_members.mesh_words({"mesh": {**case["mesh"], "generator": {"geometry": 1}}})
    with pytest.raises(MovingCaseError, match="drop the generator block"):
        moving_members.mesh_words({"mesh": {**case["mesh"], "generator": {"geometry": 2, "ramp_onset": 1.0}}})
    with pytest.raises(MovingCaseError, match="seam_finish is 'acute' or absent"):
        moving_members.mesh_words(_block(seam_finish="obtuse"))


def test_the_stitch_refuses_an_unknown_finish() -> None:
    with pytest.raises(ValueError, match="seam_finish is None or 'acute'"):
        moving_zone.build_insert_member(np.zeros((1, 3)), np.zeros((1, 3)), (1, 0, 0), (1, 0, 0), {},
                                        inner_radius_km=1, outer_radius_km=2, fixed_spacing_km=1,
                                        seam_finish="smooth")


def _patch(seed=3, n=14, jitter=0.32):
    """A jittered triangular lattice on a 0.05-rad patch of the sphere; the middle third is free."""
    rng = np.random.default_rng(seed)
    h = 0.05 / n
    rows = []
    for j in range(n):
        for i in range(n):
            rows.append(((i + 0.5 * (j % 2)) * h, j * h * np.sqrt(3) / 2))
    xy = np.asarray(rows) - 0.025
    xy += rng.uniform(-jitter, jitter, xy.shape) * h
    points = moving_zone._unit(np.column_stack((np.ones(len(xy)), xy)))
    free = np.linalg.norm(xy, axis=1) < 0.012
    return points, free


def test_the_finish_lifts_every_seam_edge_and_moves_no_fixed_generator() -> None:
    points, free = _patch()
    fixed_before = points[~free].copy()
    centre = moving_zone._unit(points[free].mean(axis=0))
    _, before = moving_zone._seam_edges(points, free, centre)
    assert before.min() < moving_zone.SEAM_FINISH_TARGET
    report = moving_zone._finish_acute(points, free)
    _, after = moving_zone._seam_edges(points, free, centre)
    assert after.min() >= moving_zone.SEAM_FINISH_TARGET and report["min_q_after"] == after.min()
    assert report["edges_under_target_before"] == int((before < moving_zone.SEAM_FINISH_TARGET).sum())
    assert report["cells_moved"] > 0
    assert np.array_equal(points[~free], fixed_before)
    assert np.allclose(np.linalg.norm(points, axis=1), 1.0)


def test_the_jolt_check_takes_the_corridor_family_and_keeps_its_default(tmp_path) -> None:
    from woof.hex.cli import build_parser
    from woof.hex import moving_jolt_check

    parsed = build_parser().parse_args(["moving", "check", "--out", str(tmp_path)])
    assert parsed.family == "contracted" and parsed.seam_finish is None
    parsed = build_parser().parse_args(["moving", "check", "--family", "corridor", "--seam-finish", "acute"])
    assert parsed.family == "corridor" and parsed.seam_finish == "acute"
    with pytest.raises(ValueError, match="add --family corridor"):
        moving_jolt_check.run_check(tmp_path, device="cpu", seam_finish="acute")
    with pytest.raises(ValueError, match="unknown jolt check family"):
        moving_jolt_check.run_check(tmp_path, device="cpu", family="globe")
    case = moving_jolt_check.CORRIDOR_CASE
    assert moving_members.mesh_words(case) == [] and moving_members.corridor_seam_finish(case) is None


def test_the_finish_refuses_when_its_rounds_run_out_and_accepts_the_last_one() -> None:
    points, free = _patch()
    with pytest.raises(ValueError, match="after 0 rounds"):
        moving_zone._finish_acute(points.copy(), free, max_rounds=0)
    rounds = moving_zone._finish_acute(points.copy(), free)["rounds"]
    # converging on its last allowed round is not a refusal
    assert moving_zone._finish_acute(points.copy(), free, max_rounds=rounds)["rounds"] == rounds
