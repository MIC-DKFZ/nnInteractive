"""Tests for the refinement patch that keeps the last interaction refined after AutoZoom
(``nnInteractiveInferenceSession._interaction_patch_if_uncovered``).

Run with ``pytest tests/test_refinement_planning.py``.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from nnInteractive.inference.inference_session import nnInteractiveInferenceSession

PATCH = (192, 192, 192)
MARGIN = nnInteractiveInferenceSession.REFINEMENT_PATCH_MARGIN


def session_with(center, patch_size=PATCH):
    """Only the attributes the method reads; no network, image or store."""
    session = nnInteractiveInferenceSession.__new__(nnInteractiveInferenceSession)
    session.new_interaction_centers = [list(center)]
    session.configuration_manager = SimpleNamespace(patch_size=list(patch_size))
    return session


def holds(bbox, center):
    return all(lb + m <= c < ub - m for (lb, ub), c, m in zip(bbox, center, MARGIN))


def hull_growth(hull, patch):
    return sum(max(hu, pu) - min(hl, pl) - (hu - hl) for (hl, hu), (pl, pu) in zip(hull, patch))


@pytest.mark.parametrize(
    "center",
    [
        (100 + 24, 300, 300),  # first interior voxel of the first box along axis 0
        (100 + 192 - 24 - 1, 300, 300),  # last interior voxel
        (500, 500, 500),  # interior of the second box
    ],
)
def test_no_patch_when_a_planned_patch_holds_the_interaction(center):
    bboxes = [[[100, 292], [200, 392], [200, 392]], [[420, 612], [420, 612], [420, 612]]]
    assert session_with(center)._interaction_patch_if_uncovered(bboxes) is None


@pytest.mark.parametrize("center", [(100 + 24 - 1, 300, 300), (100 + 192 - 24, 300, 300), (300, 10, 300)])
def test_patch_when_the_interaction_is_only_in_a_margin_or_outside(center):
    bboxes = [[[100, 292], [200, 392], [200, 392]]]
    patch = session_with(center)._interaction_patch_if_uncovered(bboxes)
    assert patch is not None
    assert [ub - lb for lb, ub in patch] == list(PATCH)
    assert holds(patch, center)


def test_patch_inside_the_hull_does_not_grow_it():
    # Two planned patches far apart; the interaction lies between them, where neither holds it.
    bboxes = [[[0, 192], [0, 192], [0, 192]], [[400, 592], [400, 592], [400, 592]]]
    center = (296, 296, 296)
    patch = session_with(center)._interaction_patch_if_uncovered(bboxes)
    assert holds(patch, center)
    assert hull_growth([[0, 592]] * 3, patch) == 0
    # inside a large hull the patch stays centered on the interaction
    assert patch == [[200, 392]] * 3


def test_patch_grows_the_hull_as_little_as_possible():
    """Brute force over every admissible lower bound per axis: the chosen patch reaches the minimal growth."""
    rng = np.random.default_rng(0)
    for _ in range(300):
        bboxes = []
        for _ in range(rng.integers(1, 4)):
            lb = rng.integers(-100, 600, size=3)
            bboxes.append([[int(x), int(x) + p] for x, p in zip(lb, PATCH)])
        center = [int(x) for x in rng.integers(-50, 800, size=3)]
        patch = session_with(center)._interaction_patch_if_uncovered(bboxes)
        if any(holds(b, center) for b in bboxes):
            assert patch is None
            continue
        assert holds(patch, center)
        hull = nnInteractiveInferenceSession._union_bboxes(*bboxes)
        for d in range(3):
            c, p, m = center[d], PATCH[d], MARGIN[d]
            (hl, hu), (pl, pu) = hull[d], patch[d]
            best = min(max(hu, lb + p) - min(hl, lb) for lb in range(c - p + m + 1, c - m + 1))
            assert max(hu, pu) - min(hl, pl) == best
