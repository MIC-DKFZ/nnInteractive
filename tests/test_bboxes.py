"""Tests for the refinement bbox planning (nnInteractive/utils/bboxes.py).

``generate_bounding_boxes`` covers the changed region of a prediction with patch-sized boxes. When its greedy cover
leaves voxels uncovered (or the recursion gets too deep), ``random_sampling_fallback`` places the remaining boxes on
randomly sampled voxels. That sampling must be reproducible (same mask, same boxes) and must not draw from the global
numpy RNG, whose sequence belongs to the caller (benchmarks draw their prompts from it).

Run with ``pytest tests/test_bboxes.py``.
"""

import numpy as np
import pytest
import torch

import nnInteractive.utils.bboxes as bboxes_module
from nnInteractive.utils.bboxes import generate_bounding_boxes

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
BBOX_SIZE = (32, 32, 32)
MARGIN = (4, 4, 4)


def sparse_mask(device):
    """Scattered voxels plus a blob: the greedy cover only gets the grid candidates, the fallback the rest."""
    rng = np.random.default_rng(0)
    mask = rng.random((96, 96, 96)) < 0.002
    mask[20:50, 30:70, 40:60] = True
    return torch.from_numpy(mask.astype(np.uint8)).to(device)


def off_grid_mask(device):
    """Two voxels that no stride-16 or stride-8 grid starting at the mask's min corner hits, so with max_depth=0
    generate_bounding_boxes gives up the recursion and calls the fallback directly."""
    mask = torch.zeros((64, 64, 64), dtype=torch.uint8, device=device)
    mask[3, 41, 7] = 1
    mask[40, 5, 43] = 1
    return mask


CASES = {
    "greedy_then_fallback": (sparse_mask, {"stride": "auto", "max_depth": 3}),
    "max_depth_fallback": (off_grid_mask, {"stride": (16, 16, 16), "max_depth": 0}),
}


def plan(make_mask, kwargs, device):
    return generate_bounding_boxes(make_mask(device), BBOX_SIZE, margin=MARGIN, **kwargs)


@pytest.fixture
def fallback_calls(monkeypatch):
    """Count the fallback calls, so each case proves it exercised the random sampling."""
    calls = []
    orig = bboxes_module.random_sampling_fallback

    def counting(*args, **kwargs):
        calls.append(1)
        return orig(*args, **kwargs)

    monkeypatch.setattr(bboxes_module, "random_sampling_fallback", counting)
    return calls


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("case", list(CASES))
def test_fallback_is_reproducible_and_independent_of_the_global_seed(case, device, fallback_calls):
    make_mask, kwargs = CASES[case]
    results = []
    for global_seed in (0, 1, 2):
        np.random.seed(global_seed)
        results.append(plan(make_mask, kwargs, device))
    assert len(fallback_calls) == 3
    assert results[0] == results[1] == results[2]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("case", list(CASES))
def test_fallback_leaves_the_global_rng_alone(case, device, fallback_calls):
    make_mask, kwargs = CASES[case]
    np.random.seed(123)
    plan(make_mask, kwargs, device)
    after = np.random.random(4)
    np.random.seed(123)
    assert len(fallback_calls) == 1
    np.testing.assert_array_equal(after, np.random.random(4))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("case", list(CASES))
def test_boxes_cover_every_mask_voxel(case, device, fallback_calls):
    """Each box marks its interior (box shrunk by the margin, clipped to the mask) as covered; together the interiors
    must contain every nonzero voxel."""
    make_mask, kwargs = CASES[case]
    mask = make_mask(device)
    boxes = plan(make_mask, kwargs, device)
    assert len(fallback_calls) == 1
    covered = torch.zeros_like(mask)
    for box in boxes:
        covered[tuple(slice(max(0, lb + m), min(s, ub - m)) for (lb, ub), m, s in zip(box, MARGIN, mask.shape))] = 1
    assert not (mask.bool() & ~covered.bool()).any()
