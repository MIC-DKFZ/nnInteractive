"""Refinement patch fade (REFINEMENT_PATCH_FADE): with weight 1 everywhere it equals the plain argmax paste, the
weights are 1 in the interior and fall linearly over the margin, results stay binary, and errors in a patch's rim
are faded out."""

import numpy as np
import torch
from test_interaction_regions import SHAPE, make_image, make_session


def run(fade, margin):
    s = make_session("tensor", True, "cpu")
    s.REFINEMENT_PATCH_FADE = fade
    s.REFINEMENT_PATCH_MARGIN = margin
    s.set_image(make_image())
    s.set_target_buffer(np.zeros(SHAPE, dtype=np.uint8))
    out, planned = [], []
    plan = s._plan_refinement_bboxes
    s._plan_refinement_bboxes = lambda *a, **k: planned.append(plan(*a, **k)) or planned[-1]
    for point, positive in [((100, 85, 70), True), ((140, 95, 75), False), ((60, 80, 70), True)]:
        s.add_point_interaction(point, positive)
        out.append(s.target_buffer.copy())
    return out, planned, s


def test_weight_one_everywhere_equals_the_argmax_paste():
    # margin 0: every voxel is interior, w = 1, so w * p + (1 - w) * old = p and the threshold is the argmax
    ref, planned, _ = run(False, (0, 0, 0))
    got, _, s = run(True, (0, 0, 0))
    assert planned, "the script must reach the refinement"
    for a, b in zip(ref, got):
        np.testing.assert_array_equal(a, b)
    assert set(np.unique(s.target_buffer)) <= {0, 1}


def test_weights_are_one_inside_and_fall_linearly_over_the_margin():
    s = make_session("tensor", True, "cpu")
    s.REFINEMENT_PATCH_MARGIN = (24, 24, 24)
    p = s.configuration_manager.patch_size[0]
    w = s._refinement_fade_weights()[0].flatten()
    assert torch.all(w[24 : p - 24] == 1) and w[0] < 0.03 and w[-1] < 0.03
    assert torch.isclose(w[12], torch.tensor(1 - 11.5 / 24))
    assert torch.all(w[:24] < 1) and torch.all(torch.diff(w[:25]) > 0)
    assert torch.equal(w, w.flip(0))
    # the weights follow a margin change (cached per margin)
    s.REFINEMENT_PATCH_MARGIN = (12, 12, 12)
    assert torch.all(s._refinement_fade_weights()[0].flatten()[12 : p - 12] == 1)


def test_faded_results_are_binary():
    _, planned, s = run(True, (24, 24, 24))
    assert planned
    assert set(np.unique(s.target_buffer)) <= {0, 1}
    prev = s.interactions[s._get_prev_seg_channel()]
    assert set(torch.unique(prev).tolist()) <= {0.0, 1.0}


class RimNetwork(torch.nn.Module):
    """Foreground only in the outermost `rim` voxels of its patch (where real predictions are least reliable), or
    everywhere."""

    def __init__(self, rim):
        super().__init__()
        self.rim = rim

    def forward(self, x):
        fg = torch.full(x.shape[2:], 10.0)
        if self.rim is not None:
            inner = tuple(slice(self.rim, n - self.rim) for n in x.shape[2:])
            fg[inner] = -10.0
        return torch.stack((torch.zeros_like(fg), fg))[None]


def refine_one_patch(fade, rim):
    """One refinement patch over an all-background coarse result: returns the committed patch."""
    s = make_session("tensor", True, "cpu")
    s.REFINEMENT_PATCH_FADE = fade
    s.set_image(make_image())
    s.set_target_buffer(np.zeros(SHAPE, dtype=np.uint8))
    s._finish_preprocessing_and_initialize_interactions()
    s.network = RimNetwork(rim)
    box = [[50, 146], [40, 136], [20, 116]]
    coarse = torch.zeros([ub - lb for lb, ub in box], dtype=torch.uint8)
    with torch.inference_mode():
        s._refine_coarse_with_local_cache([box], s._get_prev_seg_channel(), coarse, box)
    return s.target_buffer[tuple(slice(lb, ub) for lb, ub in box)].copy()


def test_rim_errors_are_kept_by_the_argmax_paste_and_faded_out_by_the_fade():
    assert refine_one_patch(False, 3).sum() > 0  # plain paste: the rim's foreground is written
    assert refine_one_patch(True, 3).sum() == 0  # w < 0.5 in the rim: the coarse result (0) wins
    full = refine_one_patch(True, None)  # foreground everywhere: kept where w > 0.5
    assert full[48, 48, 48] == 1 and full[0, 48, 48] == 0 and full[-1, -1, -1] == 0
