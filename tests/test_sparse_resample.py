"""resample_channel (utils/sparse_resample.py) must equal the dense computation bit for bit: max-pool dilation of the
whole crop, then F.interpolate(mode="area") (and mode="nearest"), on every device and for every crop size, including
the sizes where the area average is emulated (CUDA, large alignment quantum)."""

import pytest
import torch
import torch.nn.functional as F

from nnInteractive.inference.inference_session import interpolate as session_interpolate
from nnInteractive.utils import sparse_resample
from nnInteractive.utils.erosion_dilation import iterative_3x3_same_padding_pool3d
from nnInteractive.utils.rounding import round_to_nearest_odd

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _case(shape, n_boxes, gen, wide_values, border):
    x = torch.zeros(shape, dtype=torch.float16)
    boxes = []
    for _ in range(n_boxes):
        size = [int(torch.randint(1, 12, (1,), generator=gen)) for _ in shape]
        lo = [int(torch.randint(0, s - w + 1, (1,), generator=gen)) for s, w in zip(shape, size)]
        box = [[a, a + w] for a, w in zip(lo, size)]
        value = 1.0
        if wide_values:  # intensities of different prompts differ: exercises the float32 summation order
            value = float(2.0 ** torch.randint(-12, 14, (1,), generator=gen)) * (
                1 + float(torch.rand(1, generator=gen))
            )
        block = (torch.rand(size, generator=gen) < 0.6).to(torch.float16) * value
        sl = tuple(slice(a, b) for a, b in box)
        x[sl] = torch.maximum(x[sl], block)
        boxes.append(box)
    if border:  # a box touching the low and the high border of the crop
        box = [[0, 3], [shape[1] - 4, shape[1]], [0, shape[2]]]
        x[tuple(slice(a, b) for a, b in box)] = 2.0
        boxes.append(box)
    # a loose box around one of the others (the store's boxes are covers, not exact supports)
    if boxes:
        b = boxes[0]
        boxes.append([[max(0, lo - 2), min(s, hi + 3)] for (lo, hi), s in zip(b, shape)])
    return x, boxes


def _dense(x, out_shape, kernel_size, interp=F.interpolate):
    dilated = iterative_3x3_same_padding_pool3d(x[None, None], kernel_size)[0, 0] if kernel_size > 1 else x
    area = interp(dilated[None, None], out_shape, mode="area")[0, 0]
    nearest = interp(x[None, None], out_shape, mode="nearest")[0, 0]
    return area, nearest


def _sparse(x, boxes, out_shape, kernel_size, interp=F.interpolate):
    out = torch.full(out_shape, 7.0, dtype=torch.float16, device=x.device)  # garbage: every voxel must be written
    nearest = torch.full(out_shape, 7.0, dtype=torch.float16, device=x.device)

    def read(box, dst):
        dst.copy_(x[tuple(slice(a, b) for a, b in box)])

    sparse_resample.resample_channel(boxes, read, x.shape, out, kernel_size, nearest_out=nearest, interpolate=interp)
    return out, nearest


# Scaled-down versions of the real ratios (patch 192): the click zoom steps 1.5x and 2.25x (alignment quantum 2 and 4
# here), integer ratios, and arbitrary sizes as large prompts produce them (quantum 8-40, emulated average on CUDA);
# non-cubic crops and patches. The real sizes are covered by the emulation test below and the session checks.
SHAPES = [
    ((288,) * 3, (64,) * 3),
    ((432,) * 3, (96,) * 3),
    ((216, 162, 216), (48, 36, 48)),
    ((96, 96, 96), (32, 32, 32)),
    ((100, 77, 131), (32, 32, 32)),
    ((79, 113, 67), (40, 40, 40)),
]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("in_shape,out_shape", SHAPES)
@pytest.mark.parametrize("wide_values", [False, True])
@pytest.mark.parametrize("interp", [F.interpolate, session_interpolate], ids=["torch", "session"])
@pytest.mark.parametrize("chunk", [None, 5000], ids=["chunk_default", "chunk_mixed"])
def test_resample_channel_equals_dense(device, in_shape, out_shape, wide_values, interp, chunk, monkeypatch):
    if chunk is not None:  # on CUDA: large groups take the aligned kernel next to emulated small ones
        monkeypatch.setattr(sparse_resample, "EMULATION_CHUNK_ELEMENTS", chunk)
    gen = torch.Generator().manual_seed(hash((in_shape, out_shape, wide_values)) % 2**31)
    zoom = max(s / p for s, p in zip(in_shape, out_shape))
    for trial in range(3):
        x, boxes = _case(in_shape, 1 + 4 * trial, gen, wide_values, border=trial == 2)
        x = x.to(device)
        for kernel_size in sorted({1, 3, round_to_nearest_odd(zoom * 2 - 1)}):
            dense_area, dense_nearest = _dense(x, out_shape, kernel_size, interp)
            area, nearest = _sparse(x, boxes, out_shape, kernel_size, interp)
            assert torch.equal(area, dense_area), (in_shape, kernel_size, trial, int((area != dense_area).sum()))
            assert torch.equal(nearest, dense_nearest), (in_shape, trial)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="emulated area average is CUDA only")
@pytest.mark.parametrize("size", [263, 301, 455, 514, 677])
def test_emulated_area_matches_kernel_on_dense_data(size):
    """Dense values over 29 binades: the emulated average must reproduce the CUDA kernel everywhere (a different
    summation order does not: it changes tens of voxels here)."""
    gen = torch.Generator(device="cuda").manual_seed(size)
    shape = [size, 40, 40]
    out_shape = [192, 8, 8]
    x = (
        torch.rand(shape, generator=gen, device="cuda")
        * 2.0 ** torch.randint(-14, 15, shape, generator=gen, device="cuda")
    ).half()
    ref = F.interpolate(x[None, None], out_shape, mode="area")[0, 0]
    out = torch.empty(out_shape, dtype=torch.float16, device="cuda")
    win = [[0, s] for s in shape]
    sparse_resample._area_emulated(x, win, [[0, p] for p in out_shape], shape, out_shape, out)
    assert torch.equal(out, ref), int((out != ref).sum())


def test_empty_and_aligned_quantum():
    out = torch.full((8, 8, 8), 3.0, dtype=torch.float16)
    sparse_resample.resample_channel([], lambda b, d: None, (24, 24, 24), out, 3)
    assert not out.any()
    # every group footprint is aligned when not emulated
    groups = sparse_resample._plan_groups([[[5, 9], [100, 104], [0, 1]]], (301, 301, 301), (192,) * 3, 1, aligned=True)
    assert groups[0]["fp"] == [[0, 192]] * 3
    groups = sparse_resample._plan_groups([[[5, 9], [100, 104], [0, 1]]], (288,) * 3, (192,) * 3, 1, aligned=True)
    assert all(o0 % 2 == 0 and o1 % 2 == 0 for o0, o1 in groups[0]["fp"])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("k", [2, 3, 4])
@pytest.mark.parametrize(
    "pad", [((0, 0), (0, 0), (0, 0)), ((5, 0), (0, 7), (2, 3)), ((0, 9), (11, 0), (0, 0)), ((1, 0), (0, 0), (0, 2))]
)
def test_integer_zoom_image_patch_equals_dense(device, k, pad):
    from nnInteractive.utils.staging import copy_into_device

    out_shape = [12, 10, 14]
    full = [k * p for p in out_shape]
    inside = [s - b - a for s, (b, a) in zip(full, pad)]
    gen = torch.Generator().manual_seed(k * 1000 + sum(sum(p) for p in pad))
    image = torch.randn([2, inside[0] + 6, inside[1] + 4, inside[2] + 5], generator=gen) * 300
    crop = image[:, 3 : 3 + inside[0], 1 : 1 + inside[1], 2 : 2 + inside[2]]  # a strided view, as crop_to_valid gives
    dense = torch.zeros([2, *full], device=device)
    dense[(slice(None), *[slice(b, b + n) for (b, _), n in zip(pad, inside)])] = crop.to(device)
    ref = F.interpolate(dense[None], out_shape, mode="trilinear")[0]
    for copy_into in (lambda s, d: d.copy_(s.to(d.device)), lambda s, d: copy_into_device(s, d, torch.device(device))):
        out = sparse_resample.integer_zoom_image_patch(
            crop, pad, out_shape, torch.device(device), copy_into, session_interpolate
        )
        assert torch.equal(out, ref)


def test_integer_zoom_image_patch_declines_fractional_zoom():
    crop = torch.zeros([1, 30, 30, 30])
    assert sparse_resample.integer_zoom_image_patch(crop, [(0, 0)] * 3, [20, 20, 20], torch.device("cpu"), None) is None
