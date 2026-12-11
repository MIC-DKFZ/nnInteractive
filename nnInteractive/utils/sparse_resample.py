"""Downsampling of sparse interaction channels to the network patch, computed only around their tracked boxes.

For an AutoZoom step, every interaction channel of a crop of ``in_shape`` (up to 768^3 at zoom 4) is reduced to the
patch size ``out_shape`` (192^3): point and scribble channels by max-pool dilation followed by area averaging, the
other channels by area averaging, and the previous segmentation additionally by nearest-neighbour sampling. Done
densely, each channel materializes the whole crop (zero-filled, then dilated, then averaged) although it is nonzero only
inside a few small boxes, which ``InteractionStore`` tracks anyway (``InteractionRegions``).

``resample_channel`` produces the same outputs, bit for bit, while touching only the neighbourhood of the boxes:

1. Each box grows by the dilation radius (``D``). Its *footprint* ``O`` is the set of output voxels whose averaging
   window intersects ``D``; ``W`` is the union of those windows in the input. Boxes whose footprints overlap are merged
   (their hull), until all footprints are disjoint. Then every output voxel's window sees at most one box group, and
   every input voxel of ``W`` that is not inside the group's boxes is zero.
2. Per group, only ``W`` is materialized: zeros, the group's boxes read from the store, dilated on ``D`` only (outside
   ``D`` a window holds only zeros, and the zero margin of ``D`` reproduces the replicate padding at its border).
3. The area average of ``O`` comes from PyTorch's own kernel whenever possible: ``F.interpolate(mode="area")`` is
   adaptive average pooling with windows ``[floor(i*S/P), ceil((i+1)*S/P))``, and on a crop that starts at a multiple
   of ``S/gcd(S, P)`` input voxels, with a length that is a multiple of it, the kernel's windows are exactly the global
   ones. Footprints are therefore aligned to multiples of ``q = P/gcd(S, P)`` output voxels. That is cheap when ``q``
   is small (clicks zoom by 1.5x steps from 1: S = 288, 432, 648, 768 give q = 2, 4, 8, 1), but large prompts start
   AutoZoom at an arbitrary factor, and S = 301 gives q = 192 (the whole axis). On CUDA the average is then computed
   here instead, for the unaligned footprint, reproducing the kernel's arithmetic: each window summed in float32 in
   the kernel's order (depth, then height, then width), divided by the window volume, rounded to the output dtype.
   ``tests/test_sparse_resample.py`` checks both paths against ``F.interpolate`` and would catch a PyTorch kernel
   whose summation order differs.
4. Nearest-neighbour sampling is a pure gather with the kernel's source indices (``floor(i * float32(S/P))``,
   computed in float32 as the kernel does); voxels whose source lies outside every ``W`` are zero.

Everything outside the footprints is zero in the output, as the dense computation gives (a window of zeros averages to
zero, dilation of zeros is zero).
"""

from collections.abc import Callable, Sequence
from math import gcd

import numpy as np
import torch
import torch.nn.functional as F

from nnInteractive.utils.erosion_dilation import iterative_3x3_same_padding_pool3d
from nnInteractive.utils.interaction_regions import Box

# Above this alignment quantum (output voxels per axis), CUDA computes the area average itself (step 3).
MAX_ALIGNED_QUANTUM = 8
# Bound for the gathered windows of the emulated average (elements; fp16), processed in slabs along depth.
EMULATION_CHUNK_ELEMENTS = 1 << 24


def _ceil_div(a: int, b: int) -> int:
    return -((-a) // b)


def _plan_groups(boxes: Sequence[Box], in_shape, out_shape, radius: int, aligned: bool) -> list[dict]:
    """Group the boxes so that the output footprints of the groups are pairwise disjoint (see the module docstring)."""
    q = [p // gcd(s, p) if aligned else 1 for s, p in zip(in_shape, out_shape)]

    def make(members: list[Box]) -> dict:
        hull = [[min(b[a][0] for b in members), max(b[a][1] for b in members)] for a in range(len(in_shape))]
        dil = [[max(0, lb - radius), min(s, ub + radius)] for (lb, ub), s in zip(hull, in_shape)]
        fp, win = [], []
        for (d0, d1), s, p, qq in zip(dil, in_shape, out_shape, q):
            o0 = (d0 * p) // s  # first output whose window ends after d0
            o1 = _ceil_div(d1 * p, s)  # one past the last output whose window starts before d1
            o0 = (o0 // qq) * qq
            o1 = min(p, _ceil_div(o1, qq) * qq)
            fp.append([o0, o1])
            win.append([(o0 * s) // p, _ceil_div(o1 * s, p)])
        return {"members": list(members), "hull": hull, "dil": dil, "fp": fp, "win": win}

    groups = [make([b]) for b in boxes]
    merged = True
    while merged:
        merged = False
        for i in range(len(groups)):
            for j in range(i + 1, len(groups)):
                if all(a0 < b1 and b0 < a1 for (a0, a1), (b0, b1) in zip(groups[i]["fp"], groups[j]["fp"])):
                    groups[i] = make(groups[i]["members"] + groups[j]["members"])
                    del groups[j]
                    merged = True
                    break
            if merged:
                break
    return groups


def _local(box: Box, origin: Box) -> tuple:
    return tuple(slice(lb - o[0], ub - o[0]) for (lb, ub), o in zip(box, origin))


def _area_emulated(src: torch.Tensor, win: Box, fp: Box, in_shape, out_shape, out: torch.Tensor) -> None:
    """out[...] = the area average of the footprint ``fp``, from ``src`` (the input over ``win``), computed with the
    arithmetic of PyTorch's CUDA adaptive average pooling kernel (float32 sum in depth, height, width order)."""
    dev = src.device
    axes = []
    for (o0, o1), (w0, w1), s, p in zip(fp, win, in_shape, out_shape):
        i = np.arange(o0, o1, dtype=np.int64)
        start = (i * s) // p
        length = -((-(i + 1) * s) // p) - start
        k = int(length.max())
        offs = np.arange(k, dtype=np.int64)
        idx = np.minimum(start[:, None] - w0 + offs[None], w1 - w0 - 1)
        axes.append(tuple(torch.as_tensor(a, device=dev) for a in (idx, offs[None] < length[:, None], length)) + (k,))
    (idx_d, m_d, len_d, kd), (idx_h, m_h, len_h, kh), (idx_w, m_w, len_w, kw) = axes
    od, oh, ow = idx_d.shape[0], idx_h.shape[0], idx_w.shape[0]
    rows = max(1, EMULATION_CHUNK_ELEMENTS // (kd * oh * kh * ow * kw))
    ih_idx = idx_h[None, None, :, :, None, None]
    iw_idx = idx_w[None, None, None, None, :, :]
    mask_hw = (m_h[:, :, None, None] & m_w[None, None, :, :])[None, None]
    divisor = (len_h[:, None] * len_w[None, :]).to(torch.float32)
    for r0 in range(0, od, rows):
        r1 = min(od, r0 + rows)
        g = src[idx_d[r0:r1, :, None, None, None, None], ih_idx, iw_idx]  # [rows, kd, oh, kh, ow, kw]
        g.masked_fill_(~(m_d[r0:r1, :, None, None, None, None] & mask_hw), 0)
        acc = torch.zeros((r1 - r0, oh, ow), dtype=torch.float32, device=dev)
        for t in range(kd):
            for h in range(kh):
                for w in range(kw):
                    acc += g[:, t, :, h, :, w]
        del g
        acc /= len_d[r0:r1, None, None].to(torch.float32) * divisor[None]
        out[r0:r1].copy_(acc)


def nearest_source_indices(in_size: int, out_size: int) -> np.ndarray:
    """Source index of each output voxel for ``F.interpolate(mode="nearest")`` with an output size (float32 math)."""
    scale = np.float32(in_size) / np.float32(out_size)
    idx = np.floor(np.arange(out_size, dtype=np.float32) * scale).astype(np.int64)
    return np.minimum(idx, in_size - 1)


@torch.inference_mode()
def resample_channel(
    boxes: Sequence[Box],
    read: Callable[[Box, torch.Tensor], None],
    in_shape: Sequence[int],
    out: torch.Tensor,
    kernel_size: int = 1,
    nearest_out: torch.Tensor | None = None,
    interpolate: Callable = F.interpolate,
) -> None:
    """Write the downsampled channel into ``out`` (and its nearest-neighbour sampling into ``nearest_out``).

    Equal, bit for bit, to ``F.interpolate(dilate(x), out.shape, mode="area")`` (and ``F.interpolate(x, ...,
    mode="nearest")``) for the full input ``x`` of ``in_shape``, where ``dilate`` is
    ``iterative_3x3_same_padding_pool3d(x, kernel_size)`` (identity for 1).

    Args:
        boxes: boxes in input coordinates that together contain every nonzero voxel of the input (may overlap).
        read: ``read(box, dst)`` writes the input values inside ``box`` into ``dst`` (a tensor of the box's shape on
            ``out.device``).
        in_shape: spatial shape of the (virtual) input.
        out: output of the patch shape (3D), fp16, on the compute device. Every voxel is written.
        kernel_size: odd max-pool size applied before the area average.
        nearest_out: optional output of the same shape for nearest sampling of the undilated input.
        interpolate: the ``F.interpolate`` the dense computation would use (the session's wrapper computes float16
            in float32 on CPU); called on crops for the area average unless it is emulated (CUDA only, where the
            session's wrapper is ``F.interpolate`` itself).
    """
    out_shape = list(out.shape)
    out.zero_()
    if nearest_out is not None:
        nearest_out.zero_()
    if len(boxes) == 0:
        return
    radius = (kernel_size - 1) // 2
    dev = out.device
    quantum = max(p // gcd(s, p) for s, p in zip(in_shape, out_shape))
    emulate = dev.type == "cuda" and quantum > MAX_ALIGNED_QUANTUM
    groups = _plan_groups(boxes, in_shape, out_shape, radius, aligned=not emulate)
    if nearest_out is not None:
        near = [nearest_source_indices(s, p) for s, p in zip(in_shape, out_shape)]
    for g in groups:
        win = g["win"]
        tmp = torch.zeros([w1 - w0 for w0, w1 in win], dtype=out.dtype, device=dev)
        for b in g["members"]:
            read(b, tmp[_local(b, win)])
        if nearest_out is not None:
            sel = []
            for idx, (w0, w1) in zip(near, win):
                o0, o1 = int(np.searchsorted(idx, w0, "left")), int(np.searchsorted(idx, w1, "left"))
                sel.append((o0, o1, torch.as_tensor(idx[o0:o1] - w0, device=dev)))
            if all(o1 > o0 for o0, o1, _ in sel):
                (d0, d1, i_d), (h0, h1, i_h), (w0_, w1_, i_w) = sel
                nearest_out[d0:d1, h0:h1, w0_:w1_] = tmp[i_d[:, None, None], i_h[None, :, None], i_w[None, None, :]]
        if radius:
            dl = _local(g["dil"], win)
            tmp[dl] = iterative_3x3_same_padding_pool3d(tmp[dl][None, None], kernel_size, release_cache=False)[0, 0]
        fp = g["fp"]
        dst = out[tuple(slice(o0, o1) for o0, o1 in fp)]
        if emulate:
            _area_emulated(tmp, win, fp, in_shape, out_shape, dst)
        else:
            dst.copy_(interpolate(tmp[None, None], [o1 - o0 for o0, o1 in fp], mode="area")[0, 0])
        del tmp
