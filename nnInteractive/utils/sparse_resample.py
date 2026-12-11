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

# Above this alignment quantum (output voxels per axis), CUDA computes the area average itself (step 3) for box groups
# whose gathered windows fit into one chunk; larger groups use the kernel on an aligned crop.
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
        # longest window along this axis, on the host (the loop bounds); the index tensors are built on the device,
        # so no host-to-device copy (a synchronizing pageable transfer) is needed
        i_h = np.arange(o0, o1, dtype=np.int64)
        k = int((-((-(i_h + 1) * s) // p) - (i_h * s) // p).max())
        i = torch.arange(o0, o1, device=dev)
        start = torch.div(i * s, p, rounding_mode="floor")
        length = -torch.div(-(i + 1) * s, p, rounding_mode="floor") - start
        offs = torch.arange(k, device=dev)
        idx = (start[:, None] - w0 + offs[None]).clamp_(max=w1 - w0 - 1)
        axes.append((idx, offs[None] < length[:, None], length, k))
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


def nearest_source_indices(in_size: int, out_size: int, device: torch.device | None = None):
    """Source index of each output voxel for ``F.interpolate(mode="nearest")`` with an output size: the kernel's
    ``min(floor(i * float32(in / out)), in - 1)`` in float32. A numpy array, or a tensor computed on ``device`` (the
    same IEEE float32 product, no host-to-device copy)."""
    scale = np.float32(in_size) / np.float32(out_size)
    if device is None:
        idx = np.floor(np.arange(out_size, dtype=np.float32) * scale).astype(np.int64)
        return np.minimum(idx, in_size - 1)
    idx = (torch.arange(out_size, dtype=torch.float32, device=device) * float(scale)).floor_().long()
    return idx.clamp_(max=in_size - 1)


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
    quanta = [p // gcd(s, p) for s, p in zip(in_shape, out_shape)]
    # Emulation (CUDA only) is planned with exact footprints. A group whose emulation would need more than one chunk
    # (many small launches) uses the kernel on its aligned footprint instead and keeps only its exact footprint:
    # outputs there see no other group (footprints are disjoint), the extra outputs are discarded.
    emulate = dev.type == "cuda" and max(quanta) > MAX_ALIGNED_QUANTUM
    window_volume = int(np.prod([_ceil_div(s, p) + (s % p != 0) for s, p in zip(in_shape, out_shape)]))
    groups = _plan_groups(boxes, in_shape, out_shape, radius, aligned=not emulate)
    if nearest_out is not None:
        near = [nearest_source_indices(s, p) for s, p in zip(in_shape, out_shape)]
        near_dev = [nearest_source_indices(s, p, dev) for s, p in zip(in_shape, out_shape)]
    for g in groups:
        win, fp = g["win"], g["fp"]
        emulate_group = emulate and int(np.prod([b - a for a, b in fp])) * window_volume <= EMULATION_CHUNK_ELEMENTS
        if emulate and not emulate_group:
            fp_k = [[(a // q) * q, min(p, _ceil_div(b, q) * q)] for (a, b), q, p in zip(fp, quanta, out_shape)]
            buf = [[(a * s) // p, (b * s) // p] for (a, b), s, p in zip(fp_k, in_shape, out_shape)]
        else:
            fp_k, buf = fp, win
        tmp = torch.zeros([w1 - w0 for w0, w1 in buf], dtype=out.dtype, device=dev)
        for b in g["members"]:
            read(b, tmp[_local(b, buf)])
        if nearest_out is not None:
            # outputs whose source lies in this group's window union (there, tmp holds the true values)
            sel = []
            for idx, idx_dev, (w0, w1), (b0, _) in zip(near, near_dev, win, buf):
                o0, o1 = int(np.searchsorted(idx, w0, "left")), int(np.searchsorted(idx, w1, "left"))
                sel.append((o0, o1, idx_dev[o0:o1] - b0))
            if all(o1 > o0 for o0, o1, _ in sel):
                (d0, d1, i_d), (h0, h1, i_h), (w0_, w1_, i_w) = sel
                nearest_out[d0:d1, h0:h1, w0_:w1_] = tmp[i_d[:, None, None], i_h[None, :, None], i_w[None, None, :]]
        if radius:
            dl = _local(g["dil"], buf)
            tmp[dl] = iterative_3x3_same_padding_pool3d(tmp[dl][None, None], kernel_size, release_cache=False)[0, 0]
        dst = out[tuple(slice(o0, o1) for o0, o1 in fp)]
        if emulate_group:
            _area_emulated(tmp, buf, fp, in_shape, out_shape, dst)
        else:
            area = interpolate(tmp[None, None], [o1 - o0 for o0, o1 in fp_k], mode="area")[0, 0]
            dst.copy_(area[_local(fp, fp_k)])
            del area
        del tmp


def integer_zoom_image_patch(
    crop: torch.Tensor,
    pad: Sequence[Sequence[int]],
    out_shape: Sequence[int],
    device: torch.device,
    copy_into: Callable[[torch.Tensor, torch.Tensor], None],
    interpolate: Callable = F.interpolate,
) -> torch.Tensor | None:
    """The trilinear downsampling of a zero-padded image crop to ``out_shape``, for an integer zoom, from only the
    voxels it reads. Returns None if the zoom is not an integer on every axis.

    ``F.interpolate(mode="trilinear")`` (align_corners=False) at an integer factor k reads, along each axis, voxels
    ``k*d + k/2 - 1`` and ``k*d + k/2`` with weights 1/2 each (k even), or voxel ``k*d + (k-1)/2`` with weight 1 (k
    odd). A compact tensor holding just those voxels, downsampled by trilinear at factor 2 (or 1), reads the same voxels
    with the same weights for every output voxel: the result is bit-identical. At the largest zoom (4) the compact
    tensor has 1/8 of the crop's voxels, so the transfer and the device buffer shrink 8x.

    Args:
        crop: the in-image part of the crop, ``[C, X, Y, Z]`` (CPU; a view is fine).
        pad: ``[(before, after), ...]`` per spatial axis: how far the crop extends past the image (zeros there).
        out_shape: spatial output size.
        copy_into: ``copy_into(src, dst)`` writes CPU ``src`` into the (strided) device view ``dst``.
    """
    full = [c + b + a for c, (b, a) in zip(crop.shape[1:], pad)]
    if any(s % p for s, p in zip(full, out_shape)):
        return None
    ks = [s // p for s, p in zip(full, out_shape)]
    # per axis: the offsets within each block of k voxels that trilinear reads
    bases = [[k // 2 - 1, k // 2] if k % 2 == 0 else [(k - 1) // 2] for k in ks]
    padded = any(b or a for b, a in pad)
    compact = (torch.zeros if padded else torch.empty)(
        [crop.shape[0], *[x for p, b in zip(out_shape, bases) for x in (p, len(b))]], dtype=crop.dtype, device=device
    )

    def axis_part(k, base, before, inside, p):
        # outputs d whose voxel k*d + base (crop coordinates) lies in the image part [before, before + inside)
        d0 = max(0, _ceil_div(before - base, k))
        d1 = min(p, _ceil_div(before + inside - base, k))
        return d0, d1, k * d0 + base - before

    for j in np.ndindex(*[len(b) for b in bases]):
        parts = [
            axis_part(k, b[jj], before, inside, p)
            for k, b, jj, (before, _), inside, p in zip(ks, bases, j, pad, crop.shape[1:], out_shape)
        ]
        if any(d1 <= d0 for d0, d1, _ in parts):
            continue
        src = crop[(slice(None), *[slice(s, s + k * (d1 - d0) - (k - 1), k) for (d0, d1, s), k in zip(parts, ks)])]
        dst = compact[(slice(None), *[x for (d0, d1, _), jj in zip(parts, j) for x in (slice(d0, d1), jj)])]
        copy_into(src, dst)
    compact = compact.view(crop.shape[0], *[p * len(b) for p, b in zip(out_shape, bases)])
    return interpolate(compact[None], list(out_shape), mode="trilinear")[0]


@torch.inference_mode()
def warm_up(device: torch.device, copy_into: Callable[[torch.Tensor, torch.Tensor], None], interpolate=F.interpolate):
    """Run every path of this module once on tiny inputs (aligned and emulated area average, dilation, nearest
    sampling, integer-zoom image patch), so that their CUDA kernels, which CUDA loads lazily on first use, are loaded
    before the first AutoZoom step rather than during it."""
    for in_shape, out_shape in (((12, 12, 12), (8, 8, 8)), ((19, 19, 19), (10, 10, 10))):  # aligned, emulated on CUDA
        x = torch.zeros(in_shape, dtype=torch.float16, device=device)
        x[2:4, 3:5, 1:3] = 1
        out = torch.empty(out_shape, dtype=torch.float16, device=device)
        resample_channel(
            [[[2, 4], [3, 5], [1, 3]]],
            lambda box, dst, x=x: dst.copy_(x[tuple(slice(lb, ub) for lb, ub in box)]),
            in_shape,
            out,
            kernel_size=3,
            nearest_out=torch.empty_like(out),
            interpolate=interpolate,
        )
    integer_zoom_image_patch(
        torch.zeros((1, 17, 16, 16), dtype=torch.float32)[:, 1:],
        [(0, 0)] * 3,
        (8, 8, 8),
        device,
        copy_into,
        interpolate,
    )
