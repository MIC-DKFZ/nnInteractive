"""InteractionStore: the interaction channels and everything that has to stay consistent with them.

The array is private and can only be changed through the methods of this class. Each of them, before it writes:

1. registers the region in the tracked regions (so network inputs, which copy only tracked regions, see the write);
2. saves the undo pre-image of the region in the undo history (inference/undo.py), unless a pre-image saved earlier
   in the same undo step already covers it.

So neither can be forgotten. What stays with the caller is only *when* an expensive pre-image is taken:
``save_pre_image`` takes it ahead of the write (e.g. while the GPU is busy). That is an optimization now, not an
obligation: a write that nobody prepared simply saves its own pre-image.

Bboxes are ``[[lb, ub], ...]`` per spatial axis, half-open, in image coordinates.
"""

from typing import List, Optional, Tuple

import blosc2
import numpy as np
import torch
from acvl_utils.cropping_and_padding.bounding_boxes import bounding_box_to_slice

from nnInteractive.utils.crop import paste_tensor
from nnInteractive.inference.undo import UndoHistory, UndoOwner, restore_pre_image
from nnInteractive.utils.blosc2_settings import Blosc2Settings
from nnInteractive.utils.interaction_regions import InteractionRegions
from nnInteractive.utils.staging import copy_into_device, get_stager

Box = List[List[int]]


def slicer_to_bbox(spatial_slicer: tuple, spatial_shape) -> Box:
    return [list(sl.indices(int(s))[:2]) for sl, s in zip(spatial_slicer, spatial_shape)]


def clip_bbox(bbox: Box, spatial_shape) -> Optional[Box]:
    clipped = [[max(0, int(lb)), min(int(ub), int(s))] for (lb, ub), s in zip(bbox, spatial_shape)]
    if any(ub <= lb for lb, ub in clipped):
        return None
    return clipped


class InteractionStore(UndoOwner):
    def __init__(
        self,
        shape,
        backend: str,
        device: torch.device,
        undo: UndoHistory,
        blosc2_settings: Blosc2Settings,
        max_crop_shape,
        skip_zero_regions: bool = True,
        validate_regions: bool = False,
    ):
        """``backend``: "tensor" (dense CPU fp16) or "blosc2". ``device``: where reads go. ``max_crop_shape``: the
        largest crop a network input reads (sizes the blosc2 read buffer)."""
        self.shape = tuple(int(i) for i in shape)
        self.spatial_shape = self.shape[1:]
        self.dense = backend == "tensor"
        self.device = device
        self.skip_zero_regions = skip_zero_regions
        self.validate_regions = validate_regions
        self._undo = undo
        self._blosc2 = blosc2_settings
        undo.register(self)
        self._full = (slice(None),) * len(self.spatial_shape)

        self._array = self._new_array()
        # Per channel, boxes covering every voxel that can be nonzero. Only grows, until the channels are zeroed.
        self._regions = InteractionRegions(self.shape[0])
        # Channels written since they were last zeroed: a write into any other channel needs no pre-image copy.
        self._dirty_channels: set = set()
        self._read_buffer = self._new_read_buffer(max_crop_shape)

    # ------------------------------------------------------------------ storage
    def _new_array(self):
        if self.dense:
            # Deliberately NOT pinned (see utils/staging.py).
            return torch.zeros(self.shape, dtype=torch.float16, device="cpu")
        return blosc2.zeros(
            self.shape,
            dtype=np.float16,
            chunks=(1, *[min(64, s) for s in self.spatial_shape]),
            blocks=(1, *[min(32, s) for s in self.spatial_shape]),
            cparams=self._blosc2.cparams(),
            dparams=self._blosc2.dparams(),
        )

    def _blosc2_staging_available(self) -> bool:
        """blosc2 crops can be decompressed straight into the pinned staging buffer (CUDA, pinned memory usable)."""
        return not self.dense and get_stager(self.device) is not None

    def _new_read_buffer(self, max_crop_shape) -> Optional[np.ndarray]:
        """Pre-faulted buffer to decompress blosc2 crops into, one channel of the largest network-input crop. Only
        for the blosc2 backend on a device without pinned staging memory: with staging, crops are decompressed
        straight into it, and CPU sessions decompress them straight into their destination (NDArray.read_into)."""
        if self.dense or self._blosc2_staging_available() or self.device.type == "cpu":
            return None
        n = int(np.prod([min(p, s) for p, s in zip(max_crop_shape, self.spatial_shape)], dtype=np.int64))
        buffer = np.empty(n, dtype=np.float16)
        buffer[:] = 0  # first-touch the pages once, up front
        return buffer

    @property
    def array(self):
        """The stored channels (dense tensor or blosc2 array). READ ONLY: writing through it bypasses the tracking."""
        return self._array

    @property
    def regions(self) -> InteractionRegions:
        return self._regions

    @property
    def cratio(self) -> Optional[float]:
        return None if self.dense else self._array.cratio

    # ------------------------------------------------------- tracking and undo
    def _protect(self, channel: int, spatial_slicer: tuple, current=None, may_add_nonzero: bool = True) -> None:
        """Called by every mutator right before it writes ``channel[spatial_slicer]`` (in-image slices).

        ``current``: the region's current values if the caller holds them anyway (blosc2 read-modify-write).
        ``may_add_nonzero=False``: the write only scales or zeroes, so the tracked regions need not grow."""
        clean = channel not in self._dirty_channels
        self._dirty_channels.add(channel)
        bbox = slicer_to_bbox(spatial_slicer, self.spatial_shape)
        if may_add_nonzero:
            self._regions.add(channel, bbox)
        if not self._undo.recording:
            return
        if any(ub <= lb for lb, ub in bbox):
            return  # nothing will be written
        if self._undo.covers(self, channel, bbox):
            return
        key = (channel, *spatial_slicer)
        if clean:
            pre_image = None  # the region is all zeros; undo zeroes it
        elif current is not None:
            pre_image = self._undo.compress(current)
        elif self.dense:
            pre_image = self._undo.compress(self._array[key])
        else:
            # NDArray.slice builds the compressed copy chunk by chunk, no host temporary of the whole region
            pre_image = self._array.slice(key, cparams=self._blosc2.cparams(), dparams=self._blosc2.dparams())
        self._undo.add(self, channel, bbox, pre_image)

    def _protect_channels(self, channels, array_replaced: bool = False) -> None:
        """Pre-images of whole channels before an operation rewrites them without adding nonzero voxels (scale,
        clear). Channels that cannot be nonzero are skipped."""
        if not self._undo.recording:
            return
        if not self.dense and array_replaced:
            # the array is about to be swapped out: keep it as it is (free; covers all channels)
            self._undo.add(self, None, None, self._array)
            return
        channels = [c for c in channels if c in self._dirty_channels]
        if len(channels) == 0:
            return
        if not self.dense:
            # a copy of the compressed array is far cheaper than decompressing channels
            self._undo.add(self, None, None, self._array.copy())
            return
        for c in channels:
            self._protect(c, self._full, may_add_nonzero=False)

    def save_pre_image(self, channel: int, bbox: Box) -> None:
        """Optional: take the pre-image of a later write to ``bbox`` (clipped to the image) now, e.g. while the GPU
        is busy. The write then finds it and takes none. Also registers the region."""
        clipped = clip_bbox(bbox, self.spatial_shape)
        if clipped is not None:
            self._protect(channel, bounding_box_to_slice(clipped))

    # UndoOwner
    def undo_mark(self):
        return set(self._dirty_channels)

    def undo_rollback(self, mark) -> None:
        self._dirty_channels = mark

    def undo_snapshot(self):
        return set(self._dirty_channels), self._regions.copy()

    def undo_restore(self, channel, bbox, pre_image) -> None:
        if bbox is None:
            self._array = pre_image  # the whole array as it was
        else:
            restore_pre_image(self._array, (channel, *bounding_box_to_slice(bbox)), pre_image)

    def undo_finish(self, snapshot) -> None:
        """Supersets are safe: restored channels may be nonzero again, inside the regions from the start of the
        undone interaction (which a clear in between may have dropped)."""
        dirty_channels, regions = snapshot
        self._dirty_channels |= dirty_channels
        self._regions.update(regions)

    # ----------------------------------------------------------------- mutators
    def fill(self, channel: int, bbox: Box, value: float) -> None:
        """Set ``bbox`` (inside the image) of ``channel`` to ``value``."""
        slicer = bounding_box_to_slice(bbox)
        self._protect(channel, slicer)
        self._array[(channel, *slicer)] = value

    def maximum(self, channel: int, slicer: tuple, new_values) -> None:
        """In-place element-wise maximum of ``channel[slicer]`` (inside the image) with ``new_values``."""
        key = (channel, *slicer)
        if self.dense:
            self._protect(channel, slicer)
            if not isinstance(new_values, torch.Tensor):
                new_values = torch.as_tensor(new_values)
            view = self._array[key]
            torch.maximum(view, new_values.to(view.dtype), out=view)
            return
        if isinstance(new_values, torch.Tensor):
            new_values = new_values.cpu().numpy().astype(np.float16)
        current_sub = np.asarray(self._array[key])
        # the region is decompressed anyway for the read-modify-write: its pre-image is compressed from it
        self._protect(channel, slicer, current=current_sub)
        np.maximum(current_sub, new_values, out=current_sub)
        self._array[key] = current_sub

    def write(self, channel: int, value, bbox: Optional[Box] = None) -> None:
        """Overwrite ``bbox`` of ``channel`` (default: the whole channel) with ``value``."""
        spatial = self._full if bbox is None else bounding_box_to_slice(bbox)
        self._protect(channel, spatial)
        key = channel if bbox is None else (channel, *spatial)
        if not isinstance(value, torch.Tensor):
            value = torch.as_tensor(value)
        if self.dense:
            self._array[key] = value.to(self._array.dtype)
            return
        if value.dtype == torch.float64:
            # torch converts float64 to float16 through float32 and so rounds twice; numpy rounds once
            self._array[key] = value.cpu().numpy().astype(np.float16)
            return
        # cast with torch (multithreaded), not numpy's astype
        self._array[key] = value.to(torch.float16).cpu().numpy()

    def paste(self, channel: int, source: torch.Tensor, bbox: Box) -> None:
        """Paste ``source`` at ``bbox``, which may extend past the image; the in-image part is written."""
        clipped = clip_bbox(bbox, self.spatial_shape)
        if clipped is not None:
            self._protect(channel, bounding_box_to_slice(clipped))
        paste_tensor(self._array, source, bbox, channel_idx=channel)

    def scale(self, channels: List[int], factor: float) -> None:
        """Multiply whole channels by ``factor``. Cannot turn a zero nonzero: the tracked regions stay as they are."""
        self._protect_channels(channels)
        if self.dense:
            for ch in channels:
                self._array[ch] *= factor
            return
        # blosc2: zeros stay zeros, so only the chunks that are not all zeros are scaled, with the same fp16
        # arithmetic as array[ch] *= factor (49x faster for 7 sparse 1100x512x512 channels: 12.8 -> 0.26 s)
        for box in self._nonzero_chunk_boxes(set(channels)):
            values = self._array[box]
            values *= factor
            self._array[box] = values

    def clear(self) -> None:
        """Zero every channel and forget the tracked regions."""
        self._protect_channels(range(self.shape[0]), array_replaced=True)
        if self.dense:
            self._array.zero_()
        else:
            self._array = self._new_array()
        self._dirty_channels = set()
        self._regions.clear()

    # -------------------------------------------------------------------- reads
    def read_into(self, channels: Tuple[int, int], valid: Box, dst: torch.Tensor) -> None:
        """Copy channels ``channels[0]:channels[1]`` over the in-image region ``valid`` into ``dst`` (compute device
        or CPU, possibly a strided view). Every voxel of ``dst`` is written; ``dst`` never aliases the store. Only
        the parts that can be nonzero are copied, the rest is zero-filled where ``dst`` lives."""
        if dst.numel() == 0:
            return
        c0, c1 = channels
        if not self.skip_zero_regions:
            self._copy_raw_into(channels, valid, dst)
            return
        valid = [[int(lb), int(ub)] for lb, ub in valid]
        parts = [self._regions.parts_in(c, valid) for c in range(c0, c1)]
        full = [len(p) == 1 and p[0] == valid for p in parts]
        i = 0
        while i < c1 - c0:
            if full[i]:
                # a run of fully covered channels: one copy
                j = i
                while j < c1 - c0 and full[j]:
                    j += 1
                self._copy_raw_into((c0 + i, c0 + j), valid, dst[i:j])
                i = j
                continue
            out = dst[i]
            out.zero_()
            for part in parts[i]:
                local = bounding_box_to_slice([[lb - v[0], ub - v[0]] for (lb, ub), v in zip(part, valid)])
                self._copy_raw_into((c0 + i, c0 + i + 1), part, out[local][None])
            i += 1
        if self.validate_regions:
            self._validate_skipped(channels, valid, dst)

    def is_zero(self, channel: int, valid: Box) -> bool:
        """True if ``channel`` is zero everywhere in ``valid`` according to the tracked regions."""
        if not self.skip_zero_regions or self._regions.parts_in(channel, valid):
            return False
        if self.validate_regions:
            zeros = torch.zeros([1, *[ub - lb for lb, ub in valid]], dtype=torch.float16, device=self.device)
            self._validate_skipped((channel, channel + 1), valid, zeros)
        return True

    def nonzero_parts(self, channel: int, valid: Box) -> list[Box]:
        """The parts of ``valid`` (global coordinates) where ``channel`` can be nonzero: every nonzero voxel of the
        channel inside ``valid`` lies in one of them (they may overlap). ``[valid]`` when region skipping is off. With
        ``validate_regions`` this checks that the channel really is zero in ``valid`` outside them (slow)."""
        valid = [[int(lb), int(ub)] for lb, ub in valid]
        if not self.skip_zero_regions:
            return [valid]
        if self.validate_regions:
            scratch = torch.empty([1, *[ub - lb for lb, ub in valid]], dtype=torch.float16, device=self.device)
            self.read_into((channel, channel + 1), valid, scratch)  # validates the skipped voxels
            del scratch
        return self._regions.parts_in(channel, valid)

    def read_region(self, channel: int, valid: Box) -> torch.Tensor:
        """``channel`` over ``valid`` on the compute device, for READ-ONLY use (a view of the store for the dense
        backend on a CPU session)."""
        if self.dense and self._array.device.type == self.device.type:
            return self._array[(channel, *bounding_box_to_slice(valid))]
        out = torch.empty([ub - lb for lb, ub in valid], dtype=torch.float16, device=self.device)
        self.read_into((channel, channel + 1), valid, out[None])
        return out

    def bbox_above(self, channel: int, threshold: float) -> Optional[Box]:
        """Bbox of the voxels of ``channel`` above ``threshold``, or None."""
        occupancy = [np.zeros(s, dtype=bool) for s in self.spatial_shape]
        if not self.dense:
            # blosc2: only the chunks that are not all zeros (19x faster than reading the whole channel on a
            # 1100x512x512 image with one segmented object)
            for box in self._nonzero_chunk_boxes({channel}):
                slab = np.asarray(self._array[box])[0] > threshold
                if not slab.any():
                    continue
                occupancy[0][box[1]] |= np.any(slab, axis=(1, 2))
                occupancy[1][box[2]] |= np.any(slab, axis=(0, 2))
                occupancy[2][box[3]] |= np.any(slab, axis=(0, 1))
            return self._occupancies_to_bbox(occupancy)
        chunk_depth = 64
        for d0 in range(0, self.spatial_shape[0], chunk_depth):
            d1 = min(self.spatial_shape[0], d0 + chunk_depth)
            slab = np.asarray(self._array[(channel, slice(d0, d1), slice(None), slice(None))]) > threshold
            if not slab.any():
                continue
            occupancy[0][d0:d1] |= np.any(slab, axis=(1, 2))
            occupancy[1] |= np.any(slab, axis=(0, 2))
            occupancy[2] |= np.any(slab, axis=(0, 1))
        return self._occupancies_to_bbox(occupancy)

    @staticmethod
    def _occupancies_to_bbox(occupancy) -> Optional[Box]:
        bbox = []
        for occ in occupancy:
            indices = np.flatnonzero(occ)
            if len(indices) == 0:
                return None
            bbox.append([int(indices[0]), int(indices[-1]) + 1])
        return bbox

    def _nonzero_chunk_boxes(self, channels) -> List[tuple]:
        """Slicers of the chunks of the blosc2 array in ``channels`` that may hold nonzero values, from the chunk
        metadata alone (nothing is decompressed). blosc2 stores a chunk of zeros, from blosc2.zeros or written later,
        as a special chunk without data, and those are left out. Interactions are sparse: on a 8x1100x512x512 image
        with a few prompts and a segmentation, ~150 of 9216 chunks."""
        arr = self._array
        grid = [-(-s // c) for s, c in zip(arr.shape, arr.chunks)]
        empty = (blosc2.SpecialValue.ZERO, blosc2.SpecialValue.UNINIT)
        boxes = []
        for info in arr.schunk.iterchunks_info():
            if info.special in empty:
                continue
            idx = np.unravel_index(info.nchunk, grid)
            if idx[0] in channels:
                boxes.append(tuple(slice(i * c, min((i + 1) * c, s)) for i, c, s in zip(idx, arr.chunks, arr.shape)))
        return boxes

    def _validate_skipped(self, channels: Tuple[int, int], valid: Box, result: torch.Tensor) -> None:
        expected = torch.empty(result.shape, dtype=torch.float16, device=result.device)
        self._copy_raw_into(channels, valid, expected)
        if not torch.equal(expected, result):
            for i, c in enumerate(range(*channels)):
                if not torch.equal(expected[i], result[i]):
                    raise AssertionError(
                        f"Interaction channel {c} is nonzero outside its tracked regions within {valid} "
                        f"(regions: {self._regions.boxes(c)}). Something wrote to the array without going through "
                        f"InteractionStore; the network would have seen zeros there."
                    )

    def _blosc2_channel_to_device(self, channel: int, valid: Box, out: torch.Tensor) -> None:
        lbs = [lb for lb, _ in valid]

        def fill(view: np.ndarray, lo: tuple, hi: tuple) -> None:
            start = (channel, *[lb + i for lb, i in zip(lbs, lo)])
            stop = (channel + 1, *[lb + i for lb, i in zip(lbs, hi)])
            self._array.read_into(view[None], tuple(slice(a, b) for a, b in zip(start, stop)))

        get_stager(self.device).fill_to(out, fill)

    def _copy_raw_into(self, channels: Tuple[int, int], valid: Box, dst: torch.Tensor) -> None:
        """Copy the stored values, without looking at the tracked regions."""
        if dst.numel() == 0:
            return
        c0, c1 = channels
        spatial = bounding_box_to_slice(valid)
        to_compute_device = dst.device.type == self.device.type

        def copy(src: torch.Tensor, out: torch.Tensor) -> None:
            if to_compute_device:
                copy_into_device(src, out, self.device)
            else:
                out.copy_(src)

        if self.dense:
            copy(self._array[(slice(c0, c1), *spatial)], dst)
            return
        if to_compute_device and self._blosc2_staging_available():
            for i, c in enumerate(range(c0, c1)):
                self._blosc2_channel_to_device(c, valid, out=dst[i])
            return
        if dst.device.type == "cpu":
            # all channels in one call, straight into dst (also where it is a strided view)
            self._array.read_into(dst.numpy(), (slice(c0, c1), *spatial))
            return
        shape = [ub - lb for lb, ub in valid]
        n = int(np.prod(shape, dtype=np.int64))
        buffer = self._read_buffer
        for i, c in enumerate(range(c0, c1)):
            if buffer is not None and n <= buffer.size:
                # a view into the shared read buffer: consumed by the (synchronous) copy before the next channel
                region = buffer[:n].reshape(1, *shape)
                self._array.read_into(region, (slice(c, c + 1), *spatial))
                region = region[0]
            else:
                region = np.asarray(self._array[(c, *spatial)])
            copy(torch.from_numpy(region), dst[i])
