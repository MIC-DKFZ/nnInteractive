"""TargetBuffer: the segmentation buffer the user handed in (usually shared with a GUI).

The session changes it only through the methods here; each saves the undo pre-image of what it overwrites, unless a
pre-image saved earlier in the same undo step already covers it. ``save_pre_image`` takes one ahead of a write (e.g.
while the GPU is busy); that is an optimization, not an obligation.
"""

from typing import List, Optional, Union

import numpy as np
import torch
from acvl_utils.cropping_and_padding.bounding_boxes import bounding_box_to_slice

from nnInteractive.inference.undo import UndoHistory, UndoOwner, restore_pre_image
from nnInteractive.utils.crop import paste_tensor

Box = List[List[int]]


class TargetBuffer(UndoOwner):
    def __init__(self, undo: UndoHistory):
        self.buffer: Optional[Union[np.ndarray, torch.Tensor]] = None
        self._undo = undo
        undo.register(self)

    def set(self, buffer) -> None:
        self.buffer = buffer

    @property
    def on_gpu(self) -> bool:
        """A pre-image of a buffer on the GPU has to wait for the GPU."""
        return isinstance(self.buffer, torch.Tensor) and self.buffer.device.type != "cpu"

    def _clip(self, bbox: Box) -> Optional[Box]:
        clipped = [[max(0, int(lb)), min(int(ub), int(s))] for (lb, ub), s in zip(bbox, self.buffer.shape)]
        return None if any(ub <= lb for lb, ub in clipped) else clipped

    def save_pre_image(self, bbox: Box) -> None:
        """Save the pre-image of ``bbox`` (clipped to the buffer) unless the current undo step already covers it."""
        if self.buffer is None or not self._undo.recording:
            return
        bbox = self._clip(bbox)
        if bbox is None or self._undo.covers(self, None, bbox):
            return
        self._undo.add(self, None, bbox, self._undo.compress(self.buffer[bounding_box_to_slice(bbox)]))

    def paste(self, prediction: torch.Tensor, bbox: Box) -> None:
        """Paste ``prediction`` at ``bbox``, which may extend past the buffer."""
        self.save_pre_image(bbox)
        target_device = self.buffer.device if isinstance(self.buffer, torch.Tensor) else torch.device("cpu")
        if prediction.device != target_device:
            # Narrow the 0/1 labels to uint8 on the source device before the transfer: the one-patch prediction is the
            # int64 argmax. Moving those 57 MB into fresh pageable host memory costs ~30 ms of page faults per prompt
            # on hosts without transparent huge pages (uint8: <1 ms). The paste casts to the buffer's dtype anyway.
            # .to("cpu", dtype=torch.uint8) would not help: blocking copies convert on the destination.
            prediction = prediction.to(torch.uint8)
        paste_tensor(self.buffer, prediction.to(target_device), bbox)

    def overwrite(self, values: np.ndarray) -> None:
        """Replace the whole buffer content with ``values``."""
        if self.buffer is None:
            return
        self.save_pre_image([[0, s] for s in self.buffer.shape])
        if isinstance(self.buffer, torch.Tensor):
            self.buffer[:] = torch.from_numpy(values)
        else:
            self.buffer[:] = values

    def clear(self) -> None:
        if self.buffer is None:
            return
        self.save_pre_image([[0, s] for s in self.buffer.shape])
        if isinstance(self.buffer, torch.Tensor):
            self.buffer.zero_()
        else:
            self.buffer.fill(0)

    def undo_restore(self, key, bbox, pre_image) -> None:
        if self.buffer is not None:
            restore_pre_image(self.buffer, bounding_box_to_slice(bbox), pre_image)
