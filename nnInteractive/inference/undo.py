"""Undo history: the pre-images of the last interactions.

Every interaction gets one ``UndoStep``. Whatever changes persistent state during the interaction (the
``InteractionStore``, the ``TargetBuffer``) first saves the pre-image of the region it is about to overwrite in the
current step. Undoing a step restores its pre-images in reverse order, which reproduces the state before the
interaction exactly. Steps are undone newest first, so each one finds the state it was recorded against; that is all
it takes to keep several of them.

The cost of a step scales with the size of the change, not the image: pre-images are compressed, and regions that
were all zeros are recorded as ``None``.
"""

from typing import Callable, List, Optional

import numpy as np
import torch

from nnInteractive.utils.interaction_regions import box_contains

Box = List[List[int]]


def restore_pre_image(dst, slicer: tuple, pre_image) -> None:
    """Write a pre-image back into ``dst[slicer]`` (``None``: the region was all zeros). ``dst``: dense tensor, numpy
    array or blosc2 array."""
    if pre_image is None:
        if isinstance(dst, torch.Tensor):
            dst[slicer].zero_()
        else:
            dst[slicer] = 0
        return
    # pre-images are blosc2 arrays
    if isinstance(dst, np.ndarray):
        # numpy target buffer: decompress straight into the region, no temporary
        pre_image.read_into(dst[slicer])
        return
    if not isinstance(dst, torch.Tensor):
        # blosc2 interactions
        dst[slicer] = pre_image[:]
        return
    view = dst[slicer]
    if view.device.type == "cpu":
        # decompress straight into the region (contiguous or not), no temporary
        pre_image.read_into(view.numpy())
    else:
        values = pre_image[:]
        if not isinstance(values, torch.Tensor):
            values = torch.from_numpy(values)
        view.copy_(values)


class UndoOwner:
    """Something whose changes the history records. ``undo_restore`` is required, the rest is for owners that keep
    bookkeeping next to their data (the InteractionStore's dirty channels and tracked regions)."""

    def undo_restore(self, key, bbox: Optional[Box], pre_image) -> None:
        """Write ``pre_image`` back. ``bbox`` None: the pre-image is everything the owner holds."""
        raise NotImplementedError

    def undo_snapshot(self):
        """Bookkeeping to hand to ``undo_finish`` when the step that starts now is undone."""
        return None

    def undo_finish(self, snapshot) -> None:
        """Called after the pre-images of a step were restored."""

    def undo_mark(self):
        """Bookkeeping to hand to ``undo_rollback`` if pre-images saved from now on are dropped again."""
        return None

    def undo_rollback(self, mark) -> None:
        pass


class UndoStep:
    """The pre-images of one interaction, in write order."""

    def __init__(self, owners: List[UndoOwner]):
        self.records: list = []  # (owner, key, bbox, pre_image); bbox None = everything the owner holds
        self.snapshots = [(o, o.undo_snapshot()) for o in owners]
        self.state: dict = {}  # for the session: scalar state from before the interaction

    def covers(self, owner: UndoOwner, key, bbox: Box) -> bool:
        """True if a pre-image already in this step restores ``bbox`` of ``owner``/``key``. Records are restored in
        reverse order, so the earliest pre-image of a voxel is the one that counts: later ones are redundant."""
        for o, k, b, _ in self.records:
            if o is owner and (b is None or (k == key and box_contains(b, bbox))):
                return True
        return False

    def bboxes(self, owner: UndoOwner) -> List[Box]:
        return [b for o, _, b, _ in self.records if o is owner and b is not None]

    def restore(self) -> None:
        # A whole-owner record restores everything the owner holds: its records written after the earliest such
        # record would only be overwritten again, so they are skipped.
        first_whole = {}
        for i, (o, _, b, _) in enumerate(self.records):
            if b is None:
                first_whole.setdefault(id(o), i)
        for i in reversed(range(len(self.records))):
            o, k, b, pre_image = self.records[i]
            if i > first_whole.get(id(o), len(self.records)):
                continue
            o.undo_restore(k, b, pre_image)
        for o, snapshot in self.snapshots:
            o.undo_finish(snapshot)

    def stored_nbytes(self) -> int:
        """Bytes the compressed pre-images of this step hold in RAM."""
        return sum(p.schunk.cbytes for _, _, _, p in self.records if p is not None)


class UndoHistory:
    """The steps of the last ``levels`` interactions, oldest first. With 0 levels nothing is ever recorded."""

    def __init__(self, levels: int, compress: Callable):
        """``compress``: makes the compressed in-RAM copy of an array region (numpy array or torch view)."""
        self.levels = max(int(levels), 0)
        self.compress = compress
        self._owners: List[UndoOwner] = []
        self._steps: List[UndoStep] = []

    def register(self, owner: UndoOwner) -> None:
        self._owners.append(owner)

    def unregister(self, owner: UndoOwner) -> None:
        self._owners = [o for o in self._owners if o is not owner]

    def __len__(self) -> int:
        return len(self._steps)

    def stored_nbytes(self) -> int:
        return sum(s.stored_nbytes() for s in self._steps)

    # ------------------------------------------------------------- per interaction
    def begin(self) -> Optional[UndoStep]:
        """Start the step of a new interaction (None with 0 levels). The oldest step is only forgotten in
        ``commit``, so an interaction that fails and is rolled back leaves the history as it was."""
        if self.levels == 0:
            self._steps.clear()
            return None
        self._steps.append(UndoStep(self._owners))
        return self._steps[-1]

    def commit(self) -> None:
        """The interaction succeeded: forget the steps beyond ``levels``."""
        del self._steps[: max(len(self._steps) - self.levels, 0)]

    def pop(self) -> Optional[UndoStep]:
        """Take the newest step out of the history (to restore it), or None."""
        return self._steps.pop() if self._steps else None

    def clear(self) -> None:
        self._steps.clear()

    # ------------------------------------------------------------------ recording
    @property
    def recording(self) -> bool:
        return len(self._steps) > 0

    def covers(self, owner: UndoOwner, key, bbox: Box) -> bool:
        return self._steps[-1].covers(owner, key, bbox)

    def add(self, owner: UndoOwner, key, bbox: Optional[Box], pre_image) -> None:
        self._steps[-1].records.append((owner, key, bbox, pre_image))

    def mark(self):
        """Position to hand to ``drop_since``: for pre-images saved ahead of a write that may not happen."""
        step = self._steps[-1]
        return step, len(step.records), [(o, o.undo_mark()) for o in self._owners]

    def drop_since(self, mark) -> None:
        step, n_records, owner_marks = mark
        del step.records[n_records:]
        for o, m in owner_marks:
            o.undo_rollback(m)
