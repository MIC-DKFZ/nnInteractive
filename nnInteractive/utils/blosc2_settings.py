"""blosc2 parameters shared by the interaction array and the undo pre-images."""

from dataclasses import dataclass
from typing import Optional

import blosc2


@dataclass(frozen=True)
class Blosc2Settings:
    compression_nthreads: int
    # Threads for every blosc2 array the session reads. Deliberately explicit: blosc2's own default follows
    # blosc2.nthreads at array creation; only BLOSC_NTHREADS overrides it (c-blosc2 applies it to every context).
    decompression_nthreads: int

    def cparams(self, nthreads: Optional[int] = None) -> dict:
        """LZ4/NOFILTER: interactions compress better with NOFILTER, which is also faster than SHUFFLE. Level 1, not
        5: the interactions are mostly zeros, so the compressed size is unchanged (0.4 MB either way on a 2.9 GB
        8x694x512x512 fp16 tensor, measured) while compression drops 271 ms -> 80 ms."""
        return {
            "codec": blosc2.Codec.LZ4,
            "clevel": 1,
            "filters": [blosc2.Filter.NOFILTER],
            "nthreads": self.compression_nthreads if nthreads is None else nthreads,
        }

    def dparams(self) -> dict:
        return {"nthreads": self.decompression_nthreads}
