import sys

from .bpe import (
    BPEModel as BPEModel,
    BPETokenizer as BPETokenizer,
    BPETrainer as BPETrainer,
)
from .fast_bpe import (
    FastBPETokenizer as FastBPETokenizer,
    FastBPETrainer as FastBPETrainer,
)
from .utils import (
    bytes_to_unicode as bytes_to_unicode,
    unicode_to_bytes as unicode_to_bytes,
)

# TODO: Remove this part when Python 3.14 is the minimum supported version.
if sys.version_info < (3, 14):

    def _patch_heapq_for_max_heap():
        """Patch the ``heapq`` module to add support for max heaps in Python < 3.14."""

        import heapq

        def _heappush_max[T](heap: list[T], item: T) -> None:
            heap.append(item)
            heapq._siftdown_max(heap, 0, len(heap) - 1)

        def _heappushpop_max[T](heap: list[T], item: T) -> T:
            heapq._heappush_max(heap, item)
            return heapq._heappop_max(heap)

        heapq._heappush_max = _heappush_max
        heapq._heappushpop_max = _heappushpop_max

        for func in (
            '_heappush_max',
            '_heappop_max',
            '_heappushpop_max',
            '_heapreplace_max',
            '_heapify_max',
        ):
            if not hasattr(heapq, func):
                raise ImportError(
                    f'Failed to patch heapq for max heap support: {func[1:]!r} not found.'
                )

        for attr in dir(heapq):
            if attr.startswith('_heap') and attr.endswith('_max'):
                setattr(heapq, attr[1:], getattr(heapq, attr))

    _patch_heapq_for_max_heap()
    del _patch_heapq_for_max_heap
