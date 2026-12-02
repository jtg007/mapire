"""Document-local deterministic VMF ID allocation."""

from __future__ import annotations


class DeterministicIdAllocator:
    """Allocate positive, monotonic IDs in creation order.

    An allocator is intentionally document-local.  It never derives IDs from
    Python object identity, hashes, time, or global process state.
    """

    def __init__(self, *, first_id: int = 1) -> None:
        if isinstance(first_id, bool) or not isinstance(first_id, int) or first_id < 1:
            raise ValueError("first_id must be a positive integer")
        self._next_id = first_id

    def allocate(self) -> int:
        """Return the next positive ID and advance this allocator."""

        allocated = self._next_id
        self._next_id += 1
        return allocated
