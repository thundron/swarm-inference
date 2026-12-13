"""Single-coordinator slot lease with epoch fencing.

All slot submissions must go through one ``SlotLease`` arbiter. Each
reservation mints a new epoch; operations carrying a stale epoch are refused.

Lifecycle::

    reserve(ttl) -> epoch          # slot becomes available for ttl seconds
    borrow(epoch) -> bool          # a borrower starts running on the slot
    yield_slot(epoch)              # borrower stops running
    claim(epoch) -> bool           # a claimant takes the slot before expiry
    release(epoch)                 # claimant gives the slot back

The class is thread-safe; every method takes one internal lock.
"""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable
from typing import Any

__all__ = ["SlotLease"]


class SlotLease:
    """Thread-safe, epoch-fenced lease over a single inference slot.

    Args:
        clock: Monotonic time source in seconds. Injectable for tests.
    """

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self._epoch = 0
        self._until = 0.0
        self._claimed = False
        self._running = False

    def _active(self, now: float) -> bool:
        """Return True while the current reservation has not expired."""
        return now < self._until

    def reserve(self, ttl: float) -> int:
        """Reserve the slot for ``ttl`` seconds and return the new epoch.

        Raises:
            ValueError: If ``ttl`` is not a positive finite number, or the slot
                is still held, claimed or running.
        """
        if not math.isfinite(ttl) or ttl <= 0:
            raise ValueError("ttl must be a finite positive number")
        with self._lock:
            now = self._clock()
            if self._claimed or self._running or self._active(now):
                raise ValueError("slot unavailable")
            self._epoch += 1
            self._until = now + ttl
            return self._epoch

    def borrow(self, epoch: int) -> bool:
        """Start running on the slot. Return False if the epoch is stale or the lease expired."""
        with self._lock:
            if epoch != self._epoch or self._claimed or self._running:
                return False
            if not self._active(self._clock()):
                return False
            self._running = True
            return True

    def yield_slot(self, epoch: int) -> None:
        """Stop running on the slot.

        Raises:
            ValueError: If the epoch is not current or nothing is borrowed.
        """
        with self._lock:
            if epoch != self._epoch or not self._running:
                raise ValueError("invalid borrower")
            self._running = False

    def claim(self, epoch: int) -> bool:
        """Claim the slot. At most one caller wins per epoch.

        Returns False if the epoch is stale, the slot is already claimed, or the
        lease has expired.
        """
        with self._lock:
            if epoch != self._epoch or self._claimed:
                return False
            if not self._active(self._clock()):
                return False
            self._claimed = True
            return True

    def release(self, epoch: int) -> None:
        """Release a claimed slot.

        Raises:
            ValueError: If the epoch is not current, the slot is not claimed, or
                the slot is still borrowed.
        """
        with self._lock:
            if epoch != self._epoch or not self._claimed or self._running:
                raise ValueError("invalid release")
            self._claimed = False
            self._until = 0.0

    def snapshot(self) -> dict[str, Any]:
        """Return a copy of the lease state for logging or inspection."""
        with self._lock:
            return {
                "epoch": self._epoch,
                "until": self._until,
                "claimed": self._claimed,
                "running": self._running,
            }
