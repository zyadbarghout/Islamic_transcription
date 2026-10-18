"""Bounded admission to local inference, independent of model transport guards."""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass
from itertools import count


class InferenceBusy(RuntimeError):
    pass


@dataclass
class _Waiter:
    priority: int
    order: int
    future: asyncio.Future


class InferenceGate:
    """One model request/bilingual bundle; bounded, cancellation-safe waiters.

    Initial translations have priority, but after three initial bundles a
    queued correction gets a turn. Suggestions never displace either.
    """

    def __init__(self, capacity: int = 12, *, max_high_priority_streak: int = 2) -> None:
        self.capacity = capacity
        self.max_high_priority_streak = max(1, max_high_priority_streak)
        self._active = False
        self._waiters: list[_Waiter] = []
        self._order = count()
        self._initial_streak = 0

    @property
    def queue_depth(self) -> int:
        return len(self._waiters)

    def _dispatch(self) -> None:
        self._waiters = [w for w in self._waiters if not w.future.cancelled()]
        if self._active or not self._waiters:
            return
        correction_waiters = [w for w in self._waiters if w.priority == 1]
        candidates = (
            correction_waiters
            if self._initial_streak >= self.max_high_priority_streak
            and correction_waiters
            else self._waiters
        )
        next_item = min(candidates, key=lambda w: (w.priority, w.order))
        self._waiters.remove(next_item)
        self._active = True
        self._initial_streak = self._initial_streak + 1 if next_item.priority == 0 else 0
        next_item.future.set_result(None)

    @asynccontextmanager
    async def lease(self, priority: int = 0):
        if len(self._waiters) >= self.capacity:
            raise InferenceBusy("Local inference is busy; the caption is retained for retry")
        future = asyncio.get_running_loop().create_future()
        waiter = _Waiter(priority, next(self._order), future)
        self._waiters.append(waiter)
        self._dispatch()
        acquired = False
        try:
            await future
            acquired = True
            yield
        finally:
            # Cancellation can arrive after checkout but before the await
            # returns. That lease still has to be released.
            if acquired or (future.done() and not future.cancelled()):
                self._active = False
            elif waiter in self._waiters:
                self._waiters.remove(waiter)
            self._dispatch()


class InferenceScheduler:
    def __init__(self) -> None:
        # Cohere and llama.cpp both use the venue's Apple Silicon resources.
        # Serializing those heavyweight jobs prevents Metal contention from
        # delaying the always-on Nemotron stream. Verification has priority 0;
        # translation call sites use priorities 1-3. After two verifications a
        # waiting translation gets a turn so completed captions still advance.
        self.heavy = InferenceGate(capacity=16, max_high_priority_streak=2)
        self.translation = self.heavy
        self.verification = self.heavy
        # DeepL and other cloud engines run on someone else's hardware. They
        # keep their own source-ordered lane so a remote round trip never
        # holds the Metal lease that the Cohere verifier is waiting for.
        self.cloud_translation = InferenceGate(capacity=16, max_high_priority_streak=2)


inference_scheduler = InferenceScheduler()
