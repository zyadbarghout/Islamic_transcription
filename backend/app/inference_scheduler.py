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

    def __init__(self, capacity: int = 12) -> None:
        self.capacity = capacity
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
        corrections = [w for w in self._waiters if w.priority == 1]
        candidates = corrections if self._initial_streak >= 3 and corrections else self._waiters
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
        # A translation lease reserves both llama.cpp slots for one bilingual
        # bundle. Cohere has its own single decoder on the same venue runtime.
        self.translation = InferenceGate()
        # One active checkpoint and at most two waiting intervals. The live
        # Nemotron stream never waits for queue admission; a saturated
        # specialist falls back to its already-visible local wording and the
        # complete semantic interval can be verified later.
        self.verification = InferenceGate(capacity=2)


inference_scheduler = InferenceScheduler()
