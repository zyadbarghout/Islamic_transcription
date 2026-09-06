from __future__ import annotations

import asyncio
from collections import defaultdict
from dataclasses import dataclass
from uuid import UUID, uuid4

from .live_models import LiveEvent
from .live_store import LiveStore


@dataclass
class Subscription:
    id: UUID
    session_id: UUID
    role: str
    queue: asyncio.Queue[LiveEvent]
    dropped_events: int = 0


class LiveEventBroker:
    """Persists once, then fans out without awaiting slow clients."""

    def __init__(self, store: LiveStore, queue_size: int = 256) -> None:
        self.store = store
        self.queue_size = queue_size
        self._subscriptions: dict[UUID, dict[UUID, Subscription]] = defaultdict(dict)

    def subscribe(self, session_id: UUID, role: str) -> Subscription:
        subscription = Subscription(
            id=uuid4(),
            session_id=session_id,
            role=role,
            queue=asyncio.Queue(maxsize=self.queue_size),
        )
        self._subscriptions[session_id][subscription.id] = subscription
        return subscription

    def unsubscribe(self, subscription: Subscription) -> None:
        subscriptions = self._subscriptions.get(subscription.session_id)
        if subscriptions is None:
            return
        subscriptions.pop(subscription.id, None)
        if not subscriptions:
            self._subscriptions.pop(subscription.session_id, None)

    def metrics(self, session_id: UUID) -> dict[str, int]:
        subscriptions = list(self._subscriptions.get(session_id, {}).values())
        return {
            "subscriber_count": len(subscriptions),
            "queued_events": sum(item.queue.qsize() for item in subscriptions),
            "dropped_client_events": sum(
                item.dropped_events for item in subscriptions
            ),
        }

    def publish(
        self,
        session_id: UUID,
        event_type: str,
        payload: dict,
        *,
        segment_id: UUID | None = None,
        revision: int | None = None,
        audience_visible: bool = False,
    ) -> LiveEvent:
        event = self.store.append_event(
            session_id,
            event_type,
            payload,
            segment_id=segment_id,
            revision=revision,
            audience_visible=audience_visible,
        )
        for subscription in list(self._subscriptions.get(session_id, {}).values()):
            if subscription.role in {"audience", "output"} and not audience_visible:
                continue
            if subscription.role == "output" and event_type not in {"caption.published", "caption.updated", "segments.discarded", "session.ended", "session.output_settings_changed"}:
                continue
            if subscription.queue.full():
                try:
                    subscription.queue.get_nowait()
                    subscription.dropped_events += 1
                except asyncio.QueueEmpty:
                    pass
            try:
                subscription.queue.put_nowait(event)
            except asyncio.QueueFull:
                subscription.dropped_events += 1
        return event
