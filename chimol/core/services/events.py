"""``EventBus``: typed topics, many subscribers -- how the engine tells anyone.

The chrome had ten single-subscriber ``on_*`` attributes and the hosts polled
the object registry's revision. Both keep working; this is the multi-
subscriber door beside them, for plugins first (``api.on("objects.changed",
fn)``): a subscription outlives nothing it should not, a subscriber that
raises is logged and skipped, and ``unsubscribe_owner`` takes a plugin's
subscriptions out with it.

Topics the viewer publishes today (payload in brackets):

* ``objects.changed`` [``Change``] -- every registry mutation (add, remove,
  rename, reorder, visibility, measurements);
* ``selection.changed`` [``dict(atoms=list[int], residues=list[int])``] -- a
  pick or a ``select`` changed what is selected;
* ``frame.changed`` [``float`` position] -- the trajectory frame moved;
* ``command.executed`` [``str`` line] -- a command line ran without error
  (published by the command object, which owns that fact).
"""
from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Callable

log = logging.getLogger(__name__)

Handler = Callable[[Any], None]


@dataclass(frozen=True)
class Subscription:
    topic: str
    handler: Handler
    owner: str

    def cancel(self) -> None:  # bound by the bus at subscribe time
        raise NotImplementedError


class EventBus:
    def __init__(self) -> None:
        self._subs: dict[str, list[Subscription]] = defaultdict(list)

    def subscribe(self, topic: str, handler: Handler, *, owner: str = "anon") -> Subscription:
        sub = Subscription(topic, handler, owner)
        bus = self

        def _cancel(_self=sub) -> None:
            bus.unsubscribe(_self)

        object.__setattr__(sub, "cancel", _cancel)
        self._subs[topic].append(sub)
        return sub

    on = subscribe

    def unsubscribe(self, sub: Subscription) -> None:
        subs = self._subs.get(sub.topic)
        if subs and sub in subs:
            subs.remove(sub)

    def unsubscribe_owner(self, owner: str) -> None:
        for topic, subs in list(self._subs.items()):
            self._subs[topic] = [s for s in subs if s.owner != owner]

    def publish(self, topic: str, payload: Any = None) -> int:
        """Deliver *payload* to every subscriber of *topic*; returns how many heard it."""
        subs = list(self._subs.get(topic, ()))
        for sub in subs:
            try:
                sub.handler(payload)
            except Exception:  # noqa: BLE001 - one bad listener must not stop the rest
                log.warning("chimol: %s subscriber %r failed", topic, sub.owner, exc_info=True)
        return len(subs)

    emit = publish

    def topics(self) -> list[str]:
        return sorted(t for t, s in self._subs.items() if s)

    def count(self, topic: str) -> int:
        return len(self._subs.get(topic, ()))


__all__ = ["EventBus", "Handler", "Subscription"]
