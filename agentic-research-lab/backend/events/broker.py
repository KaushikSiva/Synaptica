from __future__ import annotations

import asyncio
from collections import defaultdict, deque
from typing import Any, Deque, Dict, List, Set


class EventBroker:
    def __init__(self, buffer_size: int = 200) -> None:
        self._buffer_size = buffer_size
        self._buffers: Dict[str, Deque[Dict[str, Any]]] = defaultdict(
            lambda: deque(maxlen=buffer_size)
        )
            
        self._subscribers: Dict[str, Set[asyncio.Queue]] = defaultdict(set)
        self._lock = asyncio.Lock()

    async def publish(self, run_id: str | None, event: Dict[str, Any]) -> None:
        if not run_id:
            return
        async with self._lock:
            buffer = self._buffers[run_id]
            buffer.append(event)
            subscribers = list(self._subscribers.get(run_id, set()))
        for queue in subscribers:
            await queue.put(event)

    async def subscribe(self, run_id: str) -> tuple[asyncio.Queue, List[Dict[str, Any]]]:
        queue: asyncio.Queue = asyncio.Queue()
        async with self._lock:
            self._subscribers[run_id].add(queue)
            backlog = list(self._buffers.get(run_id, []))
        return queue, backlog

    async def unsubscribe(self, run_id: str, queue: asyncio.Queue) -> None:
        async with self._lock:
            self._subscribers.get(run_id, set()).discard(queue)
            if not self._subscribers.get(run_id) and not self._buffers.get(run_id):
                self._subscribers.pop(run_id, None)
                self._buffers.pop(run_id, None)


event_broker = EventBroker()
