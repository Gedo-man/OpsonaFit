"""Turn the pipeline's blocking event iterator into a Server-Sent Events stream.

The pipeline runs in a worker thread. Events cross into the event loop through
a queue. While nothing arrives (a CPU model can take many seconds before its
first token) a comment line is sent so proxies keep the connection open.
"""

from __future__ import annotations

import asyncio
import json
import threading
from collections.abc import AsyncIterator, Callable, Iterator
from typing import Any

_END = object()


def format_event(event: dict[str, Any]) -> str:
    return f"event: {event['type']}\ndata: {json.dumps(event, ensure_ascii=False)}\n\n"


async def stream_events(
    make_events: Callable[[], Iterator[dict[str, Any]]], keepalive_seconds: float
) -> AsyncIterator[str]:
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[Any] = asyncio.Queue()
    stop = threading.Event()

    def worker() -> None:
        try:
            for event in make_events():
                if stop.is_set():
                    return
                loop.call_soon_threadsafe(queue.put_nowait, event)
        except Exception as exc:  # surfaced to the client as an error event
            loop.call_soon_threadsafe(
                queue.put_nowait, {"type": "error", "message": f"Server error: {exc}"}
            )
        finally:
            loop.call_soon_threadsafe(queue.put_nowait, _END)

    threading.Thread(target=worker, daemon=True).start()
    try:
        while True:
            try:
                item = await asyncio.wait_for(queue.get(), timeout=keepalive_seconds)
            except asyncio.TimeoutError:
                yield ": keepalive\n\n"
                continue
            if item is _END:
                return
            yield format_event(item)
    finally:
        stop.set()  # client went away: let the worker stop at the next event
