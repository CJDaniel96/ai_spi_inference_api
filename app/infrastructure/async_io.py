"""Await supervised IO without blocking the controller."""

from __future__ import annotations

import asyncio

from app.infrastructure.deadline_io import DeadlineIO, IOWorkerStillRunning


async def call_io(lane: DeadlineIO, function, *args, deadline_at: float, **kwargs):
    try:
        lane.submit(function, *args, deadline_at=deadline_at, function_kwargs=kwargs)
        while True:
            done, result = lane.poll()
            if done:
                return result
            await asyncio.sleep(0.005)
    except IOWorkerStillRunning:
        raise
    except BaseException as exc:
        try:
            lane.close()
        except IOWorkerStillRunning as stop_error:
            raise stop_error from exc
        raise
