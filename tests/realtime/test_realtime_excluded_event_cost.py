"""A burst of excluded events crosses to the event loop once.

The watchdog handler runs on watchdog's thread and forwards its records to the
service's event loop; the two threads share one interpreter lock, so each
crossing is paid by both. After an npm install hundreds of thousands of
excluded events arrive at once, and an edit made then waits behind all of them.
"""

from __future__ import annotations

import asyncio
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from watchdog.events import FileCreatedEvent, FileDeletedEvent, FileModifiedEvent

from chunkhound.core.config.config import Config
from chunkhound.services.realtime.service import RealtimeIndexingService

_BURST = 200


class _CountingLoop:
    """The running loop, counting the calls made to it from another thread."""

    def __init__(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop
        self.crossings = 0

    def call_soon_threadsafe(self, *args: Any) -> asyncio.Handle:
        self.crossings += 1
        return self._loop.call_soon_threadsafe(*args)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._loop, name)


@pytest.mark.asyncio
async def test_excluded_burst_costs_one_loop_crossing(tmp_path: Path) -> None:
    root = (tmp_path / "repo").resolve()
    edited = root / "src" / "app.py"
    edited.parent.mkdir(parents=True)
    edited.write_text("x = 1\n")
    config = Config(
        database={"path": str(tmp_path / "db.duckdb"), "provider": "duckdb"},
        indexing={"realtime_backend": "watchdog"},
        target_dir=root,
    )
    # The database is the external boundary: note how many crossings had been
    # made each time it is asked what is indexed.
    crossings_at_lookup: list[int] = []

    def snapshot(_prefix: str) -> frozenset[str]:
        crossings_at_lookup.append(counting.crossings)
        return frozenset()

    provider = SimpleNamespace(
        get_base_directory=lambda: root,
        get_resolved_base_directory=lambda: root,
        snapshot_file_paths_under_directory=snapshot,
    )
    service = RealtimeIndexingService(SimpleNamespace(provider=provider), config)
    submitted: list[tuple[str, Path]] = []

    def submit(event_type: str, file_path: Path) -> tuple[bool, None]:
        submitted.append((event_type, file_path))
        return True, None

    service.rust_consumer = SimpleNamespace(submit_event=submit)
    loop = asyncio.get_running_loop()
    counting = _CountingLoop(loop)

    # The handler exactly as the service builds it for its watchdog observer.
    bootstrapped = service._bootstrap_fs_monitor(
        root,
        counting,  # type: ignore[arg-type]
        threading.Event(),
    )
    assert bootstrapped is not None
    handler = bootstrapped.event_handler
    # Only the events below reach the handler.
    service._stop_bootstrap_observer(bootstrapped.observer)
    counting.crossings = 0

    package = root / "node_modules" / "pkg"
    for i in range(_BURST):
        handler.dispatch(FileCreatedEvent(str(package / f"f{i}.js")))
    handler.dispatch(FileModifiedEvent(str(edited)))

    # One wakeup drains the burst; the edit records its source and its result.
    assert counting.crossings == 3
    assert submitted == [("modified", edited)]
    drained = loop.create_future()
    loop.call_soon(drained.set_result, None)
    await drained
    assert service._filtered_event_count == _BURST
    assert service._last_source_event_path == str(edited)

    # An excluded delete asks the database, which can wait; its source record
    # has crossed before that, so a status read counts it.
    crossings_before_delete = counting.crossings
    handler.dispatch(FileDeletedEvent(str(package / "gone.js")))
    assert crossings_at_lookup == [crossings_before_delete + 1]
