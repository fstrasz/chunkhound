"""Keeps MCP search answering while startup writes to the index."""

import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING, cast

from chunkhound.services.search_service import SearchService

if TYPE_CHECKING:
    from chunkhound.interfaces.database_provider import DatabaseProvider
    from chunkhound.providers.database.duckdb.search_snapshot import SearchSnapshot
    from chunkhound.providers.database.duckdb_provider import DuckDBProvider


class StartupSearch:
    """Chooses the index view each search uses during startup.

    The first handover of the database to a Rust run copies the committed index
    and moves new searches to that copy. They stay on it across every later
    handover until ``finish_startup`` moves them back to the live index.

    Lock order: the handover's ``rust_pipeline_ownership``, then ``_condition``.
    ``_condition`` only guards the fields below and is never held across SQL, an
    await or a callback, and searches never take the ownership lock.
    """

    def __init__(
        self,
        provider: "DuckDBProvider",
        search_service: SearchService,
        log: Callable[[str], None],
    ) -> None:
        self._provider = provider
        self._search_service = search_service
        self._log = log
        self._condition = threading.Condition()
        self._armed = True
        self._stopping = False
        # Open until the last search on it has ended.
        self._snapshot: SearchSnapshot | None = None
        # What new searches use; None is the live index.
        self._reader: SearchService | None = None
        self._live_searches = 0
        self._copy_searches = 0

    @property
    def holds_copy(self) -> bool:
        """Whether new searches are answered from the copy."""
        return self._reader is not None

    @contextmanager
    def pin_search(self) -> Iterator[SearchService | None]:
        """Keep one search on one view from start to end.

        Yields the service to search with, or None for the live index.
        """
        with self._condition:
            if self._stopping:
                raise RuntimeError("The server is shutting down")
            reader = self._reader
            if reader is None:
                self._live_searches += 1
            else:
                self._copy_searches += 1
        try:
            yield reader
        finally:
            with self._condition:
                if reader is None:
                    self._live_searches -= 1
                else:
                    self._copy_searches -= 1
                self._condition.notify_all()

    def prepare_before_release(self) -> None:
        """Move searches to a copy before Python gives up the database.

        The caller holds ``rust_pipeline_ownership`` and is not on the event
        loop. Returns once no search uses the live index. An error means the
        database must not be handed over.
        """
        if not self._armed or self.holds_copy:
            return
        started = time.monotonic()
        self._log("startup search: copying the index")
        snapshot = self._provider.create_search_snapshot()
        if snapshot is None:
            self._armed = False
            self._log("startup search: the index is empty, nothing to copy")
            return
        reader = self._search_service.bound_to(
            cast("DatabaseProvider", snapshot.provider)
        )
        with self._condition:
            self._snapshot = snapshot
            self._reader = reader
        self._log(
            "startup search: answering from the copy "
            f"seconds={time.monotonic() - started:.3f} bytes={snapshot.size_bytes}"
        )
        with self._condition:
            self._condition.wait_for(lambda: self._live_searches == 0 or self._stopping)
            if self._stopping:
                raise RuntimeError("The server is shutting down")

    def note_batch(self, error: str | None, kept: set[str]) -> None:
        """Log what a queued batch could not apply while startup catches up."""
        if not self._armed:
            return
        if error is not None:
            self._log(f"startup search: a queued batch failed: {error}")
        if kept:
            self._log(
                "startup search: a queued batch kept the earlier content of "
                f"{', '.join(sorted(kept))}"
            )

    def finish_startup(self, caught_up: Callable[[], bool]) -> bool:
        """Move new searches to the live index if startup has caught up.

        ``caught_up`` runs while no writer can start. Returns False, without
        waiting, when a writer owns the database or ``caught_up`` says no.
        """
        ownership = self._provider.rust_pipeline_ownership
        if not ownership.acquire(blocking=False):
            return False
        try:
            if not caught_up():
                return False
            with self._condition:
                self._armed = False
                self._reader = None
        finally:
            ownership.release()
        self._log("startup search: caught up, answering from the live index")
        return True

    def close_copy(self) -> None:
        """Close the copy once the last search on it has ended."""
        with self._condition:
            self._condition.wait_for(lambda: self._copy_searches == 0)
            snapshot, self._snapshot = self._snapshot, None
        if snapshot is not None:
            snapshot.close()

    def stop_admission(self) -> None:
        """Refuse new searches and abort a handover that waits for running ones."""
        with self._condition:
            self._stopping = True
            self._condition.notify_all()

    def wait_for_writers(self, consumer_joined: threading.Event | None) -> None:
        """Block until no Rust run can touch the database any more.

        ``consumer_joined`` is set once the realtime worker thread has ended.
        """
        if consumer_joined is not None:
            consumer_joined.wait()
        with self._provider.rust_pipeline_ownership:
            pass
