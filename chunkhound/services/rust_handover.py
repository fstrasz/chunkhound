"""Shared Rust-pipeline database handover.

Both bulk indexing (`run_rust_indexing_phase`) and the opt-in realtime Rust
consumer run the native pipeline, which opens its own DuckDB connection under a
lease. Python must disconnect first and reconnect afterwards. Releasing opens a
Python connection and checkpoints, which damages a file another Rust run is
writing, so a handover first waits for `db.rust_pipeline_ownership` and keeps it
until Python has reconnected. The sequence —
move MCP searches to a copy of the index while an MCP server starts up, publish
the ownership flag *before* the (possibly slow) release so concurrent
submissions fast-fail for the whole window, tear down both the connection
manager's and the serial executor's connections, and reconnect in `finally` even
when the run raised — is subtle enough that it must live in one place.

Extracted from `rust_pipeline_runner.run_rust_indexing_phase` so the bulk path
and the realtime consumer share one definition.
"""

import asyncio
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from typing import Any

_OWNERSHIP_POLL_SECONDS = 0.05


@contextmanager
def rust_database_handover(db: Any | None) -> Iterator[None]:
    """Hand the database file to a native Rust run once no other run owns it.

    Blocks the calling thread while it waits. On an event loop, use
    ``run_with_rust_database``.
    """
    if db is None:
        yield
        return
    with db.rust_pipeline_ownership:
        _release(db)
        try:
            yield
        finally:
            _reconnect(db)


async def run_with_rust_database[T](db: Any, run: Callable[[], Awaitable[T]]) -> T:
    """Await ``run()`` inside a handover, without blocking the event loop.

    Once the database is owned, a cancellation reaches only ``run()``: the
    release and the reconnect always complete before ownership is given up, and
    the cancellation is raised afterwards.
    """
    # Polled, not awaited in a thread: a cancelled wait then never leaves a
    # thread behind that takes the lock with nobody to release it.
    while not db.rust_pipeline_ownership.acquire(blocking=False):
        await asyncio.sleep(_OWNERSHIP_POLL_SECONDS)

    loop = asyncio.get_running_loop()
    cancelled = False

    async def finish[R](future: asyncio.Future[R], *, cancel: bool = False) -> R:
        nonlocal cancelled
        while not future.done():
            try:
                await asyncio.wait({future})
            except asyncio.CancelledError:
                if cancel and not cancelled:
                    future.cancel()
                cancelled = True
        return future.result()

    try:
        await finish(loop.run_in_executor(None, _release, db))
        try:
            if cancelled:
                raise asyncio.CancelledError
            result = await finish(asyncio.ensure_future(run()), cancel=True)
        finally:
            await finish(loop.run_in_executor(None, _reconnect, db))
    finally:
        db.rust_pipeline_ownership.release()
    if cancelled:
        raise asyncio.CancelledError
    return result


def _release(db: Any) -> None:
    """Release the database file. The caller holds ownership.

    Searches move to a copy first, while the index can still be read; if that
    fails, the database stays open and the error propagates. Then publishes
    ``set_rust_pipeline_in_progress(True)`` before the release, so the
    fast-fail guard is live for the whole, possibly seconds-long, checkpoint.

    Deliberately not gated on ``db.is_connected``: that property only reflects
    the connection manager's connection, not the executor's separate
    thread-local one, and a prior run that failed mid-release can leave the two
    out of sync. ``release_for_rust_pipeline()`` is idempotent, so it is always
    safe to call.

    A release failure propagates (a native run must not start on an ambiguously
    closed connection), after a reconnect.
    """
    startup_search = getattr(db, "startup_search", None)
    if startup_search is not None:
        startup_search.prepare_before_release()
    db.set_rust_pipeline_in_progress(True)
    try:
        db.release_for_rust_pipeline()
    except Exception:
        _reconnect(db)
        raise


def _reconnect(db: Any) -> None:
    """Reopen the Python-side connection, so the process is never left without."""
    # Clear the flag before connect(): connect()'s own defense-in-depth check
    # would otherwise reject this trusted reconnect.
    db.set_rust_pipeline_in_progress(False)
    db.connect()
