"""Shared Rust-pipeline database handover.

Both bulk indexing (`run_rust_indexing_phase`) and the opt-in realtime Rust
consumer run the native pipeline, which opens its own DuckDB connection under a
lease. Python must disconnect first and reconnect afterwards. Releasing opens a
Python connection and checkpoints, which damages a file another Rust run is
writing, so a handover needs `db.rust_pipeline_ownership` first and keeps it
until Python has reconnected. The sequence —
move MCP searches to a copy of the index while an MCP server starts up, publish
the ownership flag *before* the (possibly slow) release so concurrent
submissions fast-fail for the whole window, tear down both the connection
manager's and the serial executor's connections, and reconnect in `finally` even
when the run raised — is subtle enough that it must live in one place.

Extracted from `rust_pipeline_runner.run_rust_indexing_phase` so the bulk path
and the realtime consumer share one definition.

A scan takes its turn with ``database_turn`` before it lists the files, and runs
Rust inside that turn.
"""

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from contextlib import asynccontextmanager, contextmanager
from typing import Any


@contextmanager
def rust_database_handover(db: Any | None) -> Iterator[None]:
    """Hand the database file to a native Rust run once no other run owns it.

    Blocks the calling thread while it waits. On an event loop, use
    ``run_with_rust_database`` inside ``database_turn``.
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

    The caller holds ``database_turn``. A cancellation reaches only ``run()``:
    the release and the reconnect always complete before this returns, so before
    ownership is given up, and the cancellation is raised afterwards.
    """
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

    await finish(loop.run_in_executor(None, _release, db))
    try:
        if cancelled:
            raise asyncio.CancelledError
        result = await finish(asyncio.ensure_future(run()), cancel=True)
    finally:
        await finish(loop.run_in_executor(None, _reconnect, db))
    if cancelled:
        raise asyncio.CancelledError
    return result


@asynccontextmanager
async def database_turn(db: Any) -> AsyncIterator[None]:
    """Wait until no Rust run owns the database, and hold off runs until the exit.

    Python keeps its connection, so searches go on. The body hands the database
    to Rust only with ``run_with_rust_database``; ``rust_database_handover``
    would wait for this turn to end.
    """
    await db.rust_pipeline_ownership.acquire_async()
    try:
        yield
    finally:
        db.rust_pipeline_ownership.release()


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
