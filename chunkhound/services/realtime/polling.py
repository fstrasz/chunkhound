"""The polling state machine: what one pass sees, and what polling remembers.

A pass walks at most ``_POLLING_FILE_LIMIT`` files. The index rows, read a page
at a time through the database provider, stand for the files a truncated walk
leaves out.
"""

from __future__ import annotations

import stat
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

from chunkhound.pipeline_bridge import rust_mtime_epsilon
from chunkhound.providers.database.serial_executor import (
    DatabaseTemporarilyUnavailableError,
)
from chunkhound.services.realtime_path_filter import RealtimePathFilter

if TYPE_CHECKING:
    from chunkhound.core.config.config import Config
    from chunkhound.interfaces.database_provider import DatabaseProvider

# Caps the files one poll walks.
_POLLING_FILE_LIMIT = 5_000
# Caps the files one poll checks on disk because its walk did not return them.
_POLLING_RECHECK_LIMIT = 1_000


class PollingSnapshot(NamedTuple):
    """One polling pass: ``(mtime_ns, size)`` by path, and how complete it is.

    ``deleted`` holds the files this pass found gone. ``indexed`` holds files new
    to polling whose index row matches them. ``partial`` is true if files may
    exist that this pass does not list.
    """

    files: dict[Path, tuple[int, int]]
    checked: int
    truncated: bool
    unreadable: list[Path]
    deleted: Sequence[Path] = ()
    indexed: frozenset[Path] = frozenset()
    partial: bool = False


@dataclass
class PollingMemory:
    """What polling remembers between passes.

    It never grows with the number of names seen: the index rows, read in pages,
    stand for every file the last pass did not return.
    """

    # The files of the last pass, as last seen. After a complete walk also the
    # earlier ones under paths it could not read.
    known: dict[Path, tuple[int, int]] = field(default_factory=dict)
    # True if the last pass was: files may exist that ``known`` does not list.
    partial: bool = False
    # The last index row checked in the current round, None between rounds.
    recheck_after: str | None = None
    # True while another round must follow the current one.
    recheck_due: bool = False

    def record(self, snapshot: PollingSnapshot) -> None:
        """Take over what a pass saw, once its changes are queued."""
        if snapshot.truncated:
            self.known = snapshot.files
        else:
            self.known.update(snapshot.files)
            for file_path in snapshot.deleted:
                self.known.pop(file_path, None)
        self.partial = snapshot.partial


def take_polling_snapshot(
    config: Config,
    provider: DatabaseProvider,
    watch_path: Path,
    memory: PollingMemory,
) -> PollingSnapshot:
    """Walk the tree once, off the event loop, and compare it with ``memory``.

    Each poll builds its own filter, so it uses the current rules and
    recovers after a filter failure.
    """
    current_files: dict[Path, tuple[int, int]] = {}
    # A Watchman fallback passes the root as requested. The walk skips a
    # linked top, and new-directory indexing uses the same root spelling as
    # the backend, so only polling resolves it here.
    root = watch_path.resolve()
    path_filter = RealtimePathFilter(config=config, root_path=root)
    walk = path_filter.walk_files(root, limit=_POLLING_FILE_LIMIT)
    unreadable = list(walk.unreadable)
    for file_path in walk.files:
        try:
            result = file_path.stat()
        except (FileNotFoundError, NotADirectoryError):
            continue
        except OSError:
            unreadable.append(file_path)
            continue
        current_files[file_path] = (result.st_mtime_ns, result.st_size)
    failed = set(unreadable)
    deleted = [
        path
        for path in memory.known
        if path not in current_files
        and path not in failed
        and failed.isdisjoint(path.parents)
    ]
    if walk.truncated:
        deleted = _no_longer_admitted(path_filter, deleted)
    deleted += _recheck_unseen_files(
        provider,
        root,
        memory,
        walk.truncated,
        current_files.keys() | set(deleted),
        failed,
    )
    partial = walk.truncated
    indexed: frozenset[Path] = frozenset()
    if memory.partial:
        unfamiliar = {
            path: fingerprint
            for path, fingerprint in current_files.items()
            if path not in memory.known
        }
        try:
            indexed = _files_matching_index(
                provider, root, unfamiliar, rust_mtime_epsilon(config)
            )
        except (DatabaseTemporarilyUnavailableError, TimeoutError):
            # Leave them out, so a later poll decides whether to queue them.
            for path in unfamiliar:
                del current_files[path]
            partial = True
    return PollingSnapshot(
        current_files,
        walk.checked,
        walk.truncated,
        unreadable,
        deleted,
        indexed,
        partial,
    )


def _files_matching_index(
    provider: DatabaseProvider,
    root: Path,
    files: dict[Path, tuple[int, int]],
    mtime_tolerance: float,
) -> frozenset[Path]:
    """Return the files whose index row has their current mtime and size."""
    if not files:
        return frozenset()
    by_row = {path.relative_to(root).as_posix(): path for path in files}
    matching = set()
    for row in provider.get_indexed_files(list(by_row)):
        path = by_row[row.path]
        mtime_ns, size = files[path]
        if row.size == size and row.mtime_matches(mtime_ns / 1e9, mtime_tolerance):
            matching.add(path)
    return frozenset(matching)


def _no_longer_admitted(
    path_filter: RealtimePathFilter, paths: list[Path]
) -> list[Path]:
    """Return the paths that even a walk without a limit would leave out."""
    # Resolved once per directory, not once per file.
    parents = {path.parent for path in paths}
    real_parents = {parent for parent in parents if parent.resolve() == parent}
    gone: list[Path] = []
    for path in paths:
        try:
            mode = path.stat(follow_symlinks=False).st_mode
        except (FileNotFoundError, NotADirectoryError):
            gone.append(path)
            continue
        except OSError:
            continue
        if not (
            stat.S_ISREG(mode)
            and path.parent in real_parents
            and path_filter.should_index(path, check_target=False)
        ):
            gone.append(path)
    if path_filter.is_degraded:
        raise RuntimeError("Realtime path filtering failed while polling")
    return gone


def _recheck_unseen_files(
    provider: DatabaseProvider,
    root: Path,
    memory: PollingMemory,
    truncated: bool,
    settled: set[Path],
    unreadable: set[Path],
) -> list[Path]:
    """Return indexed files found missing that truncated walks did not return.

    A truncated walk does not show whether a file it left out still exists.
    So polling pages through the index rows in rounds and checks at most
    ``_POLLING_RECHECK_LIMIT`` of them on disk per poll, skipping those in
    ``settled``. Rounds repeat while walks are truncated. One more round
    starts after the first complete walk, because ``memory.known`` does not
    list the files that earlier walks left out.

    Only a missing file counts. The scan also indexes files that polling
    rejects, such as tracked files that match .gitignore.
    """
    memory.recheck_due = memory.recheck_due or truncated
    starting = memory.recheck_after is None
    if starting and not memory.recheck_due:
        return []
    page_size = _POLLING_RECHECK_LIMIT + len(settled)
    try:
        page = provider.get_indexed_files(
            after=memory.recheck_after or "", limit=page_size
        )
    except (DatabaseTemporarilyUnavailableError, TimeoutError):
        return []  # The next poll tries this page again.

    gone: list[Path] = []
    checked = 0
    last: str | None = None
    for row in page:
        if checked == _POLLING_RECHECK_LIMIT:
            break
        last = row.path
        path = root / row.path
        if path in settled:
            continue
        checked += 1
        if path in unreadable or not unreadable.isdisjoint(path.parents):
            continue
        try:
            path.stat(follow_symlinks=False)
        except (FileNotFoundError, NotADirectoryError):
            gone.append(path)
        except OSError:
            continue
    if starting:
        memory.recheck_due = truncated
    at_end = not page or (len(page) < page_size and last == page[-1].path)
    memory.recheck_after = None if at_end else last
    return gone
