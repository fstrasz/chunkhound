"""Direct contract test for the polling module, without the realtime service."""

from __future__ import annotations

from pathlib import Path

import pytest

from chunkhound.core.config.config import Config
from chunkhound.core.models import File
from chunkhound.core.types.common import Language
from chunkhound.providers.database.duckdb_provider import DuckDBProvider
from chunkhound.services.realtime import polling


def test_polling_reports_changed_and_removed_files_but_not_unchanged_ones(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Changes are found against the index for files the last walk left out,
    and against the last pass for files it returned."""
    root = (tmp_path / "repo").resolve()
    package = root / "package"
    package.mkdir(parents=True)
    first = root / "first.py"
    unchanged, changed, removed = (
        package / f"{name}.py" for name in ("unchanged", "changed", "removed")
    )
    db = tmp_path / "polling.duckdb"
    config = Config(
        target_dir=root,
        database={"path": str(db), "provider": "duckdb"},
        indexing={"include": ["**/*.py"], "exclude": []},
    )
    provider = DuckDBProvider(db, base_directory=root)
    provider.connect()
    try:
        for path in (first, unchanged, changed, removed):
            path.write_text("X = 1\n", encoding="utf-8")
            on_disk = path.stat()
            provider.insert_file(
                File(
                    path=path.relative_to(root).as_posix(),
                    mtime=on_disk.st_mtime,
                    language=Language.PYTHON,
                    size_bytes=on_disk.st_size,
                )
            )

        memory = polling.PollingMemory()
        # A walk lists a directory's files before its subdirectories, so this
        # pass returns only the first file.
        with monkeypatch.context() as patch:
            patch.setattr(polling, "_POLLING_FILE_LIMIT", 1)
            snapshot = polling.take_polling_snapshot(config, provider, root, memory)
        assert snapshot.truncated
        assert list(snapshot.files) == [first]
        assert list(snapshot.deleted) == []
        memory.record(snapshot)

        changed.write_text("X = 1000\n", encoding="utf-8")
        removed.unlink()
        snapshot = polling.take_polling_snapshot(config, provider, root, memory)
        assert set(snapshot.files) == {first, unchanged, changed}
        assert snapshot.files[first] == memory.known[first]
        # New to polling: a match with the index is what marks it unchanged.
        assert snapshot.indexed == {unchanged}
        assert list(snapshot.deleted) == [removed]
        memory.record(snapshot)

        changed.write_text("X = 1000000\n", encoding="utf-8")
        first.unlink()
        snapshot = polling.take_polling_snapshot(config, provider, root, memory)
        assert snapshot.files[changed] != memory.known[changed]
        assert snapshot.files[unchanged] == memory.known[unchanged]
        assert list(snapshot.deleted) == [first]
        memory.record(snapshot)
        assert set(memory.known) == {unchanged, changed}
    finally:
        provider.disconnect()
