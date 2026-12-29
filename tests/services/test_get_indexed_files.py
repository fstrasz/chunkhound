"""Provider-level test for get_indexed_files: fingerprints and paging."""

from __future__ import annotations

from pathlib import Path

from chunkhound.core.models import File
from chunkhound.core.types.common import Language
from chunkhound.providers.database.duckdb_provider import DuckDBProvider


def test_duckdb_get_indexed_files_matches_fingerprints_and_pages(
    tmp_path: Path,
) -> None:
    """Polling and the Rust precheck call a file unchanged on this comparison,
    so it must hold in any time zone; a page must continue where the last ended."""
    base = tmp_path / "repo"
    base.mkdir()
    provider = DuckDBProvider(tmp_path / "files.duckdb", base_directory=base)
    provider.connect()
    try:
        # The files table stores local time, so UTC would hide a missed shift.
        provider.execute_query("SET TimeZone = 'America/Los_Angeles'")
        mtime = 1_750_000_000.25
        for size, path in enumerate(["b.py", "a/z.py", "c.py", "a.py"]):
            provider.insert_file(
                File(
                    path=path,
                    mtime=mtime,
                    language=Language.PYTHON,
                    size_bytes=size,
                )
            )

        rows = provider.get_indexed_files(["c.py", "missing.py", "b.py"])
        assert [(row.path, row.size) for row in rows] == [("b.py", 0), ("c.py", 2)]
        assert all(row.mtime_matches(mtime, 0.01) for row in rows)
        assert not any(row.mtime_matches(mtime + 1, 0.01) for row in rows)
        assert provider.get_indexed_files([]) == []

        first = provider.get_indexed_files(limit=3)
        rest = provider.get_indexed_files(after=first[-1].path, limit=3)
        assert [row.path for row in first] == ["a.py", "a/z.py", "b.py"]
        assert [row.path for row in rest] == ["c.py"]
        assert provider.get_indexed_files() == first + rest
    finally:
        provider.disconnect()
