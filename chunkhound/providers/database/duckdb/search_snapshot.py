"""A private, read-only copy of the committed search data."""

import uuid
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any

from chunkhound.providers.database.duckdb.schema_constants import (
    _embedding_tables_where_clause,
)

if TYPE_CHECKING:
    from chunkhound.providers.database.duckdb_provider import DuckDBProvider


def copy_search_tables(source: Any, target: Path) -> list[str]:
    """Copy the files, chunks and embedding tables to a new database at ``target``.

    ``source`` is an open DuckDB connection. The copy is one transaction on a
    cursor of its own, so other connections keep reading and writing meanwhile.
    Returns the copied tables, or none when ``source`` has no files yet.
    """
    alias = f"search_copy_{uuid.uuid4().hex}"
    with source.cursor() as cursor:
        if cursor.execute("SELECT 1 FROM files LIMIT 1").fetchone() is None:
            return []
        catalog = cursor.execute("SELECT current_database()").fetchone()[0]
        embedding_tables = cursor.execute(
            "SELECT table_name FROM information_schema.tables "
            "WHERE table_catalog = current_database() "
            f"AND {_embedding_tables_where_clause()}"
        ).fetchall()
        tables = ["files", "chunks", *(name for (name,) in embedding_tables)]
        quoted_catalog = '"' + catalog.replace('"', '""') + '"'
        quoted_target = "'" + str(target).replace("'", "''") + "'"
        cursor.execute(f"ATTACH {quoted_target} AS {alias}")
        try:
            cursor.execute("BEGIN TRANSACTION")
            try:
                for table in tables:
                    cursor.execute(
                        f"CREATE TABLE {alias}.main.{table} AS "
                        f"SELECT * FROM {quoted_catalog}.main.{table}"
                    )
            except BaseException:
                cursor.execute("ROLLBACK")
                raise
            cursor.execute("COMMIT")
            cursor.execute(f"CHECKPOINT {alias}")
        finally:
            cursor.execute(f"DETACH {alias}")
    return tables


class SearchSnapshot:
    """An open copy of the search data and the directory that holds it."""

    def __init__(
        self, directory: TemporaryDirectory[str], provider: "DuckDBProvider"
    ) -> None:
        self._directory = directory
        self.provider = provider

    @property
    def size_bytes(self) -> int:
        """Size of the copied database file."""
        return Path(self.provider.db_path).stat().st_size

    def close(self) -> None:
        """Close the copy, then remove its files."""
        try:
            self.provider.close()
        finally:
            self._directory.cleanup()
