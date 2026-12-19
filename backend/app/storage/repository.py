import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.domain import Chunk, DocumentSegment


class SQLiteRepository:
    def __init__(self, database_path: Path, uploads_dir: Path) -> None:
        self.database_path = database_path
        self.uploads_dir = uploads_dir
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    file_path TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    segment_count INTEGER NOT NULL,
                    chunk_count INTEGER NOT NULL,
                    chunking_strategy TEXT NOT NULL,
                    chunk_size INTEGER NOT NULL,
                    chunk_overlap INTEGER NOT NULL,
                    chunk_unit TEXT NOT NULL DEFAULT 'chars',
                    chunking_params_json TEXT NOT NULL DEFAULT '{}'
                );
                CREATE TABLE IF NOT EXISTS parent_chunks (
                    id TEXT PRIMARY KEY,
                    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                    content TEXT NOT NULL,
                    page_number INTEGER,
                    section_heading TEXT,
                    source_location TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    ordinal INTEGER NOT NULL DEFAULT 0
                );
                CREATE TABLE IF NOT EXISTS chunks (
                    id TEXT PRIMARY KEY,
                    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                    document_name TEXT NOT NULL,
                    content TEXT NOT NULL,
                    page_number INTEGER,
                    section_heading TEXT,
                    source_location TEXT NOT NULL,
                    chunking_strategy TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    parent_id TEXT,
                    raw_content TEXT,
                    ordinal INTEGER NOT NULL DEFAULT 0
                );
                CREATE TABLE IF NOT EXISTS chunk_embeddings (
                    chunk_id TEXT NOT NULL REFERENCES chunks(id) ON DELETE CASCADE,
                    model TEXT NOT NULL,
                    target_dimensions INTEGER NOT NULL DEFAULT 0,
                    embedding_type TEXT NOT NULL DEFAULT 'dense',
                    vector_json TEXT NOT NULL,
                    dimensions INTEGER NOT NULL,
                    PRIMARY KEY (chunk_id, model, target_dimensions)
                );
                CREATE TABLE IF NOT EXISTS chunk_representations (
                    id TEXT PRIMARY KEY,
                    chunk_id TEXT NOT NULL REFERENCES chunks(id) ON DELETE CASCADE,
                    representation_type TEXT NOT NULL,
                    content TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS representation_embeddings (
                    rep_id TEXT NOT NULL REFERENCES chunk_representations(id) ON DELETE CASCADE,
                    model TEXT NOT NULL,
                    target_dimensions INTEGER NOT NULL DEFAULT 0,
                    vector_json TEXT NOT NULL,
                    dimensions INTEGER NOT NULL,
                    PRIMARY KEY (rep_id, model, target_dimensions)
                );
                CREATE INDEX IF NOT EXISTS chunks_document_id_idx
                    ON chunks(document_id);
                CREATE INDEX IF NOT EXISTS parent_chunks_document_id_idx
                    ON parent_chunks(document_id);
                CREATE INDEX IF NOT EXISTS chunk_representations_chunk_id_idx
                    ON chunk_representations(chunk_id);
                """
            )
            document_columns = {
                row["name"] for row in connection.execute("PRAGMA table_info(documents)")
            }
            if "chunk_unit" not in document_columns:
                connection.execute(
                    "ALTER TABLE documents ADD COLUMN chunk_unit TEXT NOT NULL DEFAULT 'chars'"
                )
            if "chunking_params_json" not in document_columns:
                connection.execute(
                    "ALTER TABLE documents ADD COLUMN chunking_params_json TEXT NOT NULL DEFAULT '{}'"
                )

            chunk_columns = {
                row["name"] for row in connection.execute("PRAGMA table_info(chunks)")
            }
            if "parent_id" not in chunk_columns:
                connection.execute("ALTER TABLE chunks ADD COLUMN parent_id TEXT")
            if "raw_content" not in chunk_columns:
                connection.execute("ALTER TABLE chunks ADD COLUMN raw_content TEXT")
            if "ordinal" not in chunk_columns:
                connection.execute(
                    "ALTER TABLE chunks ADD COLUMN ordinal INTEGER NOT NULL DEFAULT 0"
                )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS chunks_parent_id_idx ON chunks(parent_id)"
            )

            embedding_columns = {
                row["name"]
                for row in connection.execute("PRAGMA table_info(chunk_embeddings)")
            }
            if "target_dimensions" not in embedding_columns:
                connection.executescript(
                    """
                    CREATE TABLE chunk_embeddings_migrated (
                        chunk_id TEXT NOT NULL REFERENCES chunks(id) ON DELETE CASCADE,
                        model TEXT NOT NULL,
                        target_dimensions INTEGER NOT NULL DEFAULT 0,
                        embedding_type TEXT NOT NULL DEFAULT 'dense',
                        vector_json TEXT NOT NULL,
                        dimensions INTEGER NOT NULL,
                        PRIMARY KEY (chunk_id, model, target_dimensions)
                    );
                    INSERT INTO chunk_embeddings_migrated (
                        chunk_id, model, target_dimensions, embedding_type,
                        vector_json, dimensions
                    )
                    SELECT chunk_id, model, 0, 'dense', vector_json, dimensions
                    FROM chunk_embeddings;
                    DROP TABLE chunk_embeddings;
                    ALTER TABLE chunk_embeddings_migrated RENAME TO chunk_embeddings;
                    """
                )

    def add_document(
        self,
        document_id: str,
        name: str,
        file_path: Path,
        metadata: dict[str, str],
        segments: list[DocumentSegment],
        chunks: list[Chunk],
        chunking_strategy: str,
        chunk_size: int,
        chunk_overlap: int,
        chunk_unit: str = "chars",
        chunking_params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        created_at = datetime.now(timezone.utc).isoformat()
        resolved_params = dict(chunking_params or {})
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO documents (
                    id, name, file_path, created_at, metadata_json,
                    segment_count, chunk_count, chunking_strategy,
                    chunk_size, chunk_overlap, chunk_unit, chunking_params_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    document_id,
                    name,
                    str(file_path),
                    created_at,
                    json.dumps(metadata),
                    len(segments),
                    len(chunks),
                    chunking_strategy,
                    chunk_size,
                    chunk_overlap,
                    chunk_unit,
                    json.dumps(resolved_params),
                ),
            )
            self._insert_chunks(connection, document_id, chunks)
        return {
            "id": document_id,
            "name": name,
            "created_at": created_at,
            "metadata": metadata,
            "segment_count": len(segments),
            "chunk_count": len(chunks),
            "chunking_strategy": chunking_strategy,
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
            "chunk_unit": chunk_unit,
            "chunking_params": resolved_params,
        }

    def replace_document_chunks(
        self,
        document_id: str,
        segments: list[DocumentSegment],
        chunks: list[Chunk],
        chunking_strategy: str,
        chunk_size: int,
        chunk_overlap: int,
        chunk_unit: str = "chars",
        chunking_params: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        resolved_params = dict(chunking_params or {})
        with self._connect() as connection:
            existing = connection.execute(
                "SELECT id FROM documents WHERE id = ?", (document_id,)
            ).fetchone()
            if existing is None:
                return None
            connection.execute(
                "DELETE FROM chunks WHERE document_id = ?", (document_id,)
            )
            connection.execute(
                "DELETE FROM parent_chunks WHERE document_id = ?", (document_id,)
            )
            connection.execute(
                """
                UPDATE documents
                SET segment_count = ?,
                    chunk_count = ?,
                    chunking_strategy = ?,
                    chunk_size = ?,
                    chunk_overlap = ?,
                    chunk_unit = ?,
                    chunking_params_json = ?
                WHERE id = ?
                """,
                (
                    len(segments),
                    len(chunks),
                    chunking_strategy,
                    chunk_size,
                    chunk_overlap,
                    chunk_unit,
                    json.dumps(resolved_params),
                    document_id,
                ),
            )
            self._insert_chunks(connection, document_id, chunks)
            row = connection.execute(
                "SELECT * FROM documents WHERE id = ?", (document_id,)
            ).fetchone()
        return self._document_from_row(row) if row else None

    def get_document_file_path(self, document_id: str) -> Path | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT file_path FROM documents WHERE id = ?", (document_id,)
            ).fetchone()
        return Path(row["file_path"]) if row else None

    def list_documents(self) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM documents ORDER BY created_at DESC"
            ).fetchall()
        return [self._document_from_row(row) for row in rows]

    def get_document(self, document_id: str) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM documents WHERE id = ?", (document_id,)
            ).fetchone()
        return self._document_from_row(row) if row else None

    def get_chunks(self) -> list[Chunk]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT c.*, p.content AS parent_content
                FROM chunks c
                LEFT JOIN parent_chunks p ON c.parent_id = p.id
                ORDER BY c.document_id, c.ordinal, c.id
                """
            ).fetchall()
        return [self._chunk_from_row(row) for row in rows]

    def document_chunks(self, document_id: str) -> list[Chunk]:
        # Older databases have ordinal zero throughout. Use insertion order for ties.
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT c.*, p.content AS parent_content
                FROM chunks c LEFT JOIN parent_chunks p ON c.parent_id = p.id
                WHERE c.document_id = ? ORDER BY c.ordinal, c.rowid
                """, (document_id,)
            ).fetchall()
        return [self._chunk_from_row(row) for row in rows]

    def embedding_coverage(self, document_id: str) -> list[dict]:
        """Count cached vectors without loading their contents."""
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT e.model, e.target_dimensions, COUNT(*) AS total
                FROM chunk_embeddings e JOIN chunks c ON c.id = e.chunk_id
                WHERE c.document_id = ?
                GROUP BY e.model, e.target_dimensions
                ORDER BY e.model, e.target_dimensions
                """, (document_id,)
            ).fetchall()
        return [dict(row) for row in rows]

    def get_chunk_embeddings(
        self,
        model: str,
        chunk_ids: list[str],
        target_dimensions: int | None = None,
    ) -> dict[str, Any]:
        if not chunk_ids:
            return {}
        resolved_target = int(target_dimensions or 0)
        placeholders = ",".join("?" for _ in chunk_ids)
        with self._connect() as connection:
            rows = connection.execute(
                f"SELECT chunk_id, vector_json FROM chunk_embeddings "
                f"WHERE model = ? AND target_dimensions = ? AND chunk_id IN ({placeholders})",
                [model, resolved_target, *chunk_ids],
            ).fetchall()
        return {row["chunk_id"]: json.loads(row["vector_json"]) for row in rows}

    def save_chunk_embeddings(
        self,
        model: str,
        embeddings: dict[str, Any],
        target_dimensions: int | None = None,
        embedding_type: str = "dense",
    ) -> None:
        if not embeddings:
            return
        resolved_target = int(target_dimensions or 0)
        with self._connect() as connection:
            connection.executemany(
                """
                INSERT OR REPLACE INTO chunk_embeddings (
                    chunk_id, model, target_dimensions, embedding_type,
                    vector_json, dimensions
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        chunk_id,
                        model,
                        resolved_target,
                        embedding_type,
                        json.dumps(vector),
                        len(vector),
                    )
                    for chunk_id, vector in embeddings.items()
                ],
            )

    def get_chunk_representations(
        self,
        chunk_ids: list[str],
        representation_type: str | None = None,
    ) -> dict[str, list[dict[str, str]]]:
        if not chunk_ids:
            return {}
        placeholders = ",".join("?" for _ in chunk_ids)
        params: list[Any] = list(chunk_ids)
        query = (
            f"SELECT id, chunk_id, representation_type, content FROM chunk_representations "
            f"WHERE chunk_id IN ({placeholders})"
        )
        if representation_type is not None:
            query += " AND representation_type = ?"
            params.append(representation_type)
        query += " ORDER BY id"
        with self._connect() as connection:
            rows = connection.execute(query, params).fetchall()
        grouped: dict[str, list[dict[str, str]]] = {}
        for row in rows:
            grouped.setdefault(row["chunk_id"], []).append(
                {
                    "id": row["id"],
                    "chunk_id": row["chunk_id"],
                    "representation_type": row["representation_type"],
                    "content": row["content"],
                }
            )
        return grouped

    def save_chunk_representations(
        self,
        representations: list[tuple[str, str, str, str]],
    ) -> None:
        if not representations:
            return
        with self._connect() as connection:
            connection.executemany(
                """
                INSERT OR REPLACE INTO chunk_representations (
                    id, chunk_id, representation_type, content
                ) VALUES (?, ?, ?, ?)
                """,
                representations,
            )

    def get_representation_embeddings(
        self,
        model: str,
        rep_ids: list[str],
        target_dimensions: int | None = None,
    ) -> dict[str, list[float]]:
        if not rep_ids:
            return {}
        resolved_target = int(target_dimensions or 0)
        placeholders = ",".join("?" for _ in rep_ids)
        with self._connect() as connection:
            rows = connection.execute(
                f"SELECT rep_id, vector_json FROM representation_embeddings "
                f"WHERE model = ? AND target_dimensions = ? AND rep_id IN ({placeholders})",
                [model, resolved_target, *rep_ids],
            ).fetchall()
        return {row["rep_id"]: json.loads(row["vector_json"]) for row in rows}

    def save_representation_embeddings(
        self,
        model: str,
        embeddings: dict[str, list[float]],
        target_dimensions: int | None = None,
    ) -> None:
        if not embeddings:
            return
        resolved_target = int(target_dimensions or 0)
        with self._connect() as connection:
            connection.executemany(
                """
                INSERT OR REPLACE INTO representation_embeddings (
                    rep_id, model, target_dimensions, vector_json, dimensions
                ) VALUES (?, ?, ?, ?, ?)
                """,
                [
                    (
                        rep_id,
                        model,
                        resolved_target,
                        json.dumps(vector),
                        len(vector),
                    )
                    for rep_id, vector in embeddings.items()
                ],
            )

    def delete_document(self, document_id: str) -> str | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT file_path FROM documents WHERE id = ?", (document_id,)
            ).fetchone()
            if row is None:
                return None
            connection.execute("DELETE FROM documents WHERE id = ?", (document_id,))
        return str(row["file_path"])

    @staticmethod
    def _insert_chunks(
        connection: sqlite3.Connection,
        document_id: str,
        chunks: list[Chunk],
    ) -> None:
        parents: dict[str, tuple[Any, ...]] = {}
        for index, chunk in enumerate(chunks):
            if chunk.parent_id and chunk.parent_content and chunk.parent_id not in parents:
                parents[chunk.parent_id] = (
                    chunk.parent_id,
                    document_id,
                    chunk.parent_content,
                    chunk.page_number,
                    chunk.section_heading,
                    chunk.source_location,
                    json.dumps(chunk.metadata),
                    index,
                )
        if parents:
            connection.executemany(
                """
                INSERT OR IGNORE INTO parent_chunks (
                    id, document_id, content, page_number, section_heading,
                    source_location, metadata_json, ordinal
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                list(parents.values()),
            )
        connection.executemany(
            """
            INSERT INTO chunks (
                id, document_id, document_name, content, page_number,
                section_heading, source_location, chunking_strategy,
                metadata_json, parent_id, raw_content, ordinal
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    chunk.id,
                    chunk.document_id,
                    chunk.document_name,
                    chunk.content,
                    chunk.page_number,
                    chunk.section_heading,
                    chunk.source_location,
                    chunk.chunking_strategy,
                    json.dumps(chunk.metadata),
                    chunk.parent_id,
                    chunk.raw_content,
                    chunk.ordinal if chunk.ordinal else index,
                )
                for index, chunk in enumerate(chunks)
            ],
        )

    @staticmethod
    def _document_from_row(row: sqlite3.Row) -> dict[str, Any]:
        params_raw = (
            row["chunking_params_json"]
            if "chunking_params_json" in row.keys()
            else "{}"
        )
        return {
            "id": row["id"],
            "name": row["name"],
            "created_at": row["created_at"],
            "metadata": json.loads(row["metadata_json"]),
            "segment_count": row["segment_count"],
            "chunk_count": row["chunk_count"],
            "chunking_strategy": row["chunking_strategy"],
            "chunk_size": row["chunk_size"],
            "chunk_overlap": row["chunk_overlap"],
            "chunk_unit": row["chunk_unit"],
            "chunking_params": json.loads(params_raw or "{}"),
        }

    @staticmethod
    def _chunk_from_row(row: sqlite3.Row) -> Chunk:
        keys = set(row.keys())
        return Chunk(
            id=row["id"],
            document_id=row["document_id"],
            document_name=row["document_name"],
            content=row["content"],
            page_number=row["page_number"],
            section_heading=row["section_heading"],
            source_location=row["source_location"],
            chunking_strategy=row["chunking_strategy"],
            metadata=json.loads(row["metadata_json"]),
            parent_id=row["parent_id"] if "parent_id" in keys else None,
            parent_content=row["parent_content"] if "parent_content" in keys else None,
            raw_content=row["raw_content"] if "raw_content" in keys else None,
            ordinal=row["ordinal"] if "ordinal" in keys else 0,
        )
