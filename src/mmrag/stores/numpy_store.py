"""Shared by every approach: an exact vector store kept in one NumPy .npz file.

Meant for a few thousand vectors: every search scores every stored vector of one kind.
"""

import io
import json
import zipfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, get_args

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, ValidationError

from mmrag.core.errors import REBUILD_ADVICE, IndexMismatchError, WorkspaceCorruptError
from mmrag.core.schemas import RecordKind, SearchHit, StoredRecord, Vector, VectorRecord
from mmrag.core.workspace import write_atomically

INDEX_FORMAT_VERSION = 1

type _Matrix = npt.NDArray[np.float32]
_KINDS = frozenset(get_args(RecordKind.__value__))
_STRICT = ConfigDict(extra="forbid", frozen=True)


class _RecordModel(BaseModel):
    model_config = _STRICT
    record_id: str
    kind: Literal["text", "image", "image_description"]
    reference_id: str
    content_sha256: str


class _MetaModel(BaseModel):
    model_config = _STRICT
    format_version: Literal[1]
    embedding_model_id: str
    dimension: int
    records: tuple[_RecordModel, ...]


@dataclass(frozen=True, slots=True)
class _Row:
    record_id: str
    record: StoredRecord


def _unit_vector(vector: Sequence[float], label: str, dimension: int | None) -> np.ndarray:
    array = np.asarray(vector, dtype=np.float64)
    if array.ndim != 1 or array.size == 0:
        raise ValueError(f"{label}: the vector must be a non-empty flat list of numbers.")
    if dimension is not None and array.size != dimension:
        raise ValueError(f"{label}: the vector has {array.size} values, expected {dimension}.")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{label}: the vector holds a value that is not finite.")
    norm = float(np.linalg.norm(array))
    if norm == 0.0:
        raise ValueError(f"{label}: the vector is all zeros.")
    return array / norm


class NumpyVectorStore:
    """Cosine search over normalised vectors, saved atomically after every add."""

    def __init__(self, path: Path, *, embedding_model_id: str) -> None:
        self._path = path
        self._embedding_model_id = embedding_model_id
        self._loaded = False
        self._matrix: _Matrix = np.zeros((0, 0), dtype=np.float32)
        self._rows: list[_Row] = []

    @property
    def dimension(self) -> int | None:
        self._load_once()
        return int(self._matrix.shape[1]) if self._rows else None

    def stored(self) -> Mapping[str, StoredRecord]:
        self._load_once()
        return {row.record_id: row.record for row in self._rows}

    def add(self, records: Sequence[VectorRecord]) -> None:
        self._load_once()
        known = {row.record_id for row in self._rows}
        dimension = self.dimension
        new_vectors: list[np.ndarray] = []
        for record in records:
            if record.record_id in known:
                raise ValueError(f"{record.record_id}: this record id is already stored.")
            if record.kind not in _KINDS:
                raise ValueError(f"{record.record_id}: unknown record kind {record.kind!r}.")
            vector = _unit_vector(record.vector, record.record_id, dimension)
            dimension = vector.size
            known.add(record.record_id)
            new_vectors.append(vector)
        if not new_vectors:
            return
        added = np.vstack(new_vectors).astype(np.float32)
        matrix = added if not self._rows else np.vstack([self._matrix, added])
        rows = self._rows + [
            _Row(r.record_id, StoredRecord(r.kind, r.reference_id, r.content_sha256))
            for r in records
        ]
        self._save(matrix, rows)
        self._matrix, self._rows = matrix, rows

    def search(self, query: Vector, *, kind: RecordKind, k: int) -> list[SearchHit]:
        if k < 1:
            raise ValueError(f"k must be at least 1, got {k}.")
        self._load_once()
        if not self._rows:
            return []
        unit_query = _unit_vector(query, "query", self.dimension)
        positions = [i for i, row in enumerate(self._rows) if row.record.kind == kind]
        if not positions:
            return []
        scores = self._matrix[positions].astype(np.float64) @ unit_query
        hits = [
            SearchHit(
                self._rows[position].record_id,
                self._rows[position].record.reference_id,
                float(score),
            )
            for position, score in zip(positions, scores, strict=True)
        ]
        hits.sort(key=lambda hit: (-hit.score, hit.record_id))
        return hits[:k]

    def _save(self, matrix: _Matrix, rows: Sequence[_Row]) -> None:
        meta = {
            "format_version": INDEX_FORMAT_VERSION,
            "embedding_model_id": self._embedding_model_id,
            "dimension": int(matrix.shape[1]),
            "records": [
                {
                    "record_id": row.record_id,
                    "kind": row.record.kind,
                    "reference_id": row.record.reference_id,
                    "content_sha256": row.record.content_sha256,
                }
                for row in rows
            ],
        }
        buffer = io.BytesIO()
        np.savez(buffer, vectors=matrix, meta=np.array(json.dumps(meta, ensure_ascii=False)))
        write_atomically(self._path, buffer.getvalue())

    def _load_once(self) -> None:
        if self._loaded:
            return
        if self._path.exists():
            self._matrix, self._rows = self._read()
        self._loaded = True

    def _corrupt(self, reason: str) -> WorkspaceCorruptError:
        return WorkspaceCorruptError(f"{self._path} cannot be used ({reason}). {REBUILD_ADVICE}")

    def _read(self) -> tuple[_Matrix, list[_Row]]:
        try:
            # Reading the bytes first means a damaged archive never leaves a file handle open.
            loaded = np.load(io.BytesIO(self._path.read_bytes()), allow_pickle=False)
            if not isinstance(loaded, np.lib.npyio.NpzFile):
                raise self._corrupt("not an .npz archive")
            with loaded as archive:
                vectors = archive["vectors"]
                meta_array = archive["meta"]
        except (OSError, ValueError, EOFError, KeyError, zipfile.BadZipFile) as error:
            raise self._corrupt(type(error).__name__) from error
        if meta_array.dtype.kind != "U" or meta_array.ndim != 0:
            raise self._corrupt("meta is not one string")
        try:
            meta = _MetaModel.model_validate_json(str(meta_array.item()))
        except ValidationError as error:
            raise self._corrupt("ValidationError") from error
        if meta.embedding_model_id != self._embedding_model_id:
            raise IndexMismatchError(
                f"The index was built with {meta.embedding_model_id}, but the embedder is "
                f"{self._embedding_model_id}. {REBUILD_ADVICE}"
            )
        self._check_vectors(vectors, meta)
        rows = [
            _Row(r.record_id, StoredRecord(r.kind, r.reference_id, r.content_sha256))
            for r in meta.records
        ]
        return vectors.astype(np.float32), rows

    def _check_vectors(self, vectors: np.ndarray, meta: _MetaModel) -> None:
        if vectors.dtype != np.float32 or vectors.ndim != 2:
            raise self._corrupt("vectors are not a float32 matrix")
        if vectors.shape != (len(meta.records), meta.dimension):
            raise self._corrupt("rows and records disagree")
        if not np.all(np.isfinite(vectors)):
            raise self._corrupt("a vector holds a value that is not finite")
        ids = [record.record_id for record in meta.records]
        if len(ids) != len(set(ids)):
            raise self._corrupt("duplicate record ids")
        norms = np.linalg.norm(vectors, axis=1)
        if not np.all(np.abs(norms - 1.0) < 1e-3):
            raise self._corrupt("a stored vector is not unit length")
