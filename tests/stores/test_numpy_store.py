import io
import json
import math
from pathlib import Path

import numpy as np
import pytest

from mmrag.core.errors import IndexMismatchError, WorkspaceCorruptError
from mmrag.core.schemas import RecordKind, StoredRecord, Vector, VectorRecord
from mmrag.stores.numpy_store import NumpyVectorStore

DIMENSION = 8


def _vectors(seed: int, count: int) -> list[Vector]:
    rng = np.random.default_rng(seed)
    return [[float(value) for value in row] for row in rng.normal(size=(count, DIMENSION))]


def _record(record_id: str, vector: Vector, kind: RecordKind = "text") -> VectorRecord:
    return VectorRecord(record_id, kind, record_id.split(":", 1)[1], "hash-" + record_id, vector)


def _store(tmp_path: Path, model: str = "fake:embedder") -> NumpyVectorStore:
    return NumpyVectorStore(tmp_path / "index.npz", embedding_model_id=model)


def _filled(tmp_path: Path) -> tuple[NumpyVectorStore, list[Vector]]:
    vectors = _vectors(1, 5)
    store = _store(tmp_path)
    store.add([_record(f"text:c{i}", vectors[i]) for i in range(3)])
    store.add([_record(f"image:f{i}", vectors[i], "image") for i in range(3, 5)])
    return store, vectors


def test_empty_store_search_returns_nothing(tmp_path: Path) -> None:
    assert _store(tmp_path).search([1.0, 0.0], kind="text", k=3) == []
    assert _store(tmp_path).dimension is None


def test_search_returns_cosine_order_for_one_kind(tmp_path: Path) -> None:
    store, vectors = _filled(tmp_path)
    hits = store.search(vectors[4], kind="image", k=5)
    assert [hit.record_id for hit in hits] == ["image:f4", "image:f3"]
    assert hits[0].score == pytest.approx(1.0, abs=1e-6)
    assert hits[0].reference_id == "f4"
    assert hits[0].score >= hits[1].score


def test_vectors_are_normalised_without_changing_the_caller_list(tmp_path: Path) -> None:
    store = _store(tmp_path)
    vector = [3.0, 4.0]
    store.add([_record("text:c1", vector)])
    assert vector == [3.0, 4.0]
    assert store.search([30.0, 40.0], kind="text", k=1)[0].score == pytest.approx(1.0)


def test_k_larger_than_count_returns_all(tmp_path: Path) -> None:
    store, vectors = _filled(tmp_path)
    assert len(store.search(vectors[0], kind="text", k=20)) == 3


def test_k_below_one_raises(tmp_path: Path) -> None:
    store, vectors = _filled(tmp_path)
    with pytest.raises(ValueError, match="k"):
        store.search(vectors[0], kind="text", k=0)


def test_ties_are_ordered_by_record_id(tmp_path: Path) -> None:
    store = _store(tmp_path)
    store.add([_record("text:b", [1.0, 0.0]), _record("text:a", [1.0, 0.0])])
    assert [hit.record_id for hit in store.search([1.0, 0.0], kind="text", k=2)] == [
        "text:a",
        "text:b",
    ]


def test_scores_are_python_floats(tmp_path: Path) -> None:
    store, vectors = _filled(tmp_path)
    assert all(type(hit.score) is float for hit in store.search(vectors[0], kind="text", k=3))


@pytest.mark.parametrize(
    "vector",
    [[], [1.0, 2.0], [math.nan] * DIMENSION, [math.inf] * DIMENSION, [0.0] * DIMENSION],
)
def test_invalid_vectors_raise_value_error(tmp_path: Path, vector: Vector) -> None:
    store, _ = _filled(tmp_path)
    before = dict(store.stored())
    with pytest.raises(ValueError, match="text:bad"):
        store.add([_record("text:good", _vectors(2, 1)[0]), _record("text:bad", vector)])
    assert store.stored() == before


def test_duplicate_id_raises_value_error(tmp_path: Path) -> None:
    store, vectors = _filled(tmp_path)
    with pytest.raises(ValueError, match="text:c1"):
        store.add([_record("text:c1", vectors[0])])
    with pytest.raises(ValueError, match="text:new"):
        store.add([_record("text:new", vectors[0]), _record("text:new", vectors[1])])


def test_add_persists_immediately(tmp_path: Path) -> None:
    store, vectors = _filled(tmp_path)
    reopened = _store(tmp_path)
    assert reopened.stored() == store.stored()
    assert reopened.search(vectors[1], kind="text", k=3) == store.search(
        vectors[1], kind="text", k=3
    )


def test_other_embedding_model_raises_index_mismatch(tmp_path: Path) -> None:
    _filled(tmp_path)
    with pytest.raises(IndexMismatchError, match="fake:other"):
        _store(tmp_path, "fake:other").stored()


def _npy_bytes() -> bytes:
    buffer = io.BytesIO()
    np.save(buffer, np.zeros(3))
    return buffer.getvalue()


@pytest.mark.parametrize("damage", ["truncated", "empty", "text", "npy"])
def test_damaged_index_raises_workspace_corrupt(tmp_path: Path, damage: str) -> None:
    _filled(tmp_path)
    path = tmp_path / "index.npz"
    data = {
        "truncated": path.read_bytes()[:100],
        "empty": b"",
        "text": b"not an index",
        "npy": _npy_bytes(),
    }[damage]
    path.write_bytes(data)
    with pytest.raises(WorkspaceCorruptError, match="--rebuild"):
        _store(tmp_path).stored()


def _write_npz(path: Path, vectors: np.ndarray, meta: object) -> None:
    buffer = io.BytesIO()
    np.savez(buffer, vectors=vectors, meta=np.array(json.dumps(meta)))
    path.write_bytes(buffer.getvalue())


def test_rows_and_records_disagree_raises_workspace_corrupt(tmp_path: Path) -> None:
    meta = {
        "format_version": 1,
        "embedding_model_id": "fake:embedder",
        "dimension": 2,
        "records": [
            {"record_id": "text:a", "kind": "text", "reference_id": "a", "content_sha256": "h"}
        ],
    }
    _write_npz(tmp_path / "index.npz", np.ones((2, 2), dtype=np.float32), meta)
    with pytest.raises(WorkspaceCorruptError):
        _store(tmp_path).stored()


def test_object_array_is_refused(tmp_path: Path) -> None:
    buffer = io.BytesIO()
    np.savez(buffer, vectors=np.array([{"x": 1}], dtype=object), meta=np.array("{}"))
    (tmp_path / "index.npz").write_bytes(buffer.getvalue())
    with pytest.raises(WorkspaceCorruptError):
        _store(tmp_path).stored()


def test_stored_reports_kind_reference_and_hash(tmp_path: Path) -> None:
    store, _ = _filled(tmp_path)
    assert store.stored()["image:f3"] == StoredRecord("image", "f3", "hash-image:f3")
    assert store.dimension == DIMENSION
