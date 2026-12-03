import json
import os
from pathlib import Path

import pytest

from mmrag.core.errors import WorkspaceCorruptError
from mmrag.core.hashing import sha256_bytes
from mmrag.core.schemas import Chunk, Corpus, Description, Document, Figure
from mmrag.core.workspace import CachedAnswer, Workspace, write_atomically

PNG = b"\x89PNG fake figure"


def _figure() -> Figure:
    return Figure("doc:p2:f1", "doc", 2, 1, (1.5, 2.0, 300.0, 400.0), 10, 20, sha256_bytes(PNG))


def _corpus() -> Corpus:
    document = Document(
        doc_id="doc",
        file_name="doc.pdf",
        sha256="abc",
        page_count=2,
        chunks=(Chunk("doc:p1:c1", "doc", 1, "Text with °F"),),
        figures=(_figure(),),
        skipped_images=1,
        downscaled_images=0,
    )
    return Corpus(chunk_size=1200, chunk_overlap=150, documents=(document,))


def _descriptions() -> list[Description]:
    return [
        Description("img1", "fake:llm", "p", "described", "A red pump.", None, 10, 5),
        Description("img2", "fake:llm", "p", "refused", None, "blocked", None, None),
    ]


def test_missing_files_mean_empty_state(tmp_path: Path) -> None:
    workspace = Workspace(tmp_path / "ws")
    assert workspace.load_corpus() is None
    assert workspace.load_descriptions() == []
    assert workspace.load_answers() == {}


def test_corpus_round_trip(tmp_path: Path) -> None:
    workspace = Workspace(tmp_path)
    workspace.save_corpus(_corpus())
    assert workspace.load_corpus() == _corpus()


def test_descriptions_round_trip(tmp_path: Path) -> None:
    workspace = Workspace(tmp_path)
    workspace.save_descriptions(_descriptions())
    assert workspace.load_descriptions() == _descriptions()


def test_answers_round_trip(tmp_path: Path) -> None:
    workspace = Workspace(tmp_path)
    answers = {"k1": CachedAnswer("k1", "Blue.", 100, 20, False)}
    workspace.save_answers(answers)
    assert workspace.load_answers() == answers


def test_truncated_corpus_raises_workspace_corrupt(tmp_path: Path) -> None:
    workspace = Workspace(tmp_path)
    workspace.save_corpus(_corpus())
    path = tmp_path / "corpus.json"
    path.write_bytes(path.read_bytes()[:50])
    with pytest.raises(WorkspaceCorruptError) as raised:
        workspace.load_corpus()
    assert "corpus.json" in str(raised.value)
    assert "--rebuild" in str(raised.value)


def test_corrupt_descriptions_message_names_the_paid_calls(tmp_path: Path) -> None:
    (tmp_path / "descriptions.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(WorkspaceCorruptError) as raised:
        Workspace(tmp_path).load_descriptions()
    assert "descriptions.json" in str(raised.value)
    assert "paid LLM calls" in str(raised.value)


def _rewrite_corpus(tmp_path: Path, change: str) -> None:
    workspace = Workspace(tmp_path)
    workspace.save_corpus(_corpus())
    path = tmp_path / "corpus.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    if change == "version":
        payload["format_version"] = 99
    elif change == "extra":
        payload["documents"][0]["unexpected"] = True
    else:
        payload["documents"][0]["figures"][0]["figure_id"] = "doc:page2:figure1"
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_unknown_format_version_raises_workspace_corrupt(tmp_path: Path) -> None:
    _rewrite_corpus(tmp_path, "version")
    with pytest.raises(WorkspaceCorruptError):
        Workspace(tmp_path).load_corpus()


def test_extra_field_raises_workspace_corrupt(tmp_path: Path) -> None:
    _rewrite_corpus(tmp_path, "extra")
    with pytest.raises(WorkspaceCorruptError):
        Workspace(tmp_path).load_corpus()


def test_bad_figure_id_raises_workspace_corrupt(tmp_path: Path) -> None:
    _rewrite_corpus(tmp_path, "figure_id")
    with pytest.raises(WorkspaceCorruptError):
        Workspace(tmp_path).load_corpus()


def _raise_os_error(*args: object) -> None:
    raise OSError("disk full")


def test_failed_write_keeps_the_previous_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "file.json"
    write_atomically(path, b"old")
    monkeypatch.setattr(os, "replace", _raise_os_error)
    with pytest.raises(OSError, match="disk full"):
        write_atomically(path, b"new")
    assert path.read_bytes() == b"old"
    assert [entry.name for entry in tmp_path.iterdir()] == ["file.json"]


def _interrupt(*args: object) -> None:
    raise KeyboardInterrupt


def test_interrupted_write_leaves_no_temporary_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "file.json"
    write_atomically(path, b"old")
    monkeypatch.setattr(os, "fsync", _interrupt)
    with pytest.raises(KeyboardInterrupt):
        write_atomically(path, b"new")
    assert path.read_bytes() == b"old"
    assert [entry.name for entry in tmp_path.iterdir()] == ["file.json"]


def test_figure_round_trip_and_hash_check(tmp_path: Path) -> None:
    workspace = Workspace(tmp_path)
    figure = _figure()
    workspace.write_figure(figure, PNG)
    assert workspace.figure_path(figure) == tmp_path / "figures" / "doc" / "p002-f1.png"
    assert workspace.read_figure(figure) == PNG
    assert workspace.figure_is_intact(figure)
    workspace.figure_path(figure).write_bytes(b"changed")
    assert not workspace.figure_is_intact(figure)
    with pytest.raises(WorkspaceCorruptError):
        workspace.read_figure(figure)


def test_write_figure_rejects_wrong_bytes(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="doc:p2:f1"):
        Workspace(tmp_path).write_figure(_figure(), b"other bytes")


def _fill(workspace: Workspace) -> None:
    workspace.save_corpus(_corpus())
    workspace.write_figure(_figure(), PNG)
    workspace.index_path.write_bytes(b"index")
    workspace.save_descriptions(_descriptions())
    workspace.save_answers({"k": CachedAnswer("k", "A.", None, None, False)})
    write_atomically(workspace.reports_dir() / "r" / "report.md", b"# report")


def test_reset_keeps_descriptions_answers_and_reports(tmp_path: Path) -> None:
    workspace = Workspace(tmp_path)
    _fill(workspace)
    workspace.reset()
    assert workspace.load_corpus() is None
    assert not (tmp_path / "figures").exists()
    assert not workspace.index_path.exists()
    assert workspace.load_answers() != {}
    assert (workspace.reports_dir() / "r" / "report.md").exists()
    assert [entry.status for entry in workspace.load_descriptions()] == ["described"]


def test_reset_drops_refused_descriptions(tmp_path: Path) -> None:
    workspace = Workspace(tmp_path)
    workspace.save_descriptions(_descriptions())
    workspace.reset()
    assert [entry.image_sha256 for entry in workspace.load_descriptions()] == ["img1"]


def test_reset_of_an_empty_workspace_does_nothing(tmp_path: Path) -> None:
    Workspace(tmp_path / "ws").reset()
    assert not (tmp_path / "ws").exists()
