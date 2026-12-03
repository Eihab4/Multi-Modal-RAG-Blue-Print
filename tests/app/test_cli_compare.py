from datetime import UTC, datetime
from pathlib import Path

import pytest
from fake_services import (
    FIGURE_QUESTION,
    TEXT_QUESTION,
    make_services,
    two_page_pdf,
    write_question_file,
)
from fakes import RecordingLLM

from mmrag.app import cli
from mmrag.app.cli import main
from mmrag.core.config import Settings
from mmrag.core.services import Services
from mmrag.ingest.indexing import ingest

FIXED = datetime(2026, 12, 10, 14, 2, 11, tzinfo=UTC)


def _fixed_now() -> datetime:
    return FIXED


def _setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, indexed: bool = True) -> Path:
    root = tmp_path / ".mmrag"
    if indexed:
        llm = RecordingLLM(["A red square.", "A blue square."])
        ingest(make_services(root, llm=llm), [two_page_pdf(tmp_path / "doc.pdf")], "combined")

    def build(settings: Settings) -> Services:
        return make_services(root)

    monkeypatch.setattr(cli, "open_services", build)
    monkeypatch.setattr(cli, "_now", _fixed_now)
    return write_question_file(tmp_path / "questions.json", [TEXT_QUESTION, FIGURE_QUESTION])


def test_compare_retrieval_only_writes_report_and_exits_0(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    questions = _setup(tmp_path, monkeypatch)
    assert main(["compare", "--retrieval-only", "--questions", str(questions)]) == 0
    folder = tmp_path / ".mmrag" / "reports" / "2026-12-10T14-02-11+00-00"
    assert (folder / "report.md").exists()
    assert (folder / "report.json").exists()
    assert f"Report: {folder / 'report.md'}" in capsys.readouterr().out


def test_compare_prints_the_per_question_rank_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    questions = _setup(tmp_path, monkeypatch)
    assert main(["compare", "--questions", str(questions)]) == 0
    out = capsys.readouterr().out
    assert "Rank of the right figure (2 figures, 2 sent per question" in out
    header = next(line for line in out.splitlines() if line.lstrip().startswith("question"))
    assert header.split() == [
        "question",
        "evidence",
        "hybrid",
        "full",
        "combined",
        "page",
        "adjacency",
    ]
    assert any(line.lstrip().startswith("f1 ") for line in out.splitlines())
    assert "found in top 2" in out
    assert "Text search (same for every approach): answer passage in top 4 for 1/1 questions" in out


def _refuse(settings: Settings) -> Services:
    raise AssertionError("open_services must not be called for a bad question file")


def test_bad_question_file_exits_3(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "open_services", _refuse)
    bad = tmp_path / "questions.json"
    bad.write_text("{not json", encoding="utf-8")
    assert main(["compare", "--questions", str(bad)]) == 3


def test_compare_before_ingest_exits_4(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    questions = _setup(tmp_path, monkeypatch, indexed=False)
    assert main(["compare", "--questions", str(questions)]) == 4


def test_compare_logs_its_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    questions = _setup(tmp_path, monkeypatch)
    assert main(["compare", "--questions", str(questions)]) == 0
    err = capsys.readouterr().err
    assert "info compare_planned" in err
    assert err.index("compare_planned") < err.index("compare_question_done")
