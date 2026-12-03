from pathlib import Path

import pytest
from fake_services import PAGE_ONE, make_services, two_page_pdf
from fakes import RecordingLLM

from mmrag.app import cli
from mmrag.app.cli import main
from mmrag.core.config import Settings
from mmrag.core.schemas import Approach
from mmrag.core.services import Services
from mmrag.ingest.indexing import ingest


def _indexed(tmp_path: Path, approach: Approach) -> Path:
    root = tmp_path / ".mmrag"
    llm = RecordingLLM(["A red square on a white page.", "A blue square."])
    ingest(make_services(root, llm=llm), [two_page_pdf(tmp_path / "doc.pdf")], approach)
    return root


def _use(monkeypatch: pytest.MonkeyPatch, root: Path) -> None:
    def build(settings: Settings) -> Services:
        return make_services(root, llm=RecordingLLM(["The pump is red [p. 1]."]))

    monkeypatch.setattr(cli, "open_services", build)


def test_ask_prints_answer_passages_and_figure_ranking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _use(monkeypatch, _indexed(tmp_path, "combined"))
    assert main(["ask", "Which part is red?", "--approach", "full"]) == 0
    out = capsys.readouterr().out
    assert out.startswith(
        "Answer (full: figures found by their image vectors)\nThe pump is red [p. 1]."
    )
    assert "Text passages (same for every approach)" in out
    assert "p.1" in out
    assert "Figure ranking for this question" in out
    assert "Figures sent" in out
    assert "Model fake:llm; tokens 10 in, 5 out (incl. thinking)" in out


def test_ask_output_ranks_figures_under_every_indexed_route(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _use(monkeypatch, _indexed(tmp_path, "combined"))
    assert main(["ask", "Which part is red?", "--approach", "hybrid"]) == 0
    out = capsys.readouterr().out
    header = next(line for line in out.splitlines() if line.startswith("  rank"))
    assert "hybrid (by description)" in header
    assert "full (by image)" in header
    assert "combined (fused)" in header
    assert "*" in out
    assert "(The LLM also received each sent figure's description" in out
    assert "not indexed" not in out


def test_unindexed_routes_show_not_indexed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _use(monkeypatch, _indexed(tmp_path, "hybrid"))
    assert main(["ask", "Which part is red?", "--approach", "hybrid"]) == 0
    assert capsys.readouterr().out.count("not indexed") == 2


def test_show_context_prints_chunk_text_and_descriptions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _use(monkeypatch, _indexed(tmp_path, "hybrid"))
    assert main(["ask", "Which part is red?", "--approach", "hybrid", "--show-context"]) == 0
    out = capsys.readouterr().out
    assert PAGE_ONE in out
    assert "Description: A red square on a white page." in out


@pytest.mark.parametrize("option", ["--top-k-text", "--top-k-images"])
@pytest.mark.parametrize("value", ["0", "21"])
def test_top_k_out_of_range_exits_2(option: str, value: str) -> None:
    with pytest.raises(SystemExit) as raised:
        main(["ask", "Q?", option, value])
    assert raised.value.code == 2


def test_question_over_the_limit_exits_2() -> None:
    with pytest.raises(SystemExit) as raised:
        main(["ask", "x" * 2001])
    assert raised.value.code == 2


def test_ask_without_index_exits_4(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _use(monkeypatch, tmp_path / ".mmrag")
    assert main(["ask", "Which part is red?"]) == 4
    assert "Nothing is indexed yet" in capsys.readouterr().err


def test_min_figure_score_of_one_sends_no_figure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _use(monkeypatch, _indexed(tmp_path, "combined"))
    assert main(["ask", "Which part is red?", "--approach", "full", "--min-figure-score", "1"]) == 0
    out = capsys.readouterr().out
    assert "The pump is red [p. 1]." in out
    assert "Figures sent\n  none" in out


@pytest.mark.parametrize("value", ["-1.5", "2", "high"])
def test_min_figure_score_outside_the_range_exits_2(value: str) -> None:
    with pytest.raises(SystemExit) as raised:
        main(["ask", "Q?", "--min-figure-score", value])
    assert raised.value.code == 2
