from collections.abc import Callable
from pathlib import Path

import pytest
from fake_services import make_services, two_page_pdf
from fakes import FakeEmbedder, RecordingLLM, TextOnlyEmbedder
from pdf_builder import RED, PdfPageSpec, place_image, solid_image, write_pdf

from mmrag.app import cli
from mmrag.app.cli import INTERRUPTED, RUN_AGAIN, exit_code_for, main
from mmrag.core import errors
from mmrag.core.config import Settings
from mmrag.core.interfaces import MultimodalLLM, TextEmbedder
from mmrag.core.services import Services

type ServicesFactory = Callable[[Settings], Services]


def _factory(
    root: Path, embedder: TextEmbedder | None = None, llm: MultimodalLLM | None = None
) -> ServicesFactory:
    def build(settings: Settings) -> Services:
        return make_services(root, embedder, llm)

    return build


@pytest.fixture
def workspace_root(tmp_path: Path) -> Path:
    return tmp_path / ".mmrag"


def _run(monkeypatch: pytest.MonkeyPatch, factory: ServicesFactory, argv: list[str]) -> int:
    monkeypatch.setattr(cli, "open_services", factory)
    return main(argv)


def test_ingest_prints_the_summary_and_returns_zero(
    tmp_path: Path,
    workspace_root: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    pdf = two_page_pdf(tmp_path / "doc.pdf")
    assert _run(monkeypatch, _factory(workspace_root), ["ingest", str(pdf)]) == 0
    out = capsys.readouterr().out
    assert "doc: 2 pages, 2 chunks, 2 figures kept" in out
    assert "Ready: hybrid, full, combined" in out


def test_default_approach_is_hybrid_for_text_only_embedder(
    tmp_path: Path,
    workspace_root: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    pdf = two_page_pdf(tmp_path / "doc.pdf")
    factory = _factory(workspace_root, TextOnlyEmbedder())
    assert _run(monkeypatch, factory, ["ingest", str(pdf)]) == 0
    assert "Ready: hybrid\n" in capsys.readouterr().out


def test_rebuild_resets_the_workspace_first(
    tmp_path: Path, workspace_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf = two_page_pdf(tmp_path / "doc.pdf")
    assert _run(monkeypatch, _factory(workspace_root), ["ingest", str(pdf)]) == 0
    embedder, llm = FakeEmbedder(), RecordingLLM()
    factory = _factory(workspace_root, embedder, llm)
    assert _run(monkeypatch, factory, ["ingest", "--rebuild", str(pdf)]) == 0
    assert ("embed_documents", 2) in embedder.calls
    assert llm.requests == []


def test_rate_limit_exits_5_with_message(
    tmp_path: Path,
    workspace_root: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    pdf = two_page_pdf(tmp_path / "doc.pdf")
    factory = _factory(workspace_root, FakeEmbedder(fail_on_call=1))
    assert _run(monkeypatch, factory, ["ingest", str(pdf)]) == 5
    err = capsys.readouterr().err
    assert "error: fake rate limit" in err
    assert RUN_AGAIN in err
    assert "run the same command again" in err


def test_already_usable_approach_is_named_after_a_provider_error(
    tmp_path: Path,
    workspace_root: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    pdf = two_page_pdf(tmp_path / "doc.pdf")
    factory = _factory(workspace_root, llm=RecordingLLM(fail_on_call=1))
    assert _run(monkeypatch, factory, ["ingest", str(pdf)]) == 5
    assert "Already usable: mmrag ask QUESTION --approach full" in capsys.readouterr().err


def test_missing_key_exits_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    pdf = two_page_pdf(tmp_path / "doc.pdf")
    assert main(["ingest", str(pdf)]) == 2
    assert "GOOGLE_API_KEY" in capsys.readouterr().err


def test_missing_pdf_exits_3(
    tmp_path: Path, workspace_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert _run(monkeypatch, _factory(workspace_root), ["ingest", str(tmp_path / "x.pdf")]) == 3


def _interrupt(settings: Settings) -> Services:
    raise KeyboardInterrupt


def test_ctrl_c_exits_130_with_message(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    pdf = two_page_pdf(tmp_path / "doc.pdf")
    assert _run(monkeypatch, _interrupt, ["ingest", str(pdf)]) == 130
    assert INTERRUPTED in capsys.readouterr().err


@pytest.mark.parametrize(
    ("error_type", "code"),
    [
        (errors.ConfigurationError, 2),
        (errors.PdfError, 3),
        (errors.QuestionFileError, 3),
        (errors.IndexNotBuiltError, 4),
        (errors.IndexMismatchError, 4),
        (errors.WorkspaceCorruptError, 4),
        (errors.RateLimitError, 5),
        (errors.ProviderUnavailableError, 5),
        (errors.ProviderRequestError, 6),
        (errors.ProviderResponseError, 6),
        (errors.EmptyResponseError, 6),
        (errors.ProviderError, 6),
        (errors.MmragError, 1),
    ],
)
def test_exit_code_for_each_error(error_type: type[errors.MmragError], code: int) -> None:
    assert exit_code_for(error_type("x")) == code


def test_log_lines_show_event_and_fields(
    tmp_path: Path,
    workspace_root: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    page = PdfPageSpec(
        content=place_image("Im1", (100, 600, 20, 20)) + place_image("Im1", (100, 200, 200, 200)),
        images=(("Im1", solid_image(RED)),),
    )
    pdf = write_pdf(tmp_path / "small.pdf", [page])
    line = "info pdf_figures_filtered page=1 skipped_images=1 downscaled_images=0"
    assert (
        _run(monkeypatch, _factory(workspace_root), ["ingest", "--approach", "full", str(pdf)]) == 0
    )
    assert line in capsys.readouterr().err
    pdf.write_bytes(pdf.read_bytes() + b"\n% changed\n")
    assert (
        _run(monkeypatch, _factory(tmp_path / "other"), ["ingest", "--approach", "full", str(pdf)])
        == 0
    )
    assert capsys.readouterr().err.count(line) == 1
