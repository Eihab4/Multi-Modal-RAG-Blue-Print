from pathlib import Path
from types import MappingProxyType

import pytest
from fake_services import FIGURE_QUESTION, TEXT_QUESTION, two_page_pdf, write_question_file
from fakes import FakeEmbedder, RecordingLLM

from mmrag import providers
from mmrag.app.cli import main
from mmrag.core.config import Settings
from mmrag.core.interfaces import MultimodalLLM, TextEmbedder


def _embedder(settings: Settings) -> TextEmbedder:
    return FakeEmbedder()


def _llm(settings: Settings) -> MultimodalLLM:
    return RecordingLLM()


def test_every_command_runs_with_providers_chosen_by_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gemini_embedder = providers.EMBEDDING_PROVIDERS["gemini"]
    gemini_llm = providers.LLM_PROVIDERS["gemini"]
    monkeypatch.setattr(
        providers,
        "EMBEDDING_PROVIDERS",
        MappingProxyType({"gemini": gemini_embedder, "fake": _embedder}),
    )
    monkeypatch.setattr(
        providers, "LLM_PROVIDERS", MappingProxyType({"gemini": gemini_llm, "fake": _llm})
    )
    monkeypatch.setenv("MMRAG_EMBEDDING_PROVIDER", "fake")
    monkeypatch.setenv("MMRAG_LLM_PROVIDER", "fake")
    monkeypatch.setenv("MMRAG_DATA_DIR", str(tmp_path / "ws"))
    pdf = two_page_pdf(tmp_path / "doc.pdf")
    questions = write_question_file(tmp_path / "q.json", [TEXT_QUESTION, FIGURE_QUESTION])
    assert main(["ingest", str(pdf)]) == 0
    assert main(["ask", "Which part is red?"]) == 0
    assert main(["compare", "--retrieval-only", "--questions", str(questions)]) == 0
    assert main(["check"]) == 0
