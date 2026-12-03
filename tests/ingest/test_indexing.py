import logging
from pathlib import Path

import pytest
from fake_services import make_services, text_only_pdf, two_page_pdf
from fakes import FakeEmbedder, RecordingLLM, TextOnlyEmbedder
from pdf_builder import RED, PdfPageSpec, place_image, solid_image, write_pdf

from mmrag.core.errors import (
    ConfigurationError,
    IndexMismatchError,
    IndexNotBuiltError,
    ProviderRequestError,
    RateLimitError,
)
from mmrag.core.schemas import Corpus, ExtractedDocument
from mmrag.ingest import indexing
from mmrag.ingest.indexing import ensure_indexed, indexed_approaches, ingest, required_record_ids
from mmrag.ingest.pdfium_extractor import PdfiumExtractor


class _CountingExtractor:
    def __init__(self) -> None:
        self.calls = 0

    def extract(self, path: Path) -> ExtractedDocument:
        self.calls += 1
        return PdfiumExtractor().extract(path)


def _corpus(root: Path) -> Corpus:
    corpus = make_services(root).workspace.load_corpus()
    assert corpus is not None
    return corpus


def test_ingest_combined_builds_every_kind(tmp_path: Path) -> None:
    services = make_services(tmp_path / "ws")
    summary = ingest(services, [two_page_pdf(tmp_path / "doc.pdf")], "combined")
    kinds = sorted({record.kind for record in services.store.stored().values()})
    assert kinds == ["image", "image_description", "text"]
    corpus = _corpus(tmp_path / "ws")
    assert required_record_ids(corpus, "combined", frozenset()) <= set(services.store.stored())
    assert dict(summary.records_added) == {"text": 2, "image": 2, "image_description": 2}
    assert summary.description_calls == 2
    assert summary.documents[0].chunks == 2
    assert summary.documents[0].figures == 2


def test_ingest_hybrid_skips_image_vectors(tmp_path: Path) -> None:
    services = make_services(tmp_path / "ws")
    ingest(services, [two_page_pdf(tmp_path / "doc.pdf")], "hybrid")
    assert "image" not in {record.kind for record in services.store.stored().values()}


def test_ingest_full_skips_descriptions(tmp_path: Path) -> None:
    llm = RecordingLLM()
    services = make_services(tmp_path / "ws", llm=llm)
    ingest(services, [two_page_pdf(tmp_path / "doc.pdf")], "full")
    assert llm.requests == []
    assert "image_description" not in {r.kind for r in services.store.stored().values()}


def test_second_ingest_makes_no_calls(tmp_path: Path) -> None:
    pdf = two_page_pdf(tmp_path / "doc.pdf")
    ingest(make_services(tmp_path / "ws"), [pdf], "combined")
    embedder, llm = FakeEmbedder(), RecordingLLM()
    ingest(make_services(tmp_path / "ws", embedder, llm), [pdf], "combined")
    assert embedder.calls == []
    assert llm.requests == []


def test_known_pdf_is_not_re_extracted(tmp_path: Path) -> None:
    pdf = two_page_pdf(tmp_path / "doc.pdf")
    ingest(make_services(tmp_path / "ws"), [pdf], "full")
    extractor = _CountingExtractor()
    summary = ingest(make_services(tmp_path / "ws", extractor=extractor), [pdf], "full")
    assert extractor.calls == 0
    assert summary.documents[0].reused


def test_missing_figure_file_is_rewritten(tmp_path: Path) -> None:
    pdf = two_page_pdf(tmp_path / "doc.pdf")
    ingest(make_services(tmp_path / "ws"), [pdf], "combined")
    workspace = make_services(tmp_path / "ws").workspace
    figure = _corpus(tmp_path / "ws").documents[0].figures[0]
    workspace.figure_path(figure).unlink()
    embedder, llm, extractor = FakeEmbedder(), RecordingLLM(), _CountingExtractor()
    ingest(make_services(tmp_path / "ws", embedder, llm, extractor), [pdf], "combined")
    assert extractor.calls == 1
    assert workspace.figure_is_intact(figure)
    assert (embedder.calls, llm.requests) == ([], [])


def test_ingest_resumes_without_repeating_paid_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(indexing, "TEXTS_PER_CHECKPOINT", 1)
    pdf = text_only_pdf(tmp_path / "doc.pdf", ["first page", "second page", "third page"])
    with pytest.raises(RateLimitError):
        ingest(make_services(tmp_path / "ws", FakeEmbedder(fail_on_call=2)), [pdf], "hybrid")
    assert len(make_services(tmp_path / "ws").store.stored()) == 1
    healthy = FakeEmbedder()
    ingest(make_services(tmp_path / "ws", healthy), [pdf], "hybrid")
    assert healthy.calls == [("embed_documents", 1), ("embed_documents", 1)]


def test_descriptions_are_saved_one_at_a_time(tmp_path: Path) -> None:
    services = make_services(tmp_path / "ws", llm=RecordingLLM(fail_on_call=2))
    with pytest.raises(RateLimitError):
        ingest(services, [two_page_pdf(tmp_path / "doc.pdf")], "hybrid")
    assert len(services.workspace.load_descriptions()) == 1


def test_refused_figure_gets_no_description_record_and_is_reported(tmp_path: Path) -> None:
    services = make_services(tmp_path / "ws", llm=RecordingLLM(["", "A blue valve."]))
    summary = ingest(services, [two_page_pdf(tmp_path / "doc.pdf")], "hybrid")
    assert summary.refused_figures == ("doc:p1:f1",)
    assert "image_description:doc:p1:f1" not in services.store.stored()
    ensure_indexed(services, _corpus(tmp_path / "ws"), "hybrid")


def test_ingest_of_changed_pdf_raises_index_mismatch(tmp_path: Path) -> None:
    pdf = two_page_pdf(tmp_path / "doc.pdf")
    ingest(make_services(tmp_path / "ws"), [pdf], "full")
    text_only_pdf(pdf, ["a different document"])
    with pytest.raises(IndexMismatchError, match="changed"):
        ingest(make_services(tmp_path / "ws"), [pdf], "full")


def test_changed_llm_raises_before_any_description_call(tmp_path: Path) -> None:
    ingest(
        make_services(tmp_path / "ws", llm=RecordingLLM(model_id="fake:a")),
        [two_page_pdf(tmp_path / "doc.pdf")],
        "hybrid",
    )
    second = RecordingLLM(model_id="fake:b")
    other = two_page_pdf(tmp_path / "other.pdf")
    other.write_bytes(other.read_bytes() + b"\n% another file\n")
    with pytest.raises(IndexMismatchError, match=r"fake:a.*fake:b"):
        ingest(make_services(tmp_path / "ws", llm=second), [other], "hybrid")
    assert second.requests == []


def test_full_with_text_only_embedder_raises_configuration_error(tmp_path: Path) -> None:
    services = make_services(tmp_path / "ws", TextOnlyEmbedder())
    with pytest.raises(ConfigurationError, match="cannot embed images"):
        ingest(services, [two_page_pdf(tmp_path / "doc.pdf")], "full")


def test_request_error_names_the_figures_in_the_request(tmp_path: Path) -> None:
    embedder = FakeEmbedder(fail_on_call=2, failure=ProviderRequestError("bad image"))
    with pytest.raises(ProviderRequestError) as raised:
        ingest(
            make_services(tmp_path / "ws", embedder), [two_page_pdf(tmp_path / "doc.pdf")], "full"
        )
    assert "doc:p1:f1" in str(raised.value)
    assert "doc:p2:f1" in str(raised.value)


def test_pdf_without_text_is_reported(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    page = PdfPageSpec(
        content=place_image("Im1", (100, 300, 200, 150)), images=(("Im1", solid_image(RED)),)
    )
    pdf = write_pdf(tmp_path / "scan.pdf", [page])
    summary = ingest(make_services(tmp_path / "ws"), [pdf], "full")
    assert summary.documents[0].chunks == 0
    assert [r for r in caplog.records if r.getMessage() == "document_has_no_text"]


def test_ingest_logs_plan_then_progress(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="mmrag")
    ingest(make_services(tmp_path / "ws"), [two_page_pdf(tmp_path / "doc.pdf")], "combined")
    events = [record.getMessage() for record in caplog.records]
    assert events.index("ingest_planned") < events.index("embedding_batch_stored")
    assert {"figure_description_started", "figure_described"} <= set(events)
    planned = next(r for r in caplog.records if r.getMessage() == "ingest_planned")
    assert planned.__dict__["pending_text_records"] == 2
    assert planned.__dict__["pending_descriptions"] == 2


def test_ensure_indexed_names_missing_kinds_and_command(tmp_path: Path) -> None:
    services = make_services(tmp_path / "ws")
    ingest(services, [two_page_pdf(tmp_path / "doc.pdf")], "hybrid")
    with pytest.raises(IndexNotBuiltError) as raised:
        ensure_indexed(services, _corpus(tmp_path / "ws"), "full")
    message = str(raised.value)
    assert "2 image" in message
    assert "--approach full" in message
    assert "doc.pdf" in message


def test_indexed_approaches_after_hybrid_ingest(tmp_path: Path) -> None:
    services = make_services(tmp_path / "ws")
    ingest(services, [two_page_pdf(tmp_path / "doc.pdf")], "hybrid")
    assert indexed_approaches(services, _corpus(tmp_path / "ws")) == frozenset({"hybrid"})


def test_text_checkpoints_stay_within_the_character_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(indexing, "CHECKPOINT_TEXT_CHARS", 25, raising=False)
    pdf = text_only_pdf(tmp_path / "doc.pdf", ["first page text", "second page text", "third"])
    embedder = FakeEmbedder()
    ingest(make_services(tmp_path / "ws", embedder), [pdf], "hybrid")
    assert embedder.calls == [("embed_documents", 1), ("embed_documents", 2)]


def test_image_checkpoints_stay_within_the_byte_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf = two_page_pdf(tmp_path / "doc.pdf")
    ingest(make_services(tmp_path / "probe"), [pdf], "hybrid")
    figure = _corpus(tmp_path / "probe").documents[0].figures[0]
    png_size = len(make_services(tmp_path / "probe").workspace.read_figure(figure))
    monkeypatch.setattr(indexing, "CHECKPOINT_IMAGE_BYTES", png_size + 1, raising=False)
    embedder = FakeEmbedder()
    ingest(make_services(tmp_path / "ws", embedder), [pdf], "full")
    assert [call for call in embedder.calls if call[0] == "embed_images"] == [
        ("embed_images", 1),
        ("embed_images", 1),
    ]


def test_changed_llm_raises_before_any_embedding_call(tmp_path: Path) -> None:
    ingest(
        make_services(tmp_path / "ws", llm=RecordingLLM(model_id="fake:a")),
        [two_page_pdf(tmp_path / "doc.pdf")],
        "hybrid",
    )
    other = two_page_pdf(tmp_path / "other.pdf")
    other.write_bytes(other.read_bytes() + b"\n% another file\n")
    embedder = FakeEmbedder()
    services = make_services(tmp_path / "ws", embedder, RecordingLLM(model_id="fake:b"))
    with pytest.raises(IndexMismatchError):
        ingest(services, [other], "combined")
    assert embedder.calls == []
