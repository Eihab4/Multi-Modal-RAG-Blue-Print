from pathlib import Path

from fake_services import PAGE_ONE, make_services, two_page_pdf

from mmrag.app import api


def test_every_public_name_exists() -> None:
    for name in api.__all__:
        assert hasattr(api, name), name


def test_the_documented_flow_runs_with_hand_built_services(tmp_path: Path) -> None:
    services = make_services(tmp_path / "ws")
    pdf = two_page_pdf(tmp_path / "doc.pdf")

    summary = api.ingest(services, [pdf], "combined")
    result = api.ask(
        services, "What moves the dust?", api.RetrievalRequest("combined", api.Limits())
    )

    assert summary.documents[0].figures == 2
    assert any(PAGE_ONE in retrieved.chunk.text for retrieved in result.retrieval.chunks)
    assert len(result.retrieval.figures) == 2
    assert result.response.text
