from pathlib import Path

import pytest
from fake_services import make_services
from fakes import FakeEmbedder, RecordingLLM
from test_provider_check import ShortEmbedder

from mmrag import cli
from mmrag.cli import RUN_AGAIN, main
from mmrag.config import Settings
from mmrag.interfaces import TextEmbedder
from mmrag.services import Services


def _use(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, embedder: TextEmbedder) -> None:
    def build(settings: Settings) -> Services:
        return make_services(tmp_path, embedder, RecordingLLM())

    monkeypatch.setattr(cli, "open_services", build)


def test_check_prints_model_ids_and_pass_lines_and_exits_0(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _use(monkeypatch, tmp_path, FakeEmbedder())
    assert main(["check"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[:2] == ["Embedding: fake:embedder", "LLM: fake:llm"]
    assert sum(line.startswith("PASS") for line in lines) == 4


def test_failed_check_exits_6(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _use(monkeypatch, tmp_path, ShortEmbedder())
    assert main(["check"]) == 6
    assert "FAIL" in capsys.readouterr().out


def test_rate_limit_during_check_exits_5(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _use(monkeypatch, tmp_path, FakeEmbedder(fail_on_call=1))
    assert main(["check"]) == 5
    err = capsys.readouterr().err
    assert "error: fake rate limit" in err
    assert RUN_AGAIN in err
