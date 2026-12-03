import subprocess
import sys
from pathlib import Path

import pytest

import mmrag
from mmrag.app.api import open_services
from mmrag.app.cli import main
from mmrag.core.config import load_settings
from mmrag.stores.numpy_store import NumpyVectorStore


def test_help_lists_the_program_name(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as raised:
        main(["--help"])
    assert raised.value.code == 0
    assert "mmrag" in capsys.readouterr().out


def test_version_prints_the_package_version(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as raised:
        main(["--version"])
    assert raised.value.code == 0
    assert mmrag.__version__ in capsys.readouterr().out


def test_no_command_is_a_usage_error() -> None:
    with pytest.raises(SystemExit) as raised:
        main([])
    assert raised.value.code == 2


def test_python_dash_m_runs_the_cli() -> None:
    completed = subprocess.run(
        [sys.executable, "-m", "mmrag", "--version"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0
    assert mmrag.__version__ in completed.stdout


def test_open_services_wires_workspace_and_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    monkeypatch.setenv("MMRAG_DATA_DIR", str(tmp_path / "ws"))
    services = open_services(load_settings(env_file=None))
    assert services.workspace.root == tmp_path / "ws"
    assert isinstance(services.store, NumpyVectorStore)
    assert not (tmp_path / "ws").exists()
