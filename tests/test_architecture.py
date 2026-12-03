import subprocess
import sys

import pytest

CORE_MODULES = [
    "mmrag.errors",
    "mmrag.hashing",
    "mmrag.schemas",
    "mmrag.interfaces",
    "mmrag.config",
    "mmrag.chunking",
    "mmrag.corpus",
    "mmrag.workspace",
    "mmrag.services",
    "mmrag.figure_descriptions",
    "mmrag.indexing",
    "mmrag.formatting",
    "mmrag.fusion",
    "mmrag.retrieval",
    "mmrag.answering",
    "mmrag.metrics",
    "mmrag.evaluation",
    "mmrag.report",
    "mmrag.provider_check",
]
# Imports the module named in argv[1] in a fresh interpreter and prints the adapter libraries
# that came with it.
_PROBE = (
    "import importlib, sys\n"
    "importlib.import_module(sys.argv[1])\n"
    "print(','.join(name for name in ('google.genai', 'pypdfium2') if name in sys.modules))\n"
)


@pytest.mark.parametrize("module", CORE_MODULES)
def test_core_modules_do_not_import_adapters(module: str) -> None:
    # S603: the command is this interpreter, a fixed script and a name from CORE_MODULES.
    completed = subprocess.run(  # noqa: S603
        [sys.executable, "-c", _PROBE, module], capture_output=True, text=True, check=True
    )
    assert completed.stdout.strip() == ""
