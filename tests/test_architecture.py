import subprocess
import sys

import pytest

CORE_MODULES = [
    "mmrag.core.errors",
    "mmrag.core.hashing",
    "mmrag.core.schemas",
    "mmrag.core.interfaces",
    "mmrag.core.config",
    "mmrag.ingest.chunking",
    "mmrag.ingest.corpus",
    "mmrag.core.workspace",
    "mmrag.core.services",
    "mmrag.ingest.figure_descriptions",
    "mmrag.ingest.indexing",
    "mmrag.app.formatting",
    "mmrag.retrieve.fusion",
    "mmrag.retrieve.retrieval",
    "mmrag.generate.answering",
    "mmrag.evaluate.metrics",
    "mmrag.evaluate.evaluation",
    "mmrag.evaluate.report",
    "mmrag.app.provider_check",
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
