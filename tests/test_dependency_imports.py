import importlib
import warnings

import pytest


@pytest.mark.parametrize(
    "name",
    [
        "google.genai",
        "google.genai.types",
        "google.genai.errors",
        "httpx2",
        "langchain_text_splitters",
        "numpy",
        "PIL.Image",
        "pydantic",
        "pydantic_settings",
        "pypdfium2",
        "pypdfium2.raw",
    ],
)
def test_runtime_dependency_imports_without_warnings(name: str) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        importlib.import_module(name)
