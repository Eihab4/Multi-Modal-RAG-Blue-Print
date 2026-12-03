import ast
import importlib
import inspect
import re
from collections.abc import Callable

from paths import REPO_ROOT

from mmrag.app.cli import exit_code_for
from mmrag.core import errors
from mmrag.core.interfaces import MultimodalEmbedder, TextEmbedder
from mmrag.evaluate.evaluation import load_questions
from mmrag.evaluate.report import KNOWN_DIFFERENCES

README = (REPO_ROOT / "README.md").read_text(encoding="utf-8")


def _collapsed(text: str) -> str:
    return " ".join(text.replace("\\|", "|").split())


def test_readme_known_differences_match_the_report() -> None:
    readme = _collapsed(README)
    for difference, _ in KNOWN_DIFFERENCES:
        assert _collapsed(difference) in readme, difference


def test_readme_exit_codes_match_the_cli() -> None:
    rows = re.findall(r"^\| (\d+) \| ([^|]*) \|", README, flags=re.MULTILINE)
    checked = 0
    for code, names in rows:
        for name in re.findall(r"`(\w+)`", names):
            error_type = getattr(errors, name, None)
            if isinstance(error_type, type) and issubclass(error_type, errors.MmragError):
                assert exit_code_for(error_type("x")) == int(code), name
                checked += 1
    assert checked >= 12


def _parameters(function: Callable[..., object]) -> list[str]:
    return list(inspect.signature(function).parameters)


def test_readme_provider_skeleton_matches_the_protocols() -> None:
    blocks = re.findall(r"```python\n(.*?)```", README, flags=re.DOTALL)
    classes = [
        node
        for block in blocks
        for node in ast.walk(ast.parse(block))
        if isinstance(node, ast.ClassDef)
    ]
    assert len(classes) == 1
    methods = {
        node.name: [argument.arg for argument in node.args.args]
        for node in classes[0].body
        if isinstance(node, ast.FunctionDef)
    }
    model_id = TextEmbedder.model_id
    assert isinstance(model_id, property)
    assert model_id.fget is not None
    assert methods == {
        "model_id": _parameters(model_id.fget),
        "embed_documents": _parameters(TextEmbedder.embed_documents),
        "embed_queries": _parameters(TextEmbedder.embed_queries),
        "embed_images": _parameters(MultimodalEmbedder.embed_images),
    }


def test_readme_provider_skeleton_imports_exist() -> None:
    blocks = re.findall(r"```python\n(.*?)```", README, flags=re.DOTALL)
    imports = [
        node
        for block in blocks
        for node in ast.walk(ast.parse(block))
        if isinstance(node, ast.ImportFrom)
    ]
    assert imports
    for node in imports:
        assert node.module is not None
        module = importlib.import_module(node.module)
        for alias in node.names:
            assert hasattr(module, alias.name), f"{node.module}.{alias.name}"


def test_readme_quick_start_question_is_in_the_question_file() -> None:
    asked = re.findall(r'mmrag ask "([^"]+)"', README)
    assert asked
    questions = load_questions(REPO_ROOT / "data" / "eval" / "questions.json").question_set
    texts = {question.question for question in questions.questions}
    assert set(asked) <= texts


def test_readme_maps_the_article_terms() -> None:
    for term in ("Captions + original image", "Image embeddings", "Hybrid retrieval"):
        assert term in README
    for not_built in ("BM25", "OCR", "rerank", "ColPali"):
        assert not_built in README
