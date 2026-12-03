"""The workspace folder (default .mmrag/): corpus, figures, caches, with atomic writes."""

import dataclasses
import json
import os
import shutil
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    ValidationError,
    model_validator,
)

from mmrag.core.errors import REBUILD_ADVICE, WorkspaceCorruptError
from mmrag.core.hashing import sha256_bytes
from mmrag.core.schemas import Chunk, Corpus, Description, Document, Figure

WORKSPACE_FORMAT_VERSION = 1

_CORPUS_FILE = "corpus.json"
_DESCRIPTIONS_FILE = "descriptions.json"
_ANSWERS_FILE = "answers.json"
_REMEDIES = {
    _CORPUS_FILE: REBUILD_ADVICE,
    _DESCRIPTIONS_FILE: (
        "Delete it, then run: mmrag ingest --rebuild PDF [PDF ...] with every document you want "
        "indexed (the figures are described again: paid LLM calls)."
    ),
    _ANSWERS_FILE: "Delete it; answers are requested again by the next compare.",
}
_STRICT = ConfigDict(extra="forbid", frozen=True)

type _ChunkId = Annotated[str, StringConstraints(pattern=r"^[a-z0-9-]+:p\d+:c\d+$")]
type _FigureId = Annotated[str, StringConstraints(pattern=r"^[a-z0-9-]+:p\d+:f\d+$")]


@dataclasses.dataclass(frozen=True, slots=True)
class CachedAnswer:
    """An LLM answer stored under the hash of the exact request that produced it."""

    key: str
    text: str
    input_tokens: int | None
    output_tokens: int | None
    truncated: bool


def write_atomically(path: Path, data: bytes) -> None:
    """Replace the file in one step; on any failure the previous file and no stray file remain."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False
        ) as handle:
            temporary = Path(handle.name)
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
        raise


class _ChunkModel(BaseModel):
    model_config = _STRICT
    chunk_id: _ChunkId
    doc_id: str
    page: int = Field(ge=1)
    text: str


class _FigureModel(BaseModel):
    model_config = _STRICT
    figure_id: _FigureId
    doc_id: str
    page: int = Field(ge=1)
    index: int = Field(ge=1)
    bbox: tuple[float, float, float, float]
    width_px: int = Field(ge=1)
    height_px: int = Field(ge=1)
    png_sha256: str


class _DocumentModel(BaseModel):
    model_config = _STRICT
    doc_id: str
    file_name: str
    sha256: str
    page_count: int = Field(ge=1)
    chunks: tuple[_ChunkModel, ...]
    figures: tuple[_FigureModel, ...]
    skipped_images: int = Field(ge=0)
    downscaled_images: int = Field(ge=0)


class _CorpusFile(BaseModel):
    model_config = _STRICT
    format_version: Literal[1]
    chunk_size: int
    chunk_overlap: int
    documents: tuple[_DocumentModel, ...]

    @model_validator(mode="after")
    def _ids_are_unique(self) -> _CorpusFile:
        for ids in (
            [document.doc_id for document in self.documents],
            [chunk.chunk_id for document in self.documents for chunk in document.chunks],
            [figure.figure_id for document in self.documents for figure in document.figures],
        ):
            if len(ids) != len(set(ids)):
                raise ValueError("duplicate ids")
        return self


class _DescriptionModel(BaseModel):
    model_config = _STRICT
    image_sha256: str
    llm_model_id: str
    prompt_sha256: str
    status: Literal["described", "refused"]
    text: str | None
    reason: str | None
    input_tokens: int | None
    output_tokens: int | None


class _DescriptionsFile(BaseModel):
    model_config = _STRICT
    format_version: Literal[1]
    descriptions: tuple[_DescriptionModel, ...]


class _AnswerModel(BaseModel):
    model_config = _STRICT
    key: str
    text: str
    input_tokens: int | None
    output_tokens: int | None
    truncated: bool


class _AnswersFile(BaseModel):
    model_config = _STRICT
    format_version: Literal[1]
    answers: tuple[_AnswerModel, ...]

    @model_validator(mode="after")
    def _keys_are_unique(self) -> _AnswersFile:
        keys = [answer.key for answer in self.answers]
        if len(keys) != len(set(keys)):
            raise ValueError("duplicate keys")
        return self


def _corpus_from_model(model: _CorpusFile) -> Corpus:
    documents = tuple(
        Document(
            doc_id=document.doc_id,
            file_name=document.file_name,
            sha256=document.sha256,
            page_count=document.page_count,
            chunks=tuple(Chunk(**chunk.model_dump()) for chunk in document.chunks),
            figures=tuple(Figure(**figure.model_dump()) for figure in document.figures),
            skipped_images=document.skipped_images,
            downscaled_images=document.downscaled_images,
        )
        for document in model.documents
    )
    return Corpus(model.chunk_size, model.chunk_overlap, documents)


def _json_bytes(payload: Mapping[str, object]) -> bytes:
    return json.dumps(payload, indent=2, ensure_ascii=False).encode("utf-8")


class Workspace:
    """Reads and writes everything under the workspace folder except the vector index."""

    def __init__(self, root: Path) -> None:
        self._root = root

    @property
    def root(self) -> Path:
        return self._root

    @property
    def index_path(self) -> Path:
        return self._root / "index.npz"

    def reports_dir(self) -> Path:
        return self._root / "reports"

    def figure_path(self, figure: Figure) -> Path:
        return self._root / "figures" / figure.doc_id / f"p{figure.page:03d}-f{figure.index}.png"

    def _read[M: BaseModel](self, name: str, model: type[M]) -> M | None:
        path = self._root / name
        try:
            return model.model_validate_json(path.read_bytes())
        except FileNotFoundError:
            return None
        except (OSError, ValidationError, UnicodeDecodeError) as error:
            raise WorkspaceCorruptError(
                f"{path} cannot be used ({type(error).__name__}). {_REMEDIES[name]}"
            ) from error

    def load_corpus(self) -> Corpus | None:
        model = self._read(_CORPUS_FILE, _CorpusFile)
        return None if model is None else _corpus_from_model(model)

    def save_corpus(self, corpus: Corpus) -> None:
        payload = {"format_version": WORKSPACE_FORMAT_VERSION, **dataclasses.asdict(corpus)}
        write_atomically(self._root / _CORPUS_FILE, _json_bytes(payload))

    def write_figure(self, figure: Figure, png: bytes) -> None:
        if sha256_bytes(png) != figure.png_sha256:
            raise ValueError(f"The bytes given for {figure.figure_id} do not match its hash.")
        write_atomically(self.figure_path(figure), png)

    def read_figure(self, figure: Figure) -> bytes:
        path = self.figure_path(figure)
        try:
            png = path.read_bytes()
        except OSError as error:
            raise WorkspaceCorruptError(self._figure_remedy(path)) from error
        if sha256_bytes(png) != figure.png_sha256:
            raise WorkspaceCorruptError(self._figure_remedy(path))
        return png

    @staticmethod
    def _figure_remedy(path: Path) -> str:
        return (
            f"{path} is missing or changed. Run: mmrag ingest PDF with the same documents "
            "(figures are rewritten from the PDF)."
        )

    def figure_is_intact(self, figure: Figure) -> bool:
        try:
            return sha256_bytes(self.figure_path(figure).read_bytes()) == figure.png_sha256
        except OSError:
            return False

    def load_descriptions(self) -> list[Description]:
        model = self._read(_DESCRIPTIONS_FILE, _DescriptionsFile)
        if model is None:
            return []
        return [Description(**entry.model_dump()) for entry in model.descriptions]

    def save_descriptions(self, descriptions: Sequence[Description]) -> None:
        payload = {
            "format_version": WORKSPACE_FORMAT_VERSION,
            "descriptions": [dataclasses.asdict(entry) for entry in descriptions],
        }
        write_atomically(self._root / _DESCRIPTIONS_FILE, _json_bytes(payload))

    def load_answers(self) -> dict[str, CachedAnswer]:
        model = self._read(_ANSWERS_FILE, _AnswersFile)
        if model is None:
            return {}
        return {answer.key: CachedAnswer(**answer.model_dump()) for answer in model.answers}

    def save_answers(self, answers: Mapping[str, CachedAnswer]) -> None:
        payload = {
            "format_version": WORKSPACE_FORMAT_VERSION,
            "answers": [dataclasses.asdict(answer) for answer in answers.values()],
        }
        write_atomically(self._root / _ANSWERS_FILE, _json_bytes(payload))

    def reset(self) -> None:
        """Delete the corpus, figures and index; keep answers and reports; drop refusals."""
        (self._root / _CORPUS_FILE).unlink(missing_ok=True)
        shutil.rmtree(self._root / "figures", ignore_errors=True)
        self.index_path.unlink(missing_ok=True)
        if (self._root / _DESCRIPTIONS_FILE).exists():
            kept = [entry for entry in self.load_descriptions() if entry.status == "described"]
            self.save_descriptions(kept)
