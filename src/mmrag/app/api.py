"""Python entry point: use the pipeline from your own code instead of the command line.

    from mmrag.app.api import Limits, RetrievalRequest, ask, ingest, load_settings, open_services

    services = open_services(load_settings())
    ingest(services, [Path("my.pdf")], "combined")
    result = ask(services, "Where is valve B?", RetrievalRequest("combined", Limits()))
    print(result.response.text)

open_services builds the parts named in the settings. To use your own embedder, LLM, vector
store or PDF extractor without registering it, build Services yourself with any object that
implements the matching Protocol in mmrag.core.interfaces.
"""

from mmrag.core.config import Settings, load_settings
from mmrag.core.services import Services
from mmrag.core.workspace import Workspace
from mmrag.evaluate.evaluation import CompareOptions, load_questions, run_comparison
from mmrag.generate.answering import AskResult, ask
from mmrag.ingest.indexing import IngestSummary, ingest
from mmrag.ingest.pdfium_extractor import PdfiumExtractor
from mmrag.providers import build_embedder, build_llm
from mmrag.retrieve.retrieval import Limits, Retrieval, RetrievalRequest, retrieve
from mmrag.stores.numpy_store import NumpyVectorStore

__all__ = [
    "AskResult",
    "CompareOptions",
    "IngestSummary",
    "Limits",
    "Retrieval",
    "RetrievalRequest",
    "Services",
    "Settings",
    "ask",
    "ingest",
    "load_questions",
    "load_settings",
    "open_services",
    "retrieve",
    "run_comparison",
]


def open_services(settings: Settings) -> Services:
    """Build the configured providers, the workspace, the vector store and the PDF extractor."""
    workspace = Workspace(settings.data_dir)
    embedder = build_embedder(settings)
    llm = build_llm(settings)
    store = NumpyVectorStore(workspace.index_path, embedding_model_id=embedder.model_id)
    return Services(workspace, embedder, llm, store, PdfiumExtractor())
