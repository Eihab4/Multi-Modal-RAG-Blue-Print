"""Command line entry point and composition root: the only module that prints.

It reads the arguments and settings, builds the real providers, calls core logic, and turns
results into text on stdout and errors into a message on stderr and an exit code.
"""

import argparse
import contextlib
import logging
import sys
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path

from mmrag import __version__
from mmrag.app.api import open_services
from mmrag.app.formatting import (
    format_ask_result,
    format_check_report,
    format_compare_summary,
    format_ingest_summary,
)
from mmrag.app.provider_check import run_checks
from mmrag.core.config import Settings, load_settings
from mmrag.core.errors import (
    ConfigurationError,
    IndexMismatchError,
    IndexNotBuiltError,
    MmragError,
    PdfError,
    ProviderError,
    ProviderUnavailableError,
    QuestionFileError,
    RateLimitError,
    WorkspaceCorruptError,
)
from mmrag.core.schemas import APPROACHES, Approach
from mmrag.core.services import Services, default_approach
from mmrag.core.workspace import Workspace
from mmrag.evaluate.evaluation import CompareOptions, load_questions, run_comparison
from mmrag.evaluate.report import write_report
from mmrag.generate.answering import MAX_QUESTION_CHARS, ask
from mmrag.ingest.indexing import indexed_approaches, ingest
from mmrag.retrieve.retrieval import MAX_TOP_K, Limits, RetrievalRequest

logger = logging.getLogger(__name__)

RUN_AGAIN = (
    "The provider stopped the run. Finished work is saved; run the same command again later."
)
INTERRUPTED = "stopped; every finished call is saved. Run the same command again to continue."
_EXIT_INTERRUPTED = 130
_EXIT_STOPPED_BY_PROVIDER = 5
# Attributes every LogRecord has; anything else on a record came from `extra`.
_STANDARD_RECORD_ATTRIBUTES = frozenset(
    vars(logging.LogRecord("", logging.INFO, "", 0, "", (), None))
) | {"message", "asctime"}

type _Handler = Callable[[argparse.Namespace, Settings], int]


class _EventFormatter(logging.Formatter):
    """Prints `level event key=value ...` with the fields passed in `extra`."""

    def format(self, record: logging.LogRecord) -> str:
        fields = "".join(
            f" {key}={value}"
            for key, value in record.__dict__.items()
            if key not in _STANDARD_RECORD_ATTRIBUTES
        )
        return f"{record.levelname.lower()} {record.getMessage()}{fields}"


class _StderrEventHandler(logging.Handler):
    """Writes to the sys.stderr of the moment, so a replaced stderr (tests) is honoured."""

    def emit(self, record: logging.LogRecord) -> None:
        try:
            sys.stderr.write(self.format(record) + "\n")
        except Exception:  # logging must never break the program
            self.handleError(record)


def configure_logging(verbose: bool) -> logging.Handler:
    """Route log events to stderr, replacing any handler an earlier call added."""
    root = logging.getLogger()
    for handler in list(root.handlers):
        if isinstance(handler, _StderrEventHandler):
            root.removeHandler(handler)
    handler = _StderrEventHandler()
    handler.setFormatter(_EventFormatter())
    root.addHandler(handler)
    root.setLevel(logging.DEBUG if verbose else logging.INFO)
    logging.getLogger("httpx2").setLevel(logging.WARNING)
    logging.getLogger("google_genai.models").setLevel(logging.WARNING)
    return handler


def exit_code_for(error: MmragError) -> int:
    """The documented exit code of an error (README, Troubleshooting)."""
    codes: tuple[tuple[tuple[type[MmragError], ...], int], ...] = (
        ((ConfigurationError,), 2),
        ((PdfError, QuestionFileError), 3),
        ((IndexNotBuiltError, IndexMismatchError, WorkspaceCorruptError), 4),
        ((RateLimitError, ProviderUnavailableError), _EXIT_STOPPED_BY_PROVIDER),
        ((ProviderError,), 6),
    )
    for error_types, code in codes:
        if isinstance(error, error_types):
            return code
    return 1


def _approach_for(services: Services, chosen: Approach | None) -> Approach:
    if chosen is not None:
        return chosen
    approach = default_approach(services.embedder)
    logger.info(
        "approach_defaulted",
        extra={"approach": approach, "embedder_model_id": services.embedder.model_id},
    )
    return approach


def _print_usable_approaches(services: Services) -> None:
    with contextlib.suppress(MmragError):
        corpus = services.workspace.load_corpus()
        if corpus is None:
            return
        ready = indexed_approaches(services, corpus)
        for approach in APPROACHES:
            if approach in ready:
                print(f"Already usable: mmrag ask QUESTION --approach {approach}", file=sys.stderr)


def _ingest_command(args: argparse.Namespace, settings: Settings) -> int:
    pdfs: list[Path] = args.pdfs
    chosen: Approach | None = args.approach
    if args.rebuild:
        Workspace(settings.data_dir).reset()
    services = open_services(settings)
    approach = _approach_for(services, chosen)
    try:
        summary = ingest(services, pdfs, approach)
    except ProviderError:
        _print_usable_approaches(services)
        raise
    corpus = services.workspace.load_corpus()
    ready = frozenset() if corpus is None else indexed_approaches(services, corpus)
    print(format_ingest_summary(summary, ready))
    return 0


def _ask_command(args: argparse.Namespace, settings: Settings) -> int:
    question: str = args.question
    chosen: Approach | None = args.approach
    limits = Limits(top_k_text=args.top_k_text, top_k_images=args.top_k_images)
    services = open_services(settings)
    request = RetrievalRequest(_approach_for(services, chosen), limits, args.min_figure_score)
    result = ask(services, question, request)
    print(format_ask_result(result, show_context=args.show_context))
    return 0


def _now() -> datetime:
    """The current time; tests replace it."""
    return datetime.now(UTC)


def _compare_command(args: argparse.Namespace, settings: Settings) -> int:
    questions_path: Path = args.questions
    out_dir: Path | None = args.out
    loaded = load_questions(questions_path)
    services = open_services(settings)
    query_format = (
        settings.gemini_query_task
        if settings.embedding_provider == "gemini"
        else "set by the provider"
    )
    options = CompareOptions(
        limits=Limits(top_k_text=args.top_k_text, top_k_images=args.top_k_images),
        retrieval_only=args.retrieval_only,
        started_at=_now(),
        query_format=query_format,
    )
    result = run_comparison(services, loaded, options)
    folder = write_report(services.workspace, result, out_dir)
    print(format_compare_summary(result, folder))
    return 0


def _report_error(error: MmragError) -> int:
    print(f"error: {error}", file=sys.stderr)
    code = exit_code_for(error)
    if code == _EXIT_STOPPED_BY_PROVIDER:
        print(RUN_AGAIN, file=sys.stderr)
    return code


def _check_command(args: argparse.Namespace, settings: Settings) -> int:
    services = open_services(settings)
    report = run_checks(services.embedder, services.llm)
    print(format_check_report(report))
    if report.stopped_by is not None:
        return _report_error(report.stopped_by)
    return 6 if any(result.status == "fail" for result in report.results) else 0


def _top_k(value: str) -> int:
    try:
        number = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"{value!r} is not a whole number") from error
    if not 1 <= number <= MAX_TOP_K:
        raise argparse.ArgumentTypeError(f"must be from 1 to {MAX_TOP_K}, got {number}")
    return number


def _min_figure_score(value: str) -> float:
    try:
        number = float(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"{value!r} is not a number") from error
    if not -1.0 <= number <= 1.0:
        raise argparse.ArgumentTypeError(f"must be from -1 to 1, got {number}")
    return number


def _question(value: str) -> str:
    if not value.strip() or len(value.strip()) > MAX_QUESTION_CHARS:
        raise argparse.ArgumentTypeError(
            f"a question must have 1 to {MAX_QUESTION_CHARS} characters"
        )
    return value


def _add_approach_option(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--approach",
        choices=APPROACHES,
        default=None,
        help="default: combined with a multimodal embedder, hybrid otherwise",
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser; each command adds its own sub-parser."""
    parser = argparse.ArgumentParser(
        prog="mmrag",
        description="Index PDFs and answer questions with hybrid, full or combined multimodal RAG.",
    )
    parser.add_argument("--version", action="version", version=f"mmrag {__version__}")
    parser.add_argument("--verbose", action="store_true", help="log debug events too")
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")
    ingest_parser = commands.add_parser("ingest", help="index PDFs for an approach")
    ingest_parser.add_argument("pdfs", nargs="+", type=Path, metavar="PDF")
    _add_approach_option(ingest_parser)
    ingest_parser.add_argument(
        "--rebuild",
        action="store_true",
        help="delete the corpus, figures and index first (descriptions and answers are kept)",
    )
    ingest_parser.set_defaults(handler=_ingest_command)
    defaults = Limits()
    ask_parser = commands.add_parser("ask", help="answer one question with an approach")
    ask_parser.add_argument("question", type=_question, metavar="QUESTION")
    _add_approach_option(ask_parser)
    ask_parser.add_argument("--top-k-text", type=_top_k, default=defaults.top_k_text, metavar="N")
    ask_parser.add_argument(
        "--top-k-images", type=_top_k, default=defaults.top_k_images, metavar="N"
    )
    ask_parser.add_argument(
        "--min-figure-score",
        type=_min_figure_score,
        default=None,
        metavar="SCORE",
        help="send only figures whose cosine score reaches SCORE (-1 to 1); default: no minimum",
    )
    ask_parser.add_argument(
        "--show-context", action="store_true", help="also print the chunks and descriptions sent"
    )
    ask_parser.set_defaults(handler=_ask_command)
    compare_parser = commands.add_parser(
        "compare", help="compare the approaches on a labelled question set"
    )
    compare_parser.add_argument(
        "--questions", type=Path, default=Path("data/eval/questions.json"), metavar="PATH"
    )
    compare_parser.add_argument("--out", type=Path, default=None, metavar="DIR")
    compare_parser.add_argument(
        "--retrieval-only", action="store_true", help="rank only; make no LLM call"
    )
    compare_parser.add_argument(
        "--top-k-text", type=_top_k, default=defaults.top_k_text, metavar="N"
    )
    compare_parser.add_argument(
        "--top-k-images", type=_top_k, default=defaults.top_k_images, metavar="N"
    )
    compare_parser.set_defaults(handler=_compare_command)
    check_parser = commands.add_parser(
        "check", help="check that the configured providers behave as expected (4 requests)"
    )
    check_parser.set_defaults(handler=_check_command)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line and return the exit code."""
    args = build_parser().parse_args(argv)
    root = logging.getLogger()
    previous_level = root.level
    handler = configure_logging(args.verbose)
    try:
        command: _Handler = args.handler
        return command(args, load_settings())
    except MmragError as error:
        return _report_error(error)
    except KeyboardInterrupt:
        print(INTERRUPTED, file=sys.stderr)
        return _EXIT_INTERRUPTED
    finally:
        root.removeHandler(handler)
        root.setLevel(previous_level)
