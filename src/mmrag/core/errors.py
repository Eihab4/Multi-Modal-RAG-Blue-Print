"""Errors the user can act on. The command line maps each class to an exit code."""

REBUILD_ADVICE = (
    "Run: mmrag ingest --rebuild PDF [PDF ...] with every document you want indexed "
    "(cached figure descriptions and answers are kept)."
)


class MmragError(Exception):
    """Base class of every error this project raises on purpose."""


class ConfigurationError(MmragError):
    """A setting is missing or invalid, or the providers cannot do what was asked."""


class PdfError(MmragError):
    """A PDF cannot be read, or is over a limit."""


class QuestionFileError(MmragError):
    """The question file cannot be read or does not match the corpus."""


class IndexNotBuiltError(MmragError):
    """Nothing is indexed yet, or the requested approach is not fully indexed."""


class IndexMismatchError(MmragError):
    """Stored data was made from other input, another model or another renderer."""


class WorkspaceCorruptError(MmragError):
    """A file under the workspace folder is damaged or of an unknown format."""


class ProviderError(MmragError):
    """A provider call failed."""


class RateLimitError(ProviderError):
    """The provider refused the call because a rate limit was reached."""


class ProviderUnavailableError(ProviderError):
    """The provider did not answer, answered with a server error, or timed out."""


class ProviderRequestError(ProviderError):
    """The provider refused the request as invalid."""


class ProviderResponseError(ProviderError):
    """The provider answered with something the code cannot use."""


class EmptyResponseError(ProviderResponseError):
    """The provider returned no text, for example because the answer was blocked."""
