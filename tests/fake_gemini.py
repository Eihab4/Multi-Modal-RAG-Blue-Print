"""A fake Gemini HTTP endpoint: answers the real SDK inside the process and records requests."""

import base64
import json
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

import httpx2
from google import genai

from mmrag.providers.gemini_client import RetryPolicy, create_gemini_client

type Responder = Callable[[httpx2.Request], httpx2.Response]

FAST_RETRY = RetryPolicy(attempts=2, initial_delay=0.0, max_delay=0.0, jitter=0.0)


class FakeGemini:
    """Stands in for generativelanguage.googleapis.com behind ``httpx2.MockTransport``.

    Unscripted embedding requests get the vector ``[n, 1.0]`` per entry, where ``n`` counts
    the entries served so far, so a test can check that order survives batching. Unscripted
    generation requests get one candidate with the text "fake reply".
    """

    def __init__(self) -> None:
        self.requests: list[httpx2.Request] = []
        self._queued: deque[Responder] = deque()
        self._fallback: Responder | None = None
        self._served_entries = 0

    @property
    def transport(self) -> httpx2.MockTransport:
        return httpx2.MockTransport(self._handle)

    def client(self, retry: RetryPolicy = FAST_RETRY) -> genai.Client:
        return create_gemini_client(
            "test-key", timeout_seconds=5.0, retry=retry, transport=self.transport
        )

    def always(self, responder: Responder) -> None:
        """Answer every request with ``responder`` once the queue is empty."""
        self._fallback = responder

    def then(self, *responders: Responder) -> None:
        """Queue answers for the next requests, in order."""
        self._queued.extend(responders)

    def bodies(self) -> list[object]:
        """The decoded JSON body of every request received."""
        return [json.loads(request.content) for request in self.requests]

    def batch_sizes(self) -> list[int]:
        """How many entries each embedding request carried."""
        return [len(_entries(body)) for body in self.bodies()]

    def _handle(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        if self._queued:
            return self._queued.popleft()(request)
        if self._fallback is not None:
            return self._fallback(request)
        if request.url.path.endswith(":generateContent"):
            return httpx2.Response(200, json=generate_reply("fake reply"))
        embeddings: list[dict[str, list[float]]] = []
        for _ in _entries(json.loads(request.content)):
            embeddings.append({"values": [float(self._served_entries), 1.0]})
            self._served_entries += 1
        return httpx2.Response(200, json={"embeddings": embeddings})


def _entries(body: object) -> list[object]:
    if not isinstance(body, dict):
        raise AssertionError(f"request body is not a JSON object: {body!r}")
    entries: object = body.get("requests")
    if not isinstance(entries, list):
        raise AssertionError(f'request body has no "requests" list: {body!r}')
    return list(entries)


def embed_entries(request_json: object) -> list[tuple[str | None, bytes | None, str | None]]:
    """(text, image bytes, mime type) of each entry of a captured embedding request."""
    found: list[tuple[str | None, bytes | None, str | None]] = []
    for entry in _entries(request_json):
        if not isinstance(entry, dict):
            raise AssertionError(f"entry is not an object: {entry!r}")
        content = entry.get("content")
        parts = content.get("parts") if isinstance(content, dict) else None
        if not isinstance(parts, list) or len(parts) != 1 or not isinstance(parts[0], dict):
            raise AssertionError(f"entry does not hold exactly one part: {entry!r}")
        part = parts[0]
        text = part.get("text")
        inline = part.get("inline_data")
        if isinstance(inline, dict):
            data, mime = inline.get("data"), inline.get("mime_type")
            if not isinstance(data, str) or not isinstance(mime, str):
                raise AssertionError(f"bad inline_data: {inline!r}")
            found.append((None, base64.urlsafe_b64decode(data), mime))
        elif isinstance(text, str):
            found.append((text, None, None))
        else:
            raise AssertionError(f"part has neither text nor inline_data: {part!r}")
    return found


@dataclass(frozen=True)
class TokenUsage:
    """Token counts a generateContent response reports; None leaves a count out."""

    prompt: int | None = None
    candidates: int | None = None
    thoughts: int | None = None


def generate_reply(
    text: str | None, *, finish_reason: str = "STOP", usage: TokenUsage | None = None
) -> dict[str, object]:
    """A generateContent response body with one candidate; text None gives no text part."""
    parts: list[dict[str, object]] = [] if text is None else [{"text": text}]
    candidate = {"content": {"role": "model", "parts": parts}, "finishReason": finish_reason}
    body: dict[str, object] = {"candidates": [candidate]}
    if usage is not None:
        counts = {
            "promptTokenCount": usage.prompt,
            "candidatesTokenCount": usage.candidates,
            "thoughtsTokenCount": usage.thoughts,
        }
        body["usageMetadata"] = {key: value for key, value in counts.items() if value is not None}
    return body


@dataclass(frozen=True)
class GenerateBody:
    """The parts of a captured generateContent request that tests check."""

    role: str
    parts: tuple[dict[str, object], ...]
    system_text: str | None
    generation_config: dict[str, object]


def _object(value: object, what: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise AssertionError(f"{what} is not an object: {value!r}")
    return {str(key): item for key, item in value.items()}


def generate_body(request_json: object) -> GenerateBody:
    """A typed view of a captured generateContent request body with one content."""
    body = _object(request_json, "body")
    contents = body.get("contents")
    if not isinstance(contents, list) or len(contents) != 1:
        raise AssertionError(f"expected one content: {contents!r}")
    content = _object(contents[0], "content")
    parts = content.get("parts")
    if not isinstance(parts, list):
        raise AssertionError(f"content has no parts: {content!r}")
    system = body.get("systemInstruction")
    system_text = None
    if system is not None:
        system_parts = _object(system, "systemInstruction").get("parts")
        if not isinstance(system_parts, list) or len(system_parts) != 1:
            raise AssertionError(f"bad systemInstruction: {system!r}")
        text = _object(system_parts[0], "system part").get("text")
        system_text = text if isinstance(text, str) else None
    return GenerateBody(
        role=str(content.get("role")),
        parts=tuple(_object(part, "part") for part in parts),
        system_text=system_text,
        generation_config=_object(body.get("generationConfig", {}), "generationConfig"),
    )


def reply_json(payload: object, status_code: int = 200) -> Responder:
    """Answer with ``payload`` as JSON."""

    def respond(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(status_code, json=payload)

    return respond


def reply_text(text: str, status_code: int = 200) -> Responder:
    """Answer with a body that is not JSON, as a proxy or captive portal would."""

    def respond(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(status_code, text=text)

    return respond


def reply_error(
    status_code: int, message: str = "simulated", status: str = "SIMULATED"
) -> Responder:
    """Answer with a Google-style error body and the given HTTP status."""
    body = {"error": {"code": status_code, "message": message, "status": status}}
    return reply_json(body, status_code)


def fail_with(error_type: type[httpx2.TransportError], message: str = "simulated") -> Responder:
    """Raise a transport error instead of answering, as a dead network would."""

    def respond(request: httpx2.Request) -> httpx2.Response:
        raise error_type(message, request=request)

    return respond
