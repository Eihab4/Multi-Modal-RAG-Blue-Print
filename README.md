# Multimodal RAG blueprint

[![checks](https://github.com/Eihab4/Multi-Modal-RAG-Blue-Print/actions/workflows/checks.yml/badge.svg)](https://github.com/Eihab4/Multi-Modal-RAG-Blue-Print/actions/workflows/checks.yml)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-3776AB)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

A reference implementation of multimodal RAG over PDFs that contain text and pictures. It builds
two ways of finding figures, plus a third that merges them, and compares them on the same
document, the same questions, the same embedding model and the same LLM. It is the companion
repository of the Medium article
["I Lost a Night's Sleep to Multimodal RAG So You Don't Have To"](https://medium.com/@eihabmuhammed56/i-lost-a-nights-sleep-to-multimodal-rag-so-you-don-t-have-to-b28a024b751a).

The embedding model and the multimodal LLM each sit behind a small interface (strategy pattern),
so you can plug in the provider you prefer. Google Gemini is the default for both and runs on the
free tier, with no model downloads.

## Tech stack

| Area | Used |
|---|---|
| Language | Python 3.12+ (developed on 3.14), fully typed |
| Models | Google Gemini through `google-genai`: `gemini-embedding-2` for text and image embeddings, a Gemini multimodal LLM for figure descriptions and answers |
| PDF reading | `pypdfium2` (text and embedded images), `Pillow` (figure images) |
| Chunking | `langchain-text-splitters` (only the recursive character splitter) |
| Vector search | `NumPy` (exact cosine search in one `.npz` file), behind a `VectorStore` interface |
| Retrieval | Dense search per route, Reciprocal Rank Fusion for the combined route |
| Settings and data | `pydantic`, `pydantic-settings` |
| Tooling | `uv` (environment and lock), Ruff (lint and format), mypy (strict), pytest, GitHub Actions |

## What this is

The same designs go by different names, and "hybrid" means different things to different people.
This table maps the names this repository uses:

| This repository | The Medium article | IBM Technology video | IBM article | LangChain blog (2023) |
|---|---|---|---|---|
| (not built) | "Captions only" | "Textify everything RAG" | "Text-translation approach" | Option 2 |
| hybrid | "Captions + original image" (also called "hybrid multimodal RAG"; its answer step is "hybrid context") | "Hybrid multimodal RAG" | "Text retrieval with multimodal generation" | Option 3 |
| full | "Image embeddings" (multimodal embeddings) | "Full multimodal RAG" | "Multimodal retrieval" | Option 1 |
| combined | "Hybrid retrieval" (several searches merged): here the two figure searches, merged by rank | (none) | (none) | (none) |

Sources: the IBM Technology video "What is Multimodal RAG?"
(https://www.youtube.com/watch?v=anLahYrEFiQ), the IBM article
(https://www.ibm.com/think/topics/multimodal-rag) and the LangChain post
(https://www.langchain.com/blog/semi-structured-multi-modal-rag).

- **hybrid**: a multimodal LLM writes a description of every figure. Only text is embedded and
  searched. When a description is found, the original figure goes to the LLM with its
  description and the retrieved text.
- **full**: a multimodal embedding model embeds the text chunks and the figures themselves into
  one vector space, so a text question finds figures directly.
- **combined**: both figure searches run and their rankings are merged.

**What this repository builds from the article:** captions + original image (hybrid), image
embeddings (full), and hybrid retrieval over those two figure searches (combined). It does not
build captions only, keyword search (BM25), OCR of scanned pages, reranking or page screenshots
(ColPali).

### Versions and dates

- google-genai 3.6.1; default LLM `gemini-4-hydrogen`; embedding model `gemini-embedding-2`.
- First run with a real API key, on 2026-12-03: `mmrag check` passed. `ingest` embedded all 138
  chunks and 10 figures, then stopped after 7 of the 10 descriptions at the free tier's daily
  limit of 20 `gemini-4-hydrogen` requests (it finishes the rest when run again the next day).
- Measured ingest and compare times: not yet measured.

## How the approaches work

```mermaid
flowchart TD
    PDF[PDF] --> X[Extract: text per page, figures as PNG]
    X --> C[Text chunks]
    X --> F[Figures]
    C -->|embed text| T[(text vectors)]
    F -->|LLM describes each figure| D[Descriptions]
    D -->|embed text| H[(description vectors: hybrid)]
    F -->|embed image| I[(image vectors: full)]
    Q[Question] -->|embed once| QV[query vector]
    QV --> T
    QV --> H
    QV --> I
    T --> R[Retrieved chunks]
    H --> RF[Ranked figures]
    I --> RF
    R --> A[Multimodal LLM answers]
    RF --> A
```

Text chunks are searched the same way in every approach. The best 4 chunks and, separately, the
best 2 figures are sent to the LLM. Because the question is embedded once and the search is
local, every indexed approach ranks every figure on every question, so `ask` can show all of
them side by side at no extra cost.

### Known differences between hybrid and full

| # | Difference | Kind |
|---|---|---|
| 1 | A figure is found through its description's vector (hybrid) or its own vector (full). | The thing compared. |
| 2 | The description comes from an LLM with a fixed prompt. Another prompt, model or run gives other descriptions. | Inherent to hybrid. The prompt is fixed; descriptions used are saved in the report. |
| 3 | Descriptions copy text that is printed inside a figure, so hybrid can match those words. | Inherent to hybrid. Questions are tagged by evidence type and results split by it. |
| 4 | Descriptions are embedded with the document format `title: none \| text: ...`; figures are embedded as raw images. | Inherent (the format Google documents for text). |
| 5 | One query vector, formatted `task: question answering \| query: ...`, is used for all searches. Google documents this format for text targets only. | Same vector, unequal fit: documented for text targets (chunks, descriptions), not for images. The format is a setting so its effect can be measured. |
| 6 | At answer time hybrid and combined send each figure's description with the figure; full sends the figure only. | By definition. Retrieval results are not affected; answers are shown with this stated, and two ablations measure it. |
| 7 | A figure the LLM refuses to describe cannot be found by hybrid. | Inherent to hybrid. Listed in the report. |
| 8 | Chunks, text search, embedding model, LLM, result counts, answer prompt. | Identical. |

Because of difference 6, answers mix two effects: how the figure was found and whether its
description was sent. `compare` therefore also answers every figure question with two
**ablations**, which together with hybrid and full form a 2 x 2:

| | Figure sent alone | Figure sent with its description |
|---|---|---|
| Found by its description | ablation: hybrid's figures without descriptions | hybrid |
| Found by its image vector | full | ablation: full's figures with descriptions |

## Where to look

The code is grouped by RAG stage under `src/mmrag/`:

- `ingest/`: read PDFs (`pdfium_extractor.py`), split text (`chunking.py`), build the corpus
  (`corpus.py`), describe figures for hybrid (`figure_descriptions.py`: `DESCRIBE_PROMPT`,
  `describe_figure`), and index everything (`indexing.py`: `_index_text_chunks`,
  `_index_figure_images` for full, `_index_figure_descriptions` for hybrid).
- `retrieve/`: rank chunks and figures per approach (`retrieval.py`: `rank_figures`,
  `APPROACH_ROUTE`, `fuse_figure_rankings`) and merge rankings for combined (`fusion.py`).
- `generate/`: send the question, chunks and figures, with descriptions for hybrid
  (`answering.py`: `answer_context`, `build_answer_parts`).
- `evaluate/`: the question set and comparison runner (`evaluation.py`), metrics
  (`metrics.py`) and the report (`report.py`).
- `providers/`: the Gemini adapters (`gemini_embedder.py`, `gemini_llm.py`) and the registry
  (`__init__.py`); `stores/`: the NumPy vector store.
- `core/`: the interfaces you implement to plug in a model (`interfaces.py`), value types,
  errors, settings (`config.py`) and the workspace.
- `app/`: the Python entry point (`api.py`), the command line (`cli.py`), the text it prints and
  `mmrag check`.

## Before you start

- On the free tier Google may use what you send (your prompts, the PDF's text and its figures)
  to improve its products, and humans may read it. Use public documents only. In the European
  Economic Area, Switzerland and the United Kingdom the paid-service data terms apply instead
  (https://ai.google.dev/gemini-api/terms).
- The free tier is not offered in every country; see Troubleshooting.

## Quick start

1. Install uv (https://docs.astral.sh/uv/getting-started/installation/). In this folder,
   `uv sync` downloads Python 3.14 when needed and the locked packages (about 200 MB); any
   Python from 3.12 works too (`uv sync --python 3.12`). It runs on
   the platforms pypdfium2 publishes wheels for (https://pypi.org/project/pypdfium2/#files).
2. Get a key at https://aistudio.google.com/apikey.
3. Copy the settings file and set `GOOGLE_API_KEY` in it. mmrag reads `.env` from the folder you
   run it in.

   ```bash
   cp .env.example .env
   ```

   On Windows: `copy .env.example .env`.
4. Check the providers (4 requests):

   ```bash
   uv run mmrag check
   ```

5. Index the sample document (about 20 requests; stop and run it again at any time):

   ```bash
   uv run mmrag ingest data/sample/csb-us-ink-case-study.pdf
   ```

6. Ask the same question with each approach and compare the "Figure ranking" tables:

   ```bash
   uv run mmrag ask "What do the words on the warning tape around the bag emptying equipment say?" --approach full
   uv run mmrag ask "What do the words on the warning tape around the bag emptying equipment say?" --approach hybrid
   ```

7. Compare the approaches on the 15 labelled questions without any LLM call (1 embedding
   request):

   ```bash
   uv run mmrag compare --retrieval-only
   ```

8. Optional: compare with answers (up to 63 answers, cached as they arrive):

   ```bash
   uv run mmrag compare
   ```

## What it costs

Requests on the sample (E = embedding, L = LLM): `check` 3 E + 1 L; `ingest` (combined) 10 E +
10 L (hybrid 8 E + 10 L, full 9 E); `ask` 1 E + 1 L; `compare --retrieval-only` 1 E; `compare`
1 E + up to 63 L (fewer when two requests are identical).

- Limits apply per project; yours are at https://aistudio.google.com/rate-limit. Daily limits
  reset at midnight Pacific time.
- mmrag spaces its requests to `MMRAG_GEMINI_EMBEDDING_RPM` and `MMRAG_GEMINI_LLM_RPM` (default
  5 per minute each; set them to your limits in `.env`). At the default, an ingest of the sample
  spends at least about 2 minutes on each model, and a full compare at least about 12 minutes.
- Every command logs the calls it plans before making them. Every finished call is saved, so a
  command stopped by a rate limit or Ctrl-C continues where it stopped when you run it again.
  With about 20 requests per day per model, `compare` with answers takes several days.

## Reading the report

`compare` writes `report.md` and `report.json` to `.mmrag/reports/<date>/` and prints the rank of
the right figure for every question.

- **Figure retrieval**: per approach and for a free baseline, page adjacency (figures ordered by
  the best rank of any text chunk on their page). "Found first" and "found in top 2" are counts
  with a 95% Wilson interval; MRR is the mean reciprocal rank. The "random order" row shows what
  chance alone gives: with 10 figures and 2 sent, a random pick already contains the right figure
  20% of the time.
- **Ties** count against the route: a figure tied with others gets the worst of their ranks,
  marked `=`.
- **Paired: hybrid against full** counts on how many questions each ranked the right figure
  higher. The per-route intervals must not be compared as a test.
- **One mixed list** shows whether one list of all chunks and figures ranked by raw score would
  have kept the right figure. It is not a quality comparison: descriptions are text, like the
  chunks, while images are not.
- **Answers** are shown next to the reference answers, with the two ablations for figure
  questions. No winner is named and no correct answers are counted.
- The caution paragraph at the top says how much 15 questions about one document can carry: they
  are a worked example of how to measure, not evidence that one approach is better.

The query format is a setting. To measure it, run `compare --retrieval-only` once per
`MMRAG_GEMINI_QUERY_TASK` value (`question answering`, `search result`, `none`); this needs no
re-indexing and no LLM call. Published numbers use the default; choosing the best format per
approach after seeing these questions would be tuning on the test set and must be reported as
such.

## Use another model

**Change the LLM with settings only.** `MMRAG_LLM_MODEL` takes another Gemini model id (for
example `gemini-3.5-flash-lite`) or Gemma 4 (`gemma-4-31b-it`), which Google serves through the
same API and which accepts only `MMRAG_GEMINI_THINKING_LEVEL=minimal` or `high`. `ask` and
`compare` use the new LLM for answers at once; the descriptions stay those made at ingest. To have
the new LLM describe the figures too, run `mmrag ingest --rebuild` with your PDFs (descriptions
from other models stay cached). Not run with a key yet.

**Add a provider** with four edits, each like a Gemini file you can copy from:

1. An adapter module, for example `src/mmrag/providers/my_provider.py`, with a class like the one
   below (compare `src/mmrag/providers/gemini_embedder.py`).
2. A factory function that builds it from the settings (compare `src/mmrag/providers/gemini.py`).
3. A registry entry in `EMBEDDING_PROVIDERS` or `LLM_PROVIDERS` in
   `src/mmrag/providers/__init__.py`.
4. Its settings, such as a key and a model name, in `src/mmrag/core/config.py` and `.env.example`.

Then set `MMRAG_EMBEDDING_PROVIDER` (or `MMRAG_LLM_PROVIDER`) to the new name and run
`uv run mmrag check`. No other module changes; a test runs every command with providers chosen
by name. An embedder without `embed_images` gives the hybrid approach only, and the commands
default to it.

```python
from collections.abc import Sequence

from mmrag.core.schemas import ImageInput, Vector


class MyEmbedder:
    """Embeds with my provider (implements MultimodalEmbedder)."""

    @property
    def model_id(self) -> str:
        # A name that changes whenever the vectors would change.
        raise NotImplementedError

    def embed_documents(self, texts: Sequence[str]) -> list[Vector]:
        # One vector per text, in order.
        raise NotImplementedError

    def embed_queries(self, texts: Sequence[str]) -> list[Vector]:
        # One vector per question, in order.
        raise NotImplementedError

    def embed_images(self, images: Sequence[ImageInput]) -> list[Vector]:
        # One vector per image, in order; leave this out for a text-only embedder.
        raise NotImplementedError
```

## Build on it

The blueprint is meant to be extended. Every stage sits behind a small interface or in one
module, so you can swap a part without touching the rest, and the tests run without a key.

**Use it from Python.** `mmrag.app.api` builds the configured parts and gives you the same
functions the command line uses:

```python
from pathlib import Path

from mmrag.app.api import Limits, RetrievalRequest, ask, ingest, load_settings, open_services

services = open_services(load_settings())
ingest(services, [Path("data/sample/csb-us-ink-case-study.pdf")], "combined")
request = RetrievalRequest("combined", Limits(top_k_text=4, top_k_images=2))
result = ask(services, "What does the explosion pressure chart show?", request)
print(result.response.text)
for figure in result.retrieval.figures:
    print(figure.figure_id, figure.page)
```

To use your own parts without registering them, build `Services` yourself
(`mmrag.core.services`) from any objects that implement the Protocols in
`src/mmrag/core/interfaces.py`.

**Where each change goes:**

| You want to | Change |
|---|---|
| Use another embedding model or LLM | Add a provider (see "Use another model"). |
| Use a real vector database (Qdrant, pgvector, ...) | Implement `VectorStore` and pass it in `Services`. The NumPy store is meant for a few thousand vectors. |
| Read scanned pages or vector drawings | Implement `PdfExtractor` (for example with an OCR or layout library) and pass it in `Services`. |
| Change how text is split | `src/mmrag/ingest/chunking.py`. A changed `CHUNK_SIZE` or `CHUNK_OVERLAP` is detected and asks for `mmrag ingest --rebuild`; after any other change to the splitter, rebuild yourself. |
| Give the figure descriptions more context | `DESCRIBE_PROMPT` and `describe_figure` in `src/mmrag/ingest/figure_descriptions.py`. The LLM sees only the figure, which keeps hybrid and full comparable; in a real system, passing the page text around the figure usually gives better descriptions. A changed prompt is detected, and `ingest` asks for `mmrag ingest --rebuild`. |
| Add keyword search (BM25) or another route | Rank it in `retrieve` (`src/mmrag/retrieve/retrieval.py`) and merge it with `reciprocal_rank_fusion` (`src/mmrag/retrieve/fusion.py`). |
| Send fewer unrelated figures | `RetrievalRequest(..., min_figure_score=0.4)` or `mmrag ask --min-figure-score 0.4`. Scores depend on the embedding model: read them in the `ask` output before choosing one. |
| Add a reranker | Reorder `retrieval.chunks` and `retrieval.figures` before `build_answer_parts` in `src/mmrag/generate/answering.py`. |
| Test on your own documents | Write a question file in the format of `data/eval/questions.json`, ingest your PDFs and run `mmrag compare --questions YOUR_FILE`. |

**Contributing.** Read `AGENTS.md` first: it holds the rules every change follows. GitHub Actions
runs the four checks (lint, format, types, tests) on Python 3.12, 3.13 and 3.14 for every pull
request.

## Limits

- Figures drawn as vector graphics are not found; only embedded images are.
- Scanned pages have no text (there is no OCR); `ingest` says so.
- A label that only partly overlaps a figure is cut at the figure's edge.
- An image cut into thin strips is dropped strip by strip.
- The NumPy store is meant for a few thousand vectors.
- Run one `ingest` at a time.

## Troubleshooting

| Code | Errors | What to do |
|---|---|---|
| 0 | (none) | Done. |
| 1 | `MmragError` (any other) | Unexpected; report it. |
| 2 | `ConfigurationError` | Fix the setting the message names (often the API key). |
| 3 | `PdfError`, `QuestionFileError` | Fix the input file the message names. |
| 4 | `IndexNotBuiltError`, `IndexMismatchError`, `WorkspaceCorruptError` | Run the command the message gives (an ingest, or a rebuild). |
| 5 | `RateLimitError`, `ProviderUnavailableError` | Finished work is saved; run the same command again later. |
| 6 | `ProviderRequestError`, `ProviderResponseError`, `EmptyResponseError`, `ProviderError` (any other) | The provider refused the request or answered unusably; read the message. |
| 130 | Ctrl-C | Run the same command again to continue. |

- **400 `FAILED_PRECONDITION`, "free tier is not available in your country"**: enable billing
  on the project or use a project where the free tier is offered.
- **400 with an invalid API key**: check `GOOGLE_API_KEY` (or `GEMINI_API_KEY`) in `.env`.
- **403 `PERMISSION_DENIED`**: the project cannot use the Gemini API.
- **404 for a model**: it was renamed or retired; set `MMRAG_LLM_MODEL` to a current id from
  https://ai.google.dev/gemini-api/docs/models.
- **Rate limits**: set `MMRAG_GEMINI_EMBEDDING_RPM` and `MMRAG_GEMINI_LLM_RPM` to the limits
  shown on your rate-limit page.
- **Timeouts with thinking level `high` or `xhigh`**: raise `MMRAG_GEMINI_LLM_TIMEOUT_SECONDS`
  (default 300).
- **After upgrading pypdfium2 or Pillow**: figure bytes can change and `ingest` stops; a rebuild
  then repeats the description calls.
- `--rebuild` keeps the cached descriptions and answers.
- The SDK's own variables `GOOGLE_GEMINI_BASE_URL` and `GOOGLE_GENAI_HTTP_CLIENT` are not
  supported.

## Gemini specifics, as read on 2026-12-03

- Thinking levels are `minimal`, `low`, `medium`, `high` and `xhigh`. `gemini-4-hydrogen`
  defaults to `high`, adds `xhigh` and rejects `minimal` (Google's "What's new in Gemini 4
  Hydrogen" guide); `gemini-3.5-flash-lite` accepts `minimal`, `low`, `medium` and `high`
  (https://ai.google.dev/gemini-api/docs/models). Gemma 4 accepts only `minimal` and `high`
  (https://gemma.ai/deployment/gemini-api/).
- `gemini-embedding-2` takes at most 8,192 tokens per input and cuts longer input silently; it
  merges a plain list of inputs into one vector, so each input is sent as its own content;
  documents are sent as `title: none | text: ...` and questions as
  `task: question answering | query: ...` (https://ai.google.dev/gemini-api/docs/embeddings).
  mmrag sends at most 20 texts (24,000 characters) or 6 images per request.
- A request with inline images is limited to 20 MB in total
  (https://ai.google.dev/gemini-api/docs/image-understanding); mmrag stays under 14 MB of image
  bytes.
- Daily limits reset at midnight Pacific time (https://ai.google.dev/gemini-api/docs/rate-limits).
- The free-tier data terms are in https://ai.google.dev/gemini-api/terms.

### What only a real key can confirm

Checked with a real key on 2026-12-03:

1. Confirmed: `gemini-embedding-2` returns one unit-length vector of 3,072 values per input.
2. Confirmed: API version `v1` accepts what the SDK sends, including the thinking level.
3. Confirmed: six images in one embedding request are accepted.
4. The free tier allowed 20 `gemini-4-hydrogen` requests per day, so indexing the sample takes
   one day and `compare` with answers several. "High demand" answers (503) appeared often and
   seem to count against the daily limit, so the LLM is retried only once.
5. Confirmed: a daily-limit answer is HTTP 429 `RESOURCE_EXHAUSTED` and says when to retry.
6. Not yet confirmed: whether the 8,192-token limit applies per input or per request.
7. Confirmed: a 1,600 x 1,600 image cost about 1,120 input tokens, so images are capped, not
   cut into tiles.

## Running the checks

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy .
uv run pytest
```

## Sample document

`data/sample/csb-us-ink-case-study.pdf` is a public report by the U.S. Chemical Safety and Hazard
Investigation Board; `data/sample/SOURCE.md` says where it comes from and why it can be
redistributed.

## Licence

The code is under the MIT licence (`LICENSE`). The sample PDF is a work of the US government;
see `data/sample/SOURCE.md`.
