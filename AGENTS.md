# Engineering rules for this repository

These rules are mandatory for every person and every AI agent that writes code here. Read this file to the end before you write, change or commit anything. If a rule cannot be met, stop and say so; do not work around it.

Where a rule can be checked by a tool, it should be checked by a tool. The tools that exist are listed under "Enforcement"; a human reviewer checks every other rule.

## 1. Scope and authority (AI agents)

- Do exactly the task you were given. No drive-by refactors, renames, file moves, reformatting of untouched code or "while I was here" fixes. If you notice something else that is wrong, list it in your report; do not change it.
- When the task is ambiguous, or two readings lead to different code, ask before writing. State every assumption you made in your report.
- For any change touching more than one module or more than ~150 lines, write a short plan first (files to change, approach, tests) and wait for approval.
- Stop and ask a human before you:
  - add, remove or upgrade a dependency;
  - change a stored data format, or anything that makes data already stored unreadable;
  - change anything that handles secrets, credentials or personal data;
  - change a public interface: a function signature, a command, or an input or output shape that other code or a user depends on;
  - delete a file, or delete or rewrite more than 50 lines of working code.
- Never edit these without explicit permission in the task: `pyproject.toml`, `uv.lock`, `.python-version`, `.gitignore`, this file.
- Never read, print or copy the contents of `.env`.
- Never invent an API, package, function, setting or environment variable. Before using one, confirm it exists: in the installed package, in the official documentation for the version in `uv.lock`, or in this codebase.
- Never leave placeholder work: no `TODO`, stub implementations, hard-coded fake data, simulated success or "implement later" in committed code. If you cannot finish, say what is missing.
- Never claim a check passed unless you ran it in this session and saw it pass.

## 2. Before you start any task

1. Read the code you are about to change and the code that calls it.
2. Find how the same thing is already done in this codebase and follow that, unless the task is to change it.
3. Check the current official documentation for the library version in `uv.lock`. Do not rely on memory.
4. Decide which layer and module the change belongs to before writing it.
5. Write or update the tests together with the code, not afterwards.

## 3. Design principles

Each is required. When two pull apart, the earlier one wins.

1. **KISS.** The simplest design that solves the problem in front of you. Clever code is a defect.
2. **YAGNI.** Build what the current task needs. No options, layers, parameters or abstractions for a future nobody asked for.
3. **Separation of concerns.** Each of these goes in its own module:
   - entry points (`src/mmrag/app/cli.py`, `src/mmrag/app/api.py` and `__main__.py`): read the input, call the core logic, turn its result or its error into output. No product rules.
   - core logic: the rules of the product. It raises its own exceptions and knows nothing about how it was called.
   - outside services (for example a model provider or a data store): one module per provider, behind an interface the core logic depends on.
   - schemas: the shapes that cross a boundary.

   Layout, all under `src/mmrag/`, one folder per stage of the RAG pipeline:
   - `app/`: `cli.py` (command line entry point: the only place that prints), `api.py` (Python entry point and composition root: the only place that builds real providers, in `open_services`), `formatting.py` (text the command line prints), `provider_check.py`. `__main__.py` runs the command line.
   - `core/`: `schemas.py` (value types), `interfaces.py` (Protocols only), `errors.py`, `config.py` (settings; the only reader of the environment), `hashing.py`, `services.py` (the `Services` bundle), `workspace.py` (the JSON files and figures under `.mmrag/`, and `write_atomically`).
   - `ingest/`: `pdfium_extractor.py` (the only module that imports pypdfium2 and Pillow), `chunking.py`, `corpus.py`, `figure_descriptions.py`, `indexing.py`.
   - `retrieve/`: `retrieval.py`, `fusion.py`.
   - `generate/`: `answering.py`.
   - `evaluate/`: `evaluation.py`, `metrics.py`, `report.py`.
   - outside services: `providers/` (the only package that imports google-genai and httpx2) and `stores/numpy_store.py` (reads and writes `index.npz` only, through `write_atomically`).

   Tests mirror this layout under `tests/`; shared test helpers sit at the top of `tests/`.
4. **SOLID.**
   - Single responsibility: one reason to change.
   - Open/closed: prefer adding code over editing working code, unless that makes the design less simple (KISS wins).
   - Liskov substitution: an implementation replaces its interface without the caller noticing.
   - Interface segregation: small, focused interfaces.
   - Dependency inversion: core logic depends on interfaces (a `Protocol`); the provider client, the clock and any other outside resource are passed in.
5. **One source of truth, rule of three.** A business rule, format, constant or request shape that must stay identical lives in one place from the start. Code that merely looks alike may be duplicated once; extract it when the same knowledge appears a third time. A wrong abstraction costs more than a duplicate.
6. **Design patterns.** When a problem matches an established pattern (repository, adapter, strategy, factory, unit of work), use it and its usual name. Do not invent one, and do not add one the problem does not call for.

## 4. Python and typing

- The code supports Python 3.12 and newer (`requires-python` in `pyproject.toml`); `.python-version` picks 3.14 for development. Do not rely on 3.14-only behaviour such as lazily evaluated annotations: a class that names itself in an annotation uses `Self`, or quotes the name where `Self` does not fit.
- Write code that passes mypy in `strict` mode. Every function is fully annotated.
- No `Any`. Use `object` or a precise type and narrow it.
- No `# type: ignore` and no `cast` to silence the checker. `# type: ignore[code]` only with a comment saying why.
- Data from outside the program (files, provider responses, user input, environment variables) is untrusted. Validate it at the boundary; the rest of the code receives typed, validated values only.
- Model states that cannot coexist as separate types or a `Literal`, not a set of booleans.
- No mutable default arguments, no module-level mutable state, no wildcard imports.

## 5. Errors

- No bare `except`, no `except Exception` that hides the cause, no `except` that only logs and continues as if nothing happened.
- Core logic raises a named exception for each failure the caller can act on. The entry point turns it into what the user sees. Unexpected errors are not caught; they surface and are logged.
- Keep the cause when re-raising: `raise NewError(...) from error`.
- Every call to an outside service has a timeout and a defined behaviour when the service is down.

## 6. Logging

- Use the standard `logging` module with a module-level `logger = logging.getLogger(__name__)`. No `print` outside an entry point that writes its result to the terminal.
- A log line is an event name plus structured fields, not a sentence built by joining strings: `logger.warning("provider_request_failed", extra={"reason": ...})`. Use the same field names everywhere for the same thing.
- Use levels with one meaning each: `error` (something failed and a user or the data is affected), `warning` (unexpected but handled), `info` (a business event worth knowing), `debug` (developer detail, off in production).
- Log an error once, at the place that handles it.
- Never log keys, tokens, passwords, secrets, full request or response bodies, or personal data beyond an internal identifier.
- A log added to chase a bug is removed before the commit, unless it is worth keeping, in which case it follows every rule above.

## 7. Debugging

- Reproduce the problem before changing anything. If it cannot be reproduced, say so and say what was tried; do not ship a guess.
- Find the cause, not the place where the symptom shows. State the cause in one sentence before writing the fix.
- Write a failing test that reproduces the bug, then fix the code until it passes.
- Change one thing at a time and check the result.
- Never hide a bug to make it go away: no swallowed exception, no retry or sleep added to mask a race, no default value that covers missing data, no check loosened until the error stops.
- Before the commit, remove everything that was only there for the investigation: `breakpoint()`, `print`, temporary logs, hard-coded values, commented-out code, skipped or focused tests.
- The commit message of a bug fix says what the cause was, not only what was changed.

## 8. Security and privacy

- Secrets come from the environment and are read in one module. No secret, key or token is ever written in code, a test fixture that could be real, a log or a commit.
- Never commit `.env` or a credentials file. `.env` is listed in `.gitignore`; keep it there.
- When the code first reads an environment variable, add a `.env.example` holding names and placeholders only, and keep it in step with the code.
- Validate and bound every input: lengths, ranges, list sizes, file sizes.

## 9. File size and complexity

- No file is longer than 1000 lines. There is no exception in this repository. No Python file under `src/` or `tests/` is longer than 1000 lines; a test enforces it.
- Split by responsibility well before the limit.
- A function stays short enough to read without scrolling: aim for at most 4 parameters (pass an object beyond that), nesting no deeper than 3, and one job.

## 10. Naming

- A name says what the thing does or holds, in full words: `load_document`, not `handle`; `is_indexed`, not `flag`; `chunks_by_document`, not `d2`.
- Functions are verbs, values are nouns, booleans read as a question (`is_`, `has_`, `can_`, `should_`).
- No abbreviations except ones every reader knows (`id`, `url`, `api`, `db`). No single-letter names outside a short loop or a maths expression.
- A name that needs a comment to explain it is the wrong name.

## 11. Comments

- Comment only what the code cannot say: why a decision was made, an external constraint, a non-obvious trap.
- A docstring on a public function describes what a caller needs to know.
- No line-by-line narration, banner comments, section dividers, commented-out code, authorship notes or change history.

## 12. Testing

- Every change ships with tests that fail without it. New logic gets unit tests; a bug fix starts with a test that reproduces the bug.
- Test behaviour through the public interface, not private helpers.
- Fake only at the boundaries (the provider, the clock, the network). Never mock the module under test.
- Each test covers one behaviour, is independent of order, and uses no real network, real clock or unseeded randomness.
- Cover the unhappy paths: invalid input, missing data, a provider that is down.
- Never delete, skip, weaken or mock away a test to make a run pass.

## 13. Dependencies

- A new dependency needs human approval and a one-line reason: what it does that a few lines of our own code cannot.
- Check before proposing: actively maintained, licence compatible, known vulnerabilities.
- Add it with `uv add` so `pyproject.toml` and `uv.lock` change together.
- Wrap third-party clients behind our own interface so they can be replaced.

## 14. Before every commit and every push

Run all of these and commit only when every one passes:

1. `uv run ruff check .`
2. `uv run ruff format --check .`
3. `uv run mypy .`
4. `uv run pytest`

Further rules:

- Never bypass a check (`--no-verify`, `# noqa` without a reason, a rule switched off, a threshold lowered). If a check is wrong, fix it in its own commit and say why.
- One logical change per commit, small enough to review in one sitting (aim under ~400 changed lines).
- Never force-push a shared branch. An AI agent never merges; a human reviews and merges every change.

### Commit messages

A commit message is written by a professional for the colleague who will read the history a year from now.

- The first line is a short summary in the imperative mood, at most 72 characters, with no full stop: "Add a timeout to the provider client", not "added stuff" or "Updates".
- After a blank line, the body says what changed and why, in plain sentences. Leave it out only when the summary says everything.
- Write the way an engineer on the team writes: specific, calm and factual. No marketing words, no emoji, no exclamation marks, no list of every file touched.
- Never mention Claude, Claude Code or any other AI tool, model or assistant, in the summary, the body or a trailer. No "Generated with", "Co-authored-by" or similar line for a tool. The author of a commit is the person who commits it.

## 15. Report at the end of every task (AI agents)

End every task with:

1. What changed and why, file by file in one line each.
2. The commands you ran and their result (lint, format, types, tests).
3. Assumptions you made and anything you are unsure about.
4. Problems you noticed but did not touch because they were out of scope.

## Enforcement

Checked by tools on every run of the four commands in section 14:

- Ruff rule sets E, F, I, B, UP, S, SIM, RUF, T10 (no `breakpoint()`), T20 (no `print` outside `src/mmrag/app/cli.py`) and PLR0913 (at most 4 parameters, tests included); `ruff format`.
- mypy in strict mode with the pydantic plugin.
- pytest with warnings as errors, a network guard that fails any socket connection in a test, and a test of the 1000-line limit.

GitHub Actions runs the four commands on Python 3.12, 3.13 and 3.14 for every pull request and every push to `main` (`.github/workflows/checks.yml`).

Still checked by a reviewer: nesting depth, naming, comments, logging style and test quality.

## Commands

```bash
uv sync                  # create the virtual environment and install dependencies
uv run mmrag --help      # list the commands
uv run mmrag check       # check the configured providers (4 API requests)
uv run mmrag ingest data/sample/csb-us-ink-case-study.pdf   # index the sample
uv run mmrag ask "QUESTION"                                # answer one question
uv run mmrag compare --retrieval-only                       # compare without LLM calls
uv run ruff check . && uv run ruff format --check . && uv run mypy . && uv run pytest   # the four checks
```

## Stack

- Python 3.12 or newer (3.14 for development); dependencies are managed with uv and packaged with uv_build as `mmrag`.
- google-genai (Gemini), pypdfium2, NumPy, Pillow, langchain-text-splitters (chunking only), pydantic and pydantic-settings.
- Development tools: Ruff, mypy, pytest.
