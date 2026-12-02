# Engineering rules for this repository

These rules are mandatory for every person and every AI agent that writes code here. Read this file to the end before you write, change or commit anything. If a rule cannot be met, stop and say so; do not work around it.

Where a rule can be checked by a tool, it is checked by a tool (see "Enforcement"). Where it cannot, a human reviewer checks it.

## 1. Scope and authority (AI agents)

- Do exactly the task you were given. No drive-by refactors, renames, file moves, reformatting of untouched code or "while I was here" fixes. If you notice something else that is wrong, list it in your report; do not change it.
- When the task is ambiguous, or two readings lead to different code, ask before writing. State every assumption you made in your report.
- For any change touching more than one module or more than ~150 lines, write a short plan first (files to change, approach, tests) and wait for approval.
- Stop and ask a human before you:
  - add, remove or upgrade a dependency;
  - add or change a database migration, a table, a column or a stored data format;
  - change authentication, authorisation, token handling or anything that touches personal data;
  - change a public API contract: a path, a request or response field, a status code;
  - delete a file, or delete or rewrite more than 50 lines of working code.
- Never edit these without explicit permission in the task: `pyproject.toml` (dependencies, Ruff, mypy and pytest settings), `uv.lock`, `alembic.ini`, `alembic/env.py`, any migration that has already been applied anywhere, `.env.example`, this file.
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
3. **Separation of concerns.** Each in its own module:
   - routers (`app/routers/`): read the request, call a service, turn its result or its error into a response. No business rules and no database queries.
   - services (for example `app/auth_service.py`): the rules of the product. They raise their own exceptions and know nothing about HTTP.
   - models and database (`app/models.py`, `app/database.py`): tables and sessions.
   - outside services (for example `app/google_identity.py`): one module per provider, behind an interface the service depends on.
   - schemas (`app/schemas.py`): the shapes that cross the API boundary.
4. **SOLID.**
   - Single responsibility: one reason to change.
   - Open/closed: prefer adding code over editing working code, unless that makes the design less simple (KISS wins).
   - Liskov substitution: an implementation replaces its interface without the caller noticing.
   - Interface segregation: small, focused interfaces.
   - Dependency inversion: services depend on interfaces (a `Protocol`); the provider client, the clock and the session are passed in, as `Clock` and `GoogleIdentityVerifier` already are.
5. **One source of truth, rule of three.** A business rule, format, constant or request shape that must stay identical lives in one place from the start. Code that merely looks alike may be duplicated once; extract it when the same knowledge appears a third time. A wrong abstraction costs more than a duplicate.
6. **Design patterns.** When a problem matches an established pattern (repository, adapter, strategy, factory, unit of work), use it and its usual name. Do not invent one, and do not add one the problem does not call for.

## 4. Python and typing

- mypy runs in `strict` mode over `app` and `tests`. Every function is fully annotated.
- No `Any`. Use `object` or a precise type and narrow it.
- No `# type: ignore` and no `cast` to silence the checker. `# type: ignore[code]` only with a comment saying why.
- Data from outside the service (request bodies, provider responses, environment variables) is untrusted. Validate it with a Pydantic model or settings class at the boundary; the rest of the code receives typed, validated values only.
- Model states that cannot coexist as separate types or a `Literal`, not a set of booleans.
- No mutable default arguments, no module-level mutable state, no wildcard imports.

## 5. Errors

- No bare `except`, no `except Exception` that hides the cause, no `except` that only logs and continues as if nothing happened.
- A service raises a named exception for each failure the caller can act on (as `InvalidRefreshTokenError` does). The router maps it to a status code. Unexpected errors are not caught; they surface as a 500 and are logged.
- Keep the cause when re-raising: `raise NewError(...) from error`.
- Every call to an outside service has a timeout and a defined behaviour when the service is down.

## 6. Logging

- Use the standard `logging` module with a module-level `logger = logging.getLogger(__name__)`. No `print`.
- A log line is an event name plus structured fields, not a sentence built by joining strings: `logger.warning("google_token_rejected", extra={"reason": ...})`. Use the same field names everywhere for the same thing.
- Use levels with one meaning each: `error` (something failed and a user or the data is affected), `warning` (unexpected but handled), `info` (a business event worth knowing), `debug` (developer detail, off in production).
- Log an error once, at the place that handles it.
- Never log tokens, passwords, secrets, full request or response bodies, or personal data beyond an internal identifier.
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

- Secrets come from the environment through `app/config.py`. No secret, key or token is ever written in code, a test fixture that could be real, a log or a commit.
- Never commit `.env` or a service account file. `.env.example` holds names and placeholders only.
- Every route that returns or changes user data requires an authenticated user, taken from `get_current_user`. A route is public only when the task says so.
- A user can read and change only their own data. Check ownership in the service, not only in the client.
- Never build SQL from strings. Use SQLAlchemy expressions and bound parameters.
- Validate and bound every input: lengths, ranges, list sizes, upload sizes.
- Do not weaken token lifetimes, rotation, hashing or reuse detection without explicit approval.

## 9. Database and migrations

- Schema changes go through Alembic, one migration per change, with a working `downgrade`.
- Never edit a migration that has been applied to any shared database. Add a new one.
- Rehearse a migration (upgrade, downgrade, upgrade) on a local database before it is committed.
- A migration that drops or rewrites data needs explicit approval and a stated way back.
- Queries select the columns and rows they need. No query inside a loop when one query can do the work.
- A unit of work commits or rolls back as a whole; a request never leaves a half-written state.

## 10. API design

- Paths are nouns in lower case with hyphens; the method says the action.
- Every route declares its response model and the error responses it can return.
- Status codes mean what they say: 400 for a bad request, 401 for no valid identity, 403 for a valid identity without permission, 404 for something that is not there, 409 for a conflict, 422 for validation, 503 when a provider is down.
- A response returns only the fields its caller uses today. Do not return a field because the model has it, because it might be useful later, or to save a future change: every extra field is data exposed, a contract to keep and a cost to maintain. Add a field when a screen needs it, in the same change that uses it.
- The same holds for a request: accept only the fields the route acts on.
- Error bodies have one shape (`ErrorResponse`) and a message safe to show.
- A contract the mobile app already uses is not changed in place. Add a field or a new route, and remove the old one only after the app no longer needs it.

## 11. File size and complexity

- No file is longer than 1000 lines. There is no exception in this repository.
- Split by responsibility well before the limit.
- A function stays short enough to read without scrolling: aim for at most 4 parameters (pass an object beyond that), nesting no deeper than 3, and one job.

## 12. Naming

- A name says what the thing does or holds, in full words: `issue_session`, not `handle`; `is_revoked`, not `flag`; `refresh_tokens_by_family`, not `d2`.
- Functions are verbs, values are nouns, booleans read as a question (`is_`, `has_`, `can_`, `should_`).
- No abbreviations except ones every reader knows (`id`, `url`, `api`, `db`). No single-letter names outside a short loop or a maths expression.
- A name that needs a comment to explain it is the wrong name.

## 13. Comments

- Comment only what the code cannot say: why a decision was made, an external constraint, a non-obvious trap.
- A docstring on a route describes what a caller needs to know; it appears in the API documentation.
- No line-by-line narration, banner comments, section dividers, commented-out code, authorship notes or change history.

## 14. Testing

- Every change ships with tests that fail without it. New logic gets unit tests; a new route gets tests through the HTTP client; a bug fix starts with a test that reproduces the bug.
- Test behaviour through the public interface: the route or the service method, not private helpers.
- Fake only at the boundaries (the provider, the clock, the network). Never mock the module under test. The fakes in `tests/conftest.py` are the pattern to follow.
- Each test covers one behaviour, is independent of order, and uses no real network, real clock or unseeded randomness.
- Cover the unhappy paths: invalid input, missing or expired token, a provider that is down, a user acting on another user's data.
- Never delete, skip, weaken or mock away a test to make a run pass.

## 15. Dependencies

- A new dependency needs human approval and a one-line reason: what it does that a few lines of our own code cannot.
- Check before proposing: actively maintained, licence compatible, known vulnerabilities.
- Add it with `uv add` so `pyproject.toml` and `uv.lock` change together.
- Wrap third-party clients behind our own interface so they can be replaced.

## 16. Before every commit and every push

Run all of these and commit only when every one passes:

1. `uv run ruff check .`
2. `uv run ruff format --check .`
3. `uv run mypy app tests`
4. `uv run pytest`

Further rules:

- Never bypass a check (`--no-verify`, `# noqa` without a reason, a rule switched off, a threshold lowered). If a check is wrong, fix it in its own commit and say why.
- One logical change per commit, small enough to review in one sitting (aim under ~400 changed lines).
- Never force-push a shared branch. An AI agent never merges; a human reviews and merges every change.

### Commit messages

A commit message is written by a professional for the colleague who will read the history a year from now.

- The first line is a short summary in the imperative mood, at most 72 characters, with no full stop: "Add Apple sign-in to the auth API", not "added stuff" or "Updates".
- After a blank line, the body says what changed and why, in plain sentences. Leave it out only when the summary says everything.
- Write the way an engineer on the team writes: specific, calm and factual. No marketing words, no emoji, no exclamation marks, no list of every file touched.
- Never mention Claude, Claude Code or any other AI tool, model or assistant, in the summary, the body or a trailer. No "Generated with", "Co-authored-by" or similar line for a tool. The author of a commit is the person who commits it.

## 17. Report at the end of every task (AI agents)

End every task with:

1. What changed and why, file by file in one line each.
2. The commands you ran and their result (lint, format, types, tests).
3. Assumptions you made and anything you are unsure about.
4. Problems you noticed but did not touch because they were out of scope.

## Enforcement

What a tool checks today:

- Ruff, with the rule sets in `pyproject.toml`: errors and pyflakes (`E`, `F`), import order (`I`), bugbear (`B`), modern syntax (`UP`), security (`S`), simplification (`SIM`) and Ruff's own rules (`RUF`). Line length is 100.
- `ruff format` for formatting.
- mypy in strict mode with the Pydantic plugin.
- pytest.

What no tool checks yet, so a reviewer must:

- There is no pre-commit hook and no pipeline. The four checks above run only when someone runs them.
- The file length limit, the complexity and parameter limits, the ban on `print` and `breakpoint()`, and test coverage have no rule behind them.

The first task that sets up a pipeline should run the four checks on every push and add these rules, so this section can move its second list into its first.

## Commands

```bash
uv sync                                                # install dependencies
uv run uvicorn app.main:create_app --factory --reload  # run the API locally
uv run alembic upgrade head                            # apply migrations
uv run ruff check .                                    # lint
uv run ruff format .                                   # format
uv run ruff format --check .                           # fail when a file is not formatted
uv run mypy app tests                                  # types, strict
uv run pytest                                          # tests
```

## Stack

- Python 3.11, FastAPI, Pydantic settings, SQLAlchemy 2 with psycopg 3, Alembic, PyJWT, google-auth. Dependencies are managed with uv.
- Configuration is read from the environment by `app/config.py`; `.env.example` lists every variable.
- Tests run against an in-memory SQLite database with fakes for Google and the clock, so they need no network and no real database.
- This service is separate from the Volafolio backend and shares nothing with it.
