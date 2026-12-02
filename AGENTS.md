# AGENTS.md

## Repository layout

- Package source lives in `src/dnnlpy/`. Keep tests in the corresponding area of `tests/` and Sphinx documentation in `docs/`.
- Keep public APIs and CLI behavior compatible unless the task calls for a change. The local Python pin is in `.python-version`. Use `pyproject.toml` and the CI matrix to check compatibility before using newer Python features.

## Python environment

- Run commands from this repository root. Reuse the existing `.venv` if it has the required tools. If it is missing or needs dependencies, run `uv sync --locked --all-extras` to create or update it from `uv.lock`.
- Use `uv run --no-sync` once the environment is ready so routine checks preserve the installed extras. Update `uv.lock` when the task changes dependencies.

## Formatting and checks

- Format changed Python files with `uv run --no-sync ruff format <paths>` and lint them with `uv run --no-sync ruff check <paths>`. Use the repository's `ruff.toml`.
- Run `uv run --no-sync pytest <test-paths>` for the affected code. For broad changes, run `uv run --no-sync pytest tests/`. For changed docstring examples, run `uv run --no-sync pytest --doctest-modules src/`.
- Run `uv run --no-sync ty check .` for changes that affect typing. For documentation or public API changes, run `uv run --no-sync sphinx-build -b html docs _site/`.
- If you need to read a PDF, use `pdftotext`.
