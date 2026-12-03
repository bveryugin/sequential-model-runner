# Contributing

Contributions are welcome. Please open an issue before starting significant
changes so the approach can be discussed first.

## Development setup

Requirements: Python 3.10+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/bveryugin/sequential-model-runner.git
cd sequential-model-runner
uv sync
```

Run the checks before submitting a pull request:

```bash
uv run pytest
uv lock --check
uv run python -m compileall -q src tests
```

The unit suite mocks HTTP, subprocesses, Hugging Face downloads, and time. It
must not require a GPU, network access, an installed backend binary, or a
running Ollama daemon.

## Pull requests

- Keep changes focused and preserve the existing public API unless the change
  requires an API update.
- Add or update tests for behavior changes.
- Update `README.md`, `AGENTS.md`, and `CHANGELOG.md` when user-facing behavior,
  contracts, or workflows change.

## Release process

Releases are published to [PyPI](https://pypi.org/project/sequential-model-runner/)
by the `Publish to PyPI` GitHub Actions workflow when a GitHub release is
published. Publishing uses PyPI trusted publishing (OIDC), so no API token is
stored in the repository.

One-time setup on PyPI:

1. Add a trusted publisher for the `sequential-model-runner` project with:
   - owner: `bveryugin`
   - repository: `sequential-model-runner`
   - workflow: `publish.yml`
   - environment: `pypi`
2. Create a `pypi` environment in the GitHub repository settings.

To cut a release:

1. Update `version` in `pyproject.toml` and `__version__` in
   `src/sequential_model_runner/__init__.py`.
2. Move the changelog entries from `Unreleased` into a dated version section in
   `CHANGELOG.md`.
3. Run the verification commands above, then build and validate locally:

   ```bash
   uv build
   uvx twine check dist/*
   ```

4. Commit, tag the version (`git tag v0.1.0`), and push the branch and tag.
5. Create a GitHub release for the tag. Publishing the release triggers the
   PyPI workflow.

Verify the result with:

```bash
uv run --no-project --with sequential-model-runner python -c \
  "import sequential_model_runner; print(sequential_model_runner.__version__)"
```
