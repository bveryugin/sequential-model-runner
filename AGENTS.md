# AGENTS.md

Guidance for AI coding agents working in this repository.

## Project overview

`sequential-model-runner` is a Python library for running multiple LLM models sequentially on machines with limited GPU memory. Its intended lifecycle is:

1. `load_model()` — start a model backend and load a model.
2. `chat()` — run one or more requests against the loaded model.
3. `unload_model()` — stop or unload the model and release its resources before loading another.

Inference is handled by an external backend:

- **llama.cpp** — launches `llama-server`.
- **vLLM** — launches its OpenAI-compatible API server.
- **Ollama** — connects to an external Ollama daemon.

Models can be loaded from local paths or resolved from Hugging Face. Hugging Face configurations can include a separate `mmproj` file for multimodal models.

## Environment and tooling

- Python: `>=3.10,<4.0` (development environment uses Python 3.12).
- Packaging: uv, using the `uv_build` backend.
- Source layout: `src/`.
- Runtime dependencies: `requests`, `huggingface-hub`.
- Test framework: `pytest`.
- External runtime requirements: `llama-server`, a Python environment with `vllm`, or a running Ollama daemon.

CI runs on GitHub Actions for Python 3.10–3.15 (`.github/workflows/ci.yml`)
and validates the built distribution. Releases are published to PyPI by
`.github/workflows/publish.yml` through trusted publishing when a GitHub release
is published; see `CONTRIBUTING.md`. There is currently no configured
linter/formatter/type checker. Do not assume tools beyond those documented here
are available. In particular, do not introduce `ruff` or `mypy` commands without
first adding and configuring those tools.

## Working rules

1. **Explore before editing.** For non-trivial changes, use the available CodeGraph MCP tools to inspect relevant symbols, callers, dependencies, and affected modules. Prefer graph-based exploration over maintaining manual file inventories.
2. **Trace the impact.** Before changing a public API, configuration field, data model, prompt, or pipeline stage, inspect its callers and tests. Consider both model-loading and inference-time behavior when changing shared components.
3. **Verify behavior in the implementation.** This document describes contracts, not a substitute for source code. When behavior or defaults are unclear, inspect the implementation and relevant tests. Treat the source code as authoritative.
4. **Keep changes focused.** Preserve established interfaces and processing behavior unless the task explicitly requires changing them. Avoid unrelated refactoring.
5. **Keep this document durable.** Document project-wide rules, invariants, workflows, and commands—not exhaustive file inventories or details that can be discovered from the code. Update this file when established development practices or important contracts change.

## Important architecture and contracts

### Public API

The package exports these symbols from `sequential_model_runner`:

- `SequentialModelRunner`
- `ModelConfig`
- `Backend`
- `Source`

Keep `__all__` in `src/sequential_model_runner/__init__.py` synchronized with the public API.

### `SequentialModelRunner`

The runner is a process-wide singleton. Its context-manager interface must unload the model on exit.

Lifecycle behavior:

- `load_model()` raises `ModelAlreadyLoadedError` when a model is already loaded.
- `chat()` raises `NoModelLoadedError` when no model is loaded.
- `load_model()` raises `InvalidConfigError` for an unsupported backend.
- `restart()` unloads and reloads the current configuration. It raises `NoModelLoadedError` if no model is loaded.
- `health()` checks the backend health endpoint.
- `is_alive()` also accounts for the child process state when the backend owns a process.

Use `restart()` as the recovery path after a backend process crashes during a request.

For Hugging Face configurations, the runner resolves and downloads the model before starting the backend. It must also resolve `mmproj` when configured.

Adding a backend requires updating both the backend implementation and the runner's backend dispatch.

### Backends

Every backend implements `BackendBase`:

- `start(config)`
- `stop()`
- `health() -> bool`
- `chat(messages, **kwargs) -> str`

The base class provides `is_alive()` using the health probe by default. Backends that own a child process override it to account for process state.

Backend-specific behavior to preserve:

- **Llama.cpp:** launches `llama-server` and communicates through `/v1/chat/completions`. Startup can take up to 300 seconds. A child process that exits before becoming healthy must raise `BackendStartError`, rather than waiting for the full timeout. `log_file` configures `--log-file`; `extra_args` is appended to the server command. The log file is the designated location for backend crash details.
- **vLLM:** launches `python -m vllm.entrypoints.openai.api_server` using `config.repo_id` as the model identifier. It communicates through `/v1/chat/completions` and allows up to 180 seconds for startup.
- **Ollama:** connects to an external daemon (default `127.0.0.1:11434`). Startup checks daemon health, pulls the model if necessary, and warm-loads it. Stopping unloads the model using `keep_alive: 0`. Its `chat()` accepts an explicit `model=` argument, which the runner passes through.

Do not assume all backends share the same process-management or model-loading behavior.

### Configuration

`ModelConfig` is a dataclass containing optional fields used by different backends:

- **Local models:** `model_path`, `mmproj_path`
- **Hugging Face:** `repo_id`, `filename`, `mmproj_filename`, `revision`, `token`
- **vLLM:** `dtype`, `tensor_parallel_size`
- **Ollama:** `ollama_model`
- **llama.cpp runtime:** `n_gpu_layers`, `ctx_size`, `threads`, `enable_reasoning`, `repeat_penalty`, `presence_penalty`, `frequency_penalty`, `log_file`
- **Additional arguments:** `extra_args`

Only fields relevant to the selected backend are required. Do not impose validation or requirements on fields that a backend does not use without an explicit design reason.

### Utilities

- `utils/hf.py` wraps `huggingface_hub.hf_hub_download`.
- `utils/network.py` provides thin `requests` wrappers:
  - `get(url, timeout=5)`
  - `post(url, json=None, timeout=60)`

  Override the default POST timeout for long-running operations where necessary. Existing Ollama operations use longer timeouts, including 7200, 3600, and 600 seconds.
- `utils/process.py` manages external processes:
  - `start_process()` uses a process group on POSIX so the entire group can be terminated. A child that exits during the startup window is treated as a launch failure.
  - `stop_process()` sends SIGTERM, polls for termination, escalates to SIGKILL, and raises `TimeoutError` if the process still cannot be stopped.
  - An already-terminated process group (`ProcessLookupError`) is a successful cleanup.

Process cleanup is important: orphaned backend processes can interfere with loading the next model. Preserve the existing termination and escalation behavior unless the task explicitly changes it.

## Development workflow

### Setup

```bash
uv sync
```

### Verification

Run the unit tests first:

```bash
uv run pytest
```

The unit suite mocks external I/O and does not require network access, GPU resources, or installed backend binaries.

Run the additional repository checks:

```bash
# Validate the lock file is consistent with pyproject.toml
uv lock --check

# Compile package and test sources
uv run python -m compileall -q src tests

# Check package imports and public API
uv run python -c "import sequential_model_runner; from sequential_model_runner import SequentialModelRunner, ModelConfig, Backend, Source; print('import OK')"
```

After changing Python code, run the tests, compilation check, and import check. Run `uv lock --check` when changing project metadata or dependencies.

### Packaging

The distribution version is declared in `pyproject.toml`. `__version__` in
`src/sequential_model_runner/__init__.py` reads the installed package metadata,
with a source-checkout fallback; keep that fallback in sync when bumping the
version. Before a release, build and validate the distribution:

```bash
uv build
uvx twine check dist/*
```

## Testing rules

Tests live in `tests/`, mirror the `src/` layout, and use `pytest` with `unittest.mock`.

**Never make unit tests depend on real I/O.** Mock external interactions at their boundaries:

| Dependency | Testing approach |
|---|---|
| HTTP | Patch `requests.get` / `requests.post` where used, or patch the imported names at their point of use (for example, `sequential_model_runner.backends.ollama.post`). |
| Subprocesses | Patch `start_process` / `stop_process` in backend tests. In process utility tests, patch `subprocess.Popen` and use a fake process with configurable `wait()` / `poll()` behavior. |
| Hugging Face | Patch `sequential_model_runner.runner.hf_download` or `huggingface_hub.hf_hub_download` where it is used. |
| Time and waits | Mock `time.sleep` and `time.monotonic` with a fake clock. Tests must not actually wait for backend startup or shutdown timeouts. |
| Singleton state | Rely on the fixture in `tests/conftest.py`, which resets `SequentialModelRunner._instance` before and after each test. |

When adding tests:

- Patch dependencies at the point where the code under test looks them up.
- Test success and failure paths, including cleanup after errors.
- Use shared fixtures in `tests/conftest.py` when multiple tests need the same setup.
- Never require a real backend daemon, binary, model download, or network connection.

## Common tasks

### Add a backend

1. Implement `FooBackend(BackendBase)` in `src/sequential_model_runner/backends/foo.py`.
2. Add the corresponding value to the `Backend` enum in `config.py`.
3. Add backend construction to the dispatch in `SequentialModelRunner.load_model()` in `runner.py`.
4. Add backend-specific defaults to `constants.py`, if needed.
5. Add any necessary optional fields to `ModelConfig`.
6. Add `tests/backends/test_foo.py`. Mock all external I/O and cover lifecycle, health, and chat behavior.
7. Run the verification commands above.

Preserve the common backend interface while accounting for backend-specific lifecycle behavior.

### Add an exception

Subclass `ModelRunnerError` in `exceptions.py`. No separate registration is required.

### Add a unit test

1. Add the test under `tests/`, following the source layout.
2. Mock HTTP, subprocess, Hugging Face, and time-dependent operations as appropriate.
3. Add shared fixtures to `tests/conftest.py` when useful.
4. Run `uv run pytest`.

## Code conventions

- Use type annotations.
- Use logging rather than ad hoc diagnostic output.
- Handle exceptions where needed; do not silently suppress failures.
- Preserve existing naming, formatting, and error-handling conventions.
- Prefer small, focused changes over unrelated refactoring.