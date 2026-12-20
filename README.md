# sequential-model-runner

[![PyPI](https://img.shields.io/pypi/v/sequential-model-runner.svg)](https://pypi.org/project/sequential-model-runner/)
[![Python versions](https://img.shields.io/pypi/pyversions/sequential-model-runner.svg)](https://pypi.org/project/sequential-model-runner/)
[![CI](https://github.com/bveryugin/sequential-model-runner/actions/workflows/ci.yml/badge.svg)](https://github.com/bveryugin/sequential-model-runner/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://github.com/bveryugin/sequential-model-runner/blob/main/LICENSE)

Run several LLM backends **one at a time** from a single Python process, even on a machine where only one model fits in GPU memory.

`sequential-model-runner` wraps three inference backends behind one small API:

| Backend | How it runs | Default endpoint |
|---|---|---|
| **llama.cpp** | Launches `llama-server` as a child process | `http://127.0.0.1:8080` |
| **vLLM** | Launches `python -m vllm.entrypoints.openai.api_server` | `http://127.0.0.1:8080` |
| **Ollama** | Talks to an already-running Ollama daemon | `http://127.0.0.1:11434` |

You load a model, chat with it, unload it, then load the next one. Unloading stops the child process (or evicts the model from Ollama) and returns its memory, so the next model starts from a clean slate.

```python
from sequential_model_runner import SequentialModelRunner, ModelConfig, Backend, Source

config = ModelConfig(
    name="qwen",
    backend=Backend.LLAMA_CPP,
    source=Source.LOCAL,
    model_path="/models/qwen2.5-7b-instruct-q4_k_m.gguf",
)

with SequentialModelRunner() as runner:
    runner.load_model(config)
    answer = runner.chat([
        {"role": "user", "content": "Explain what a KV cache is in two sentences."},
    ])
    print(answer)
```

## Why a runner at all?

If you have two 7B models and 8 GB of VRAM, you cannot keep both resident. Doing this by hand means spawning servers, polling health endpoints, parsing OpenAI-style responses, killing process groups, and cleaning up orphans when something crashes. This library does that bookkeeping and keeps the API to four verbs: `load_model`, `chat`, `unload_model`, and `restart`.

## Installation

Requires **Python 3.10+**.

```bash
pip install sequential-model-runner
```

Or with uv:

```bash
uv add sequential-model-runner
```

To work on the package itself, clone the repository and sync the development
environment:

```bash
git clone https://github.com/bveryugin/sequential-model-runner.git
cd sequential-model-runner
uv sync
```

Everything below assumes the package is importable, either from the installed
distribution or through uv (`uv run python ...`) in a checkout.

### Runtime dependencies per backend

Only install the backend you actually use:

- **llama.cpp** — a `llama-server` binary. It is looked up on `PATH` by default; point the runner at another location with `SequentialModelRunner(llama_server_path="/opt/llama.cpp/build/bin/llama-server")`. The GGUF model must be available locally or downloadable from Hugging Face.
- **vLLM** — vLLM installed in some Python environment. The runner calls `python` by default; use `SequentialModelRunner(vllm_python_bin="/path/to/venv/bin/python")` to select the interpreter that has vLLM.
- **Ollama** — a running Ollama daemon. Start it with `ollama serve` before loading a model. The runner can pull models that are not installed yet.

## Quick start

### llama.cpp with a local GGUF file

```python
from sequential_model_runner import SequentialModelRunner, ModelConfig, Backend, Source

config = ModelConfig(
    name="local-llama",
    backend=Backend.LLAMA_CPP,
    source=Source.LOCAL,
    model_path="/models/llama-3.1-8b-instruct-q4_k_m.gguf",
    n_gpu_layers=-1,      # -1 = offload all layers to the GPU
    ctx_size=8192,
    enable_reasoning=False,  # explicit --reasoning off; True enables it
    repeat_penalty=1.1,      # --repeat-penalty
    presence_penalty=0.5,    # --presence-penalty
    frequency_penalty=0.25,  # --frequency-penalty
    log_file="/tmp/llama-server.log",
)

runner = SequentialModelRunner()
runner.load_model(config)
print(runner.chat([{"role": "user", "content": "Hello!"}]))
runner.unload_model()
```

If the server dies later (for example a CUDA out-of-memory kill), the reason is written to `log_file`.

`enable_reasoning` controls the llama.cpp reasoning/thinking mode. It is passed explicitly as `--reasoning on` when `True` and `--reasoning off` when `False` (the default), rather than leaving the server at its `auto` default. The installed `llama-server` must support this flag; reasoning is only performed by models that support it.

### llama.cpp with a model from Hugging Face

When `source=Source.HUGGINGFACE`, the runner downloads the file before starting the backend and stores the resolved path on the config. For multimodal models, set `mmproj_filename` and both files are downloaded.

```python
config = ModelConfig(
    name="vision-model",
    backend=Backend.LLAMA_CPP,
    source=Source.HUGGINGFACE,
    repo_id="org/model-GGUF",
    filename="model-q4_k_m.gguf",
    mmproj_filename="mmproj-f16.gguf",
    revision="main",          # optional
    token="hf_...",           # optional, for gated repositories
)
```

### vLLM

vLLM receives `repo_id` as its `--model` argument, so supply the Hugging Face repository (or a local path) there.

```python
config = ModelConfig(
    name="mistral",
    backend=Backend.VLLM,
    source=Source.LOCAL,
    repo_id="mistralai/Mistral-7B-Instruct-v0.3",
    dtype="bfloat16",
    tensor_parallel_size=1,
)

runner = SequentialModelRunner(vllm_python_bin="/opt/vllm/bin/python")
runner.load_model(config)
print(runner.chat([{"role": "user", "content": "Hi"}]))
runner.unload_model()
```

### Ollama

Ollama does not start a server; it connects to the daemon. On load it checks the daemon, pulls the model if it is missing, and warms it up. On unload it asks Ollama to evict the model (`keep_alive: 0`).

```python
config = ModelConfig(
    name="ollama-llama3",
    backend=Backend.OLLAMA,
    source=Source.LOCAL,          # accepted but unused by this backend
    ollama_model="llama3.1:8b",
)

runner = SequentialModelRunner()
runner.load_model(config)
print(runner.chat([{"role": "user", "content": "Hi"}]))
runner.unload_model()
```

`ollama_model` is optional: if unset, the backend falls back to `name`. Passing `model="..."` to `chat()` overrides the loaded model for that request.

### Switching models in a loop

```python
runner = SequentialModelRunner()

for config in [small_config, large_config]:
    runner.load_model(config)
    try:
        print(runner.chat([{"role": "user", "content": "Summarize this text."}]))
    finally:
        runner.unload_model()
```

Calling `unload_model()` inside `finally` (or using the context manager) is what guarantees the GPU is free before the next model starts.

## Configuration reference

`ModelConfig` is a plain dataclass. Only the fields relevant to the chosen backend and source need to be set.

| Field | Default | Used by | Meaning |
|---|---|---|---|
| `name` | *required* | all | Label used in logs and as the Ollama fallback model name |
| `backend` | *required* | all | `Backend.LLAMA_CPP`, `Backend.VLLM`, or `Backend.OLLAMA` |
| `source` | *required* | all | `Source.LOCAL` or `Source.HUGGINGFACE` |
| `model_path` | `None` | llama.cpp | Path to a local GGUF file |
| `mmproj_path` | `None` | llama.cpp | Path to a local multimodal projector file |
| `repo_id` | `None` | HF, vLLM | Hugging Face repository (vLLM's model identifier) |
| `filename` | `None` | HF | File to download from the repository |
| `mmproj_filename` | `None` | HF | Optional projector file to download |
| `revision` | `None` | HF | Branch, tag, or commit |
| `token` | `None` | HF | Hugging Face access token |
| `dtype` | `None` (`auto`) | vLLM | Weight dtype passed to vLLM |
| `tensor_parallel_size` | `1` | vLLM | Number of GPUs to shard across |
| `ollama_model` | `None` | Ollama | Model tag, e.g. `llama3.1:8b` |
| `n_gpu_layers` | `-1` | llama.cpp | Layers to offload (`-1` = all) |
| `ctx_size` | `8192` | llama.cpp | Context window size |
| `enable_reasoning` | `False` | llama.cpp | Passes `--reasoning on` or `--reasoning off`; requires a `llama-server` supporting that flag |
| `repeat_penalty` | `None` | llama.cpp | When set, passes `--repeat-penalty` |
| `presence_penalty` | `None` | llama.cpp | When set, passes `--presence-penalty` |
| `frequency_penalty` | `None` | llama.cpp | When set, passes `--frequency-penalty` |
| `log_file` | `None` | llama.cpp | Enables `--log-file` so crash details survive |
| `extra_args` | `[]` | llama.cpp | Extra `llama-server` flags, appended verbatim |

For backend flags this library does not model — `--n-ubatch`, `--flash-attn`, `--no-kv-offload` — put them in `extra_args`.

## API overview

`SequentialModelRunner` is a **process-wide singleton**: every construction returns the same object, and constructor arguments are taken from the first call only.

| Method | Behavior |
|---|---|
| `load_model(config)` | Resolves HF files if needed, starts the backend, and waits until it is healthy. Raises `ModelAlreadyLoadedError` if a model is already loaded. |
| `chat(messages, **kwargs)` | Sends an OpenAI-style `messages` list and returns the assistant text as a `str`. Extra keyword arguments are forwarded to the backend (`temperature`, `max_tokens`, ...). Raises `NoModelLoadedError` when nothing is loaded. |
| `unload_model()` | Stops the backend and clears runner state. Safe to call when nothing is loaded. |
| `restart()` | Unloads and reloads the current configuration, which is the recovery path after a backend crash. Raises `NoModelLoadedError` when nothing is loaded. |
| `health()` | `True` when the backend's health endpoint answers. |
| `is_alive()` | `True` when the model can take a request *right now*. For llama.cpp/vLLM this also checks that the child process is still running, so a dead process reports `False` even if a stale endpoint answers. |

Using the runner as a context manager calls `unload_model()` on exit; it does not swallow exceptions.

### Startup and shutdown behavior

- `load_model()` waits up to **300 s** for llama.cpp and **180 s** for vLLM. Timeouts raise `BackendTimeoutError` (llama.cpp) or `RuntimeError` (vLLM).
- If a child process exits during the first seconds after launch, loading fails immediately with `BackendStartError` (llama.cpp) instead of waiting for the full timeout.
- `unload_model()` sends `SIGTERM` to the backend's process group, polls for up to 30 s, then escalates to `SIGKILL`. A process that is already gone counts as a successful cleanup. If it still cannot be stopped, `TimeoutError` is raised so you do not silently start a competing process.
- Backend stdout/stderr is discarded by default. Configure Python's `logging` module to see the library's own diagnostics.

### Exceptions

All exceptions derive from `ModelRunnerError`:

| Exception | Raised when |
|---|---|
| `ModelAlreadyLoadedError` | `load_model()` is called while a model is loaded |
| `NoModelLoadedError` | `chat()` or `restart()` is called with nothing loaded |
| `InvalidConfigError` | `backend` is not a supported value |
| `BackendStartError` | The backend cannot start (missing daemon, process exits early, ...) |
| `BackendTimeoutError` | llama.cpp does not become healthy within the startup window |

## Development

```bash
uv sync
uv run pytest
uv lock --check
uv run python -m compileall -q src tests
```

The unit suite mocks HTTP, subprocesses, Hugging Face downloads, and time, so it needs no GPU, network access, or installed backend binaries.

Build and validate the distribution before releasing:

```bash
uv build
uvx twine check dist/*
```

See [CONTRIBUTING.md](https://github.com/bveryugin/sequential-model-runner/blob/main/CONTRIBUTING.md) for the release process.

Repository layout:

```
src/sequential_model_runner/
├── runner.py        # singleton orchestrator, HF resolution
├── config.py        # ModelConfig, Backend, Source
├── exceptions.py
├── constants.py
├── backends/        # base, llama_cpp, vllm, ollama
└── utils/           # network, process, hf helpers
tests/
├── backends/
└── utils/
```

## License

MIT. See [LICENSE](https://github.com/bveryugin/sequential-model-runner/blob/main/LICENSE).
