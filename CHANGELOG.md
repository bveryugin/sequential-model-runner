# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.1] - 2026-12-20

### Added

- `ModelConfig.repeat_penalty`, `ModelConfig.presence_penalty`, and
  `ModelConfig.frequency_penalty` for llama.cpp, mapped to
  `llama-server --repeat-penalty`, `--presence-penalty`, and
  `--frequency-penalty` when configured.

## [0.2.0] - 2026-12-19

### Added

- `ModelConfig.enable_reasoning` for llama.cpp, mapped explicitly to
  `llama-server --reasoning on|off`.

## [0.1.0] - 2026-12-03

### Added

- `SequentialModelRunner` singleton for loading, querying, unloading, and
  restarting one model at a time.
- llama.cpp backend that launches `llama-server` and reports early process
  exits as startup failures.
- vLLM backend that launches its OpenAI-compatible API server.
- Ollama backend that manages models on an external daemon, including pulling
  and evicting models.
- Hugging Face model resolution with optional multimodal projector (`mmproj`)
  downloads.
- Process-group cleanup with SIGTERM, polling, and SIGKILL escalation.
- Health and liveness checks, including child-process state for backends that
  own a process.
- Unit test suite covering backends, runner lifecycle, configuration,
  utilities, and the public API.
