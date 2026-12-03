"""Shared fixtures for the sequential-model-runner test suite."""

import pytest

from sequential_model_runner.config import Backend, ModelConfig, Source


@pytest.fixture(autouse=True)
def reset_runner_singleton():
    """
    ``SequentialModelRunner`` is a process-wide singleton (``_instance``).

    Reset it before and after every test so that state (``backend``,
    ``config``, ``_initialized``) never leaks between tests.
    """
    from sequential_model_runner.runner import SequentialModelRunner

    SequentialModelRunner._instance = None
    yield
    SequentialModelRunner._instance = None


@pytest.fixture
def llama_cpp_config() -> ModelConfig:
    return ModelConfig(
        name="test-llm",
        backend=Backend.LLAMA_CPP,
        source=Source.LOCAL,
        model_path="/models/test-llm.gguf",
    )


@pytest.fixture
def ollama_config() -> ModelConfig:
    return ModelConfig(
        name="test-ollama",
        backend=Backend.OLLAMA,
        source=Source.LOCAL,
        ollama_model="llama3",
    )