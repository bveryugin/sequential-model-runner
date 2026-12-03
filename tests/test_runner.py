"""Unit tests for the ``SequentialModelRunner`` singleton/orchestrator.

Backend classes and ``hf_download`` are mocked; no real server or download
is ever started.
"""

from unittest.mock import MagicMock, patch

import pytest

from sequential_model_runner.backends.ollama import OllamaBackend
from sequential_model_runner.config import Backend, ModelConfig, Source
from sequential_model_runner.exceptions import (
    InvalidConfigError,
    ModelAlreadyLoadedError,
    NoModelLoadedError,
)
from sequential_model_runner.runner import SequentialModelRunner


def _config(**overrides) -> ModelConfig:
    values = dict(name="m", backend=Backend.LLAMA_CPP, source=Source.LOCAL)
    values.update(overrides)
    return ModelConfig(**values)


class TestSingleton:
    def test_returns_same_instance(self):
        assert SequentialModelRunner() is SequentialModelRunner()

    def test_args_taken_from_first_init_only(self):
        SequentialModelRunner(
            llama_server_path="/opt/bin/llama-server",
            vllm_python_bin="/opt/venv/bin/python",
        )
        runner = SequentialModelRunner(llama_server_path="ignored")
        assert runner.llama_server_path == "/opt/bin/llama-server"
        assert runner.vllm_python_bin == "/opt/venv/bin/python"

    def test_starts_uninitialized(self):
        runner = SequentialModelRunner()
        assert runner.backend is None
        assert runner.config is None


class TestLoadModel:
    def test_load_local_llama_cpp(self, llama_cpp_config):
        runner = SequentialModelRunner()
        backend_cls = MagicMock()
        with patch("sequential_model_runner.runner.LlamaCppBackend", backend_cls):
            runner.load_model(llama_cpp_config)
        backend_cls.assert_called_once_with(server_path="llama-server")
        backend_cls.return_value.start.assert_called_once_with(llama_cpp_config)
        assert runner.backend is backend_cls.return_value
        assert runner.config is llama_cpp_config

    def test_load_vllm_dispatch(self):
        cfg = _config(backend=Backend.VLLM, repo_id="org/llm")
        backend_cls = MagicMock()
        with patch("sequential_model_runner.runner.VLLMBackend", backend_cls):
            SequentialModelRunner().load_model(cfg)
        backend_cls.assert_called_once_with(python_bin="python")
        backend_cls.return_value.start.assert_called_once_with(cfg)

    def test_load_ollama_dispatch(self, ollama_config):
        backend_cls = MagicMock()
        with patch("sequential_model_runner.runner.OllamaBackend", backend_cls):
            SequentialModelRunner().load_model(ollama_config)
        backend_cls.assert_called_once_with()
        backend_cls.return_value.start.assert_called_once_with(ollama_config)

    def test_load_already_loaded_raises(self, llama_cpp_config):
        runner = SequentialModelRunner()
        runner.backend = MagicMock()
        with pytest.raises(ModelAlreadyLoadedError):
            runner.load_model(llama_cpp_config)
        runner.backend.start.assert_not_called()

    def test_load_unknown_backend_raises(self):
        cfg = _config(backend=None)  # type: ignore[arg-type]
        with pytest.raises(InvalidConfigError):
            SequentialModelRunner().load_model(cfg)


class TestHuggingFaceResolve:
    def test_load_hf_without_mmproj(self):
        cfg = ModelConfig(
            name="m", backend=Backend.LLAMA_CPP, source=Source.HUGGINGFACE,
            repo_id="org/llm", filename="model.gguf",
        )
        backend_cls = MagicMock()
        with (
            patch(
                "sequential_model_runner.runner.hf_download",
                return_value="/cache/model.gguf",
            ) as m_hf,
            patch("sequential_model_runner.runner.LlamaCppBackend", backend_cls),
        ):
            SequentialModelRunner().load_model(cfg)
        m_hf.assert_called_once_with("org/llm", "model.gguf", None, None)
        assert cfg.model_path == "/cache/model.gguf"
        assert cfg.mmproj_path is None

    def test_load_hf_with_mmproj(self):
        cfg = ModelConfig(
            name="m", backend=Backend.LLAMA_CPP, source=Source.HUGGINGFACE,
            repo_id="org/llm", filename="model.gguf",
            mmproj_filename="mmproj.gguf", revision="main", token="hf_x",
        )
        backend_cls = MagicMock()
        with (
            patch(
                "sequential_model_runner.runner.hf_download",
                side_effect=["/cache/model.gguf", "/cache/mmproj.gguf"],
            ) as m_hf,
            patch("sequential_model_runner.runner.LlamaCppBackend", backend_cls),
        ):
            SequentialModelRunner().load_model(cfg)
        m_hf.assert_any_call("org/llm", "model.gguf", "main", "hf_x")
        m_hf.assert_any_call("org/llm", "mmproj.gguf", "main", "hf_x")
        assert cfg.model_path == "/cache/model.gguf"
        assert cfg.mmproj_path == "/cache/mmproj.gguf"

    def test_resolve_hf_skips_mmproj_when_unset(self):
        runner = SequentialModelRunner()
        cfg = ModelConfig(
            name="m", backend=Backend.LLAMA_CPP, source=Source.HUGGINGFACE,
            repo_id="org/llm", filename="model.bin",
        )
        with patch(
            "sequential_model_runner.runner.hf_download",
            return_value="/cache/model.bin",
        ) as m_hf:
            runner._resolve_hf(cfg)
        m_hf.assert_called_once_with(
            "org/llm", "model.bin", None, None,
        )
        assert cfg.model_path == "/cache/model.bin"
        assert cfg.mmproj_path is None
class TestChat:
    def test_chat_without_model_raises(self):
        runner = SequentialModelRunner()
        with pytest.raises(NoModelLoadedError):
            runner.chat([{"role": "user", "content": "hi"}])

    def test_chat_non_ollama_forwards_kwargs(self, llama_cpp_config):
        runner = SequentialModelRunner()
        backend = MagicMock()
        backend.chat.return_value = "hi there"
        runner.backend = backend
        runner.config = llama_cpp_config
        messages = [{"role": "user", "content": "hi"}]
        assert runner.chat(messages, temperature=0.2) == "hi there"
        backend.chat.assert_called_once_with(messages, temperature=0.2)

    def test_chat_ollama_forwards_model_kwarg(self, ollama_config):
        runner = SequentialModelRunner()
        backend = OllamaBackend()
        messages = [{"role": "user", "content": "hi"}]
        with patch.object(backend, "chat", return_value="resp") as m_chat:
            runner.backend = backend
            runner.config = ollama_config
            assert runner.chat(messages, top_k=5) == "resp"
        m_chat.assert_called_once_with(messages, model="llama3", top_k=5)


class TestUnload:
    def test_unload_stops_backend_and_clears_state(self):
        runner = SequentialModelRunner()
        backend = MagicMock()
        runner.backend = backend
        runner.config = _config()
        runner.unload_model()
        backend.stop.assert_called_once()
        assert runner.backend is None
        assert runner.config is None

    def test_unload_without_backend_is_noop(self):
        runner = SequentialModelRunner()
        backend = MagicMock()
        runner.backend = backend
        runner.unload_model()
        runner.unload_model()  # second call must not raise
        assert runner.backend is None


class TestHealthAndRestart:
    def test_health_false_without_backend(self):
        assert SequentialModelRunner().health() is False

    def test_is_alive_false_without_backend(self):
        assert SequentialModelRunner().is_alive() is False

    def test_health_delegates_to_backend(self):
        runner = SequentialModelRunner()
        runner.backend = MagicMock()
        runner.backend.health.return_value = True
        assert runner.health() is True
        runner.backend.health.assert_called_once_with()

    def test_is_alive_uses_backend_liveness(self):
        runner = SequentialModelRunner()
        runner.backend = MagicMock()
        runner.backend.is_alive.return_value = False
        assert runner.is_alive() is False

    def test_restart_without_model_raises(self):
        with pytest.raises(NoModelLoadedError):
            SequentialModelRunner().restart()

    def test_restart_reloads_the_same_config(self, llama_cpp_config):
        runner = SequentialModelRunner()
        old_backend = MagicMock()
        runner.backend = old_backend
        runner.config = llama_cpp_config
        new_backend_cls = MagicMock()
        with patch("sequential_model_runner.runner.LlamaCppBackend", new_backend_cls):
            runner.restart()
        old_backend.stop.assert_called_once()
        new_backend_cls.return_value.start.assert_called_once_with(llama_cpp_config)
        assert runner.backend is new_backend_cls.return_value
        assert runner.config is llama_cpp_config


class TestContextManager:
    def test_enter_returns_runner(self):
        with SequentialModelRunner() as runner:
            assert isinstance(runner, SequentialModelRunner)

    def test_exit_unloads_model(self, llama_cpp_config):
        backend_cls = MagicMock()
        with (
            patch("sequential_model_runner.runner.LlamaCppBackend", backend_cls),
        ):
            with SequentialModelRunner() as runner:
                runner.load_model(llama_cpp_config)
                assert runner.backend is backend_cls.return_value
            backend_cls.return_value.stop.assert_called_once()
            assert runner.backend is None
            assert runner.config is None

    def test_exit_does_not_suppress_exceptions(self):
        with pytest.raises(RuntimeError, match="boom"):
            with SequentialModelRunner():
                raise RuntimeError("boom")