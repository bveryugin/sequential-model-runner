"""Unit tests for ``OllamaBackend``. All HTTP I/O is mocked."""

from unittest.mock import MagicMock, patch

import pytest
from requests.exceptions import HTTPError

from sequential_model_runner.backends.ollama import OllamaBackend
from sequential_model_runner.config import Backend, ModelConfig, Source
from sequential_model_runner.exceptions import BackendStartError


def _config(**overrides) -> ModelConfig:
    values = dict(
        name="cfg-name",
        backend=Backend.OLLAMA,
        source=Source.LOCAL,
        ollama_model="llama3",
    )
    values.update(overrides)
    return ModelConfig(**values)


class TestStart:
    def test_success(self):
        backend = OllamaBackend()
        config = _config()
        with (
            patch.object(backend, "health", return_value=True),
            patch.object(backend, "_ensure_model_present") as m_ensure,
            patch.object(backend, "_warm_load") as m_warm,
        ):
            backend.start(config)
        m_ensure.assert_called_once_with("llama3")
        m_warm.assert_called_once_with("llama3")
        assert backend.loaded_model == "llama3"

    def test_falls_back_to_config_name(self):
        backend = OllamaBackend()
        config = _config(ollama_model=None)
        with (
            patch.object(backend, "health", return_value=True),
            patch.object(backend, "_ensure_model_present") as m_ensure,
            patch.object(backend, "_warm_load"),
        ):
            backend.start(config)
        m_ensure.assert_called_once_with("cfg-name")
        assert backend.loaded_model == "cfg-name"

    def test_missing_model_raises(self):
        backend = OllamaBackend()
        config = _config(name="", ollama_model=None)
        with pytest.raises(BackendStartError, match="ollama_model"):
            backend.start(config)

    def test_unavailable_daemon_raises(self):
        backend = OllamaBackend()
        with (
            patch.object(backend, "health", return_value=False),
            pytest.raises(BackendStartError, match="daemon unavailable"),
        ):
            backend.start(_config())


class TestStop:
    def test_unloads_loaded_model(self):
        backend = OllamaBackend()
        backend.loaded_model = "llama3"
        with patch(
            "sequential_model_runner.backends.ollama.post",
            return_value=MagicMock(),
        ) as m_post:
            backend.stop()
        m_post.assert_called_once_with(
            "http://127.0.0.1:11434/api/generate",
            json={
                "model": "llama3",
                "prompt": "",
                "stream": False,
                "keep_alive": 0,
            },
            timeout=60,
        )
        assert backend.loaded_model is None

    def test_noop_when_nothing_loaded(self):
        backend = OllamaBackend()
        with patch("sequential_model_runner.backends.ollama.post") as m_post:
            backend.stop()
        m_post.assert_not_called()

    def test_swallows_unload_errors(self):
        backend = OllamaBackend()
        backend.loaded_model = "llama3"
        with (
            patch(
                "sequential_model_runner.backends.ollama.post",
                side_effect=RuntimeError("connection refused"),
            ),
            patch(
                "sequential_model_runner.backends.ollama.logger.warning",
            ) as m_warn,
        ):
            backend.stop()
        m_warn.assert_called_once()
        assert backend.loaded_model is None


class TestHealth:
    def test_true_on_200(self):
        backend = OllamaBackend()
        with patch(
            "sequential_model_runner.backends.ollama.get",
            return_value=MagicMock(status_code=200),
        ) as m_get:
            assert backend.health() is True
        m_get.assert_called_once_with(
            "http://127.0.0.1:11434/api/tags", timeout=5,
        )

    def test_false_on_non_200(self):
        backend = OllamaBackend()
        with patch(
            "sequential_model_runner.backends.ollama.get",
            return_value=MagicMock(status_code=503),
        ):
            assert backend.health() is False

    def test_false_on_exception(self):
        backend = OllamaBackend()
        with patch(
            "sequential_model_runner.backends.ollama.get",
            side_effect=ConnectionError("down"),
        ):
            assert backend.health() is False
class TestChat:
    def test_with_explicit_model(self):
        backend = OllamaBackend()
        messages = [{"role": "user", "content": "hi"}]
        response = MagicMock()
        response.json.return_value = {"message": {"content": "hello"}}
        with patch(
            "sequential_model_runner.backends.ollama.post",
            return_value=response,
        ) as m_post:
            result = backend.chat(messages, model="llama3", temperature=0.7)
        m_post.assert_called_once_with(
            "http://127.0.0.1:11434/api/chat",
            json={
                "model": "llama3",
                "messages": messages,
                "stream": False,
                "temperature": 0.7,
            },
            timeout=3600,
        )
        assert result == "hello"

    def test_falls_back_to_loaded_model(self):
        backend = OllamaBackend()
        backend.loaded_model = "my-model"
        response = MagicMock()
        response.json.return_value = {"message": {"content": "hello"}}
        with patch(
            "sequential_model_runner.backends.ollama.post",
            return_value=response,
        ) as m_post:
            backend.chat([{"role": "user", "content": "hi"}])
        assert m_post.call_args.kwargs["json"]["model"] == "my-model"

    def test_raises_without_loaded_model(self):
        backend = OllamaBackend()
        with pytest.raises(RuntimeError, match="No Ollama model loaded"):
            backend.chat([{"role": "user", "content": "hi"}])

    def test_raises_on_http_error(self):
        backend = OllamaBackend()
        backend.loaded_model = "llama3"
        response = MagicMock()
        response.raise_for_status.side_effect = HTTPError("500 Server Error")
        with (
            patch(
                "sequential_model_runner.backends.ollama.post",
                return_value=response,
            ),
            pytest.raises(HTTPError),
        ):
            backend.chat([{"role": "user", "content": "hi"}])


class TestEnsureModelPresent:
    def test_skips_pull_when_installed(self):
        backend = OllamaBackend()
        tags = MagicMock()
        tags.json.return_value = {
            "models": [{"name": "llama3"}, {"name": "other"}],
        }
        with (
            patch(
                "sequential_model_runner.backends.ollama.get",
                return_value=tags,
            ),
            patch("sequential_model_runner.backends.ollama.post") as m_post,
        ):
            backend._ensure_model_present("llama3")
        m_post.assert_not_called()

    def test_pulls_when_missing(self):
        backend = OllamaBackend()
        tags = MagicMock()
        tags.json.return_value = {"models": [{"name": "other"}]}
        with (
            patch(
                "sequential_model_runner.backends.ollama.get",
                return_value=tags,
            ),
            patch(
                "sequential_model_runner.backends.ollama.post",
                return_value=MagicMock(),
            ) as m_post,
        ):
            backend._ensure_model_present("llama3")
        m_post.assert_called_once_with(
            "http://127.0.0.1:11434/api/pull",
            json={"name": "llama3", "stream": False},
            timeout=7200,
        )


class TestWarmLoad:
    def test_posts_generate(self):
        backend = OllamaBackend()
        with patch(
            "sequential_model_runner.backends.ollama.post",
            return_value=MagicMock(),
        ) as m_post:
            backend._warm_load("llama3")
        m_post.assert_called_once_with(
            "http://127.0.0.1:11434/api/generate",
            json={
                "model": "llama3",
                "prompt": "",
                "stream": False,
                "keep_alive": "30m",
            },
            timeout=600,
        )