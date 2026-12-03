"""Unit tests for ``VLLMBackend``. All processes and HTTP I/O are mocked."""

import itertools
from unittest.mock import MagicMock, patch

import pytest

from sequential_model_runner.backends.vllm import VLLMBackend
from sequential_model_runner.config import Backend, ModelConfig, Source


def _config(**overrides) -> ModelConfig:
    values = dict(
        name="m",
        backend=Backend.VLLM,
        source=Source.LOCAL,
        repo_id="org/m",
    )
    values.update(overrides)
    return ModelConfig(**values)


def _response(content="hello", status_code=200):
    resp = MagicMock()
    resp.status_code = status_code
    resp.json.return_value = {"choices": [{"message": {"content": content}}]}
    return resp


class TestStart:
    def test_builds_expected_command(self):
        backend = VLLMBackend(python_bin="/opt/venv/bin/python")
        config = _config(dtype="bfloat16", tensor_parallel_size=2)
        with (
            patch(
                "sequential_model_runner.backends.vllm.start_process",
            ) as m_start,
            patch.object(backend, "_wait"),
        ):
            backend.start(config)
        m_start.assert_called_once_with(
            [
                "/opt/venv/bin/python",
                "-m", "vllm.entrypoints.openai.api_server",
                "--model", "org/m",
                "--host", "127.0.0.1",
                "--port", "8080",
                "--dtype", "bfloat16",
                "--tensor-parallel-size", "2",
            ],
        )
        assert backend.proc is m_start.return_value

    def test_uses_auto_dtype_when_unset(self):
        backend = VLLMBackend()
        with (
            patch("sequential_model_runner.backends.vllm.start_process") as m_start,
            patch.object(backend, "_wait"),
        ):
            backend.start(_config())
        cmd = m_start.call_args.args[0]
        assert cmd[cmd.index("--dtype") + 1] == "auto"


class TestStop:
    def test_forwards_to_stop_process(self):
        backend = VLLMBackend()
        backend.proc = MagicMock()
        with patch("sequential_model_runner.backends.vllm.stop_process") as m_stop:
            backend.stop()
        m_stop.assert_called_once_with(backend.proc)


class TestHealth:
    def test_true_on_200(self):
        backend = VLLMBackend()
        with patch(
            "sequential_model_runner.backends.vllm.get",
            return_value=MagicMock(status_code=200),
        ) as m_get:
            assert backend.health() is True
        m_get.assert_called_once_with("http://127.0.0.1:8080/health")

    def test_false_on_non_200(self):
        backend = VLLMBackend()
        with patch(
            "sequential_model_runner.backends.vllm.get",
            return_value=MagicMock(status_code=500),
        ):
            assert backend.health() is False

    def test_false_on_exception(self):
        backend = VLLMBackend()
        with patch(
            "sequential_model_runner.backends.vllm.get",
            side_effect=ConnectionError("refused"),
        ):
            assert backend.health() is False


class TestChat:
    def test_returns_content_from_openai_style_response(self):
        backend = VLLMBackend()
        messages = [{"role": "user", "content": "hi"}]
        with patch(
            "sequential_model_runner.backends.vllm.post",
            return_value=_response("hello"),
        ) as m_post:
            result = backend.chat(messages, max_tokens=10)
        m_post.assert_called_once_with(
            "http://127.0.0.1:8080/v1/chat/completions",
            json={"messages": messages, "max_tokens": 10},
        )
        assert result == "hello"


class TestWait:
    def test_returns_immediately_when_healthy(self):
        backend = VLLMBackend()
        with (
            patch.object(backend, "health", return_value=True),
            patch("sequential_model_runner.backends.vllm.time.sleep") as m_sleep,
        ):
            backend._wait()
        m_sleep.assert_not_called()

    def test_raises_after_timeout(self):
        backend = VLLMBackend()
        now = (float(i) for i in itertools.count())
        with (
            patch.object(backend, "health", return_value=False),
            patch(
                "sequential_model_runner.backends.vllm.time.time",
                side_effect=now,
            ),
            patch("sequential_model_runner.backends.vllm.time.sleep") as m_sleep,
        ):
            with pytest.raises(RuntimeError, match="vLLM backend timeout"):
                backend._wait()
        # 180s window -> health polled every 1s, so 179 sleeps before timeout.
        assert m_sleep.call_count == 179