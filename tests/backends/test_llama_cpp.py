"""Unit tests for ``LlamaCppBackend``. All processes and HTTP I/O are mocked."""

import itertools
from unittest.mock import MagicMock, patch

import pytest

from sequential_model_runner.backends.llama_cpp import LlamaCppBackend
from sequential_model_runner.config import Backend, ModelConfig, Source
from sequential_model_runner.exceptions import BackendStartError, BackendTimeoutError


def _config(**overrides) -> ModelConfig:
    values = dict(
        name="m",
        backend=Backend.LLAMA_CPP,
        source=Source.LOCAL,
        model_path="/models/m.gguf",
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
        backend = LlamaCppBackend(server_path="/usr/bin/llama-server")
        config = _config(ctx_size=4096, n_gpu_layers=99)
        with (
            patch(
                "sequential_model_runner.backends.llama_cpp.start_process",
            ) as m_start,
            patch.object(backend, "_wait"),
        ):
            backend.start(config)
        m_start.assert_called_once_with(
            [
                "/usr/bin/llama-server",
                "--model", "/models/m.gguf",
                "--host", "127.0.0.1",
                "--port", "8080",
                "--ctx-size", "4096",
                "--n-gpu-layers", "99",
                "--reasoning", "off",
            ],
        )
        assert backend.proc is m_start.return_value

    def test_enables_reasoning_when_configured(self):
        backend = LlamaCppBackend(server_path="llama-server")
        with (
            patch("sequential_model_runner.backends.llama_cpp.start_process") as m_start,
            patch.object(backend, "_wait"),
        ):
            backend.start(_config(enable_reasoning=True))
        cmd = m_start.call_args.args[0]
        assert cmd[cmd.index("--reasoning") + 1] == "on"

    def test_disables_reasoning_by_default(self):
        backend = LlamaCppBackend(server_path="llama-server")
        with (
            patch("sequential_model_runner.backends.llama_cpp.start_process") as m_start,
            patch.object(backend, "_wait"),
        ):
            backend.start(_config())
        cmd = m_start.call_args.args[0]
        assert cmd[cmd.index("--reasoning") + 1] == "off"

    def test_includes_penalties_when_configured(self):
        backend = LlamaCppBackend(server_path="llama-server")
        config = _config(
            repeat_penalty=1.1,
            presence_penalty=0.5,
            frequency_penalty=0.25,
        )
        with (
            patch("sequential_model_runner.backends.llama_cpp.start_process") as m_start,
            patch.object(backend, "_wait"),
        ):
            backend.start(config)
        cmd = m_start.call_args.args[0]
        assert cmd[cmd.index("--repeat-penalty") + 1] == "1.1"
        assert cmd[cmd.index("--presence-penalty") + 1] == "0.5"
        assert cmd[cmd.index("--frequency-penalty") + 1] == "0.25"

    def test_omits_penalties_when_not_configured(self):
        backend = LlamaCppBackend(server_path="llama-server")
        with (
            patch("sequential_model_runner.backends.llama_cpp.start_process") as m_start,
            patch.object(backend, "_wait"),
        ):
            backend.start(_config())
        cmd = m_start.call_args.args[0]
        assert "--repeat-penalty" not in cmd
        assert "--presence-penalty" not in cmd
        assert "--frequency-penalty" not in cmd

    def test_includes_mmproj_when_configured(self):
        backend = LlamaCppBackend(server_path="llama-server")
        config = _config(mmproj_path="/models/mmproj.gguf")
        with (
            patch("sequential_model_runner.backends.llama_cpp.start_process") as m_start,
            patch.object(backend, "_wait"),
        ):
            backend.start(config)
        cmd = m_start.call_args.args[0]
        assert cmd[cmd.index("--mmproj") + 1] == "/models/mmproj.gguf"

    def test_omits_mmproj_when_not_configured(self):
        backend = LlamaCppBackend(server_path="llama-server")
        with (
            patch("sequential_model_runner.backends.llama_cpp.start_process") as m_start,
            patch.object(backend, "_wait"),
        ):
            backend.start(_config())
        assert "--mmproj" not in m_start.call_args.args[0]

    def test_includes_log_file_when_configured(self):
        backend = LlamaCppBackend(server_path="llama-server")
        with (
            patch("sequential_model_runner.backends.llama_cpp.start_process") as m_start,
            patch.object(backend, "_wait"),
        ):
            backend.start(_config(log_file="/tmp/llama.log"))
        cmd = m_start.call_args.args[0]
        assert cmd[cmd.index("--log-file") + 1] == "/tmp/llama.log"

    def test_omits_log_file_when_not_configured(self):
        backend = LlamaCppBackend(server_path="llama-server")
        with (
            patch("sequential_model_runner.backends.llama_cpp.start_process") as m_start,
            patch.object(backend, "_wait"),
        ):
            backend.start(_config())
        assert "--log-file" not in m_start.call_args.args[0]

    def test_appends_extra_args_verbatim(self):
        backend = LlamaCppBackend(server_path="llama-server")
        with (
            patch("sequential_model_runner.backends.llama_cpp.start_process") as m_start,
            patch.object(backend, "_wait"),
        ):
            backend.start(_config(extra_args=["--n-ubatch", "512", "--no-kv-offload"]))
        cmd = m_start.call_args.args[0]
        assert cmd[-3:] == ["--n-ubatch", "512", "--no-kv-offload"]

    def test_custom_host_and_port_are_used(self):
        backend = LlamaCppBackend(server_path="llama-server", host="10.0.0.5", port=9090)
        with (
            patch("sequential_model_runner.backends.llama_cpp.start_process") as m_start,
            patch.object(backend, "_wait"),
        ):
            backend.start(_config())
        cmd = m_start.call_args.args[0]
        assert cmd[cmd.index("--host") + 1] == "10.0.0.5"
        assert cmd[cmd.index("--port") + 1] == "9090"


class TestStop:
    def test_forwards_to_stop_process(self):
        backend = LlamaCppBackend(server_path="llama-server")
        backend.proc = MagicMock()
        with patch("sequential_model_runner.backends.llama_cpp.stop_process") as m_stop:
            backend.stop()
        m_stop.assert_called_once_with(backend.proc)


class TestHealth:
    def test_true_on_200(self):
        backend = LlamaCppBackend(server_path="llama-server")
        with patch(
            "sequential_model_runner.backends.llama_cpp.get",
            return_value=MagicMock(status_code=200),
        ) as m_get:
            assert backend.health() is True
        m_get.assert_called_once_with("http://127.0.0.1:8080/health")

    def test_false_on_non_200(self):
        backend = LlamaCppBackend(server_path="llama-server")
        with patch(
            "sequential_model_runner.backends.llama_cpp.get",
            return_value=MagicMock(status_code=500),
        ):
            assert backend.health() is False

    def test_false_on_exception(self):
        backend = LlamaCppBackend(server_path="llama-server")
        with patch(
            "sequential_model_runner.backends.llama_cpp.get",
            side_effect=ConnectionError("refused"),
        ):
            assert backend.health() is False


class TestIsAlive:
    def test_false_when_child_process_has_exited(self):
        backend = LlamaCppBackend(server_path="llama-server")
        backend.proc = MagicMock()
        backend.proc.poll.return_value = 139  # SIGSEGV
        with patch.object(backend, "health") as m_health:
            assert backend.is_alive() is False
        m_health.assert_not_called()

    def test_true_when_process_runs_and_is_healthy(self):
        backend = LlamaCppBackend(server_path="llama-server")
        backend.proc = MagicMock()
        backend.proc.poll.return_value = None
        with patch.object(backend, "health", return_value=True):
            assert backend.is_alive() is True

    def test_false_when_process_runs_but_is_not_healthy(self):
        backend = LlamaCppBackend(server_path="llama-server")
        backend.proc = MagicMock()
        backend.proc.poll.return_value = None
        with patch.object(backend, "health", return_value=False):
            assert backend.is_alive() is False


class TestChat:
    def test_returns_content_from_openai_style_response(self):
        backend = LlamaCppBackend(server_path="llama-server")
        messages = [{"role": "user", "content": "hi"}]
        with patch(
            "sequential_model_runner.backends.llama_cpp.post",
            return_value=_response("hello"),
        ) as m_post:
            result = backend.chat(messages, temperature=0.0)
        m_post.assert_called_once_with(
            "http://127.0.0.1:8080/v1/chat/completions",
            json={"messages": messages, "temperature": 0.0},
        )
        assert result == "hello"


class TestWait:
    def test_returns_immediately_when_healthy(self):
        backend = LlamaCppBackend(server_path="llama-server")
        with (
            patch.object(backend, "health", return_value=True),
            patch("sequential_model_runner.backends.llama_cpp.time.sleep") as m_sleep,
        ):
            backend._wait()
        m_sleep.assert_not_called()

    def test_raises_after_timeout(self):
        backend = LlamaCppBackend(server_path="llama-server")
        now = (float(i) for i in itertools.count())
        with (
            patch.object(backend, "health", return_value=False),
            patch(
                "sequential_model_runner.backends.llama_cpp.time.time",
                side_effect=now,
            ),
            patch("sequential_model_runner.backends.llama_cpp.time.sleep") as m_sleep,
        ):
            with pytest.raises(BackendTimeoutError, match="llama.cpp backend timeout"):
                backend._wait()
        # 300s window -> health polled every 1s, so 299 sleeps before timeout.
        assert m_sleep.call_count == 299

    def test_raises_when_process_exits_before_becoming_ready(self):
        backend = LlamaCppBackend(server_path="llama-server")
        backend.proc = MagicMock()
        backend.proc.poll.return_value = 139
        backend.proc.returncode = 139
        with (
            patch.object(backend, "health", return_value=False),
            pytest.raises(BackendStartError, match="exited with code 139"),
        ):
            backend._wait()
