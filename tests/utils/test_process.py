"""Unit tests for ``utils/process.py`` subprocess helpers.

``subprocess.Popen``, ``os.killpg``/``os.getpgid`` and the ``time`` module are
mocked so no real process is spawned and no real time passes.
"""

import os
import signal
import subprocess
from unittest.mock import call, patch

import pytest

from sequential_model_runner.utils.process import start_process, stop_process


class _FakeProcess:
    """Stand-in for ``subprocess.Popen`` / a live process handle."""

    def __init__(self, wait_behavior="timeout", poll_sequence=(), returncode=0, pid=4242):
        self.wait_behavior = wait_behavior
        self._sequence = list(poll_sequence)
        self._index = 0
        self.returncode = returncode
        self.pid = pid
        self.killed = False
        self.terminated = False

    # start_process path
    def wait(self, timeout=None):
        if self.wait_behavior == "timeout":
            raise subprocess.TimeoutExpired(cmd=[], timeout=timeout)
        return self.returncode

    # stop_process path
    def poll(self):
        if self._index < len(self._sequence):
            value = self._sequence[self._index]
            self._index += 1
            return value
        if self._sequence:
            return self._sequence[-1]
        return None

    def terminate(self):
        self.terminated = True

    def kill(self):
        self.killed = True


class _FakeClock:
    """Monotonic clock advanced only by ``sleep`` -- lets tests run instantly."""

    def __init__(self):
        self.now = 0.0

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


@pytest.fixture
def fake_clock():
    clock = _FakeClock()
    with (
        patch("sequential_model_runner.utils.process.time.monotonic", clock.monotonic),
        patch("sequential_model_runner.utils.process.time.sleep", clock.sleep),
    ):
        yield clock


class TestStartProcess:
    def test_returns_running_process(self):
        fake = _FakeProcess()
        with patch(
            "sequential_model_runner.utils.process.subprocess.Popen",
            return_value=fake,
        ) as m_popen:
            proc = start_process(["llama-server", "--model", "m.gguf"], startup_timeout=3)
        m_popen.assert_called_once_with(
            ["llama-server", "--model", "m.gguf"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            preexec_fn=os.setsid,
        )
        assert proc is fake

    def test_verbose_keeps_output_streams(self):
        fake = _FakeProcess()
        with patch(
            "sequential_model_runner.utils.process.subprocess.Popen",
            return_value=fake,
        ) as m_popen:
            start_process(["cmd"], verbose=True, startup_timeout=3)
        m_popen.assert_called_once_with(
            ["cmd"], stdout=None, stderr=None, preexec_fn=os.setsid,
        )

    def test_immediate_exit_raises_runtime_error(self):
        fake = _FakeProcess(wait_behavior="exit", returncode=1, pid=7)
        with (
            patch(
                "sequential_model_runner.utils.process.subprocess.Popen",
                return_value=fake,
            ),
            pytest.raises(RuntimeError, match=r"exited immediately with code 1"),
        ):
            start_process(["cmd"], startup_timeout=3)

    def test_windows_skips_setsid(self):
        fake = _FakeProcess()
        with (
            patch("sequential_model_runner.utils.process.os.name", "nt"),
            patch(
                "sequential_model_runner.utils.process.subprocess.Popen",
                return_value=fake,
            ) as m_popen,
        ):
            start_process(["cmd"], startup_timeout=3)
        m_popen.assert_called_once_with(
            ["cmd"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, preexec_fn=None,
        )


class TestStopProcess:
    def test_none_is_noop(self):
        with patch("sequential_model_runner.utils.process.os.killpg") as m_killpg:
            assert stop_process(None) is None
        m_killpg.assert_not_called()

    def test_dead_process_is_a_successful_cleanup(self, fake_clock):
        """A crashed backend has no process group left; that is not an error."""
        fake = _FakeProcess()
        with (
            patch(
                "sequential_model_runner.utils.process.os.getpgid",
                side_effect=ProcessLookupError("no such process"),
            ),
            patch("sequential_model_runner.utils.process.os.killpg") as m_killpg,
        ):
            assert stop_process(fake, timeout=30) is None
        m_killpg.assert_not_called()

    def test_graceful_termination_only(self, fake_clock):
        fake = _FakeProcess(poll_sequence=[None, 0])
        with (
            patch("sequential_model_runner.utils.process.os.killpg") as m_killpg,
            patch(
                "sequential_model_runner.utils.process.os.getpgid",
                return_value=fake.pid,
            ) as m_getpgid,
        ):
            stop_process(fake, timeout=30)
        m_getpgid.assert_called_once_with(fake.pid)
        m_killpg.assert_called_once_with(fake.pid, signal.SIGTERM)
        assert not fake.killed
        assert fake.terminated is False

    def test_kill_escalation_after_timeout(self, fake_clock):
        fake = _FakeProcess(poll_sequence=[None, 0])
        with patch("sequential_model_runner.utils.process.os.killpg") as m_killpg, patch(
            "sequential_model_runner.utils.process.os.getpgid",
            return_value=fake.pid,
        ):
            stop_process(fake, timeout=1)
        assert m_killpg.call_args_list == [
            call(fake.pid, signal.SIGTERM),
            call(fake.pid, signal.SIGKILL),
        ]
        assert not fake.terminated

    def test_raises_timeout_when_process_never_exits(self, fake_clock):
        fake = _FakeProcess(poll_sequence=[None])
        with (
            patch("sequential_model_runner.utils.process.os.killpg") as m_killpg,
            patch(
                "sequential_model_runner.utils.process.os.getpgid",
                return_value=fake.pid,
            ),
            pytest.raises(TimeoutError, match="could not be stopped"),
        ):
            stop_process(fake, timeout=1)
        # SIGTERM first, then escalation to SIGKILL, then TimeoutError.
        assert m_killpg.call_args_list == [
            call(fake.pid, signal.SIGTERM),
            call(fake.pid, signal.SIGKILL),
        ]

    def test_windows_uses_terminate_then_kill(self, fake_clock):
        fake = _FakeProcess(poll_sequence=[None, 0])
        with patch("sequential_model_runner.utils.process.os.name", "nt"):
            stop_process(fake, timeout=1)
        assert fake.terminated
        assert fake.killed