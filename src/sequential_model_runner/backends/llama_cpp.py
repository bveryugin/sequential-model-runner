import time

from sequential_model_runner.constants import DEFAULT_HOST, DEFAULT_LLAMA_PORT
from sequential_model_runner.utils.process import start_process, stop_process
from sequential_model_runner.utils.network import get, post
from sequential_model_runner.backends.base import BackendBase
from sequential_model_runner.config import ModelConfig
from sequential_model_runner.exceptions import BackendStartError, BackendTimeoutError


class LlamaCppBackend(BackendBase):

    def __init__(self, server_path:str, host=DEFAULT_HOST, port=DEFAULT_LLAMA_PORT):
        self.server_path = server_path
        self.host = host
        self.port = port
        self.proc = None

    def build_command(self, config: ModelConfig) -> list:
        """Build the ``llama-server`` command line for *config*.

        ``log_file`` makes the server keep its own log: a process killed by a
        CUDA OOM or an assertion explains the crash there and nowhere else.
        ``extra_args`` is forwarded verbatim so backend flags that this library
        does not model (``--n-ubatch``, ``--no-kv-offload``...) can be tuned
        from the caller's configuration.
        """
        cmd = [
            self.server_path,
            "--model", config.model_path,
            "--host", self.host,
            "--port", str(self.port),
            "--ctx-size", str(config.ctx_size),
            "--n-gpu-layers", str(config.n_gpu_layers),
            "--reasoning", "on" if config.enable_reasoning else "off",
        ]

        if config.mmproj_path:
            cmd += ["--mmproj", config.mmproj_path]

        if config.repeat_penalty is not None:
            cmd += ["--repeat-penalty", str(config.repeat_penalty)]
        if config.presence_penalty is not None:
            cmd += ["--presence-penalty", str(config.presence_penalty)]
        if config.frequency_penalty is not None:
            cmd += ["--frequency-penalty", str(config.frequency_penalty)]

        if config.log_file:
            cmd += ["--log-file", config.log_file]

        cmd += list(config.extra_args or [])

        return cmd

    def start(self, config:ModelConfig):
        self.proc = start_process(self.build_command(config))

        self._wait()

    def stop(self):
        stop_process(self.proc)

    def health(self):
        try:
            return get(f"http://{self.host}:{self.port}/health").status_code == 200
        except:
            return False

    def is_alive(self) -> bool:
        """A dead child process can never become healthy again."""
        if self.proc is not None and self.proc.poll() is not None:
            return False
        return self.health()

    def chat(self, messages, **kwargs):
        r = post(
            f"http://{self.host}:{self.port}/v1/chat/completions",
            json={"messages": messages, **kwargs},
        )
        return r.json()["choices"][0]["message"]["content"]

    def _wait(self):
        t0 = time.time()
        while time.time() - t0 < 300:
            if self.proc is not None and self.proc.poll() is not None:
                raise BackendStartError(
                    "llama-server exited with code "
                    f"{self.proc.returncode} before becoming ready"
                )
            if self.health():
                return
            time.sleep(1)
        raise BackendTimeoutError("llama.cpp backend timeout")
