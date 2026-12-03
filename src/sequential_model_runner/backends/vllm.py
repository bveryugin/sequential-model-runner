import time

from sequential_model_runner.utils.process import start_process, stop_process
from sequential_model_runner.utils.network import get, post
from sequential_model_runner.constants import DEFAULT_HOST
from sequential_model_runner.backends.base import BackendBase
from sequential_model_runner.config import ModelConfig


class VLLMBackend(BackendBase):

    def __init__(self, python_bin="python", host=DEFAULT_HOST, port=8080):
        self.python_bin = python_bin
        self.host = host
        self.port = port
        self.proc = None

    def start(self, config:ModelConfig):
        cmd = [
            self.python_bin,
            "-m", "vllm.entrypoints.openai.api_server",
            "--model", config.repo_id,
            "--host", self.host,
            "--port", str(self.port),
            "--dtype", config.dtype or "auto",
            "--tensor-parallel-size", str(config.tensor_parallel_size),
        ]

        self.proc = start_process(cmd)
        self._wait()

    def stop(self):
        stop_process(self.proc)

    def health(self):
        try:
            return get(f"http://{self.host}:{self.port}/health").status_code == 200
        except:
            return False

    def chat(self, messages, **kwargs):
        r = post(
            f"http://{self.host}:{self.port}/v1/chat/completions",
            json={"messages": messages, **kwargs},
        )
        return r.json()["choices"][0]["message"]["content"]

    def _wait(self):
        t0 = time.time()
        while time.time() - t0 < 180:
            if self.health():
                return
            time.sleep(1)
        raise RuntimeError("vLLM backend timeout")