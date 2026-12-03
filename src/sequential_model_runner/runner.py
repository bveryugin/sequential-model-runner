from sequential_model_runner.config import Backend, Source, ModelConfig
from sequential_model_runner.exceptions import *
from sequential_model_runner.utils.hf import hf_download
from sequential_model_runner.backends.llama_cpp import LlamaCppBackend
from sequential_model_runner.backends.vllm import VLLMBackend
from sequential_model_runner.backends.ollama import OllamaBackend

import logging
logger = logging.getLogger(__name__)

class SequentialModelRunner:
    _instance = None  # singleton instance

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self, llama_server_path="llama-server", vllm_python_bin="python"):
        # Prevent reinitialization if already initialized
        if hasattr(self, '_initialized') and self._initialized:
            return

        self.backend = None
        self.config = None
        self.llama_server_path = llama_server_path
        self.vllm_python_bin = vllm_python_bin
        self._initialized = True

    # ------------------------
    # context manager
    # ------------------------

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.unload_model()
        # Do not suppress exceptions
        return False

    # ------------------------
    # load
    # ------------------------

    def load_model(self, config: ModelConfig):
        logger.debug(f"loading model {config.name}")

        if self.backend:
            raise ModelAlreadyLoadedError()

        if config.source == Source.HUGGINGFACE:
            self._resolve_hf(config)

        if config.backend == Backend.LLAMA_CPP:
            self.backend = LlamaCppBackend(server_path=self.llama_server_path)
        elif config.backend == Backend.VLLM:
            self.backend = VLLMBackend(python_bin=self.vllm_python_bin)
        elif config.backend == Backend.OLLAMA:
            self.backend = OllamaBackend()
        else:
            raise InvalidConfigError()

        self.backend.start(config)
        self.config = config

    # ------------------------
    # unload
    # ------------------------

    def unload_model(self):
        logger.debug(f"unloading model")

        if self.backend:
            self.backend.stop()
        self.backend = None
        self.config = None

    # ------------------------
    # health / crash recovery
    # ------------------------

    def health(self) -> bool:
        """Whether the loaded model answers its health endpoint."""
        if not self.backend:
            return False
        return bool(self.backend.health())

    def is_alive(self) -> bool:
        """Whether the served model can take a request right now.

        Unlike :meth:`health`, a backend whose child process has died reports
        ``False`` even if a stale endpoint still answers.
        """
        if not self.backend:
            return False
        return bool(self.backend.is_alive())

    def restart(self) -> None:
        """Reload the current model, e.g. after the backend process crashed.

        The model configuration is kept, so the same server starts again. The
        call raises :class:`NoModelLoadedError` when nothing is loaded.
        """
        if not self.config:
            raise NoModelLoadedError()

        config = self.config
        logger.debug(f"restarting model {config.name}")
        self.unload_model()
        self.load_model(config)

    # ------------------------
    # chat
    # ------------------------

    def chat(self, messages, **kwargs):
        if not self.backend:
            raise NoModelLoadedError()

        if isinstance(self.backend, OllamaBackend):
            return self.backend.chat(
                messages,
                model=self.config.ollama_model,
                **kwargs,
            )

        return self.backend.chat(messages, **kwargs)

    # ------------------------
    # hf resolve
    # ------------------------

    def _resolve_hf(self, config: ModelConfig):
        config.model_path = hf_download(
            config.repo_id,
            config.filename,
            config.revision,
            config.token,
        )

        if config.mmproj_filename:
            config.mmproj_path = hf_download(
                config.repo_id,
                config.mmproj_filename,
                config.revision,
                config.token,
            )