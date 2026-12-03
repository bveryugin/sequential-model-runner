import logging
from typing import Optional

from sequential_model_runner.constants import DEFAULT_HOST, DEFAULT_OLLAMA_PORT
from sequential_model_runner.utils.network import get, post
from sequential_model_runner.exceptions import BackendStartError
from sequential_model_runner.backends.base import BackendBase
from sequential_model_runner.config import ModelConfig


logger = logging.getLogger(__name__)


class OllamaBackend(BackendBase):
    """
    External Ollama daemon adapter.

    start()  -> ensure model exists + warm-load
    stop()   -> unload model from memory
    """

    def __init__(
        self,
        host: str = DEFAULT_HOST,
        port: int = DEFAULT_OLLAMA_PORT,
    ):
        self.base = f"http://{host}:{port}"
        self.loaded_model: Optional[str] = None

    # ---------------------------------------------------------
    # lifecycle
    # ---------------------------------------------------------

    def start(self, config:ModelConfig):
        """
        Prepare Ollama model for inference.
        """

        model = config.ollama_model or config.name

        if not model:
            raise BackendStartError(
                "ollama_model must be specified"
            )

        if not self.health():
            raise BackendStartError(
                f"Ollama daemon unavailable: {self.base}"
            )

        self._ensure_model_present(model)
        self._warm_load(model)

        self.loaded_model = model

        logger.info(
            "Ollama model loaded: %s",
            model,
        )

    def stop(self):
        """
        Explicitly unload model from memory.
        """

        if not self.loaded_model:
            return

        model = self.loaded_model

        try:
            post(
                f"{self.base}/api/generate",
                json={
                    "model": model,
                    "prompt": "",
                    "stream": False,
                    "keep_alive": 0,
                },
                timeout=60,
            )

            logger.info(
                "Ollama model unloaded: %s",
                model,
            )

        except Exception as e:
            logger.warning(
                "Failed to unload Ollama model %s: %s",
                model,
                e,
            )

        finally:
            self.loaded_model = None

    # ---------------------------------------------------------
    # status
    # ---------------------------------------------------------

    def health(self) -> bool:
        try:
            r = get(
                f"{self.base}/api/tags",
                timeout=5,
            )
            return r.status_code == 200
        except Exception:
            return False

    # ---------------------------------------------------------
    # inference
    # ---------------------------------------------------------

    def chat(self, messages, model=None, **kwargs):
        model_name = model or self.loaded_model

        if not model_name:
            raise RuntimeError(
                "No Ollama model loaded"
            )

        r = post(
            f"{self.base}/api/chat",
            json={
                "model": model_name,
                "messages": messages,
                "stream": False,
                **kwargs,
            },
            timeout=3600,
        )
        r.raise_for_status()

        data = r.json()

        return data["message"]["content"]

    # ---------------------------------------------------------
    # internals
    # ---------------------------------------------------------

    def _ensure_model_present(self, model: str):
        """
        Check model exists locally, otherwise pull.
        """

        r = get(
            f"{self.base}/api/tags",
            timeout=30,
        )
        r.raise_for_status()

        data = r.json()

        installed = {
            m["name"]
            for m in data.get("models", [])
        }

        if model in installed:
            return

        logger.info(
            "Pulling Ollama model: %s",
            model,
        )

        r = post(
            f"{self.base}/api/pull",
            json={
                "name": model,
                "stream": False,
            },
            timeout=7200,
        )
        r.raise_for_status()

    def _warm_load(self, model: str):
        """
        Force model into memory.
        """

        logger.info(
            "Warming Ollama model: %s",
            model,
        )

        r = post(
            f"{self.base}/api/generate",
            json={
                "model": model,
                "prompt": "",
                "stream": False,
                "keep_alive": "30m",
            },
            timeout=600,
        )
        r.raise_for_status()