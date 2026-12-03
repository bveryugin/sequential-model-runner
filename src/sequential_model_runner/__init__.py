from importlib.metadata import PackageNotFoundError, version

from .runner import SequentialModelRunner
from .config import ModelConfig, Backend, Source

try:
    __version__ = version("sequential-model-runner")
except PackageNotFoundError:  # pragma: no cover - only when running uninstalled
    __version__ = "0.1.0"

__all__ = [
    "SequentialModelRunner",
    "ModelConfig",
    "Backend",
    "Source",
]