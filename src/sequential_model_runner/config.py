from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, List


class Backend(str, Enum):
    LLAMA_CPP = "llama_cpp"
    VLLM = "vllm"
    OLLAMA = "ollama"


class Source(str, Enum):
    LOCAL = "local"
    HUGGINGFACE = "huggingface"


@dataclass
class ModelConfig:
    name: str
    backend: Backend
    source: Source

    # local
    model_path: Optional[str] = None
    mmproj_path: Optional[str] = None

    # HF
    repo_id: Optional[str] = None
    filename: Optional[str] = None
    mmproj_filename: Optional[str] = None
    revision: Optional[str] = None
    token: Optional[str] = None

    # vLLM
    dtype: Optional[str] = None
    tensor_parallel_size: int = 1

    # Ollama
    ollama_model: Optional[str] = None

    # runtime
    n_gpu_layers: int = -1
    ctx_size: int = 8192
    threads: int = 4
    enable_reasoning: bool = False
    repeat_penalty: Optional[float] = None
    presence_penalty: Optional[float] = None
    frequency_penalty: Optional[float] = None

    # llama.cpp diagnostics: when set, the server writes its own log to this
    # file. A backend that dies mid-request (OOM, assertion) explains itself
    # only there; without it the crash reason is lost.
    log_file: Optional[str] = None

    extra_args: List[str] = field(default_factory=list)