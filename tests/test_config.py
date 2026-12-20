"""Unit tests for ``config.py``: enums and the ``ModelConfig`` dataclass."""

from sequential_model_runner.config import Backend, ModelConfig, Source


class TestBackendEnum:
    def test_values(self):
        assert Backend.LLAMA_CPP.value == "llama_cpp"
        assert Backend.VLLM.value == "vllm"
        assert Backend.OLLAMA.value == "ollama"

    def test_is_str_enum(self):
        assert Backend.LLAMA_CPP == "llama_cpp"
        assert Backend.VLLM == "vllm"
        assert Backend.OLLAMA == "ollama"

    def test_all_backends_covered(self):
        assert {b.value for b in Backend} == {"llama_cpp", "vllm", "ollama"}


class TestSourceEnum:
    def test_values(self):
        assert Source.LOCAL.value == "local"
        assert Source.HUGGINGFACE.value == "huggingface"

    def test_is_str_enum(self):
        assert Source.LOCAL == "local"
        assert Source.HUGGINGFACE == "huggingface"


class TestModelConfig:
    def test_required_fields(self):
        cfg = ModelConfig(name="m", backend=Backend.LLAMA_CPP, source=Source.LOCAL)
        assert cfg.name == "m"
        assert cfg.backend is Backend.LLAMA_CPP
        assert cfg.source is Source.LOCAL

    def test_defaults(self):
        cfg = ModelConfig(name="m", backend=Backend.OLLAMA, source=Source.LOCAL)
        assert cfg.model_path is None
        assert cfg.mmproj_path is None
        assert cfg.repo_id is None
        assert cfg.filename is None
        assert cfg.mmproj_filename is None
        assert cfg.revision is None
        assert cfg.token is None
        assert cfg.dtype is None
        assert cfg.tensor_parallel_size == 1
        assert cfg.ollama_model is None
        assert cfg.n_gpu_layers == -1
        assert cfg.ctx_size == 8192
        assert cfg.threads == 4
        assert cfg.enable_reasoning is False
        assert cfg.repeat_penalty is None
        assert cfg.presence_penalty is None
        assert cfg.frequency_penalty is None
        assert cfg.extra_args == []

    def test_equality_is_value_based(self):
        a = ModelConfig(
            name="m", backend=Backend.LLAMA_CPP, source=Source.LOCAL,
            extra_args=["--n-gpu-layers", "99"],
        )
        b = ModelConfig(
            name="m", backend=Backend.LLAMA_CPP, source=Source.LOCAL,
            extra_args=["--n-gpu-layers", "99"],
        )
        assert a == b

    def test_mutable_default_isolation(self):
        a = ModelConfig(name="m", backend=Backend.LLAMA_CPP, source=Source.LOCAL)
        b = ModelConfig(name="m", backend=Backend.LLAMA_CPP, source=Source.LOCAL)
        assert a is not b
        a.extra_args.append("--flag")
        assert a.extra_args == ["--flag"]
        assert b.extra_args == []

    def test_all_optional_fields_are_settable(self):
        cfg = ModelConfig(
            name="m",
            backend=Backend.VLLM,
            source=Source.HUGGINGFACE,
            model_path="/m",
            mmproj_path="/mm",
            repo_id="org/repo",
            filename="model.bin",
            mmproj_filename="mmproj.bin",
            revision="v1",
            token="hf_secret",
            dtype="bfloat16",
            tensor_parallel_size=2,
            ollama_model="llama3",
            n_gpu_layers=0,
            ctx_size=2048,
            threads=2,
            enable_reasoning=True,
            repeat_penalty=1.1,
            presence_penalty=0.5,
            frequency_penalty=0.25,
            log_file="/tmp/llama.log",
            extra_args=["--x"],
        )
        assert cfg.model_path == "/m"
        assert cfg.mmproj_path == "/mm"
        assert cfg.repo_id == "org/repo"
        assert cfg.filename == "model.bin"
        assert cfg.mmproj_filename == "mmproj.bin"
        assert cfg.revision == "v1"
        assert cfg.token == "hf_secret"
        assert cfg.dtype == "bfloat16"
        assert cfg.tensor_parallel_size == 2
        assert cfg.ollama_model == "llama3"
        assert cfg.n_gpu_layers == 0
        assert cfg.ctx_size == 2048
        assert cfg.threads == 2
        assert cfg.enable_reasoning is True
        assert cfg.repeat_penalty == 1.1
        assert cfg.presence_penalty == 0.5
        assert cfg.frequency_penalty == 0.25
        assert cfg.log_file == "/tmp/llama.log"
        assert cfg.extra_args == ["--x"]