"""The public API surface must stay exactly as documented in ``__all__``."""

import sequential_model_runner


def test_all_exports_exist():
    assert sequential_model_runner.__all__ == [
        "SequentialModelRunner",
        "ModelConfig",
        "Backend",
        "Source",
    ]
    for name in sequential_model_runner.__all__:
        assert hasattr(sequential_model_runner, name), name