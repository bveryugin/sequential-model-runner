"""Unit tests for the ``exceptions.py`` hierarchy."""

import pytest

from sequential_model_runner.exceptions import (
    BackendStartError,
    BackendTimeoutError,
    InvalidConfigError,
    ModelAlreadyLoadedError,
    ModelRunnerError,
    NoModelLoadedError,
)

ALL_EXCEPTIONS = [
    ModelAlreadyLoadedError,
    NoModelLoadedError,
    BackendStartError,
    BackendTimeoutError,
    InvalidConfigError,
]


class TestExceptionHierarchy:
    def test_root_is_an_exception(self):
        assert issubclass(ModelRunnerError, Exception)

    def test_all_exceptions_subclass_root(self):
        for exc in ALL_EXCEPTIONS:
            assert issubclass(exc, ModelRunnerError), exc

    def test_all_exceptions_independent(self):
        # Each concrete error is directly usable on its own.
        for exc in ALL_EXCEPTIONS:
            err = exc("boom")
            assert str(err) == "boom"


class TestRaising:
    def test_individual_exceptions_raise(self):
        for exc in ALL_EXCEPTIONS:
            with pytest.raises(exc):
                raise exc()

    def test_catchable_via_root(self):
        for exc in ALL_EXCEPTIONS:
            with pytest.raises(ModelRunnerError):
                raise exc()