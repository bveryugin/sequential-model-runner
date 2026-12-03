"""Unit tests for the ``hf_hub_download`` wrapper in ``utils/hf.py``."""

from unittest.mock import patch

from sequential_model_runner.utils.hf import hf_download


class TestHfDownload:
    def test_passes_through_defaults(self):
        with patch(
            "sequential_model_runner.utils.hf.hf_hub_download",
            return_value="/cache/models/model.bin",
        ) as m_download:
            path = hf_download("org/repo", "model.bin")
        m_download.assert_called_once_with(
            repo_id="org/repo",
            filename="model.bin",
            revision=None,
            token=None,
        )
        assert path == "/cache/models/model.bin"

    def test_passes_revision_and_token(self):
        with patch(
            "sequential_model_runner.utils.hf.hf_hub_download",
            return_value="/cache/model.bin",
        ) as m_download:
            hf_download("org/repo", "model.bin", revision="v1.2.3", token="hf_secret")
        m_download.assert_called_once_with(
            repo_id="org/repo",
            filename="model.bin",
            revision="v1.2.3",
            token="hf_secret",
        )