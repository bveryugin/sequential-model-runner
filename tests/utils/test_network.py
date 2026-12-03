"""Unit tests for the thin ``requests`` wrappers in ``utils/network.py``."""

from unittest.mock import Mock, patch

from sequential_model_runner.utils.network import DEFAULT_HEADERS, get, post


class TestGet:
    def test_defaults_and_returns_response(self):
        response = Mock()
        with (
            patch(
                "sequential_model_runner.utils.network.requests.get",
                return_value=response,
            ) as m_get,
        ):
            result = get("http://example.com")
        m_get.assert_called_once_with(
            "http://example.com", timeout=5, headers=DEFAULT_HEADERS,
        )
        assert result is response

    def test_custom_timeout_and_headers(self):
        response = Mock()
        custom_headers = {"X-Custom": "1"}
        with patch(
            "sequential_model_runner.utils.network.requests.get",
            return_value=response,
        ) as m_get:
            get("http://example.com", timeout=42, headers=custom_headers)
        m_get.assert_called_once_with(
            "http://example.com", timeout=42, headers=custom_headers,
        )


class TestPost:
    def test_defaults_and_returns_response(self):
        response = Mock()
        payload = {"key": "value"}
        with (
            patch(
                "sequential_model_runner.utils.network.requests.post",
                return_value=response,
            ) as m_post,
        ):
            result = post("http://example.com", json=payload)
        m_post.assert_called_once_with(
            "http://example.com", json=payload, timeout=60, headers=DEFAULT_HEADERS,
        )
        assert result is response

    def test_custom_timeout_forwarded(self):
        response = Mock()
        with patch(
            "sequential_model_runner.utils.network.requests.post",
            return_value=response,
        ) as m_post:
            post("http://example.com", json=None, timeout=7200)
        m_post.assert_called_once_with(
            "http://example.com", json=None, timeout=7200, headers=DEFAULT_HEADERS,
        )