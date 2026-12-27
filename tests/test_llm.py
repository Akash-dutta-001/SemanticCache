import io
import json
import urllib.error

import pytest

from app import llm


def mock_response(payload):
    return io.BytesIO(json.dumps(payload).encode("utf-8"))


def configure_openai(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "test-api-key")
    monkeypatch.setenv("LLM_BASE_URL", "https://api.openai.com/v1")
    monkeypatch.setenv("LLM_MODEL", "gpt-4o-mini")
    monkeypatch.setenv("LLM_TIMEOUT_SECONDS", "45")


def test_generate_answer_success(monkeypatch):
    configure_openai(monkeypatch)

    monkeypatch.setattr(
        llm.urllib.request,
        "urlopen",
        lambda request, timeout: mock_response({
            "choices": [
                {"message": {"content": "Machine learning is a branch of AI."}}
            ]
        }),
    )

    answer = llm.generate_answer("What is machine learning?")

    assert answer == "Machine learning is a branch of AI."


def test_missing_openai_api_key(monkeypatch):
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.setenv("LLM_BASE_URL", "https://api.openai.com/v1")

    with pytest.raises(llm.LLMConfigurationError):
        llm.generate_answer("What is AI?")


def test_provider_http_error(monkeypatch):
    configure_openai(monkeypatch)

    def raise_http_error(request, timeout):
        raise urllib.error.HTTPError(
            request.full_url, 500, "Server Error", {}, None
        )

    monkeypatch.setattr(
        llm.urllib.request, "urlopen", raise_http_error
    )

    with pytest.raises(llm.LLMProviderError):
        llm.generate_answer("What is AI?")


def test_provider_connection_error(monkeypatch):
    configure_openai(monkeypatch)

    def raise_url_error(request, timeout):
        raise urllib.error.URLError("Connection failed")

    monkeypatch.setattr(
        llm.urllib.request, "urlopen", raise_url_error
    )

    with pytest.raises(llm.LLMProviderError):
        llm.generate_answer("What is AI?")


def test_empty_provider_response(monkeypatch):
    configure_openai(monkeypatch)

    monkeypatch.setattr(
        llm.urllib.request,
        "urlopen",
        lambda request, timeout: mock_response({"choices": []}),
    )

    with pytest.raises(llm.LLMProviderError):
        llm.generate_answer("What is AI?")


def test_invalid_provider_response(monkeypatch):
    configure_openai(monkeypatch)

    monkeypatch.setattr(
        llm.urllib.request,
        "urlopen",
        lambda request, timeout: mock_response({"unexpected": "response"}),
    )

    with pytest.raises(llm.LLMProviderError):
        llm.generate_answer("What is AI?")
