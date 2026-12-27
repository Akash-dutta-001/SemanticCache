import pytest
from fastapi.testclient import TestClient

from app import main


@pytest.fixture
def client():
    return TestClient(main.app)


def mock_stats(monkeypatch):
    monkeypatch.setattr(
        main,
        "record_cache_request",
        lambda cache_status, latency_ms: None,
    )


def test_cache_hit(client, monkeypatch):
    mock_stats(monkeypatch)

    monkeypatch.setattr(
        main,
        "get_cached_answer",
        lambda question: {
            "answer": "AI is artificial intelligence.",
            "matched_question": "What is AI?",
            "similarity": 0.99,
            "reranker_score": 1.0,
            "match_type": "exact",
        },
    )

    def should_not_generate(question):
        pytest.fail("LLM should not run on a cache hit")

    monkeypatch.setattr(main, "generate_answer", should_not_generate)

    response = client.post(
        "/api/v1/cache/query",
        json={"question": "What is AI?"},
    )

    assert response.status_code == 200
    assert response.json()["cache_status"] == "HIT"
    assert response.json()["answer"] == "AI is artificial intelligence."


def test_cache_miss_generates_and_stores_answer(client, monkeypatch):
    mock_stats(monkeypatch)

    monkeypatch.setattr(
        main, "get_cached_answer", lambda question: None
    )
    monkeypatch.setattr(
        main, "generate_answer", lambda question: "AI is artificial intelligence."
    )

    stored = {}

    def fake_store(question, answer):
        stored["question"] = question
        stored["answer"] = answer
        return True

    monkeypatch.setattr(main, "store_answer", fake_store)

    response = client.post(
        "/api/v1/cache/query",
        json={"question": "What is AI?"},
    )

    assert response.status_code == 200
    assert response.json()["cache_status"] == "MISS"
    assert response.json()["answer"] == "AI is artificial intelligence."
    assert stored["question"] == "What is AI?"
    assert stored["answer"] == "AI is artificial intelligence."


def test_llm_configuration_failure_does_not_store(client, monkeypatch):
    mock_stats(monkeypatch)

    monkeypatch.setattr(
        main, "get_cached_answer", lambda question: None
    )

    def fail_generation(question):
        raise main.LLMConfigurationError("Missing API configuration")

    monkeypatch.setattr(main, "generate_answer", fail_generation)

    def should_not_store(*args, **kwargs):
        pytest.fail("Failed LLM response must not be stored")

    monkeypatch.setattr(main, "store_answer", should_not_store)

    response = client.post(
        "/api/v1/cache/query",
        json={"question": "What is AI?"},
    )

    assert response.status_code == 503
    assert "Missing API configuration" in response.json()["detail"]


def test_llm_provider_failure_does_not_store(client, monkeypatch):
    mock_stats(monkeypatch)

    monkeypatch.setattr(
        main, "get_cached_answer", lambda question: None
    )

    def fail_generation(question):
        raise main.LLMProviderError("Provider unavailable")

    monkeypatch.setattr(main, "generate_answer", fail_generation)

    def should_not_store(*args, **kwargs):
        pytest.fail("Failed LLM response must not be stored")

    monkeypatch.setattr(main, "store_answer", should_not_store)

    response = client.post(
        "/api/v1/cache/query",
        json={"question": "What is AI?"},
    )

    assert response.status_code == 502
    assert "Provider unavailable" in response.json()["detail"]


def test_cache_storage_failure_returns_503(client, monkeypatch):
    mock_stats(monkeypatch)

    monkeypatch.setattr(
        main, "get_cached_answer", lambda question: None
    )
    monkeypatch.setattr(
        main, "generate_answer", lambda question: "Generated answer."
    )

    def fail_storage(question, answer):
        raise RuntimeError("Redis unavailable")

    monkeypatch.setattr(main, "store_answer", fail_storage)

    response = client.post(
        "/api/v1/cache/query",
        json={"question": "What is AI?"},
    )

    assert response.status_code == 503
    assert response.json()["detail"] == (
        "Answer generated, but cache storage failed."
    )


def test_invalid_request_is_rejected(client):
    response = client.post(
        "/api/v1/cache/query",
        json={"question": "a"},
    )

    assert response.status_code == 422
