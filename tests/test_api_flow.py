import redis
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


def test_cache_storage_failure_returns_generated_answer(client, monkeypatch):
    mock_stats(monkeypatch)

    monkeypatch.setattr(
        main, "get_cached_answer", lambda question: None
    )

    monkeypatch.setattr(
        main, "generate_answer", lambda question: "Generated answer."
    )

    def fail_storage(question, answer):
        raise redis.ConnectionError("Redis unavailable")

    monkeypatch.setattr(main, "store_answer", fail_storage)

    response = client.post(
        "/api/v1/cache/query",
        json={"question": "What is AI?"},
    )

    assert response.status_code == 200
    assert response.json()["cache_status"] == "MISS"
    assert response.json()["answer"] == "Generated answer."
    assert "cache_warning" in response.json()


def test_invalid_request_is_rejected(client):
    response = client.post(
        "/api/v1/cache/query",
        json={"question": "a"},
    )

    assert response.status_code == 422

def test_cache_lookup_failure_falls_back_to_llm(client, monkeypatch):
    def fail_lookup(question):
        raise redis.ConnectionError("Redis unavailable")

    monkeypatch.setattr(main, "get_cached_answer", fail_lookup)
    monkeypatch.setattr(
        main, "generate_answer", lambda question: "Generated answer."
    )
    monkeypatch.setattr(main, "store_answer", lambda question, answer: True)

    response = client.post(
        "/api/v1/cache/query",
        json={"question": "What is machine learning?"},
    )

    assert response.status_code == 200
    assert response.json()["cache_status"] == "MISS"
    assert response.json()["answer"] == "Generated answer."
    assert "cache_warning" in response.json()


def test_stats_failure_does_not_break_query(client, monkeypatch):
    monkeypatch.setattr(main, "get_cached_answer", lambda question: None)
    monkeypatch.setattr(
        main, "generate_answer", lambda question: "Generated answer."
    )
    monkeypatch.setattr(main, "store_answer", lambda question, answer: True)

    def fail_stats(cache_status, latency_ms):
        raise redis.ConnectionError("Redis stats unavailable")

    monkeypatch.setattr(main, "record_cache_request", fail_stats)

    response = client.post(
        "/api/v1/cache/query",
        json={"question": "What is deep learning?"},
    )

    assert response.status_code == 200
    assert response.json()["answer"] == "Generated answer."
    assert response.json()["cache_status"] == "MISS"


def test_health_reports_degraded_when_redis_is_unavailable(
    client, monkeypatch
):
    def fail_connection():
        raise redis.ConnectionError("Redis unavailable")

    monkeypatch.setattr(main, "check_redis_connection", fail_connection)

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "degraded"
    assert response.json()["redis"] == "unavailable"


def test_cache_lookup_failure_returns_lookup_warning(client, monkeypatch):
    monkeypatch.setattr(
        main,
        "get_cached_answer",
        lambda question: (_ for _ in ()).throw(
            redis.ConnectionError("Redis unavailable")
        ),
    )

    monkeypatch.setattr(
        main,
        "generate_answer",
        lambda question: "Generated answer."
    )

    def fail_storage(question, answer):
        raise redis.ConnectionError("Redis unavailable")

    monkeypatch.setattr(main, "store_answer", fail_storage)

    response = client.post(
        "/api/v1/cache/query",
        json={"question": "What is distributed computing?"},
    )

    assert response.status_code == 200
    assert response.json()["cache_status"] == "MISS"
    assert response.json()["answer"] == "Generated answer."
    assert response.json()["cache_warning"] == (
    "Redis lookup unavailable; generated without cache. "
    "Answer generated successfully, but Redis storage was unavailable."
)

def semantic_cache_result():
    return {
        "answer": "A dictionary stores data as key-value pairs.",
        "matched_question": "What is a Python dictionary?",
        "similarity": 0.89,
        "reranker_score": 0.91,
        "match_type": "semantic",
    }


def test_semantic_cache_hit_when_answer_is_relevant(
    client, monkeypatch
):
    mock_stats(monkeypatch)

    monkeypatch.setattr(
        main,
        "get_cached_answer",
        lambda question: semantic_cache_result(),
    )

    monkeypatch.setattr(
        main,
        "evaluate_answer_relevance",
        lambda **kwargs: "RELEVANT",
    )

    def should_not_generate(question):
        pytest.fail("Fresh answer should not be generated")

    monkeypatch.setattr(
        main, "generate_answer", should_not_generate
    )

    response = client.post(
        "/api/v1/cache/query",
        json={"question": "Why are Python dictionaries useful?"},
    )

    assert response.status_code == 200
    assert response.json()["cache_status"] == "HIT"
    assert response.json()["match_type"] == "semantic"
    assert response.json()["answer"] == (
        "A dictionary stores data as key-value pairs."
    )


@pytest.mark.parametrize(
    "relevance",
    ["NOT_RELEVANT", "UNCERTAIN"],
)
def test_semantic_cache_rejection_generates_fresh_answer(
    client, monkeypatch, relevance
):
    mock_stats(monkeypatch)

    monkeypatch.setattr(
        main,
        "get_cached_answer",
        lambda question: semantic_cache_result(),
    )

    monkeypatch.setattr(
        main,
        "evaluate_answer_relevance",
        lambda **kwargs: relevance,
    )

    monkeypatch.setattr(
        main,
        "generate_answer",
        lambda question: "Fresh answer generated.",
    )

    stored = {}

    def fake_store(question, answer):
        stored["question"] = question
        stored["answer"] = answer
        return True

    monkeypatch.setattr(main, "store_answer", fake_store)

    response = client.post(
        "/api/v1/cache/query",
        json={"question": "How does Python manage memory?"},
    )

    assert response.status_code == 200
    assert response.json()["cache_status"] == "MISS"
    assert response.json()["answer"] == "Fresh answer generated."
    assert stored["answer"] == "Fresh answer generated."


def test_relevance_provider_failure_generates_fresh_answer(
    client, monkeypatch
):
    mock_stats(monkeypatch)

    monkeypatch.setattr(
        main,
        "get_cached_answer",
        lambda question: semantic_cache_result(),
    )

    def fail_evaluator(**kwargs):
        raise main.LLMProviderError("Provider unavailable")

    monkeypatch.setattr(
        main, "evaluate_answer_relevance", fail_evaluator
    )

    monkeypatch.setattr(
        main,
        "generate_answer",
        lambda question: "Fresh answer generated.",
    )

    monkeypatch.setattr(
        main, "store_answer", lambda question, answer: True
    )

    response = client.post(
        "/api/v1/cache/query",
        json={"question": "How does Python manage memory?"},
    )

    assert response.status_code == 200
    assert response.json()["cache_status"] == "MISS"
    assert response.json()["answer"] == "Fresh answer generated."
    assert "could not be verified" in response.json()["cache_warning"]

def test_unexpected_relevance_error_generates_fresh_answer(
    client, monkeypatch
):
    mock_stats(monkeypatch)

    monkeypatch.setattr(
        main,
        "get_cached_answer",
        lambda question: semantic_cache_result(),
    )

    def fail_evaluator(**kwargs):
        raise RuntimeError("Unexpected evaluator failure")

    monkeypatch.setattr(
        main,
        "evaluate_answer_relevance",
        fail_evaluator,
    )

    monkeypatch.setattr(
        main,
        "generate_answer",
        lambda question: "Fresh answer generated.",
    )

    monkeypatch.setattr(
        main,
        "store_answer",
        lambda question, answer: True,
    )

    response = client.post(
        "/api/v1/cache/query",
        json={"question": "How does Python manage memory?"},
    )

    assert response.status_code == 200
    assert response.json()["cache_status"] == "MISS"
    assert response.json()["answer"] == "Fresh answer generated."
