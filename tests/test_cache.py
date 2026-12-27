import pytest
from app import cache


@pytest.fixture
def sample_candidates():
    return [
        {
            "question": "What is machine learning?",
            "answer": "Machine learning is a branch of AI.",
            "similarity": 0.91,
        },
        {
            "question": "What is deep learning?",
            "answer": "Deep learning uses neural networks.",
            "similarity": 0.84,
        },
    ]


def test_exact_match_returns_cached_answer(monkeypatch, sample_candidates):
    monkeypatch.setattr(
        cache, "generate_embedding", lambda question: [0.1] * 384
    )
    monkeypatch.setattr(
        cache, "search_similar", lambda embedding, k: sample_candidates
    )

    def should_not_run(*args, **kwargs):
        pytest.fail("Reranker should not run for an exact match")

    monkeypatch.setattr(cache, "rerank_candidates", should_not_run)

    result = cache.get_cached_answer("  WHAT IS MACHINE LEARNING?  ")

    assert result is not None
    assert result["answer"] == "Machine learning is a branch of AI."
    assert result["match_type"] == "exact"
    assert result["reranker_score"] == 1.0


def test_semantic_match_returns_reranked_answer(
    monkeypatch, sample_candidates
):
    monkeypatch.setattr(
        cache, "generate_embedding", lambda question: [0.1] * 384
    )
    monkeypatch.setattr(
        cache, "search_similar", lambda embedding, k: sample_candidates
    )

    def fake_reranker(incoming_question, candidates):
        assert incoming_question == "Explain machine learning."
        return [
            {
                **candidates[0],
                "reranker_score": 0.95,
            }
        ]

    monkeypatch.setattr(cache, "rerank_candidates", fake_reranker)

    result = cache.get_cached_answer("Explain machine learning.")

    assert result is not None
    assert result["answer"] == "Machine learning is a branch of AI."
    assert result["match_type"] == "semantic"
    assert result["reranker_score"] == 0.95


def test_cache_miss_when_no_candidates(monkeypatch):
    monkeypatch.setattr(
        cache, "generate_embedding", lambda question: [0.1] * 384
    )
    monkeypatch.setattr(
        cache, "search_similar", lambda embedding, k: []
    )

    result = cache.get_cached_answer("What is quantum computing?")

    assert result is None


def test_cache_miss_when_reranker_rejects_candidates(
    monkeypatch, sample_candidates
):
    monkeypatch.setattr(
        cache, "generate_embedding", lambda question: [0.1] * 384
    )
    monkeypatch.setattr(
        cache, "search_similar", lambda embedding, k: sample_candidates
    )
    monkeypatch.setattr(
        cache, "rerank_candidates", lambda incoming_question, candidates: []
    )

    result = cache.get_cached_answer("Explain quantum computing.")

    assert result is None


def test_store_answer_saves_vector(monkeypatch):
    stored = {}

    monkeypatch.setattr(
        cache, "generate_embedding", lambda question: [0.2] * 384
    )

    def fake_store_vector(question, answer, embedding):
        stored["question"] = question
        stored["answer"] = answer
        stored["embedding"] = embedding

    monkeypatch.setattr(cache, "store_vector", fake_store_vector)

    result = cache.store_answer(
        "What is AI?",
        "AI is artificial intelligence."
    )

    assert result is True
    assert stored["question"] == "What is AI?"
    assert stored["answer"] == "AI is artificial intelligence."
    assert len(stored["embedding"]) == 384


def test_store_answer_rejects_empty_values():
    with pytest.raises(ValueError):
        cache.store_answer("", "An answer")

    with pytest.raises(ValueError):
        cache.store_answer("A question", "")
