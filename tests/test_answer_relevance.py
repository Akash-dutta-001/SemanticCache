
import pytest

from app import answer_relevance


def test_relevant_answer(monkeypatch):
    monkeypatch.setattr(
        answer_relevance,
        "generate_answer",
        lambda prompt: "RELEVANT",
    )

    result = answer_relevance.evaluate_answer_relevance(
        incoming_question="Why are dictionaries used in Python?",
        cached_question="What is the purpose of a Python dictionary?",
        cached_answer="Dictionaries store data as key-value pairs.",
    )

    assert result == "RELEVANT"


def test_not_relevant_answer(monkeypatch):
    monkeypatch.setattr(
        answer_relevance,
        "generate_answer",
        lambda prompt: "NOT_RELEVANT",
    )

    result = answer_relevance.evaluate_answer_relevance(
        incoming_question="How does authorization work?",
        cached_question="How does authentication work?",
        cached_answer="Authentication verifies a user's identity.",
    )

    assert result == "NOT_RELEVANT"


def test_uncertain_answer(monkeypatch):
    monkeypatch.setattr(
        answer_relevance,
        "generate_answer",
        lambda prompt: "UNCERTAIN",
    )

    result = answer_relevance.evaluate_answer_relevance(
        incoming_question="How does Redis choose keys for eviction?",
        cached_question="What is Redis?",
        cached_answer="Redis is an in-memory data store.",
    )

    assert result == "UNCERTAIN"


def test_invalid_response_returns_uncertain(monkeypatch):
    monkeypatch.setattr(
        answer_relevance,
        "generate_answer",
        lambda prompt: "The answer is relevant.",
    )

    result = answer_relevance.evaluate_answer_relevance(
        incoming_question="What is Python?",
        cached_question="Explain Python.",
        cached_answer="Python is a programming language.",
    )

    assert result == "UNCERTAIN"


@pytest.mark.parametrize(
    "incoming,cached_question,cached_answer",
    [
        ("", "Question", "Answer"),
        ("Question", "", "Answer"),
        ("Question", "Question", ""),
        (None, "Question", "Answer"),
    ],
)
def test_invalid_inputs(
    incoming,
    cached_question,
    cached_answer,
):
    with pytest.raises(ValueError):
        answer_relevance.evaluate_answer_relevance(
            incoming,
            cached_question,
            cached_answer,
        )


def test_provider_error_propagates(monkeypatch):
    def fail_provider(prompt):
        raise answer_relevance.LLMProviderError(
            "Provider unavailable"
        )

    monkeypatch.setattr(
        answer_relevance,
        "generate_answer",
        fail_provider,
    )

    with pytest.raises(
        answer_relevance.LLMProviderError
    ):
        answer_relevance.evaluate_answer_relevance(
            "What is Python?",
            "Explain Python.",
            "Python is a programming language.",
        )
