
import pytest

from app import reranker


LABELS = {
    "contradiction": 0,
    "entailment": 1,
    "neutral": 2,
}


class FakeNLIModel:
    """Deterministic, symmetric fake NLI model."""

    def predict(self, pairs, **kwargs):
        results = []

        for question_a, question_b in pairs:
            a = question_a.lower()
            b = question_b.lower()

            equivalent = (
                ("sort" in a and "arrange" in b)
                or ("arrange" in a and "sort" in b)
                or (
                    "api" in a
                    and "application programming interface" in b
                )
                or (
                    "application programming interface" in a
                    and "api" in b
                )
                or ("reverse" in a and "backwards" in b)
                or ("backwards" in a and "reverse" in b)
                or ("sort" in a and "sort" in b)
            )

            if equivalent:
                results.append([0.001, 0.998, 0.001])
            else:
                results.append([0.90, 0.02, 0.08])

        return results

def install_fake_model(monkeypatch):
    monkeypatch.setattr(
        reranker,
        "get_reranker",
        lambda: (FakeNLIModel(), LABELS),
    )


# ---------------------------------------------------------
# 1. Opposing operations
# ---------------------------------------------------------

@pytest.mark.parametrize(
    "question_a, question_b",
    [
        ("How do I sort a list?", "How do I search a list?"),
        ("How do I encrypt a file?", "How do I decrypt a file?"),
        ("How do I install Python?", "How do I uninstall Python?"),
        ("How do I increase the value?", "How do I decrease the value?"),
        ("How do I encode text?", "How do I decode text?"),
                (
            "How do I back up my files?",
            "How do I restore my files?",
        ),
        (
            "How do I save a document?",
            "How do I delete a document?",
        ),
        (
            "How do I export data?",
            "How do I import data?",
        ),
        (
            "How do I lock an account?",
            "How do I unlock an account?",
        ),
        ("How do I add an item?", "How do I remove an item?"),
    ],
)
def test_opposing_operations_are_rejected(question_a, question_b):
    conflict, operations_a, operations_b = (
        reranker.has_operation_conflict(question_a, question_b)
    )

    assert conflict is True
    assert operations_a
    assert operations_b


# ---------------------------------------------------------
# 2. Genuine paraphrases
# ---------------------------------------------------------

@pytest.mark.parametrize(
    "question_a, question_b",
    [
        (
            "How do I sort a list?",
            "How can I arrange a list in order?",
        ),
        (
            "What is an API?",
            "What is an application programming interface?",
        ),
        (
            "How do I reverse a string?",
            "How can I make a string go backwards?",
        ),
        (
            "How do I sort numbers?",
            "How can I sort a list of numbers?",
        ),
    ],
)
def test_genuine_paraphrases_reach_nli(
    monkeypatch,
    question_a,
    question_b,
):
    install_fake_model(monkeypatch)

    result = reranker.evaluate_question_pair(
        question_a,
        question_b,
    )

    assert result["accepted"] is True
    assert result["reason"] == "accepted"


# ---------------------------------------------------------
# 3. Conservative operation guard
# ---------------------------------------------------------

@pytest.mark.parametrize(
    "question_a, question_b",
    [
        (
            "How do I avoid backing up my files?",
            "How do I restore my files?",
        ),
        (
            "How do I not export data?",
            "How do I import data?",
        ),
        (
            "How do I save and export a document?",
            "How do I delete a document?",
        ),
        (
            "How do I lock and unlock an account?",
            "How do I unlock an account?",
        ),
        (
            "How do I sort and search a list?",
            "How do I search a list?",
        ),
        (
            "How do I encrypt and decrypt a file?",
            "How do I decrypt a file?",
        ),
        (
            "How do I avoid sorting a list?",
            "How do I search a list?",
        ),
        (
            "How do I not encrypt a file?",
            "How do I decrypt a file?",
        ),
    ],
)
def test_conservative_guard_does_not_block_edge_cases(
    question_a,
    question_b,
):
    conflict, operations_a, operations_b = (
        reranker.has_operation_conflict(question_a, question_b)
    )

    assert conflict is False


# ---------------------------------------------------------
# 4. NLI rejects insufficient equivalence
# ---------------------------------------------------------

def test_nli_rejects_insufficient_equivalence(monkeypatch):
    install_fake_model(monkeypatch)

    result = reranker.evaluate_question_pair(
        "Explain machine learning.",
        "How do I bake a chocolate cake?",
    )

    assert result["accepted"] is False
    assert result["reason"] != "accepted"


# ---------------------------------------------------------
# 5. Empty input validation
# ---------------------------------------------------------

@pytest.mark.parametrize(
    "question_a, question_b",
    [
        ("", "What is Python?"),
        ("What is Python?", ""),
        ("   ", "What is Python?"),
        ("What is Python?", "   "),
    ],
)
def test_empty_question_is_rejected(question_a, question_b):
    result = reranker.evaluate_question_pair(
        question_a,
        question_b,
    )

    assert result["accepted"] is False
    assert result["reason"] == "empty_question"


# ---------------------------------------------------------
# 6. Non-string input validation
# ---------------------------------------------------------

@pytest.mark.parametrize(
    "question_a, question_b",
    [
        (None, "What is Python?"),
        ("What is Python?", None),
        (123, "What is Python?"),
        ("What is Python?", 123),
    ],
)
def test_non_string_question_is_rejected(question_a, question_b):
    result = reranker.evaluate_question_pair(
        question_a,
        question_b,
    )

    assert result["accepted"] is False
    assert result["reason"] == "empty_question"


# ---------------------------------------------------------
# 7. Candidate reranking excludes operation conflicts
# ---------------------------------------------------------

def test_rerank_candidates_excludes_operation_conflict(monkeypatch):
    install_fake_model(monkeypatch)

    candidates = [
        {
            "question": "How do I search a list?",
            "answer": "Search answer",
            "similarity": 0.90,
        },
        {
            "question": "How do I arrange a list in order?",
            "answer": "Sort answer",
            "similarity": 0.85,
        },
    ]

    results = reranker.rerank_candidates(
        "How do I sort a list?",
        candidates,
    )

    assert len(results) == 1
    assert results[0]["question"] == (
        "How do I arrange a list in order?"
    )


# ---------------------------------------------------------
# 8. All rejected candidates return empty list
# ---------------------------------------------------------

def test_rerank_candidates_returns_empty_when_all_rejected(monkeypatch):
    install_fake_model(monkeypatch)

    candidates = [
        {
            "question": "How do I search a list?",
            "answer": "Search answer",
            "similarity": 0.90,
        },
        {
            "question": "How do I decrypt a file?",
            "answer": "Decrypt answer",
            "similarity": 0.80,
        },
    ]

    results = reranker.rerank_candidates(
        "How do I sort a list?",
        candidates,
    )

    assert results == []
