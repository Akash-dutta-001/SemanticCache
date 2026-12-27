
from app.embeddings import generate_embedding
from app.vector_store import search_similar, store_vector
from app.reranker import rerank_candidates


CANDIDATE_COUNT = 5


def normalize_question(question: str) -> str:
    """Normalize whitespace and casing for exact matching."""
    return " ".join(question.strip().lower().split())


def get_cached_answer(question: str):
    """
    Retrieve Redis candidates and rerank them using NLI.

    Exact normalized matches are preferred.
    Semantic matches must pass bidirectional NLI checks.
    """

    question_embedding = generate_embedding(question)

    candidates = search_similar(
        question_embedding,
        k=CANDIDATE_COUNT
    )

    if not candidates:
        return None

    normalized_question = normalize_question(question)

    # Exact normalized match: no NLI inference required.
    for candidate in candidates:
        if normalize_question(candidate["question"]) == normalized_question:
            return {
                "answer": candidate["answer"],
                "matched_question": candidate["question"],
                "similarity": candidate["similarity"],
                "reranker_score": 1.0,
                "match_type": "exact"
            }

    # Evaluate the retrieved candidates using NLI.
    accepted_candidates = rerank_candidates(
        incoming_question=question,
        candidates=candidates
    )

    if not accepted_candidates:
        return None

    best_match = accepted_candidates[0]

    return {
        "answer": best_match["answer"],
        "matched_question": best_match["question"],
        "similarity": best_match["similarity"],
        "reranker_score": best_match["reranker_score"],
        "match_type": "semantic"
    }


def store_answer(question: str, answer: str):
    """Generate an embedding and store the answer in Redis."""

    if not question or not answer:
        raise ValueError("Question and answer cannot be empty")

    embedding = generate_embedding(question)

    store_vector(
        question=question,
        answer=answer,
        embedding=embedding
    )

    return True

