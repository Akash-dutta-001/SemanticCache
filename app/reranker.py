
import os
from functools import lru_cache

from sentence_transformers import CrossEncoder


MODEL_NAME = os.getenv(
    "RERANKER_MODEL",
    "cross-encoder/nli-deberta-v3-small"
)

ENTAILMENT_THRESHOLD = float(
    os.getenv("NLI_ENTAILMENT_THRESHOLD", "0.70")
)

MAX_CONTRADICTION_SCORE = float(
    os.getenv("NLI_MAX_CONTRADICTION_SCORE", "0.15")
)


@lru_cache(maxsize=1)
def get_reranker():
    """Load the NLI model once and reuse it."""

    model = CrossEncoder(MODEL_NAME)

    labels = model.model.config.id2label

    label_mapping = {
        str(label).lower(): int(index)
        for index, label in labels.items()
    }

    required_labels = {
        "entailment",
        "contradiction"
    }

    if not required_labels.issubset(label_mapping):
        raise RuntimeError(
            f"Unexpected NLI model labels: {labels}"
        )

    return model, label_mapping


def evaluate_question_pair(
    cached_question: str,
    incoming_question: str
):
    """
    Evaluate semantic equivalence in both directions.

    Both directions must show entailment.
    Contradiction scores must remain below the limit.
    """

    if not cached_question.strip() or not incoming_question.strip():
        return {
            "accepted": False,
            "reason": "empty_question"
        }

    model, labels = get_reranker()

    pairs = [
        (cached_question, incoming_question),
        (incoming_question, cached_question)
    ]

    predictions = model.predict(
        pairs,
        apply_softmax=True,
        show_progress_bar=False
    )

    entailment_index = labels["entailment"]
    contradiction_index = labels["contradiction"]

    forward_entailment = float(
        predictions[0][entailment_index]
    )

    reverse_entailment = float(
        predictions[1][entailment_index]
    )

    forward_contradiction = float(
        predictions[0][contradiction_index]
    )

    reverse_contradiction = float(
        predictions[1][contradiction_index]
    )

    minimum_entailment = min(
        forward_entailment,
        reverse_entailment
    )

    maximum_contradiction = max(
        forward_contradiction,
        reverse_contradiction
    )

    accepted = (
        minimum_entailment >= ENTAILMENT_THRESHOLD
        and maximum_contradiction <= MAX_CONTRADICTION_SCORE
    )

    return {
        "accepted": accepted,
        "forward_entailment": round(forward_entailment, 4),
        "reverse_entailment": round(reverse_entailment, 4),
        "minimum_entailment": round(minimum_entailment, 4),
        "maximum_contradiction": round(maximum_contradiction, 4),
        "reason": "accepted" if accepted else "insufficient_equivalence"
    }


def rerank_candidates(
    incoming_question: str,
    candidates: list
):
    """
    Evaluate Redis candidates and return the safest accepted match.

    Candidate dictionaries must contain:
    question, answer, similarity.
    """

    accepted_candidates = []

    for candidate in candidates:

        result = evaluate_question_pair(
            cached_question=candidate["question"],
            incoming_question=incoming_question
        )

        if not result["accepted"]:
            continue

        accepted_candidates.append({
            **candidate,
            "reranker_score": result["minimum_entailment"],
            "forward_entailment": result["forward_entailment"],
            "reverse_entailment": result["reverse_entailment"],
            "contradiction_score": result["maximum_contradiction"]
        })

    accepted_candidates.sort(
        key=lambda item: (
            item["reranker_score"],
            item["similarity"]
        ),
        reverse=True
    )

    return accepted_candidates

