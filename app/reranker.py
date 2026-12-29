
import os
import re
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


# Opposing operations that should not be treated as equivalent.

OPERATION_CONFLICTS = [
    {"sort", "search"},
    {"encrypt", "decrypt"},
    {"install", "uninstall"},
    {"increase", "decrease"},
    {"encode", "decode"},
    {"add", "remove"},
    {"create", "delete"},
    {"open", "close"},
    {"start", "stop"},
    {"send", "receive"},
    {"upload", "download"},
    {"compress", "extract"},
    {"include", "exclude"},
    {"enable", "disable"},
    {"connect", "disconnect"},

    # Additional opposing operations
    {"backup", "restore"},
    {"save", "delete"},
    {"export", "import"},
    {"lock", "unlock"},
]

NEGATIONS = {
    "not",
    "never",
    "avoid",
    "without",
    "don't",
    "doesn't",
    "didn't",
    "cannot",
    "can't",
}


def tokenize_with_positions(text: str):
    """Return lowercase tokens with their character positions."""
    return [
        (match.group().lower(), match.start())
        for match in re.finditer(r"[a-z']+", text.lower())
    ]


def get_active_operations(question: str):
    """
    Extract recognized operations while ignoring operations
    preceded by a negation within the previous three tokens.

    Supports multiword operations such as 'back up'.
    """
    tokens = tokenize_with_positions(question)
    active = set()

    operation_patterns = {
        "backup": r"\b(?:back[\s-]+up|backup)\b",
    }

    for group in OPERATION_CONFLICTS:
        for operation in group:

            pattern = operation_patterns.get(
                operation,
                rf"\b{re.escape(operation)}\b"
            )

            for match in re.finditer(
                pattern,
                question.lower()
            ):
                previous_words = [
                    token
                    for token, position in tokens
                    if position < match.start()
                ][-3:]

                if any(
                    negation in previous_words
                    for negation in NEGATIONS
                ):
                    continue

                active.add(operation)

    return active

def has_operation_conflict(
    question_a: str,
    question_b: str
):
    """
    Conservatively detect opposing operations.

    Only reject when each question contains exactly one
    recognized active operation and those operations oppose
    each other.
    """
    operations_a = get_active_operations(question_a)
    operations_b = get_active_operations(question_b)

    if len(operations_a) != 1 or len(operations_b) != 1:
        return False, operations_a, operations_b

    operation_a = next(iter(operations_a))
    operation_b = next(iter(operations_b))

    for group in OPERATION_CONFLICTS:
        if operation_a in group and operation_b in group:
            if operation_a != operation_b:
                return True, operations_a, operations_b

    return False, operations_a, operations_b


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
    Evaluate semantic equivalence using:
    1. Conservative operation-conflict detection.
    2. Bidirectional NLI entailment.
    3. Contradiction score limits.
    """
    if (
        not isinstance(cached_question, str)
        or not isinstance(incoming_question, str)
        or not cached_question.strip()
        or not incoming_question.strip()
    ):
        return {
            "accepted": False,
            "reason": "empty_question"
        }

    conflict, operations_a, operations_b = (
        has_operation_conflict(
            cached_question,
            incoming_question
        )
    )

    if conflict:
        return {
            "accepted": False,
            "reason": "operation_conflict",
            "operations_a": sorted(operations_a),
            "operations_b": sorted(operations_b)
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
        "reason": (
            "accepted"
            if accepted
            else "insufficient_equivalence"
        )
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

