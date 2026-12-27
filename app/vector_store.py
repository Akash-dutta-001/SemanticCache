
import math
import struct
import hashlib

from redis.commands.search.query import Query
from app.redis_client import redis_client

INDEX_NAME = "semanticcache_idx"
KEY_PREFIX = "semanticcache:"
VECTOR_DIMENSION = 384


def serialize_embedding(embedding):
    """Convert a 384-dimensional embedding into FLOAT32 bytes."""

    if len(embedding) != VECTOR_DIMENSION:
        raise ValueError(
            f"Expected {VECTOR_DIMENSION} dimensions, got {len(embedding)}"
        )

    values = [float(value) for value in embedding]

    if not all(math.isfinite(value) for value in values):
        raise ValueError("Embedding contains non-finite values")

    return struct.pack("<384f", *values)


def generate_cache_key(question):
    """Generate a stable Redis key from a normalized question."""

    normalized = " ".join(question.strip().lower().split())

    question_hash = hashlib.sha256(
        normalized.encode("utf-8")
    ).hexdigest()

    return f"{KEY_PREFIX}{question_hash}"


def store_vector(question, answer, embedding):
    """Insert or update a question in Redis."""

    vector_bytes = serialize_embedding(embedding)

    key = generate_cache_key(question)

    redis_client.hset(
        key,
        mapping={
            "question": question,
            "answer": answer,
            "embedding": vector_bytes,
        },
    )

    return key


def search_similar(query_embedding, k=1):
    """Find nearest semantic matches using Redis Vector Search."""

    if k < 1:
        raise ValueError("k must be at least 1")

    vector_bytes = serialize_embedding(query_embedding)

    query_string = (
        f"*=>[KNN {k} @embedding $vec AS vector_distance]"
    )

    query = (
        Query(query_string)
        .return_fields(
            "question",
            "answer",
            "vector_distance",
        )
        .sort_by("vector_distance", asc=True)
        .paging(0, k)
        .dialect(2)
    )

    results = redis_client.ft(INDEX_NAME).search(
        query,
        query_params={"vec": vector_bytes},
    )

    matches = []

    for document in results.docs:
        distance = float(document.vector_distance)

        matches.append({
            "question": document.question,
            "answer": document.answer,
            "similarity": 1.0 - distance,
        })

    return matches

