
from redis.commands.search.query import Query

from app.redis_client import redis_client
from app.vector_store import generate_cache_key

question = "What is machine learning?"

expected_key = generate_cache_key(question)

query = (
    Query("*")
    .return_fields("question", "answer")
    .paging(0, 100)
)

results = redis_client.ft("semanticcache_idx").search(query)

print("\nMACHINE LEARNING DUPLICATE INSPECTION")
print("=" * 65)

for document in results.docs:
    stored_question = document.question

    normalized = " ".join(
        stored_question.strip().lower().split()
    )

    target = " ".join(question.strip().lower().split())

    if normalized == target:
        print("\nRedis key:", document.id)
        print("Is current deterministic key:", document.id == expected_key)
        print("Question:", stored_question)
        print("Answer:", document.answer)
        print("-" * 65)

print("\nInspection completed. No records were modified.")


