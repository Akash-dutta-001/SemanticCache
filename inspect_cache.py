
from app.redis_client import redis_client
from app.vector_store import INDEX_NAME
from redis.commands.search.query import Query
from collections import Counter

query = (
    Query("*")
    .return_fields("question", "answer")
    .paging(0, 100)
)

results = redis_client.ft(INDEX_NAME).search(query)

questions = []

print("\nEXISTING SEMANTIC CACHE RECORDS")
print("=" * 60)

for document in results.docs:
    question = document.question
    questions.append(question)

    print("Redis key:", document.id)
    print("Question:", question)
    print("-" * 60)

print("\nTOTAL DOCUMENTS:", len(questions))

counts = Counter(questions)

print("\nDUPLICATE QUESTIONS")

for question, count in counts.items():
    if count > 1:
        print(f"{count} copies: {question}")

