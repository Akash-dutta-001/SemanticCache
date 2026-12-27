
from app.cache import store_answer
from app.redis_client import redis_client
from app.vector_store import generate_cache_key

question = "What is machine learning?"

print("\nTESTING CACHE DEDUPLICATION")
print("=" * 50)

key = generate_cache_key(question)

before = redis_client.exists(key)

store_answer(
    question,
    "Updated answer for machine learning."
)

after_first = redis_client.exists(key)

store_answer(
    question,
    "Another updated answer for machine learning."
)

after_second = redis_client.exists(key)

print("Redis key:", key)
print("Existed before:", bool(before))
print("Exists after first insert:", bool(after_first))
print("Exists after second insert:", bool(after_second))

record = redis_client.hgetall(key)

# Handle both bytes and string responses
question_value = record.get("question") or record.get(b"question")
answer_value = record.get("answer") or record.get(b"answer")

if isinstance(question_value, bytes):
    question_value = question_value.decode("utf-8")

if isinstance(answer_value, bytes):
    answer_value = answer_value.decode("utf-8")

print("Stored question:", question_value)
print("Stored answer:", answer_value)

print("\nTEST COMPLETED")

