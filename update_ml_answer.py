from app.redis_client import redis_client
from app.vector_store import generate_cache_key

question = "What is machine learning?"

key = generate_cache_key(question)

updated_answer = (
    "Machine learning is a branch of artificial intelligence "
    "that enables computers to learn patterns from data."
)

if not redis_client.exists(key):
    raise RuntimeError("Deterministic record not found!")

redis_client.hset(
    key,
    mapping={
        "answer": updated_answer
    }
)

print("Deterministic record updated successfully!")
print("Redis key:", key)
print("Updated answer:", updated_answer)
