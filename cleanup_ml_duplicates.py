from app.redis_client import redis_client
from app.vector_store import generate_cache_key

question = "What is machine learning?"

expected_key = generate_cache_key(question)

legacy_keys = [
    "semanticcache:9ee4d17c30e44129a28e35283aca9280",
    "semanticcache:b5ad08ca1be24376a3152793fd14135d",
]

print("\nCLEANING LEGACY DUPLICATES")
print("=" * 60)

# Verify the current record exists
if not redis_client.exists(expected_key):
    raise RuntimeError("Current deterministic record is missing!")

current = redis_client.hgetall(expected_key)

print("\nPreserving current record:")
print("Key:", expected_key)
print("Answer:", current.get("answer"))

# Delete only explicitly identified legacy records
for key in legacy_keys:
    if redis_client.exists(key):
        redis_client.delete(key)
        print("\nDeleted:", key)
    else:
        print("\nAlready absent:", key)

print("\nCleanup completed!")
