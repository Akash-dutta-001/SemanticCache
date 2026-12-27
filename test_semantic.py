
from app.cache import get_cached_answer, store_answer
from app.embeddings import generate_embedding
from app.vector_store import search_similar

print("\nSEMANTIC CACHE VERIFICATION")
print("=" * 55)

# Seed one known question and answer
original_question = "What is machine learning?"

original_answer = (
    "Machine learning is a branch of artificial intelligence "
    "that enables computers to learn patterns from data."
)

print("\nSTEP 1: Storing original question")

store_answer(original_question, original_answer)

print("Stored:", original_question)

# Test different types of queries
test_questions = [
    ("Exact match", "What is machine learning?"),

    ("Semantic match", "Can you explain how machines learn from data?"),

    ("Unrelated question", "How does photosynthesis work?")
]

print("\nSTEP 2: Testing cache retrieval")
print("=" * 55)

for test_type, question in test_questions:

    print(f"\nTest: {test_type}")
    print("Question:", question)

    embedding = generate_embedding(question)

    nearest = search_similar(embedding, k=1)

    result = get_cached_answer(question)

    if nearest:
        print("Nearest question:", nearest[0]["question"])
        print("Similarity:", round(nearest[0]["similarity"], 4))

    if result:
        print("Status: CACHE HIT")
        print("Answer:", result["answer"])
    else:
        print("Status: CACHE MISS")

    print("-" * 55)

