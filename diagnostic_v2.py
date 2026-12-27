
from app.embeddings import generate_embedding
from app.vector_store import search_similar

questions = [
    "Can you explain how machines learn from data?",
    "How does photosynthesis work?",
    "How do binary search trees work?",
    "What causes earthquakes?",
    "Explain object-oriented programming."
]

print("\nSEMANTIC SIMILARITY DIAGNOSTIC V2")
print("=" * 60)

for question in questions:
    embedding = generate_embedding(question)

    results = search_similar(embedding, k=5)

    print(f"\nQuery: {question}")
    print("-" * 60)

    for result in results:
        print("Matched:", result["question"])
        print("Similarity:", round(result["similarity"], 4))
        print()

