from app.embeddings import generate_embedding
from app.vector_store import search_similar

questions = [
    "What is machine learning?",
    "Can computers learn from data without explicit programming?",
    "How do machines identify patterns in information?",
    "Explain how artificial intelligence systems improve through experience.",
    "What is the process of teaching computers using examples?",
    "What is quantum mechanics?"
]

print("\nREDIS KNN SEARCH DIAGNOSTIC")
print("=" * 70)

for question in questions:
    embedding = generate_embedding(question)

    results = search_similar(embedding, k=3)

    print(f"\nQuery: {question}")

    if not results:
        print("No results found.")
        continue

    for index, result in enumerate(results, start=1):
        print(f"\nMatch {index}:")
        print("Stored question:", result["question"])
        print("Similarity:", round(result["similarity"], 4))

