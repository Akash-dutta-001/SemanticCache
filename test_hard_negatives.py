from app.embeddings import generate_embedding
from app.vector_store import search_similar

questions = [
    "What is the difference between machine learning and deep learning?",
    "How does artificial intelligence differ from machine learning?",
    "What are neural networks used for?",
    "How do computers store information?",
    "What is quantum computing?",
    "How does climate change affect ocean currents?",
    "What is international trade?",
    "How can I implement binary search in Python?",
    "What are the applications of quantum mechanics?",
    "How does backpropagation work?"
]

thresholds = [0.28, 0.30, 0.32, 0.33, 0.35, 0.38, 0.40]

print("\nHARD NEGATIVE / RELATED QUESTION TEST")
print("=" * 70)

for question in questions:

    embedding = generate_embedding(question)
    results = search_similar(embedding, k=3)

    print(f"\nQuery: {question}")

    if not results:
        print("No results")
        continue

    for result in results:
        print(
            f"Match: {result['question']} | "
            f"Similarity: {result['similarity']:.4f}"
        )

    score = results[0]["similarity"]

    print("Threshold decisions:")

    for threshold in thresholds:
        decision = "ACCEPT" if score >= threshold else "REJECT"

        print(f"  {threshold:.2f}: {decision}")
