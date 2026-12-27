from app.embeddings import generate_embedding
from app.vector_store import search_similar

questions = [
    "What is the difference between machine learning and deep learning?",
    "How does artificial intelligence differ from machine learning?",
    "What are neural networks used for?",
    "What is quantum computing?",
    "How does climate change affect ocean currents?",
    "What are the applications of quantum mechanics?",
    "How does backpropagation work?"
]

print("\nCACHE ANSWER SAFETY DIAGNOSTIC")
print("=" * 80)

for question in questions:

    embedding = generate_embedding(question)
    results = search_similar(embedding, k=1)

    print("\n" + "-" * 80)
    print("USER QUESTION:", question)

    if not results:
        print("CACHE MISS")
        continue

    match = results[0]

    print("MATCHED QUESTION:", match["question"])
    print("SIMILARITY:", round(match["similarity"], 4))
    print("CACHED ANSWER:")
    print(match["answer"])
