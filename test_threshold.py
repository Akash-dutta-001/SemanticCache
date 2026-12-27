from app.embeddings import generate_embedding
from app.vector_store import search_similar

tests = [
    {
        "type": "POSITIVE",
        "query": "Can computers learn from data without explicit programming?",
        "expected": "What is machine learning?"
    },
    {
        "type": "POSITIVE",
        "query": "How do machines identify patterns in information?",
        "expected": "What is machine learning?"
    },
    {
        "type": "POSITIVE",
        "query": "What is the process of teaching computers using examples?",
        "expected": "What is machine learning?"
    },
    {
        "type": "POSITIVE",
        "query": "Define quantum physics.",
        "expected": "Explain quantum mechanics and particle wave duality."
    },
    {
        "type": "NEGATIVE",
        "query": "What is the capital of France?",
        "expected": None
    },
    {
        "type": "NEGATIVE",
        "query": "How do I bake a chocolate cake?",
        "expected": None
    },
    {
        "type": "NEGATIVE",
        "query": "What causes earthquakes?",
        "expected": None
    },
    {
        "type": "NEGATIVE",
        "query": "How do I sort a list in Python?",
        "expected": None
    }
]

thresholds = [0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75]

print("\nSEMANTIC CACHE THRESHOLD CALIBRATION")
print("=" * 75)

results = []

for test in tests:

    query = test["query"]
    expected = test["expected"]

    embedding = generate_embedding(query)
    matches = search_similar(embedding, k=3)

    if not matches:
        print(f"\n{test['type']}: {query}")
        print("No matches found.")
        continue

    best = matches[0]

    correct_match = (
        expected is not None
        and best["question"].strip().lower()
        == expected.strip().lower()
    )

    results.append({
        "type": test["type"],
        "similarity": best["similarity"],
        "correct": correct_match,
        "question": query
    })

    print(f"\nType: {test['type']}")
    print(f"Query: {query}")
    print(f"Best match: {best['question']}")
    print(f"Similarity: {best['similarity']:.4f}")
    print(f"Expected match: {expected}")

    for threshold in thresholds:
        accepted = best["similarity"] >= threshold

        print(
            f"  Threshold {threshold:.2f}: "
            f"{'ACCEPT' if accepted else 'REJECT'}"
        )

print("\n" + "=" * 75)
print("THRESHOLD SUMMARY")

for threshold in thresholds:

    true_positives = 0
    false_positives = 0
    false_negatives = 0
    true_negatives = 0

    for result in results:

        accepted = result["similarity"] >= threshold

        if result["type"] == "POSITIVE":
            if accepted and result["correct"]:
                true_positives += 1
            else:
                false_negatives += 1

        else:
            if accepted:
                false_positives += 1
            else:
                true_negatives += 1

    print(f"\nThreshold: {threshold:.2f}")
    print("Correct matches:", true_positives)
    print("Missed matches:", false_negatives)
    print("False positives:", false_positives)
    print("Correct rejections:", true_negatives)
