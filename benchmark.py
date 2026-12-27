
import json
import time
import urllib.request
import uuid

API_URL = "http://127.0.0.1:8000/api/v1/cache/query"

questions = [
    "Explain quantum mechanics and particle wave duality.",
    "How does photosynthesis convert sunlight into chemical energy?",
    "Describe the economic impact of international trade.",
    "How do neural networks learn through backpropagation?",
    "Explain how ocean currents influence global climate."
]


def send_request(question):

    payload = json.dumps({
        "question": question
    }).encode("utf-8")

    request = urllib.request.Request(
        API_URL,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST"
    )

    start = time.perf_counter()

    with urllib.request.urlopen(request) as response:
        result = json.loads(response.read())

    elapsed = (time.perf_counter() - start) * 1000

    return result, elapsed


print("\nSEMANTIC MATCH DIAGNOSTIC")
print("=" * 55)

for i, question in enumerate(questions, 1):

    result, elapsed = send_request(question)

    print(f"\nQuestion {i}: {question}")
    print(f"Status: {result['cache_status']}")
    print(f"Latency: {elapsed:.3f} ms")

    if result["cache_status"] == "HIT":
        print(f"Matched: {result['matched_question']}")
        print(f"Similarity: {result['similarity']}")

print("\nDiagnostic completed.")

