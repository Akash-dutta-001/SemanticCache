
from app.cache import store_answer, get_cached_answer

print("\nTESTING VECTOR SEARCH AFTER UPDATE")
print("=" * 55)

question = "What is machine learning?"

# Store an updated answer
store_answer(
    question,
    "Machine learning enables computers to learn patterns from data."
)

# Search using the exact question
result = get_cached_answer(question)

if result:
    print("\nCACHE HIT")
    print("Matched question:", result["matched_question"])
    print("Similarity:", result["similarity"])
    print("Retrieved answer:", result["answer"])

    if result["answer"] == (
        "Machine learning enables computers to learn patterns from data."
    ):
        print("\nPASS: Updated answer retrieved successfully.")
    else:
        print("\nWARNING: A different cached answer was retrieved.")
else:
    print("\nCACHE MISS")
    print("The updated record was not retrieved.")

print("\nTEST COMPLETED")

