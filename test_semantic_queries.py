from app.cache import get_cached_answer

questions = [
    "What is machine learning?",
    "Can computers learn from data without explicit programming?",
    "How do machines identify patterns in information?",
    "Explain how artificial intelligence systems improve through experience.",
    "What is the process of teaching computers using examples?",
]

print("\nSEMANTIC CACHE PARAPHRASE TEST")
print("=" * 65)

for question in questions:
    result = get_cached_answer(question)

    print("\nQuestion:", question)
    print("Result:", repr(result))
    print("-" * 65)

