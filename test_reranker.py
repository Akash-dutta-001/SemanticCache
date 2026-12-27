from app.reranker import evaluate_question_pair

tests = [
    (
        "What is machine learning?",
        "What is machine learning?"
    ),
    (
        "Explain machine learning.",
        "Explain machine learning."
    ),
    (
        "What is machine learning?",
        "Define machine learning."
    ),
    (
        "What is the definition of machine learning?",
        "Explain what machine learning means."
    ),
    (
        "How does machine learning work?",
        "Explain how machine learning works."
    ),
    (
        "What is deep learning?",
        "How is machine learning different from deep learning?"
    ),
]

for first, second in tests:
    print("\nQuestion 1:", first)
    print("Question 2:", second)
    print("Result:", evaluate_question_pair(first, second))
