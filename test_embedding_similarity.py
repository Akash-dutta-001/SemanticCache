from app.embeddings import generate_embedding, cosine_similarity

original = "What is machine learning?"

questions = [
    "Can computers learn from data without explicit programming?",
    "How do machines identify patterns in information?",
    "Explain how artificial intelligence systems improve through experience.",
    "What is the process of teaching computers using examples?",
    "What is quantum mechanics?"
]

original_embedding = generate_embedding(original)

print("\nEMBEDDING SIMILARITY DIAGNOSTIC")
print("=" * 65)

for question in questions:
    embedding = generate_embedding(question)

    similarity = cosine_similarity(
        original_embedding,
        embedding
    )

    print("\nQuestion:", question)
    print("Cosine similarity:", round(similarity, 4))

