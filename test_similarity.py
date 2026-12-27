from app.embeddings import (
    generate_embedding,
    cosine_similarity
)

# Two semantically similar questions
question1 = "What is machine learning?"

question2 = "Explain machine learning to me."

# An unrelated question
question3 = "How do I cook pasta?"

# Generate embeddings
vector1 = generate_embedding(question1)
vector2 = generate_embedding(question2)
vector3 = generate_embedding(question3)

# Calculate similarities
similarity_1 = cosine_similarity(vector1, vector2)
similarity_2 = cosine_similarity(vector1, vector3)

print("\nSemantic Similarity Results")

print("----------------------------")

print("Question 1:", question1)
print("Question 2:", question2)

print("Similarity:", round(similarity_1, 4))

print("----------------------------")

print("Question 1:", question1)
print("Question 3:", question3)

print("Similarity:", round(similarity_2, 4))
