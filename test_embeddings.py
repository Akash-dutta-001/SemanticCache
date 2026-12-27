from app.embeddings import generate_embedding

question = "What is machine learning?"

vector = generate_embedding(question)

print("Question:", question)
print("Embedding dimensions:", len(vector))
print("First 5 values:", vector[:5])
