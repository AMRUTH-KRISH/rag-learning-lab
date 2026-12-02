from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

sentences = [
    "Python is a programming language.",
    "Python is used for software development.",
    "I enjoy eating pizza."
]

# Generate embeddings
embeddings = model.encode(sentences)

# Calculate cosine similarity
similarity_matrix = cosine_similarity(embeddings)

print("Similarity Matrix:\n")

print(similarity_matrix)
