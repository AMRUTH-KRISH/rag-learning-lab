from sentence_transformers import SentenceTransformer
import numpy as np

# ==========================================
# STEP 1: Load the Embedding Model
# ==========================================

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

# ==========================================
# STEP 2: Prepare Sample Sentences
# ==========================================

sentences = [
    "Python is a programming language.",
    "Python is used in artificial intelligence.",
    "I enjoy eating pizza."
]

# ==========================================
# STEP 3: Generate Original Embeddings
# ==========================================

embeddings = model.encode(
    sentences,
    convert_to_numpy=True
)

print("\n========== ORIGINAL EMBEDDINGS ==========\n")

for i, embedding in enumerate(embeddings):

    magnitude = np.linalg.norm(embedding)

    print(f"Sentence {i + 1}: {sentences[i]}")
    print("Vector dimensions:", len(embedding))
    print("Vector magnitude:", magnitude)
    print("First 5 vector values:", embedding[:5])

    print("----------------------------------------")
