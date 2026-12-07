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

# ==========================================
# STEP 4: Normalize Embeddings Manually
# ==========================================

normalized_embeddings_manual = []

for embedding in embeddings:

    magnitude = np.linalg.norm(embedding)

    if magnitude == 0:
        raise ValueError("Cannot normalize a zero vector.")

    normalized_vector = embedding / magnitude

    normalized_embeddings_manual.append(normalized_vector)


normalized_embeddings_manual = np.array(
    normalized_embeddings_manual
)

# ==========================================
# STEP 5: Normalize Using Sentence Transformers
# ==========================================

normalized_embeddings = model.encode(
    sentences,
    normalize_embeddings=True,
    convert_to_numpy=True
)

# ==========================================
# STEP 6: Display Normalized Embeddings
# ==========================================

print("\n========== NORMALIZED EMBEDDINGS ==========\n")

for i, embedding in enumerate(normalized_embeddings):

    magnitude = np.linalg.norm(embedding)

    print(f"Sentence {i + 1}: {sentences[i]}")
    print("Vector dimensions:", len(embedding))
    print("Vector magnitude:", magnitude)
    print("First 5 vector values:", embedding[:5])

    print("----------------------------------------")

# ==========================================
# STEP 7: Compare Manual and Library Normalization
# ==========================================

print("\n========== NORMALIZATION COMPARISON ==========\n")

for i in range(len(sentences)):

    difference = np.max(
        np.abs(
            normalized_embeddings_manual[i]
            - normalized_embeddings[i]
        )
    )

    print(f"Sentence {i + 1}")
    print("Maximum difference:", difference)
    print("----------------------------------------")


# ==========================================
# STEP 8: Verify Normalization
# ==========================================

print("\n========== VERIFICATION ==========\n")

for i, embedding in enumerate(normalized_embeddings):

    magnitude = np.linalg.norm(embedding)

    if np.isclose(magnitude, 1.0):
        print(f"Sentence {i + 1}: Successfully normalized!")

    else:
        print(f"Sentence {i + 1}: Normalization failed!")

print("\nAll experiments completed!")
