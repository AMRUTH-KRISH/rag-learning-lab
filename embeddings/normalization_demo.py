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
