from sentence_transformers import SentenceTransformer
import numpy as np

# ==========================================
# STEP 1: Load the Embedding Model
# ==========================================

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)
