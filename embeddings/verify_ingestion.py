from pathlib import Path

import chromadb

from sentence_transformers import SentenceTransformer


# ==========================================
# STEP 1: CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

CHROMA_PATH = BASE_DIR / "chroma_db"

COLLECTION_NAME = "rag_learning_pdf_chunks"

SOURCE_NAME = "CNN.pdf"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


# ==========================================
# STEP 2: CONNECT TO CHROMADB
# ==========================================

client = chromadb.PersistentClient(
    path=str(CHROMA_PATH)
)

print("Connected to ChromaDB!")


# ==========================================
# STEP 3: RETRIEVE EXISTING COLLECTION
# ==========================================

collection = client.get_collection(
    name=COLLECTION_NAME
)

print("Collection:", collection.name)

print("Total records:", collection.count())


# ==========================================
# STEP 4: VERIFY STORED RECORDS
# ==========================================

print("\n========== RECORD VERIFICATION ==========\n")

stored_records = collection.get(
    where={
        "source": SOURCE_NAME
    },
    include=[
        "documents",
        "metadatas",
        "embeddings"
    ]
)

record_count = len(stored_records["ids"])

print("Records belonging to", SOURCE_NAME, ":", record_count)


if record_count == 0:

    raise ValueError(
        "No records found for the specified PDF. "
        "Run ingest_pdf.py first."
    )


# Display first three records

for i in range(min(3, record_count)):

    print("\nRecord ID:", stored_records["ids"][i])

    print("Document:", stored_records["documents"][i])

    print("Metadata:", stored_records["metadatas"][i])

    print(
        "Embedding Dimensions:",
        len(stored_records["embeddings"][i])
    )

    print("----------------------------------------")


# ==========================================
# STEP 5: LOAD EMBEDDING MODEL
# ==========================================

print("\nLoading embedding model...")

model = SentenceTransformer(MODEL_NAME)

print("Embedding model loaded successfully!")


# ==========================================
# STEP 6: GENERATE QUERY EMBEDDING
# ==========================================

query = "What is the main topic discussed in this PDF?"

query_embedding = model.encode(
    [query],
    normalize_embeddings=True
).tolist()


# ==========================================
# STEP 7: PERFORM SEMANTIC SEARCH
# ==========================================

results = collection.query(

    query_embeddings=query_embedding,

    n_results=min(3, record_count),

    where={
        "source": SOURCE_NAME
    }
)


# ==========================================
# STEP 8: DISPLAY SEARCH RESULTS
# ==========================================

print("\n========== SEMANTIC SEARCH RESULTS ==========\n")


for i in range(len(results["ids"][0])):

    print("Document ID:", results["ids"][0][i])

    print("Content:", results["documents"][0][i])

    print("Metadata:", results["metadatas"][0][i])

    print("Cosine Distance:", results["distances"][0][i])

    print("----------------------------------------")


print("\nChromaDB verification completed successfully!")
