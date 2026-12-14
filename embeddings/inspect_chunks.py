from pathlib import Path
import chromadb


# Database configuration

BASE_DIR = Path(__file__).resolve().parent

CHROMA_PATH = BASE_DIR / "chroma_db"

COLLECTION_NAME = "rag_learning_pdf_chunks"

SOURCE_NAME = "CNN.pdf"


# Connect to ChromaDB

client = chromadb.PersistentClient(
    path=str(CHROMA_PATH)
)

collection = client.get_collection(
    name=COLLECTION_NAME
)


# Retrieve all records belonging to CNN.pdf

results = collection.get(
    where={"source": SOURCE_NAME},
    include=[
        "documents",
        "metadatas"
    ]
)


# Display records

print("\n========== STORED DOCUMENT CHUNKS ==========\n")

print("Total chunks:", len(results["ids"]))

for i in range(len(results["ids"])):

    print("\nChunk ID:", results["ids"][i])

    print("Content:", results["documents"][i])

    print("Metadata:", results["metadatas"][i])

    print("------------------------------------------")
