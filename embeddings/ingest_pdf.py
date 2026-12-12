from pathlib import Path

import chromadb

from sentence_transformers import SentenceTransformer

from pdf_pipeline import process_pdf


# ==========================================
# STEP 1: CONFIGURATION
# ==========================================

# Get the directory containing this Python file
BASE_DIR = Path(__file__).resolve().parent

# PDF location
PDF_PATH = (
    BASE_DIR
    / "sample_pdfs"
    / "CNN.pdf"
)

# ChromaDB storage location
CHROMA_PATH = (
    BASE_DIR
    / "chroma_db"
)

# ChromaDB collection name
COLLECTION_NAME = "rag_learning_pdf_chunks"

# Embedding model
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# Number of chunks processed per batch
BATCH_SIZE = 64


# ==========================================
# STEP 2: INITIALIZE CHROMADB
# ==========================================

def initialize_vector_database():

    # Create database directory if it doesn't exist
    CHROMA_PATH.mkdir(
        parents=True,
        exist_ok=True
    )

    # Create persistent ChromaDB client
    client = chromadb.PersistentClient(
        path=str(CHROMA_PATH)
    )

    # Create or retrieve collection
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,

        configuration={
            "hnsw": {
                "space": "cosine"
            }
        }
    )

    print("\nConnected to ChromaDB!")

    print("Collection:", collection.name)

    return client, collection


# ==========================================
# STEP 3: GENERATE EMBEDDINGS AND STORE
# ==========================================

def store_chunks(chunks, model, collection, source_name):

    if not chunks:

        raise ValueError(
            "No chunks available for storage."
        )

    total_chunks = len(chunks)

    # Retrieve previously stored records
    # belonging to this PDF

    existing_records = collection.get(
        where={
            "source": source_name
        }
    )

    existing_ids = existing_records["ids"]

    print("\nStarting embedding generation...\n")

    # Process chunks in batches

    for start in range(0, total_chunks, BATCH_SIZE):

        # Get current batch
        batch = chunks[start:start + BATCH_SIZE]

        # Extract text
        documents = [
            chunk["text"]
            for chunk in batch
        ]

        # Extract unique IDs
        ids = [
            chunk["id"]
            for chunk in batch
        ]

        # Extract metadata
        metadatas = [
            chunk["metadata"]
            for chunk in batch
        ]

        # Generate embeddings
        embeddings = model.encode(
            documents,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False
        )

        # Convert NumPy arrays into Python lists
        embeddings = embeddings.tolist()

        # Store records in ChromaDB
        collection.upsert(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas
        )

        processed = min(
            start + len(batch),
            total_chunks
        )

        print(
            f"Processed {processed}/{total_chunks} chunks"
        )

    # Remove outdated records belonging to this PDF

    new_ids = {
        chunk["id"]
        for chunk in chunks
    }

    stale_ids = [
        record_id
        for record_id in existing_ids
        if record_id not in new_ids
    ]

    if stale_ids:

        collection.delete(
            ids=stale_ids
        )

        print(
            f"Removed {len(stale_ids)} outdated records."
        )

    print("\nAll chunks stored successfully!")


# ==========================================
# STEP 4: MAIN APPLICATION
# ==========================================

def main():

    print("\n================================")
    print("     PDF DOCUMENT INGESTION")
    print("================================\n")

    # --------------------------------------
    # Check PDF existence
    # --------------------------------------

    print("Checking PDF location...")

    print("PDF Path:", PDF_PATH)

    if not PDF_PATH.is_file():

        raise FileNotFoundError(
            f"PDF file not found: {PDF_PATH}"
        )

    print("PDF found successfully!")

    # --------------------------------------
    # Extract, clean and chunk PDF
    # --------------------------------------

    print("\nProcessing PDF...")

    pages, chunks = process_pdf(PDF_PATH)

    print("Total Pages:", len(pages))

    print("Total Chunks:", len(chunks))

    if not chunks:

        raise ValueError(
            "No extractable text found in the PDF."
        )

    # --------------------------------------
    # Load embedding model
    # --------------------------------------

    print("\nLoading embedding model...")

    model = SentenceTransformer(MODEL_NAME)

    print("Embedding model loaded successfully!")

    # --------------------------------------
    # Initialize ChromaDB
    # --------------------------------------

    client, collection = initialize_vector_database()

    # --------------------------------------
    # Generate embeddings and store chunks
    # --------------------------------------

    store_chunks(
        chunks,
        model,
        collection,
        PDF_PATH.name
    )

    # --------------------------------------
    # Verify storage
    # --------------------------------------

    print("\n================================")
    print("       INGESTION SUMMARY")
    print("================================")

    print("PDF:", PDF_PATH.name)

    print("Pages Processed:", len(pages))

    print("Chunks Generated:", len(chunks))

    print("Chunks Stored:", len(chunks))

    print(
        "Total Records in Collection:",
        collection.count()
    )

    print("\nDocument ingestion completed successfully!")


# ==========================================
# STEP 5: PROGRAM ENTRY POINT
# ==========================================

if __name__ == "__main__":

    main()
