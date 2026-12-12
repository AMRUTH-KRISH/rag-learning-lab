from pathlib import Path

import chromadb

from sentence_transformers import SentenceTransformer


# ==========================================
# STEP 1: CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

CHROMA_PATH = BASE_DIR / "chroma_db"

COLLECTION_NAME = "rag_learning_pdf_chunks"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

TOP_K = 3

# Set to a filename to filter by source.
# Use None to search across all documents.

SOURCE_FILTER = None


# ==========================================
# STEP 2: CONNECT TO CHROMADB
# ==========================================

def connect_to_database():

    client = chromadb.PersistentClient(
        path=str(CHROMA_PATH)
    )

    collection = client.get_collection(
        name=COLLECTION_NAME
    )

    print("Connected to ChromaDB!")

    print("Collection:", collection.name)

    print("Total records:", collection.count())

    return collection


# ==========================================
# STEP 3: LOAD EMBEDDING MODEL
# ==========================================

def load_embedding_model():

    print("\nLoading embedding model...")

    model = SentenceTransformer(MODEL_NAME)

    print("Embedding model loaded successfully!")

    return model


# ==========================================
# STEP 4: GENERATE QUERY EMBEDDING
# ==========================================

def generate_query_embedding(query, model):

    query_embedding = model.encode(
        [query],
        normalize_embeddings=True
    )

    return query_embedding.tolist()


# ==========================================
# STEP 5: RETRIEVE RELEVANT DOCUMENTS
# ==========================================

def retrieve_documents(
    query,
    model,
    collection,
    top_k=5,
    source_filter="CNN.pdf"
):

    # Generate query embedding

    query_embedding = generate_query_embedding(
        query,
        model
    )

    # Prepare optional metadata filter

    where_filter = None

    if source_filter:

        where_filter = {
            "source": source_filter
        }

        available_records = collection.get(
            where=where_filter,
            include=["metadatas"]
        )

        record_count = len(available_records["ids"])

    else:

        record_count = collection.count()

    if record_count == 0:

        print("No matching documents found.")

        return None

    # Ensure requested results don't exceed available records

    number_of_results = min(
        top_k,
        record_count
    )

    # Perform similarity search

    results = collection.query(

        query_embeddings=query_embedding,

        n_results=number_of_results,

        where=where_filter,

        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    return results


# ==========================================
# STEP 6: DISPLAY SEARCH RESULTS
# ==========================================

def display_results(results):

    if not results:

        return

    retrieved_ids = results["ids"][0]

    print("\n========== RETRIEVAL RESULTS ==========\n")

    for i in range(len(retrieved_ids)):

        print(f"Rank: {i + 1}")

        print("Document ID:", retrieved_ids[i])

        print(
            "Content:",
            results["documents"][0][i]
        )

        print(
            "Metadata:",
            results["metadatas"][0][i]
        )

        print(
            "Distance:",
            results["distances"][0][i]
        )

        print("------------------------------------")


# ==========================================
# STEP 7: MAIN APPLICATION
# ==========================================

def main():

    print("\n================================")
    print("       SEMANTIC RETRIEVAL")
    print("================================")

    # Connect to database

    collection = connect_to_database()

    if collection.count() == 0:

        raise ValueError(
            "Collection is empty. Run ingest_pdf.py first."
        )

    # Load embedding model

    model = load_embedding_model()

    # Accept user query

    query = input(
        "\nEnter your question: "
    ).strip()

    if not query:

        raise ValueError(
            "Search query cannot be empty."
        )

    print("\nSearching for relevant documents...")

    # Retrieve relevant documents

    results = retrieve_documents(
        query,
        model,
        collection
    )

    # Display results

    display_results(results)

    print("\nRetrieval completed successfully!")


# ==========================================
# PROGRAM ENTRY POINT
# ==========================================

if __name__ == "__main__":

    main()
