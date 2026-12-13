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

TOP_K = 5

# Maximum permitted cosine distance.
# None means no threshold filtering.

MAX_COSINE_DISTANCE = None

# Set to a filename to restrict searching.
# None means search across all documents.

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

    print("\nConnected to ChromaDB!")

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
        normalize_embeddings=True,
        convert_to_numpy=True
    )

    return query_embedding.tolist()


# ==========================================
# STEP 5: RETRIEVE RELEVANT DOCUMENTS
# ==========================================

def retrieve_documents(
    query,
    model,
    collection,
    top_k=TOP_K,
    source_filter=SOURCE_FILTER
):

    # Generate query embedding

    query_embedding = generate_query_embedding(
        query,
        model
    )

    # Prepare metadata filter

    where_filter = None

    if source_filter:

        where_filter = {
            "source": source_filter
        }

        # Count records matching the source filter

        available_records = collection.get(
            where=where_filter,
            include=["metadatas"]
        )

        record_count = len(available_records["ids"])

    else:

        record_count = collection.count()

    if record_count == 0:

        print("\nNo matching documents found.")

        return None

    # Ensure requested results don't exceed available records

    number_of_results = min(
        top_k,
        record_count
    )

    # Prepare query arguments

    query_arguments = {

        "query_embeddings": query_embedding,

        "n_results": number_of_results,

        "include": [
            "documents",
            "metadatas",
            "distances"
        ]
    }

    # Apply metadata filtering if configured

    if where_filter:

        query_arguments["where"] = where_filter

    # Perform similarity search

    results = collection.query(
        **query_arguments
    )

    return results


# ==========================================
# STEP 6: FILTER RESULTS USING DISTANCE
# ==========================================

def filter_by_distance(
    results,
    max_distance=MAX_COSINE_DISTANCE
):

    if not results:

        return []

    filtered_results = []

    ids = results["ids"][0]

    documents = results["documents"][0]

    metadatas = results["metadatas"][0]

    distances = results["distances"][0]

    for i in range(len(ids)):

        # Accept all results if no threshold is configured.
        # Otherwise, accept only results within the threshold.

        if (
            max_distance is None
            or distances[i] <= max_distance
        ):

            filtered_results.append({

                "id": ids[i],

                "document": documents[i],

                "metadata": metadatas[i],

                "distance": distances[i]

            })

    return filtered_results


# ==========================================
# STEP 7: DISPLAY FILTERED RESULTS
# ==========================================

def display_filtered_results(filtered_results):

    print("\n========== RETRIEVAL RESULTS ==========\n")

    if not filtered_results:

        print("No sufficiently relevant documents found.")

        return

    for rank, result in enumerate(
        filtered_results,
        start=1
    ):

        print("Rank:", rank)

        print("Document ID:", result["id"])

        print("Content:", result["document"])

        print("Metadata:", result["metadata"])

        print(
            "Cosine Distance:",
            round(result["distance"], 4)
        )

        print("----------------------------------------")


# ==========================================
# STEP 8: MAIN APPLICATION
# ==========================================

def main():

    print("\n================================")

    print("       SEMANTIC RETRIEVAL")

    print("================================")

    # Connect to ChromaDB

    collection = connect_to_database()

    if collection.count() == 0:

        raise ValueError(
            "Collection is empty. Run ingest_pdf.py first."
        )

    # Load embedding model

    model = load_embedding_model()

    # Accept user query

    query = input(
        "\nEnter your search query: "
    ).strip()

    if not query:

        raise ValueError(
            "Search query cannot be empty."
        )

    print("\nSearching for relevant documents...")

    # Retrieve top-K documents

    results = retrieve_documents(
        query,
        model,
        collection
    )

    if not results:

        print("\nRetrieval completed with no results.")

        return

    # Display retrieval configuration

    print("\n========== SEARCH CONFIGURATION ==========")

    print("Top-K:", TOP_K)

    print("Source Filter:", SOURCE_FILTER)

    print("Maximum Cosine Distance:", MAX_COSINE_DISTANCE)

    # Apply distance threshold

    filtered_results = filter_by_distance(
        results,
        MAX_COSINE_DISTANCE
    )

    # Display filtering information

    retrieved_count = len(results["ids"][0])

    accepted_count = len(filtered_results)

    rejected_count = retrieved_count - accepted_count

    print("\n========== FILTER SUMMARY ==========")

    print("Retrieved Candidates:", retrieved_count)

    print("Accepted Results:", accepted_count)

    print("Rejected Results:", rejected_count)

    # Display final results

    display_filtered_results(filtered_results)

    print("\nRetrieval completed successfully!")


# ==========================================
# STEP 9: PROGRAM ENTRY POINT
# ==========================================

if __name__ == "__main__":

    main()
