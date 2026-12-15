from pathlib import Path
import re

import chromadb

from sentence_transformers import SentenceTransformer


# ==========================================
# STEP 1: CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

CHROMA_PATH = BASE_DIR / "chroma_db"

COLLECTION_NAME = "rag_learning_pdf_chunks"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# Number of candidates retrieved initially
RETRIEVAL_K = 10

# Maximum chunks included in final context
MAX_CONTEXT_CHUNKS = 5

# Maximum context length in characters
MAX_CONTEXT_CHARS = 6000

# Maximum permitted cosine distance
# Keep None until we evaluate the new retrieval results

MAX_COSINE_DISTANCE = None

# None means search all uploaded PDFs
SOURCE_FILTER = None


# ==========================================
# STEP 2: QUERY PROCESSING
# ==========================================

def process_query(query):

    if not isinstance(query, str):

        raise TypeError(
            "Query must be a string."
        )

    query = query.strip()

    query = re.sub(
        r"\s+",
        " ",
        query
    )

    if not query:

        raise ValueError(
            "Search query cannot be empty."
        )

    return query


# ==========================================
# STEP 3: DATABASE CONNECTION
# ==========================================

def connect_to_database():

    if not CHROMA_PATH.exists():

        raise FileNotFoundError(
            "ChromaDB directory does not exist."
        )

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
# STEP 4: LOAD EMBEDDING MODEL
# ==========================================

def load_embedding_model():

    print("\nLoading embedding model...")

    model = SentenceTransformer(
        MODEL_NAME
    )

    print("Embedding model loaded successfully!")

    return model


# ==========================================
# STEP 5: GENERATE QUERY EMBEDDING
# ==========================================

def generate_query_embedding(query, model):

    embedding = model.encode(
        [query],
        normalize_embeddings=True,
        convert_to_numpy=True
    )

    return embedding.tolist()


# ==========================================
# STEP 6: RETRIEVE CANDIDATES
# ==========================================

def retrieve_documents(
    query,
    model,
    collection
):

    query_embedding = generate_query_embedding(
        query,
        model
    )

    # Optional metadata filter

    where_filter = None

    if SOURCE_FILTER:

        where_filter = {
            "source": SOURCE_FILTER
        }

        available_records = collection.get(
            where=where_filter
        )

        record_count = len(
            available_records["ids"]
        )

    else:

        record_count = collection.count()

    if record_count == 0:

        return []

    number_of_results = min(
        RETRIEVAL_K,
        record_count
    )

    query_arguments = {

        "query_embeddings": query_embedding,

        "n_results": number_of_results,

        "include": [
            "documents",
            "metadatas",
            "distances"
        ]
    }

    if where_filter:

        query_arguments["where"] = where_filter

    results = collection.query(
        **query_arguments
    )

    retrieved_documents = []

    for i in range(len(results["ids"][0])):

        retrieved_documents.append({

            "id": results["ids"][0][i],

            "document": results["documents"][0][i],

            "metadata": results["metadatas"][0][i],

            "distance": results["distances"][0][i]

        })

    return retrieved_documents


# ==========================================
# STEP 7: DISTANCE FILTERING
# ==========================================

def filter_by_distance(
    documents,
    max_distance=MAX_COSINE_DISTANCE
):

    if max_distance is None:

        return documents

    return [

        document

        for document in documents

        if document["distance"] <= max_distance

    ]


# ==========================================
# STEP 8: REMOVE EXACT DUPLICATES
# ==========================================

def remove_duplicates(documents):

    unique_documents = []

    seen_texts = set()

    for document in documents:

        normalized_text = re.sub(
            r"\s+",
            " ",
            document["document"]
        ).strip().casefold()

        if normalized_text in seen_texts:

            continue

        seen_texts.add(normalized_text)

        unique_documents.append(document)

    return unique_documents


# ==========================================
# STEP 9: SELECT FINAL CONTEXT CHUNKS
# ==========================================

def select_context_chunks(documents):

    selected_chunks = []

    for document in documents:

        if len(selected_chunks) >= MAX_CONTEXT_CHUNKS:

            break

        selected_chunks.append(document)

    return selected_chunks


# ==========================================
# STEP 10: PREPARE CONTEXT
# ==========================================

def prepare_context(documents):

    context_parts = []

    current_length = 0

    for document in documents:

        metadata = document["metadata"]

        source = metadata.get(
            "source",
            "Unknown source"
        )

        page_number = metadata.get(
            "page_number",
            "Unknown page"
        )

        chunk_id = document["id"]

        content = document["document"]

        distance = document["distance"]

        chunk_context = (

            f"[Source: {source} | "

            f"Page: {page_number} | "

            f"Chunk ID: {chunk_id} | "

            f"Cosine Distance: {distance:.4f}]\n"

            f"{content}"

        )

        additional_length = len(chunk_context)

        # Check context character limit

        if (
            current_length + additional_length
            > MAX_CONTEXT_CHARS
        ):

            break

        context_parts.append(
            chunk_context
        )

        current_length += additional_length

    return "\n\n------------------------------\n\n".join(
        context_parts
    )


# ==========================================
# STEP 11: MAIN APPLICATION
# ==========================================

def main():

    print("\n===================================")

    print("     IMPROVED RETRIEVAL PIPELINE")

    print("===================================")

    # Connect to ChromaDB

    collection = connect_to_database()

    if collection.count() == 0:

        print("The collection is empty.")

        return

    # Load embedding model

    model = load_embedding_model()

    # Accept user query

    raw_query = input(
        "\nEnter your question: "
    )

    # Process query

    query = process_query(
        raw_query
    )

    print("\nProcessed Query:", query)

    # Retrieve candidates

    print("\nRetrieving relevant documents...")

    candidates = retrieve_documents(
        query,
        model,
        collection
    )

    if not candidates:

        print("\nNo matching documents found.")

        return

    # Apply distance filtering

    filtered_documents = filter_by_distance(
        candidates
    )

    # Remove exact duplicates

    unique_documents = remove_duplicates(
        filtered_documents
    )

    # Select final chunks

    selected_chunks = select_context_chunks(
        unique_documents
    )

    # Display retrieval summary

    print("\n========== RETRIEVAL SUMMARY ==========")

    print("Initial Candidates:", len(candidates))

    print("After Distance Filtering:", len(filtered_documents))

    print("After Duplicate Removal:", len(unique_documents))

    print("Final Context Chunks:", len(selected_chunks))

    # Display retrieved documents

    print("\n========== RETRIEVED DOCUMENTS ==========")

    if not selected_chunks:

        print("\nNo relevant context found.")

        return

    for rank, document in enumerate(
        selected_chunks,
        start=1
    ):

        print(f"\nRank: {rank}")

        print("ID:", document["id"])

        print("Distance:", document["distance"])

        print("Metadata:", document["metadata"])

        print("Content:", document["document"])

        print("-----------------------------------")

    # Prepare context

    context = prepare_context(
        selected_chunks
    )

    print("\n========== PREPARED CONTEXT ==========\n")

    print(context)

    print("\n===================================")

    print("RETRIEVAL AND CONTEXT PREPARATION COMPLETE")

    print("===================================")


# ==========================================
# STEP 12: PROGRAM ENTRY POINT
# ==========================================

if __name__ == "__main__":

    main()
