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

SOURCE_NAME = "CNN.pdf"

TOP_K = 5

# Maximum permitted cosine distance.
# None means no threshold filtering.

MAX_COSINE_DISTANCE = None


# ==========================================
# STEP 2: EVALUATION DATASET
# ==========================================

# Add actual relevant chunk IDs from your PDF.
#
# Example structure:
#
# {
#     "query": "What is the main topic discussed?",
#     "relevant_ids": [
#         "CNN-p1-c1",
#         "CNN-p1-c2"
#     ]
# }
#
# IMPORTANT:
# Replace the example IDs with actual IDs
# from your ChromaDB collection.

EVALUATION_CASES = [

    # Q1: CNN Fundamentals
    {
        "query": "What is a Convolutional Neural Network and what tasks is it used for?",

        "relevant_ids": [
            "CNN-p1-c1"
        ]
    },

    # Q2: CNN Components and Layers
    {
        "query": "What are the main components or layers of a CNN and what are their functions?",

        "relevant_ids": [
            "CNN-p1-c1",
            "CNN-p1-c2",
            "CNN-p1-c3"
        ]
    },

    # Q3: CIFAR-10 Dataset
    {
        "query": "What is the CIFAR-10 dataset and how many images and classes does it contain?",

        "relevant_ids": [
            "CNN-p2-c1"
        ]
    },

    # Q4: Image Normalization
    {
        "query": "Why are CIFAR-10 image pixel values divided by 255 during preprocessing?",

        "relevant_ids": [
            "CNN-p2-c2",
            "CNN-p2-c3"
        ]
    },

    # Q5: Pooling Operations
    {
        "query": "What are max pooling and average pooling, and how do pooling layers reduce spatial dimensions?",

        "relevant_ids": [
            "CNN-p1-c2",
            "CNN-p4-c1",
            "CNN-p4-c2",
            "CNN-p4-c3"
        ]
    },

    # Q6: Model Compilation
    {
        "query": "Which optimizer and loss function are used to compile the CNN model, and what are their purposes?",

        "relevant_ids": [
            "CNN-p5-c3",
            "CNN-p5-c4",
            "CNN-p5-c5",
            "CNN-p5-c6"
        ]
    },

    # Q7: Model Training and Evaluation
    {
        "query": "How is the CNN model trained and evaluated using training data, epochs, validation data and test accuracy?",

        "relevant_ids": [
            "CNN-p6-c1",
            "CNN-p6-c2",
            "CNN-p6-c3",
            "CNN-p6-c4",
            "CNN-p6-c5",
            "CNN-p7-c1",
            "CNN-p7-c2"
        ]
    },

    # Q8: Flatten and Dense Layers
    {
        "query": "What is the purpose of Flatten and Dense layers in a CNN?",

        "relevant_ids": [
            "CNN-p1-c3",
            "CNN-p4-c4",
            "CNN-p5-c1"
        ]
    }

]

# ==========================================
# STEP 3: CONNECT TO CHROMADB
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

    print("Total Records:", collection.count())

    return collection


# ==========================================
# STEP 4: LOAD EMBEDDING MODEL
# ==========================================

def load_embedding_model():

    print("\nLoading embedding model...")

    model = SentenceTransformer(MODEL_NAME)

    print("Embedding model loaded successfully!")

    return model


# ==========================================
# STEP 5: GENERATE QUERY EMBEDDING
# ==========================================

def generate_query_embedding(query, model):

    query_embedding = model.encode(
        [query],
        normalize_embeddings=True,
        convert_to_numpy=True
    )

    return query_embedding.tolist()


# ==========================================
# STEP 6: RETRIEVE DOCUMENTS
# ==========================================

def retrieve_documents(query, model, collection):

    # Generate query embedding

    query_embedding = generate_query_embedding(
        query,
        model
    )

    # Restrict search to the selected PDF

    results = collection.query(

        query_embeddings=query_embedding,

        n_results=TOP_K,

        where={
            "source": SOURCE_NAME
        },

        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    # Convert ChromaDB response into a simpler list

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
# STEP 7: FILTER BY COSINE DISTANCE
# ==========================================

def filter_by_distance(
    retrieved_documents,
    max_distance=MAX_COSINE_DISTANCE
):

    # If no threshold is configured,
    # return all retrieved documents.

    if max_distance is None:

        return retrieved_documents

    filtered_documents = []

    for document in retrieved_documents:

        if document["distance"] <= max_distance:

            filtered_documents.append(document)

    return filtered_documents


# ==========================================
# STEP 8: PRECISION@K
# ==========================================

def precision_at_k(retrieved_ids, relevant_ids, k):

    if k <= 0:

        return 0.0

    # Consider only the first K results

    retrieved_at_k = retrieved_ids[:k]

    # Find relevant retrieved documents

    relevant_count = len(
        set(retrieved_at_k) & set(relevant_ids)
    )

    # Precision = Relevant retrieved / K

    return relevant_count / k


# ==========================================
# STEP 9: RECALL@K
# ==========================================

def recall_at_k(retrieved_ids, relevant_ids, k):

    if not relevant_ids:

        return 0.0

    # Consider only the first K results

    retrieved_at_k = retrieved_ids[:k]

    # Count relevant retrieved documents

    relevant_count = len(
        set(retrieved_at_k) & set(relevant_ids)
    )

    # Recall = Relevant retrieved / Total relevant

    return relevant_count / len(relevant_ids)


# ==========================================
# STEP 10: RECIPROCAL RANK
# ==========================================

def reciprocal_rank(retrieved_ids, relevant_ids):

    relevant_ids = set(relevant_ids)

    # Find the first relevant result

    for rank, document_id in enumerate(
        retrieved_ids,
        start=1
    ):

        if document_id in relevant_ids:

            return 1 / rank

    # No relevant result found

    return 0.0


# ==========================================
# STEP 11: EVALUATE ONE QUERY
# ==========================================

def evaluate_query(
    case,
    model,
    collection,
    effective_k
):

    query = case["query"]

    relevant_ids = set(case["relevant_ids"])

    print("\n========================================")

    print("QUERY:", query)

    print("========================================")

    # Retrieve documents

    retrieved_documents = retrieve_documents(
        query,
        model,
        collection
    )

    retrieved_ids = [
        document["id"]
        for document in retrieved_documents
    ]

    # --------------------------------------
    # BASELINE EVALUATION
    # --------------------------------------

    print("\n========== BASELINE RESULTS ==========\n")

    print("Retrieved IDs:", retrieved_ids)

    baseline_precision = precision_at_k(
        retrieved_ids,
        relevant_ids,
        effective_k
    )

    baseline_recall = recall_at_k(
        retrieved_ids,
        relevant_ids,
        effective_k
    )

    baseline_rr = reciprocal_rank(
        retrieved_ids,
        relevant_ids
    )

    print("Precision@K:", round(baseline_precision, 3))

    print("Recall@K:", round(baseline_recall, 3))

    print("Reciprocal Rank:", round(baseline_rr, 3))

    # --------------------------------------
    # THRESHOLD FILTERING
    # --------------------------------------

    filtered_documents = filter_by_distance(
        retrieved_documents
    )

    filtered_ids = [
        document["id"]
        for document in filtered_documents
    ]

    print("\n========== THRESHOLD RESULTS ==========\n")

    print("Maximum Distance:", MAX_COSINE_DISTANCE)

    print("Accepted IDs:", filtered_ids)

    print(
        "Rejected Results:",
        len(retrieved_documents) - len(filtered_documents)
    )

    filtered_precision = precision_at_k(
        filtered_ids,
        relevant_ids,
        effective_k
    )

    filtered_recall = recall_at_k(
        filtered_ids,
        relevant_ids,
        effective_k
    )

    filtered_rr = reciprocal_rank(
        filtered_ids,
        relevant_ids
    )

    print(
        "Filtered Precision@K:",
        round(filtered_precision, 3)
    )

    print(
        "Filtered Recall@K:",
        round(filtered_recall, 3)
    )

    print(
        "Filtered Reciprocal Rank:",
        round(filtered_rr, 3)
    )

    return {

        "baseline_precision": baseline_precision,

        "baseline_recall": baseline_recall,

        "baseline_rr": baseline_rr,

        "filtered_precision": filtered_precision,

        "filtered_recall": filtered_recall,

        "filtered_rr": filtered_rr

    }


# ==========================================
# STEP 12: EVALUATE COMPLETE DATASET
# ==========================================

def main():

    print("\n===================================")

    print("       RETRIEVAL EVALUATION")

    print("===================================")

    # Check evaluation dataset

    if not EVALUATION_CASES:

        print("\nNo evaluation queries configured.")

        print(
            "Add queries and their manually labelled "
            "relevant chunk IDs to EVALUATION_CASES."
        )

        return

    # Connect to database

    collection = connect_to_database()

    # Get records belonging to selected PDF

    source_records = collection.get(

        where={
            "source": SOURCE_NAME
        }

    )

    available_ids = set(source_records["ids"])

    source_count = len(available_ids)

    if source_count == 0:

        raise ValueError(
            f"No records found for {SOURCE_NAME}."
        )

    print("\nSource:", SOURCE_NAME)

    print("Available Records:", source_count)

    # Determine effective K

    effective_k = min(TOP_K, source_count)

    # Validate evaluation dataset

    for index, case in enumerate(EVALUATION_CASES, start=1):

        if not case["relevant_ids"]:

            raise ValueError(
                f"Evaluation case {index} has no relevant IDs."
            )

        missing_ids = (
            set(case["relevant_ids"]) - available_ids
        )

        if missing_ids:

            raise ValueError(
                f"Unknown relevant IDs in evaluation case "
                f"{index}: {sorted(missing_ids)}"
            )

    # Load embedding model

    model = load_embedding_model()

    # Initialize metric totals

    totals = {

        "baseline_precision": 0,

        "baseline_recall": 0,

        "baseline_rr": 0,

        "filtered_precision": 0,

        "filtered_recall": 0,

        "filtered_rr": 0

    }

    total_queries = len(EVALUATION_CASES)

    # Evaluate each query

    for case in EVALUATION_CASES:

        metrics = evaluate_query(
            case,
            model,
            collection,
            effective_k
        )

        for metric in totals:

            totals[metric] += metrics[metric]

    # Calculate averages

    print("\n===================================")

    print("       FINAL EVALUATION")

    print("===================================")

    print("Total Queries:", total_queries)

    print("Top-K:", effective_k)

    print("Maximum Distance:", MAX_COSINE_DISTANCE)

    print("\n========== BASELINE METRICS ==========\n")

    print(
        "Average Precision@K:",
        round(totals["baseline_precision"] / total_queries, 3)
    )

    print(
        "Average Recall@K:",
        round(totals["baseline_recall"] / total_queries, 3)
    )

    print(
        "Mean Reciprocal Rank:",
        round(totals["baseline_rr"] / total_queries, 3)
    )

    print("\n========== FILTERED METRICS ==========\n")

    print(
        "Average Precision@K:",
        round(totals["filtered_precision"] / total_queries, 3)
    )

    print(
        "Average Recall@K:",
        round(totals["filtered_recall"] / total_queries, 3)
    )

    print(
        "Mean Reciprocal Rank:",
        round(totals["filtered_rr"] / total_queries, 3)
    )

    print("\nRetrieval evaluation completed successfully!")


# ==========================================
# STEP 13: PROGRAM ENTRY POINT
# ==========================================

if __name__ == "__main__":

    main()
