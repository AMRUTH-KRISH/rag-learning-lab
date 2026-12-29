import csv
import json
import re

from pathlib import Path

from documind_rag import (
    initialize_gemini,
    build_context,
    generate_answer
)

from retrieval_pipeline import (
    connect_to_database,
    load_embedding_model,
    process_query,
    retrieve_documents,
    filter_by_distance,
    remove_duplicates,
    select_context_chunks
)


# ==========================================
# STEP 1: CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

OUTPUT_FILE = BASE_DIR / "answer_evaluation_results.csv"


# ==========================================
# STEP 2: ANSWER EVALUATION DATASET
# ==========================================

EVALUATION_CASES = [

    {
        "query": "What is a Convolutional Neural Network?",

        "answerable": True,

        "expected_points": [
            "CNN is a deep learning model",
            "Used for image recognition",
            "Used for image classification"
        ],

        "expected_pages": [1]
    },

    {
        "query": "What is pooling in CNN?",

        "answerable": True,

        "expected_points": [
            "Reduces spatial dimensions",
            "Reduces feature map size",
            "Improves computational efficiency"
        ],

        "expected_pages": [1, 4]
    },

    {
        "query": "Which optimizer is used in the CNN implementation?",

        "answerable": True,

        "expected_points": [
            "Adam optimizer"
        ],

        "expected_pages": [5]
    },

    {
        "query": "What is the CIFAR-10 dataset?",

        "answerable": True,

        "expected_points": [
            "Image classification dataset",
            "Contains 60000 images",
            "Contains 10 classes"
        ],

        "expected_pages": [2]
    },

    {
        "query": "What is the actual numerical test accuracy of the CNN model?",

        "answerable": False,

        "expected_points": [
            "The document does not provide a numerical test accuracy"
        ],

        "expected_pages": [6]
    },

    {
        "query": "What is the population of Kerala?",

        "answerable": False,

        "expected_points": [
            "Information is unavailable in CNN.pdf"
        ],

        "expected_pages": []
    }

]


# ==========================================
# STEP 3: VALIDATE CITATIONS
# ==========================================

def validate_citations(answer, source_map):

    # Find all citation groups such as [S1] or [S1, S2, S3]
    citation_groups = re.findall(
        r"\[([^\]]+)\]",
        answer
    )

    # Extract individual source IDs from each citation group
    cited_ids = set()

    for group in citation_groups:

        source_ids = re.findall(
            r"\bS\d+\b",
            group
        )

        cited_ids.update(source_ids)

    # Get available source IDs
    available_ids = set(source_map.keys())

    # Separate valid and invalid citations
    valid_ids = cited_ids.intersection(
        available_ids
    )

    invalid_ids = cited_ids - available_ids

    return {

        "cited_ids": sorted(cited_ids),

        "valid_ids": sorted(valid_ids),

        "invalid_ids": sorted(invalid_ids),

        "has_citations": len(cited_ids) > 0,

        "all_ids_valid": len(invalid_ids) == 0

    }


# ==========================================
# STEP 4: RUN COMPLETE RAG PIPELINE
# ==========================================

def generate_rag_response(
    query,
    model,
    collection,
    client
):

    # Process user query

    processed_query = process_query(query)

    # Retrieve document chunks

    candidates = retrieve_documents(
        processed_query,
        model,
        collection
    )

    if not candidates:

        return {

            "answer": "No matching document context was found.",

            "source_map": {},

            "retrieved_count": 0,

            "retrieved_ids": [],

            "distances": []

        }

    # Apply distance filtering

    filtered = filter_by_distance(
        candidates
    )

    # Remove exact duplicates

    unique = remove_duplicates(
        filtered
    )

    # Select context chunks

    selected = select_context_chunks(
        unique
    )

    if not selected:

        return {

            "answer": "No usable context was found.",

            "source_map": {},

            "retrieved_count": len(candidates),

            "retrieved_ids": [],

            "distances": []

        }

    # Prepare context

    context, source_map = build_context(
        selected
    )

    # Generate answer

    answer = generate_answer(
        client,
        processed_query,
        context
    )

    return {

        "answer": answer,

        "source_map": source_map,

        "retrieved_count": len(candidates),

        "retrieved_ids": [
            item["id"]
            for item in selected
        ],

        "distances": [
            item["distance"]
            for item in selected
        ]

    }


# ==========================================
# STEP 5: EVALUATE ONE QUESTION
# ==========================================

def evaluate_question(
    case,
    model,
    collection,
    client
):

    query = case["query"]

    print("\n====================================")

    print("QUESTION:", query)

    print("====================================")

    result = generate_rag_response(
        query,
        model,
        collection,
        client
    )

    answer = result["answer"]

    source_map = result["source_map"]

    citation_results = validate_citations(
        answer,
        source_map
    )

    print("\nGENERATED ANSWER:\n")

    print(answer)

    print("\nEXPECTED ANSWERABLE:", case["answerable"])

    print("\nEXPECTED POINTS:")

    for point in case["expected_points"]:

        print("-", point)

    print("\nRETRIEVED IDS:", result["retrieved_ids"])

    print("CITATION RESULTS:", citation_results)

    return {

        "query": query,

        "answerable": case["answerable"],

        "expected_points": case["expected_points"],

        "expected_pages": case["expected_pages"],

        "answer": answer,

        "retrieved_ids": result["retrieved_ids"],

        "distances": result["distances"],

        "source_map": source_map,

        "citation_results": citation_results

    }


# ==========================================
# STEP 6: SAVE RESULTS TO CSV
# ==========================================

def save_results(results):

    fieldnames = [

        "query",

        "answerable",

        "expected_points",

        "expected_pages",

        "answer",

        "retrieved_ids",

        "distances",

        "source_map",

        "cited_ids",

        "valid_citation_ids",

        "invalid_citation_ids",

        "answer_relevance_score",

        "faithfulness_score",

        "correctness_score",

        "citation_accuracy_score",

        "abstention_correct"

    ]

    with open(
        OUTPUT_FILE,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()

        for result in results:

            citation_data = result["citation_results"]

            writer.writerow({

                "query": result["query"],

                "answerable": result["answerable"],

                "expected_points": json.dumps(
                    result["expected_points"]
                ),

                "expected_pages": json.dumps(
                    result["expected_pages"]
                ),

                "answer": result["answer"],

                "retrieved_ids": json.dumps(
                    result["retrieved_ids"]
                ),

                "distances": json.dumps(
                    result["distances"]
                ),

                "source_map": json.dumps(
                    result["source_map"]
                ),

                "cited_ids": json.dumps(
                    citation_data["cited_ids"]
                ),

                "valid_citation_ids": json.dumps(
                    citation_data["valid_ids"]
                ),

                "invalid_citation_ids": json.dumps(
                    citation_data["invalid_ids"]
                ),

                "answer_relevance_score": "",

                "faithfulness_score": "",

                "correctness_score": "",

                "citation_accuracy_score": "",

                "abstention_correct": ""

            })

    print("\nEvaluation results saved to:")

    print(OUTPUT_FILE)


# ==========================================
# STEP 7: MAIN APPLICATION
# ==========================================

def main():

    print("\n====================================")

    print("       DOCUMIND ANSWER EVALUATION")

    print("====================================")

    # Connect to ChromaDB

    collection = connect_to_database()

    # Load embedding model

    model = load_embedding_model()

    # Initialize Gemini

    client = initialize_gemini()

    evaluation_results = []

    try:

        for case in EVALUATION_CASES:

            result = evaluate_question(
                case,
                model,
                collection,
                client
            )

            evaluation_results.append(result)

    finally:

        client.close()

    # Save all evaluation results

    save_results(
        evaluation_results
    )

    print("\n====================================")

    print("ANSWER EVALUATION COMPLETED")

    print("====================================")


# ==========================================
# STEP 8: PROGRAM ENTRY POINT
# ==========================================

if __name__ == "__main__":

    main()
