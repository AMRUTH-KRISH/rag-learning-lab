import re


def process_query(query):

    # Step 1: Validate input type

    if not isinstance(query, str):

        raise TypeError(
            "Query must be a string."
        )

    # Step 2: Remove leading and trailing spaces

    query = query.strip()

    # Step 3: Replace multiple whitespace characters
    # with a single space

    query = re.sub(
        r"\s+",
        " ",
        query
    )

    # Step 4: Validate empty query

    if not query:

        raise ValueError(
            "Search query cannot be empty."
        )

    return query


# ==========================================
# TESTING
# ==========================================

if __name__ == "__main__":

    queries = [
        "   What is CNN?   ",
        "What     is     pooling?",
        "Explain\nCNN\narchitecture"
    ]

    for query in queries:

        processed_query = process_query(query)

        print("Original:", repr(query))

        print("Processed:", repr(processed_query))

        print("--------------------------")
