def split_into_chunks(text, chunk_size=500, overlap=75):

    # Validate chunk parameters

    if chunk_size <= 0:
        raise ValueError("Chunk size must be greater than zero.")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            "Overlap must be non-negative and smaller than chunk size."
        )

    chunks = []

    start = 0

    # Divide text into chunks

    while start < len(text):

        end = min(start + chunk_size, len(text))

        # Try to avoid cutting a word in half
        if end < len(text):

            split_at = text.rfind(" ", start, end)

            if split_at > start:
                end = split_at

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        # Stop when the end of the text is reached
        if end == len(text):
            break

        # Calculate the next starting position
        start = max(start + 1, end - overlap)

    return chunks

# Sample text

text = """
Amazon Web Services provides various cloud computing services.

Amazon EC2 provides scalable computing capacity in the cloud.

AWS S3 is an object storage service.

AWS IAM helps manage permissions and access control.

Amazon VPC allows users to create isolated virtual networks.
"""

# Generate chunks

chunks = split_into_chunks(
    text,
    chunk_size=100,
    overlap=20
)

# Display chunks

print("\n========== GENERATED CHUNKS ==========\n")

for index, chunk in enumerate(chunks, start=1):

    print(f"CHUNK {index}")

    print(chunk)

    print("Character Count:", len(chunk))

    print("----------------------------------")
