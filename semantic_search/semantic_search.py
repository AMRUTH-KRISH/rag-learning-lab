import chromadb

from sentence_transformers import SentenceTransformer

from sample_data import documents, metadata, ids


# Step 1: Load embedding model
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


# Step 2: Initialize ChromaDB
client = chromadb.PersistentClient(path="./chroma_db")


# Step 3: Create collection
collection = client.get_or_create_collection(
    name="rag_learning_collection"
)


# Step 4: Generate embeddings
embeddings = model.encode(documents).tolist()


# Step 5: Store documents and embeddings
collection.upsert(
    ids=ids,
    documents=documents,
    embeddings=embeddings,
    metadatas=metadata
)


print("Documents successfully stored in ChromaDB!")


# Step 6: Accept user query
query = input("\nEnter your search query: ")


# Step 7: Generate query embedding
query_embedding = model.encode([query]).tolist()


# Step 8: Perform similarity search
results = collection.query(
    query_embeddings=query_embedding,
    n_results=3
)


# Step 9: Display results.
print("\nSearch Results:\n")

for i in range(len(results["ids"][0])):

    print("Document ID:", results["ids"][0][i])

    print("Content:", results["documents"][0][i])

    print("Metadata:", results["metadatas"][0][i])

    print("Distance:", results["distances"][0][i])

    print("-----------------------------")
