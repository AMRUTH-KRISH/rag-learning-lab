import chromadb

# 1. Connect to ChromaDB
client = chromadb.PersistentClient(
    path="./chroma_db"
)

# 2. Display available collections
print("\nAvailable Collections:")

print(client.list_collections())

# 3. Access our collection
collection = client.get_collection(
    name="rag_learning_collection"
)

# 4. Display collection name
print("\nCollection Name:")

print(collection.name)

# 5. Count records
print("\nTotal Records:")

print(collection.count())

# 6. Preview records
print("\nPreview Records:")

print(collection.peek())

# 7. Retrieve a particular record
print("\nRetrieve DOC002:")

result = collection.get(
    ids=["DOC002"],
    include=[
        "documents",
        "metadatas",
        "embeddings"
    ]
)

print(result)
