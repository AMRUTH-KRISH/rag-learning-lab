import chromadb

# 1. Connect to ChromaDB
client = chromadb.PersistentClient(
    path="./chroma_db"
)

# 2. Display available collections
print("\nAvailable Collections:")

print(client.list_collections())
