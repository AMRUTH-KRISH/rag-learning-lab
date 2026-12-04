import chromadb

# 1. Connect to ChromaDB
client = chromadb.PersistentClient(
    path="./chroma_db"
)
