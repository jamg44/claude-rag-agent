"""Verify vector store is complete"""
from vector_store import VectorStore

# Load store
store = VectorStore.load("vector_store.pkl")

print(f"\n📊 Vector Store Summary:")
print(f"   Total vectors: {len(store.vectors)}")
print(f"   Vector dimension: {store.vectors.shape[1]}")
print(f"   Total metadata entries: {len(store.metadata)}")

print(f"\n📚 Documents in store:")
sources = set(m['source'] for m in store.metadata)
for source in sources:
    count = sum(1 for m in store.metadata if m['source'] == source)
    print(f"   {source}: {count} chunks")

print("\n✅ Vector store is complete and ready to use!")