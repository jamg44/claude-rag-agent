"""Test searches using saved vector store"""
from vector_store import VectorStore
from embeddings import EmbeddingGenerator
import os

if not os.getenv("VOYAGE_API_KEY"):
    print("❌ VOYAGE_API_KEY not found")
    exit(1)

# Load saved store
store = VectorStore.load("vector_store.pkl")
embedder = EmbeddingGenerator()

# Test queries
queries = [
    "¿Cómo resetear mi contraseña?",
    "¿Cómo generar una factura?",
    "¿Qué es retribución flexible?"
]

for query in queries:
    print(f"\n{'='*80}")
    print(f"🔍 Query: '{query}'")
    print('='*80)

    query_embedding = embedder.embed_query(query)
    results = store.search(query_embedding, top_k=3)

    for i, (metadata, score) in enumerate(results, 1):
        print(f"\nResult {i} (similarity: {score:.4f}):")
        print(f"  Source: {metadata['source']}")
        print(f"  Content: {metadata['content'][:200]}...")