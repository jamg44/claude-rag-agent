"""Simple vector store using numpy for similarity search"""
import numpy as np
from typing import List, Tuple
import pickle
from pathlib import Path
import time

class VectorStore:
    """Store and search vectors using cosine similarity"""

    def __init__(self):
        self.vectors = None  # Numpy array of shape (n_chunks, dimension)
        self.metadata = []   # List of metadata dicts

    def add_vectors(self, vectors: np.ndarray, metadata: List[dict]):
        """Add vectors and their metadata to the store

        Args:
            vectors: Numpy array of shape (n_vectors, dimension)
            metadata: List of metadata dicts (one per vector)
        """
        if self.vectors is None:
            self.vectors = vectors
            self.metadata = metadata
        else:
            # Append to existing vectors
            self.vectors = np.vstack([self.vectors, vectors])
            self.metadata.extend(metadata)

        print(f"✅ Added {len(vectors)} vectors. Total: {len(self.vectors)}")

    def cosine_similarity(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        """Calculate cosine similarity between two vectors

        Args:
            vec1: First vector
            vec2: Second vector

        Returns:
            Similarity score between -1 and 1 (higher is more similar)
        """
        # Cosine similarity = dot product / (norm1 * norm2)
        dot_product = np.dot(vec1, vec2)
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)

        if norm1 == 0 or norm2 == 0:
            return 0.0

        return dot_product / (norm1 * norm2)

    def search(self, query_vector: np.ndarray, top_k: int = 5) -> List[Tuple[dict, float]]:
        """Search for most similar vectors

        Args:
            query_vector: Query vector to search for
            top_k: Number of top results to return

        Returns:
            List of tuples (metadata, similarity_score) sorted by similarity
        """
        if self.vectors is None or len(self.vectors) == 0:
            return []

        # Calculate similarities with all vectors
        similarities = []
        for i, vec in enumerate(self.vectors):
            sim = self.cosine_similarity(query_vector, vec)
            similarities.append((self.metadata[i], sim))

        # Sort by similarity (highest first)
        similarities.sort(key=lambda x: x[1], reverse=True)

        # Return top k
        return similarities[:top_k]

    def save(self, filepath: str):
        """Save vector store to disk

        Args:
            filepath: Path to save the store
        """
        data = {
            'vectors': self.vectors,
            'metadata': self.metadata
        }

        with open(filepath, 'wb') as f:
            pickle.dump(data, f)

        print(f"💾 Saved vector store to {filepath}")

    @staticmethod
    def load(filepath: str) -> 'VectorStore':
        """Load vector store from disk

        Args:
            filepath: Path to the saved store

        Returns:
            Loaded VectorStore instance
        """
        with open(filepath, 'rb') as f:
            data = pickle.load(f)

        store = VectorStore()
        store.vectors = data['vectors']
        store.metadata = data['metadata']

        print(f"📂 Loaded vector store from {filepath}")
        print(f"   Vectors: {len(store.vectors)}")

        return store


# Test vector store
if __name__ == "__main__":
    from document_loader import DocumentLoader
    from chunker import TextChunker
    from embeddings import EmbeddingGenerator
    import os

    if not os.getenv("VOYAGE_API_KEY"):
        print("❌ VOYAGE_API_KEY not found in .env")
        exit(1)

    print("=" * 80)
    print("Building Vector Store")
    print("=" * 80)

    # 1. Load documents
    print("\n1️⃣ Loading documents...")
    docs = DocumentLoader.load_directory("documents")

    # 2. Chunk documents
    print("\n2️⃣ Chunking documents...")
    chunker = TextChunker(chunk_size=300, chunk_overlap=50)
    chunks = chunker.chunk_documents(docs)

    # 3. Generate embeddings
    print(f"\n3️⃣ Generating embeddings for {len(chunks)} chunks...")
    embedder = EmbeddingGenerator()
    chunk_texts = [chunk.content for chunk in chunks]
    embeddings = embedder.embed_texts(chunk_texts)

    # 4. Create vector store
    print("\n4️⃣ Creating vector store...")
    store = VectorStore()

    # Prepare metadata
    metadata = [
        {
            'content': chunk.content,
            'source': chunk.metadata['source'],
            'chunk_id': chunk.metadata['chunk_id']
        }
        for chunk in chunks
    ]

    store.add_vectors(embeddings, metadata)

    # 5. Test search
    print("\n5️⃣ Testing search...")
    print("=" * 80)

    test_queries = [
        "¿Cómo resetear mi contraseña?",
        "¿Cómo generar una factura?",
        "¿Qué es retribución flexible?"
    ]

    for i, query in enumerate(test_queries):
        print(f"\n🔍 Query: '{query}'")
        print("-" * 80)

        try:
            # Get query embedding
            query_embedding = embedder.embed_query(query)

            # Search
            results = store.search(query_embedding, top_k=3)

            # Display results
            for j, (metadata, score) in enumerate(results, 1):
                print(f"\nResult {j} (similarity: {score:.4f}):")
                print(f"  Source: {metadata['source']}")
                print(f"  Content: {metadata['content'][:150]}...")

            # Wait between queries to avoid rate limits (3 RPM = 20 seconds between calls)
            if i < len(test_queries) - 1:
                print("\n⏳ Waiting 20 seconds to avoid rate limits...")
                time.sleep(20)

        except Exception as e:
            print(f"\n❌ Error: {e}")
            print("Skipping this query...")

    # 6. Save store (always save, even if some queries failed)
    print("\n\n6️⃣ Saving vector store...")
    store.save("vector_store.pkl")

    print("\n" + "=" * 80)
    print("✅ Vector store built successfully!")
    print("=" * 80)