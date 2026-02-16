"""Embedding generation using Voyage AI"""
import os
from typing import List
import numpy as np
from dotenv import load_dotenv
import voyageai

load_dotenv()


class EmbeddingGenerator:
    """Generate embeddings for text chunks"""

    def __init__(self, model: str = "voyage-3-lite"):
        """
        Initialize embedding generator

        Args:
            model: Voyage AI model to use
                - voyage-3-lite: Fast and cheap (1024 dims)
                - voyage-3: Better quality (1024 dims)
        """
        self.model = model
        self.client = voyageai.Client(api_key=os.getenv("VOYAGE_API_KEY"))
        self.dimension = 1024  # Voyage models use 1024 dimensions

    def embed_text(self, text: str) -> np.ndarray:
        """Generate embedding for a single text

        Args:
            text: Text to embed

        Returns:
            Numpy array of embedding vector
        """
        result = self.client.embed(
            [text],
            model=self.model,
            input_type="document"
        )
        return np.array(result.embeddings[0])

    def embed_texts(self, texts: List[str]) -> np.ndarray:
        """Generate embeddings for multiple texts (batch)

        Args:
            texts: List of texts to embed

        Returns:
            Numpy array of shape (len(texts), dimension)
        """
        # Voyage supports batching - more efficient
        result = self.client.embed(
            texts,
            model=self.model,
            input_type="document"
        )
        return np.array(result.embeddings)

    def embed_query(self, query: str) -> np.ndarray:
        """Generate embedding for a search query

        Args:
            query: Search query text

        Returns:
            Numpy array of embedding vector
        """
        result = self.client.embed(
            [query],
            model=self.model,
            input_type="query"  # Different input type for queries
        )
        return np.array(result.embeddings[0])


# Test embeddings
if __name__ == "__main__":
    from document_loader import DocumentLoader
    from chunker import TextChunker

    # Check for API key
    if not os.getenv("VOYAGE_API_KEY"):
        print("❌ VOYAGE_API_KEY not found in .env")
        print("Get free API key at: https://www.voyageai.com/")
        exit(1)

    # Load and chunk documents
    print("Loading documents...")
    docs = DocumentLoader.load_directory("documents")

    print("Chunking documents...")
    chunker = TextChunker(chunk_size=300, chunk_overlap=50)
    chunks = chunker.chunk_documents(docs)

    print(f"Generating embeddings for {len(chunks)} chunks...")

    # Generate embeddings
    embedder = EmbeddingGenerator()
    chunk_texts = [chunk.content for chunk in chunks]
    embeddings = embedder.embed_texts(chunk_texts)

    print(f"\n✅ Generated embeddings")
    print(f"   Shape: {embeddings.shape}")
    print(f"   Dimension: {embeddings.shape[1]}")

    # Test query embedding
    query = "¿Cómo resetear mi contraseña?"
    query_embedding = embedder.embed_query(query)

    print(f"\n🔍 Query embedding:")
    print(f"   Query: '{query}'")
    print(f"   Shape: {query_embedding.shape}")
    print(f"   First 5 values: {query_embedding[:5]}")

