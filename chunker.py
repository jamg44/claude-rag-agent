"""Text chunker - splits documents into smaller chunks"""
from typing import List
from document_loader import Document


class Chunk:
    """Represents a text chunk with metadata"""

    def __init__(self, content: str, metadata: dict):
        self.content = content
        self.metadata = metadata

    def __repr__(self):
        return f"Chunk(source={self.metadata.get('source')}, length={len(self.content)})"


class TextChunker:
    """Split documents into chunks for embedding"""

    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50):
        """
        Args:
            chunk_size: Target size of each chunk in characters
            chunk_overlap: Number of characters to overlap between chunks
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk_document(self, document: Document) -> List[Chunk]:
        """Split a document into chunks

        Args:
            document: Document to chunk

        Returns:
            List of Chunk objects
        """
        text = document.content
        chunks = []

        # Simple character-based chunking
        start = 0
        chunk_id = 0

        while start < len(text):
            # Calculate end position
            end = start + self.chunk_size

            # If not at the end, try to break at a sentence or word boundary
            if end < len(text):
                # Look for sentence end (., !, ?)
                sentence_end = max(
                    text.rfind('.', start, end),
                    text.rfind('!', start, end),
                    text.rfind('?', start, end)
                )

                if sentence_end > start:
                    end = sentence_end + 1
                else:
                    # Look for space
                    space_pos = text.rfind(' ', start, end)
                    if space_pos > start:
                        end = space_pos

            # Extract chunk
            chunk_text = text[start:end].strip()

            if chunk_text:
                chunks.append(Chunk(
                    content=chunk_text,
                    metadata={
                        **document.metadata,
                        'chunk_id': chunk_id,
                        'start_char': start,
                        'end_char': end
                    }
                ))
                chunk_id += 1

            # Move start position (with overlap)
            start = end - self.chunk_overlap

        return chunks

    def chunk_documents(self, documents: List[Document]) -> List[Chunk]:
        """Chunk multiple documents

        Args:
            documents: List of documents to chunk

        Returns:
            List of all chunks
        """
        all_chunks = []

        for doc in documents:
            chunks = self.chunk_document(doc)
            all_chunks.extend(chunks)

        return all_chunks


# Test the chunker
if __name__ == "__main__":
    from document_loader import DocumentLoader

    # Load documents
    docs = DocumentLoader.load_directory("documents")

    # Create chunker
    chunker = TextChunker(chunk_size=300, chunk_overlap=50)

    # Chunk all documents
    chunks = chunker.chunk_documents(docs)

    print(f"\n📄 Created {len(chunks)} chunks from {len(docs)} documents\n")

    # Show some examples
    print("Examples:")
    for i, chunk in enumerate(chunks[:5]):
        print(f"\nChunk {i + 1}:")
        print(f"  Source: {chunk.metadata['source']}")
        print(f"  Length: {len(chunk.content)} chars")
        print(f"  Content: {chunk.content[:150]}...")

    # Statistics
    print(f"\n📊 Statistics:")
    print(f"  Total chunks: {len(chunks)}")
    print(f"  Avg chunk size: {sum(len(c.content) for c in chunks) / len(chunks):.0f} chars")
    print(f"  Min chunk size: {min(len(c.content) for c in chunks)} chars")
    print(f"  Max chunk size: {max(len(c.content) for c in chunks)} chars")