"""RAG Agent - Retrieval Augmented Generation with Claude"""
import os
from anthropic import Anthropic
from dotenv import load_dotenv
from vector_store import VectorStore
from embeddings import EmbeddingGenerator

load_dotenv()

# Initialize
client = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
embedder = EmbeddingGenerator()
store = VectorStore.load("vector_store.pkl")

MODEL = "claude-sonnet-4-20250514"


def retrieve_context(query: str, top_k: int = 3) -> tuple[list, str]:
    """Retrieve relevant context for a query

    Args:
        query: User's question
        top_k: Number of chunks to retrieve

    Returns:
        Tuple of (results list, formatted context string)
    """
    # Get query embedding
    query_embedding = embedder.embed_query(query)

    # Search
    results = store.search(query_embedding, top_k=top_k)

    # Format context for Claude
    context_parts = []
    for i, (metadata, score) in enumerate(results, 1):
        context_parts.append(
            f"[Document {i}] (relevance: {score:.2f})\n"
            f"Source: {metadata['source']}\n"
            f"Content: {metadata['content']}\n"
        )

    context = "\n---\n".join(context_parts)
    return results, context


def answer_question(query: str, context: str) -> str:
    """Use Claude to answer question based on retrieved context

    Args:
        query: User's question
        context: Retrieved context from vector store

    Returns:
        Claude's answer
    """
    system_prompt = """You are a helpful assistant that answers questions based on the provided context.

IMPORTANT RULES:
- Answer ONLY based on the provided context
- If the context doesn't contain the answer, say "No encuentro esa información en los documentos proporcionados"
- Be concise and direct
- Answer in Spanish
- Cite the source when relevant (e.g., "Según el documento de facturación...")"""

    user_message = f"""Context from documents:
{context}

---

User question: {query}

Please answer the question based on the context above."""

    response = client.messages.create(
        model=MODEL,
        max_tokens=1024,
        system=system_prompt,
        messages=[
            {"role": "user", "content": user_message}
        ]
    )

    # Extract text from response
    answer = ""
    for block in response.content:
        if block.type == "text":
            answer += block.text

    return answer


def ask(query: str, show_context: bool = False):
    """Ask a question using RAG

    Args:
        query: User's question
        show_context: Whether to show retrieved context
    """
    print(f"\n{'='*80}")
    print(f"❓ Question: {query}")
    print('='*80)

    # Retrieve context
    print("\n🔍 Retrieving relevant information...")
    results, context = retrieve_context(query, top_k=3)

    # Show retrieved chunks
    print(f"\n📚 Found {len(results)} relevant chunks:")
    for i, (metadata, score) in enumerate(results, 1):
        print(f"   {i}. {metadata['source']} (similarity: {score:.3f})")

    if show_context:
        print(f"\n📄 Context sent to Claude:")
        print("-" * 80)
        print(context)
        print("-" * 80)

    # Generate answer
    print(f"\n🤖 Generating answer with Claude...")
    answer = answer_question(query, context)

    print(f"\n💬 Answer:")
    print("-" * 80)
    print(answer)
    print("-" * 80)


# Interactive mode
if __name__ == "__main__":
    print("=" * 80)
    print("RAG Agent - Ask questions about your documents")
    print("=" * 80)
    print("\nCommands:")
    print("  - Type your question to get an answer")
    print("  - 'context' to show retrieved context in next query")
    print("  - 'quit' to exit")
    print("=" * 80)

    show_context = False

    while True:
        user_input = input("\n❓ Your question: ").strip()

        if user_input.lower() == 'quit':
            print("\n👋 Goodbye!")
            break

        if user_input.lower() == 'context':
            show_context = not show_context
            status = "enabled" if show_context else "disabled"
            print(f"\n✅ Context display {status}")
            continue

        if user_input:
            try:
                ask(user_input, show_context=show_context)
            except Exception as e:
                print(f"\n❌ Error: {e}")