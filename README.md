# RAG experiment

# RAG Agent - Retrieval Augmented Generation

> RAG system built from scratch without frameworks to understand the fundamentals

## What is this?

A RAG (Retrieval Augmented Generation) system that allows Claude to answer questions based on your personal documents. Built without LangChain to understand each component.

## Features

- ✅ **Document Loader** - Supports TXT, MD, PDF
- ✅ **Intelligent Chunking** - Splits documents while maintaining semantic context
- ✅ **Semantic Search** - Search by meaning, not keywords
- ✅ **Vector Store** - Persistent embedding storage
- ✅ **Claude Integration** - Answers based on relevant context

## How it works
```
1. Load docs → 2. Chunk → 3. Generate embeddings → 4. Store vectors
                                                           ↓
                                    User query → 5. Semantic search
                                                           ↓
                                    6. Claude generates answer with context
```

## Quick Start

### 1. Setup
```bash
# Create environment
uv venv
source .venv/bin/activate

# Install dependencies
uv sync
```

### 2. Configure API Keys

Create `.env`:
```
ANTHROPIC_API_KEY=your_anthropic_key
VOYAGE_API_KEY=your_voyage_key
```

Get API keys:
- Anthropic: https://console.anthropic.com/
- Voyage AI: https://www.voyageai.com/ (free tier available)

### 3. Add Your Documents

Place your documents in the `documents/` folder:
```bash
documents/
├── faq.md
├── manual.pdf
└── notes.txt
```

### 4. Build Vector Store
```bash
python vector_store.py
```

This will:
- Load all documents from `documents/`
- Chunk them intelligently
- Generate embeddings
- Save to `vector_store.pkl`

### 5. Ask Questions
```bash
python rag_agent.py
```

Interactive mode - type your questions:
```
❓ Your question: How do I reset my password?
❓ Your question: What is flexible compensation?
❓ Your question: quit
```

## Components Explained

### Document Loader
Reads various file formats and converts them to a unified `Document` format with content and metadata.

**Supported formats:** `.txt`, `.md`, `.pdf`

### Chunker
Splits documents into smaller pieces (chunks) for better semantic search. Uses intelligent boundary detection (sentences, paragraphs) to maintain context.

**Default settings:**
- Chunk size: 300 characters
- Overlap: 50 characters (prevents context loss)

### Embeddings
Converts text chunks into numerical vectors (embeddings) that capture semantic meaning. Uses Voyage AI's `voyage-3-lite` model (512 dimensions).

**Why embeddings?**
- "How do I upload files?" and "File upload instructions" → similar vectors
- Enables semantic search, not just keyword matching

### Vector Store
Stores embeddings and performs similarity search using cosine similarity. Built with pure numpy - no heavy dependencies.

**Search algorithm:**
```python
similarity = dot(query_vector, doc_vector) / (norm(query) * norm(doc))
```

### RAG Agent
Combines retrieval + generation:
1. Converts user question to embedding
2. Finds top-k most similar chunks
3. Sends chunks to Claude as context
4. Claude generates answer based only on provided context

## Configuration

### Chunk Size
Adjust in `chunker.py`:
```python
chunker = TextChunker(
    chunk_size=300,    # Larger = more context, fewer chunks
    chunk_overlap=50   # Overlap between chunks
)
```

### Number of Results
Adjust in `rag_agent.py`:
```python
results, context = retrieve_context(query, top_k=3)  # Return top 3 chunks
```

### Embedding Model
Change in `embeddings.py`:
```python
embedder = EmbeddingGenerator(
    model="voyage-3-lite"  # or "voyage-3" for better quality
)
```

## Testing
```bash
# Verify vector store
python verify_store.py

# Test search only
python test_search.py
```

## Why No LangChain?

This project intentionally avoids frameworks to learn fundamentals:

✅ **Learn how RAG actually works**
- Understand chunking strategies
- See how embeddings represent meaning
- Grasp vector similarity search

✅ **Full control**
- Customize every component
- Debug easily
- No magic abstractions

✅ **Production-ready code**
- Simple, maintainable
- Easy to extend
- No framework lock-in

## Learning Objectives

By building this, you have:

1. **Document Processing** - How to load and parse different formats
2. **Text Chunking** - Splitting strategies and overlap importance
3. **Embeddings** - How text becomes searchable vectors
4. **Vector Search** - Cosine similarity and relevance scoring
5. **RAG Pattern** - Retrieval → Augmentation → Generation flow

## Troubleshooting

### Rate Limits (Voyage AI)
Free tier has 3 requests per minute. Add delays between queries:
```python
import time
time.sleep(20)  # Wait 20 seconds between queries
```

Or add payment method (still free up to 200M tokens).

### Memory Issues
For large document sets, consider:
- Smaller chunk sizes
- Batch processing
- Using a proper vector DB (FAISS, Pinecone)

### Poor Search Results
Try:
- Adjusting chunk size
- Increasing `top_k` results
- Better embedding model (`voyage-3` vs `voyage-3-lite`)
- Adding metadata filtering

## Next Steps

**Enhancements to try:**
- [ ] Add streaming responses
- [ ] Implement hybrid search (keyword + semantic)
- [ ] Add metadata filtering (search only in specific docs)
- [ ] Cache embeddings (don't regenerate unchanged docs)
- [ ] Re-ranking for better result ordering

## Tech Stack

- **Python 3.12+**
- **Anthropic Claude** - LLM for answer generation
- **Voyage AI** - Embedding generation
- **NumPy** - Vector operations
- **PyPDF** - PDF parsing
- **UV** - Python package manager


## Voyage AI for embeddings

You need a Voyage AI API key (**free**):

1. Go to https://www.voyageai.com/
2. Sign up (free)
3. Copy API key
4. Add to `.env`

Alternatives:

- OpenAI / Anthropic
- Local models (sentence-transformers, with GPU)
- Cohere Embed

## Re-ranking

How re-ranking works:

- First stage (quick retrieval):
A bi-encoder or model such as BM25 retrieves the ~100 most similar documents. It is fast, but can make relevance errors.

- Second stage (re-ranking):
A cross-encoder analyzes each pair (query, document) and assigns a more accurate score, reordering the list.

- Final result:
Only the top-k best-ranked documents (e.g., 5 or 10) are passed to the generative model.

## Hybrid Search

What is hybrid search?

It combines two types of search:

- Lexical search (sparse): such as BM25, which finds exact keyword matches.
- Semantic search (dense): such as vector embeddings, which understand the meaning behind words.
👉 The goal is to leverage the best of both: lexical precision + semantic understanding.

How does it relate to re-ranking?

First: a hybrid search is performed to obtain a broad set of relevant candidates (fast, good recall).

Then: re-ranking is applied with a cross-encoder to reorder those results and keep the most relevant ones (slower, high precision).

It is a two-stage flow:

- Hybrid retrieval → speed and coverage.
- Re-ranking with cross-encoder → final accuracy.

How are hybrid results merged?

A common technique is Reciprocal Rank Fusion (RRF), which combines the rankings of both methods (lexical and semantic) without relying on their direct scores, using only their positions.

In summary:
🔹 Hybrid search = combining retrieval methods.
🔹 Re-ranking = final refinement with more accurate models.
✅ Together, they significantly improve the quality of responses in RAG.

## License

MIT

## Learning Resources

- [Voyage AI Docs](https://docs.voyageai.com/)
- [Anthropic Docs](https://docs.anthropic.com/)
- [Understanding Embeddings](https://platform.openai.com/docs/guides/embeddings)
- [RAG Explained](https://www.anthropic.com/news/contextual-retrieval)
