```sh
cd ..  # Sal del proyecto claude-agent
mkdir rag-agent
cd rag-agent

# Setup
uv init
uv venv
source .venv/bin/activate

# Dependencias básicas
uv add anthropic python-dotenv

# Para RAG necesitamos:
uv add numpy  # Para operaciones con vectores
uv add pypdf  # Para leer PDFs


touch .env
touch .gitignore
mkdir documents  # Aquí pondremos los docs de prueba
mkdir tests
```