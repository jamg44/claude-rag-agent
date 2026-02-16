"""Document loader - reads various file formats"""
import os
from pathlib import Path
from typing import List, Dict
import pypdf


class Document:
    """Represents a loaded document"""

    def __init__(self, content: str, metadata: Dict):
        self.content = content
        self.metadata = metadata

    def __repr__(self):
        return f"Document(source={self.metadata.get('source')}, length={len(self.content)})"


class DocumentLoader:
    """Load documents from various file formats"""

    @staticmethod
    def load_txt(file_path: str) -> Document:
        """Load a text file"""
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()

        return Document(
            content=content,
            metadata={
                'source': file_path,
                'type': 'txt'
            }
        )

    @staticmethod
    def load_md(file_path: str) -> Document:
        """Load a markdown file"""
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()

        return Document(
            content=content,
            metadata={
                'source': file_path,
                'type': 'md'
            }
        )

    @staticmethod
    def load_pdf(file_path: str) -> Document:
        """Load a PDF file"""
        content = ""

        with open(file_path, 'rb') as f:
            pdf_reader = pypdf.PdfReader(f)

            for page_num, page in enumerate(pdf_reader.pages):
                text = page.extract_text()
                content += f"\n--- Page {page_num + 1} ---\n{text}"

        return Document(
            content=content,
            metadata={
                'source': file_path,
                'type': 'pdf',
                'pages': len(pdf_reader.pages)
            }
        )

    @staticmethod
    def load_directory(directory: str) -> List[Document]:
        """Load all supported documents from a directory"""
        documents = []
        directory_path = Path(directory)

        # Supported extensions
        loaders = {
            '.txt': DocumentLoader.load_txt,
            '.md': DocumentLoader.load_md,
            '.pdf': DocumentLoader.load_pdf
        }

        for file_path in directory_path.rglob('*'):
            if file_path.is_file():
                extension = file_path.suffix.lower()

                if extension in loaders:
                    try:
                        doc = loaders[extension](str(file_path))
                        documents.append(doc)
                        print(f"✅ Loaded: {file_path.name}")
                    except Exception as e:
                        print(f"❌ Error loading {file_path.name}: {e}")

        return documents


# Test the loader
if __name__ == "__main__":
    # Load all documents from the documents directory
    docs = DocumentLoader.load_directory("documents")

    print(f"\n📚 Loaded {len(docs)} documents:")
    for doc in docs:
        print(f"  - {doc}")
        print(f"    Preview: {doc.content[:100]}...")