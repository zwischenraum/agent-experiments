from pathlib import Path

import chromadb
import fitz  # PyMuPDF
from openai import OpenAI
from transformers import AutoTokenizer

from src.settings import settings


def extract_text_from_pdf(pdf_path: str) -> str:
    """Extract text from a PDF file."""
    doc = fitz.open(pdf_path)
    text = ""
    for page in doc:
        text += page.get_text()
    doc.close()
    return text


def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 200) -> list[str]:
    """Split text into overlapping chunks using token-level chunking."""
    tokenizer = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")

    tokens = tokenizer.encode(text, add_special_tokens=False)

    chunks = []
    start = 0
    while start < len(tokens):
        end = start + chunk_size
        chunk_tokens = tokens[start:end]

        chunk_text = tokenizer.decode(chunk_tokens, skip_special_tokens=True)
        chunks.append(chunk_text)

        start = end - overlap

    return chunks


def get_embeddings(texts: list[str]) -> list[list[float]]:
    """Get embeddings for a list of texts using OpenAI."""
    client = OpenAI(api_key=settings.openai_api_key, base_url=settings.openai_base_url)
    response = client.embeddings.create(model=settings.embedding_model, input=texts)
    return [embedding.embedding for embedding in response.data]


def ingest_pdfs(
    pdf_folder: str,
    collection_name: str = "pdf_documents",
    chroma_path: str = "./chroma_db",
) -> None:
    """Ingest PDFs from a folder into ChromaDB."""

    # Initialize ChromaDB
    client = chromadb.PersistentClient(path=chroma_path)
    collection = client.get_or_create_collection(collection_name)

    pdf_folder = Path(pdf_folder)

    for pdf_file in pdf_folder.glob("*.pdf"):
        # Extract text
        text = extract_text_from_pdf(str(pdf_file))

        # Skip empty PDFs
        if not text.strip():
            continue

        # Chunk text
        chunks = chunk_text(text)

        # Get embeddings
        embeddings = get_embeddings(chunks)

        # Prepare metadata
        ids = [f"{pdf_file.stem}_{i}" for i in range(len(chunks))]
        metadatas = [
            {"source": str(pdf_file), "chunk_index": i} for i in range(len(chunks))
        ]

        # Add to collection
        collection.add(
            embeddings=embeddings, documents=chunks, metadatas=metadatas, ids=ids
        )


if __name__ == "__main__":
    # Example usage
    ingest_pdfs("./pdf")
