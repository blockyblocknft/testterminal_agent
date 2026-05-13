"""
Ingest PDFs and text files into ChromaDB.

Usage:
    python ingest.py path/to/file.pdf
    python ingest.py path/to/docs/           # ingest all PDFs in a folder
"""

import sys
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader, TextLoader, DirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

CHROMA_DIR = "./chroma_db"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
EMBED_MODEL = "all-MiniLM-L6-v2"


def get_embeddings() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(model_name=EMBED_MODEL)


def get_vectorstore() -> Chroma:
    return Chroma(
        persist_directory=CHROMA_DIR,
        embedding_function=get_embeddings(),
    )


def _load_path(path: Path) -> list:
    if path.is_dir():
        loader = DirectoryLoader(str(path), glob="**/*.pdf", loader_cls=PyPDFLoader)
        return loader.load()
    if path.suffix.lower() == ".pdf":
        return PyPDFLoader(str(path)).load()
    return TextLoader(str(path), encoding="utf-8").load()


def ingest(file_path: str) -> int:
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Path not found: {file_path}")

    docs = _load_path(path)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    chunks = splitter.split_documents(docs)

    vectorstore = get_vectorstore()
    vectorstore.add_documents(chunks)
    return len(chunks)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python ingest.py <file_or_folder>")
        sys.exit(1)

    target = sys.argv[1]
    count = ingest(target)
    print(f"Ingested {count} chunks from '{target}' into ChromaDB at '{CHROMA_DIR}'")
