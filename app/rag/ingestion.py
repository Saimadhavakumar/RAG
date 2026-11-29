
import logging
from pathlib import Path
from typing import List, Tuple, Dict
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

logger = logging.getLogger(__name__)


def load_single_pdf(file_path: str) -> List[Document]:
    """Loads all non-empty text pages from a single PDF file."""
    path = Path(file_path)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"PDF file not found: {file_path}")

    loader = PyPDFLoader(str(path))
    pages = loader.load()
    return [doc for doc in pages if doc.page_content and doc.page_content.strip()]


def load_documents_with_report(directory: str) -> Tuple[List[Document], List[Dict[str, str]]]:
    """
    Recursively loads all PDF files in `directory`, skipping corrupted/unreadable files
    instead of aborting the whole batch.

    Returns:
        (loaded_pages, failed_files)
    """
    dir_path = Path(directory)
    if not dir_path.exists() or not dir_path.is_dir():
        raise FileNotFoundError(f"Directory not found: {directory}")

    pdf_files = sorted(
        p for p in dir_path.rglob("*") if p.is_file() and p.suffix.lower() == ".pdf"
    )

    documents: List[Document] = []
    failed_files: List[Dict[str, str]] = []

    for file_path in pdf_files:
        try:
            pages = load_single_pdf(str(file_path))
            if not pages:
                logger.warning("Skipping PDF with no extractable text: %s", file_path)
                failed_files.append({
                    "file": file_path.name,
                    "error": "No extractable text found (possibly scanned/image-only PDF).",
                })
                continue
            documents.extend(pages)
        except Exception as err:
            logger.warning("Failed to load PDF '%s': %s", file_path, err)
            failed_files.append({"file": file_path.name, "error": str(err)})

    return documents, failed_files


def load_documents(directory: str) -> List[Document]:
    """Loads all readable PDF pages from `directory` (recursive)."""
    documents, _ = load_documents_with_report(directory)
    return documents


def split_documents(documents: List[Document]) -> List[Document]:
    if not documents:
        return []
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150
    )

    return splitter.split_documents(documents)


if __name__ == "__main__":
    docs = load_documents("data/documents")
    chunks = split_documents(docs)

    print(f"Documents loaded: {len(docs)}")
    print(f"Chunks created: {len(chunks)}")

    if chunks:
        print("\nFirst chunk:")
        print(chunks[0].page_content[:500])
