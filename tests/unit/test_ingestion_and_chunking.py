import pytest
from pathlib import Path
from unittest.mock import MagicMock, patch
from langchain_core.documents import Document
from app.rag.ingestion import load_documents, load_documents_with_report, split_documents
from app.rag.vector_store import index_documents


def test_load_documents_empty_dir(tmp_path):
    empty_dir = tmp_path / "empty_docs"
    empty_dir.mkdir()
    docs = load_documents(str(empty_dir))
    assert docs == []


def test_load_documents_missing_dir_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_documents(str(tmp_path / "does_not_exist"))


def test_load_documents_with_report_skips_bad_pdf(tmp_path):
    docs_dir = tmp_path / "pdfs"
    docs_dir.mkdir()
    bad_pdf = docs_dir / "corrupt.pdf"
    bad_pdf.write_bytes(b"not a real pdf")

    docs, failed = load_documents_with_report(str(docs_dir))
    assert docs == []
    assert len(failed) == 1
    assert failed[0]["file"] == "corrupt.pdf"


def test_split_documents_preserves_metadata():
    sample_doc = Document(
        page_content="DevOps is a set of practices that combines software development and IT operations. " * 20,
        metadata={"source": "Devops unit-1.pdf", "page": 1},
    )
    chunks = split_documents([sample_doc])
    assert len(chunks) > 1
    for chunk in chunks:
        assert chunk.metadata["source"] == "Devops unit-1.pdf"
        assert chunk.metadata["page"] == 1
        assert len(chunk.page_content) <= 800


def test_index_documents_batches_and_uses_stable_per_page_ids(tmp_path):
    mock_store = MagicMock()
    docs = [
        Document(page_content=f"chunk {i}", metadata={"source": "a.pdf", "page": 0})
        for i in range(5)
    ] + [
        Document(page_content="other file chunk", metadata={"source": "b.pdf", "page": 0})
    ]

    with patch("app.rag.vector_store.get_vector_store", return_value=mock_store):
        count = index_documents(docs, persist_directory=str(tmp_path), batch_size=2)

    assert count == 6
    assert mock_store.add_documents.call_count == 3

    # Verify b.pdf chunk starts at c0 regardless of how many chunks came before it
    last_call_ids = mock_store.add_documents.call_args_list[-1].kwargs["ids"]
    assert last_call_ids[-1].startswith("b_p0_c0_")
