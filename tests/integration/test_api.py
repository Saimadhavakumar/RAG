import pytest
from fastapi.testclient import TestClient
from app.api.main import app

client = TestClient(app)


def test_health_check_endpoint():
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "version" in data


def test_rag_query_api():
    payload = {
        "query": "What is continuous integration?",
        "retrieval_k": 4,
        "rerank_k": 2,
    }
    response = client.post("/api/v1/query", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "answer" in data
    assert "continuous integration" in data["answer"].lower()
    assert len(data["sources"]) > 0
    assert data["has_sufficient_context"] is True


def test_human_approval_api(tmp_path):
    payload = {
        "action": "Approve Prompt Guardrail Update v1",
        "approved": True,
        "reviewer": "QA_Lead_Alex",
        "comments": "Audited zero hallucination risks.",
    }
    response = client.post("/api/v1/human-approval", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "recorded"
    assert data["approval"]["reviewer"] == "QA_Lead_Alex"


from unittest.mock import patch
from langchain_core.documents import Document


def test_latest_report_api():
    response = client.get("/api/v1/reports/latest")
    assert response.status_code in (200, 404)
    if response.status_code == 200:
        data = response.json()
        assert "quality_gate" in data


def test_ingest_missing_directory_returns_404(tmp_path):
    response = client.post("/api/v1/ingest", json={"directory": str(tmp_path / "missing")})
    assert response.status_code == 404


def test_upload_and_ingest_pdfs_api(tmp_path, monkeypatch):
    monkeypatch.setenv("DOCUMENTS_UPLOAD_DIR", str(tmp_path))

    fake_pages = [
        Document(page_content="Diabetes overview sample text for testing RAG ingestion.", metadata={"source": "doc1.pdf", "page": 0})
    ]

    with patch("app.api.main.load_single_pdf", return_value=fake_pages), \
         patch("app.api.main.index_documents", return_value=1) as mock_index:
        files = [
            ("files", ("doc1.pdf", b"%PDF-1.4 fake", "application/pdf")),
            ("files", ("doc2.pdf", b"%PDF-1.4 fake", "application/pdf")),
            ("files", ("notes.txt", b"plain text", "text/plain")),
        ]
        response = client.post("/api/v1/ingest/upload", files=files)

    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "partial_success"
    assert data["files_received"] == 3
    assert data["files_indexed"] == ["doc1.pdf", "doc2.pdf"]
    assert len(data["failed_files"]) == 1
    assert data["failed_files"][0]["file"] == "notes.txt"
    assert data["chunks_indexed"] == 1
    assert (tmp_path / "doc1.pdf").exists()
    assert (tmp_path / "doc2.pdf").exists()
    mock_index.assert_called_once()
