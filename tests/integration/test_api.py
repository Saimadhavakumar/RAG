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
    from app.reporting.quality_gate import log_human_approval as real_log_human_approval

    audit_file = tmp_path / "audit_log.json"
    payload = {
        "action": "Approve Prompt Guardrail Update v1",
        "approved": True,
        "reviewer": "QA_Lead_Alex",
        "comments": "Audited zero hallucination risks.",
    }
    with patch(
        "app.api.main.log_human_approval",
        side_effect=lambda **kwargs: real_log_human_approval(**kwargs, audit_path=str(audit_file)),
    ):
        response = client.post("/api/v1/human-approval", json=payload)

    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "recorded"
    assert data["approval"]["reviewer"] == "QA_Lead_Alex"
    assert audit_file.exists()


from unittest.mock import patch
from langchain_core.documents import Document


def test_latest_report_api():
    response = client.get("/api/v1/reports/latest")
    assert response.status_code in (200, 404)
    if response.status_code == 200:
        data = response.json()
        assert "quality_gate" in data


def test_web_reports_routes():
    list_res = client.get("/reports")
    assert list_res.status_code == 200
    assert "Generated Reports" in list_res.text

    for route in ["/reports/latest", "/reports/retrieval", "/reports/generator", "/reports/redteam", "/reports/combined"]:
        res = client.get(route)
        assert res.status_code in (200, 404)
        if res.status_code == 200:
            assert "RAGGuard AI" in res.text

    for api_route in [
        "/api/v1/reports/retrieval",
        "/api/v1/reports/generator",
        "/api/v1/reports/redteam",
        "/api/v1/reports/combined",
    ]:
        api_res = client.get(api_route)
        assert api_res.status_code in (200, 404)

    for pdf_route in [
        "/reports/latest/pdf",
        "/reports/retrieval/pdf",
        "/reports/generator/pdf",
        "/reports/redteam/pdf",
        "/reports/combined/pdf",
    ]:
        pdf_res = client.get(pdf_route)
        assert pdf_res.status_code in (200, 404)
        if pdf_res.status_code == 200:
            assert pdf_res.headers["content-type"] == "application/pdf"
            assert pdf_res.content.startswith(b"%PDF-")

    missing_res = client.get("/reports/nonexistent.html")
    assert missing_res.status_code == 404


def test_prometheus_metrics_endpoint():
    response = client.get("/metrics")
    assert response.status_code == 200
    body = response.text
    assert "ragguard_eval_pass_rate_pct" in body
    assert "ragguard_golden_dataset_size" in body
    assert "ragguard_quality_gate_passed" in body


def test_golden_dataset_api(tmp_path):
    from app.evaluation.dataset import get_default_eval_dataset, save_eval_dataset_to_json

    get_res = client.get("/api/v1/golden-dataset")
    assert get_res.status_code == 200
    data = get_res.json()
    assert data["total_samples"] >= 50
    assert any(s["id"] == "DEV-001" for s in data["samples"])

    temp_dataset = tmp_path / "golden_dataset.json"
    save_eval_dataset_to_json(get_default_eval_dataset(), str(temp_dataset))
    with patch("app.api.main.GOLDEN_DATASET_PATH", str(temp_dataset)), \
         patch("app.api.main.save_eval_dataset_to_json", side_effect=lambda ds, _: save_eval_dataset_to_json(ds, str(temp_dataset))):
        post_res = client.post(
            "/api/v1/golden-dataset",
            json={
                "id": "TEST-999",
                "query": "What is DevOps testing?",
                "ground_truth_answer": "Automated continuous testing.",
                "expected_sources": ["Devops unit-3.pdf"],
                "is_answerable": True,
                "category": "functional",
            },
        )
    assert post_res.status_code == 200
    assert post_res.json()["sample"]["id"] == "TEST-999"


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
